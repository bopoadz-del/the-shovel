"""Formula Executor v2 — LLM code generation + sandboxed execution.

Reasoning Engine Plan 4. Supersedes the pattern-matching FormulaExecutorBlock.

Flow: build prompt -> LLM writes Python -> run in the sandbox process ->
cache a success on the session -> retry with the error message on a failure.

The code runs in a child process of its own
(``app.core.sandbox_process.run_in_process``), the one the ``run_code`` tool
uses: the kernel keeps it off files, the network and other processes, its
environment carries no secret, and it is killed when ``timeout_seconds`` is up.
"""

import os
import re
from typing import Any, Dict, Optional

import httpx

from app.core.universal_base import UniversalBlock
from app.core.offload import off_loop_in
from app.core.sandbox_process import run_in_process, values_refusal

from app.prompts.codegen_system import build_codegen_prompt

_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)\s*```", re.DOTALL)


def _strip_fences(text: str) -> str:
    """Pull the code out of a ```python ...``` block; return text as-is if
    the LLM did not fence it."""
    m = _FENCE_RE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


def _cache_key(task: str, variables: Dict[str, Any]) -> str:
    """Stable key for a code-gen request: the task plus the sorted variable
    NAMES (not values — cached code is re-run with fresh values)."""
    names = ",".join(sorted(variables))
    return f"{task.strip().lower()}|{names}"


def _error(
    message: str,
    *,
    attempts: int = 0,
    generated_code: str = "",
    traceback: Optional[str] = None,
    error_type: Optional[str] = None,
    task: str = "",
) -> Dict[str, Any]:
    """Build an error result with the FULL key set every error path emits.

    The three error exits in ``process()`` previously returned inconsistent
    keys, so a caller doing ``out["generated_code"]`` could KeyError depending
    on which failure fired. This helper guarantees a uniform shape; the
    ``traceback`` key is always present (a test asserts on it)."""
    return {
        "status": "error",
        "error": message,
        "generated_code": generated_code,
        "traceback": traceback if traceback is not None else message,
        "error_type": error_type,
        "attempts": attempts,
        "task": task,
    }


#: The sandbox's own reasons for not running the code. New code would meet the
#: same answer, so none is asked for.
_NOT_THE_CODE = frozenset({"Busy", "SandboxUnavailable"})
#: How long a run waits for its turn. One runs at a time for the whole server
#: and the code is already paid for, so it waits out a few others.
_TURN_WAIT_S = 30.0


def _cut_short(ran: Dict[str, Any]) -> Dict[str, int]:
    """How many characters of the result or the print were left out, if any."""
    return {name: ran[name] for name in ("result_cut_chars", "stdout_cut_chars") if ran.get(name)}


async def _run(code: str, variables: Dict[str, Any], timeout_seconds: int) -> Dict[str, Any]:
    """Run ``code`` in the locked child process (``app.core.sandbox_process``),
    never in this one: it is killed at ``timeout_seconds``, holds no secret and
    reads no file of the app. Waited for in the sandbox's own threads."""
    return await off_loop_in("sandbox", run_in_process, code, variables, timeout_seconds,
                             wait_s=_TURN_WAIT_S)


class KernelCheckUnavailable(RuntimeError):
    """The kernel registry could not be consulted, so codegen is refused."""


def kernel_covering(task: str) -> Optional[str]:
    """Registry kernel name the ask names (name or display phrase), else None.

    Fails CLOSED. An import failure raises ``KernelCheckUnavailable``, and so
    does a name the text resolves to that the registry does not hold. In
    both cases nobody can prove that no kernel covers the ask, so the caller
    refuses codegen instead of improvising. Only a clean "no kernel named"
    returns None, and that falls through to codegen labelled ``improvised``.
    """
    try:
        from app.lib.construction_formulas import calculator_name_from_text
        from app.lib import formula_registry
        name = calculator_name_from_text(task)
        spec = formula_registry.get(name) if name else None
    except ImportError as exc:
        raise KernelCheckUnavailable(f"kernel registry unavailable: {exc}") from exc
    if not name:
        return None
    if spec is None:
        raise KernelCheckUnavailable(f"calculator {name} is not in the kernel registry")
    return name


class FormulaExecutorV2Block(UniversalBlock):
    name = "formula_executor_v2"
    version = "2.0.0"
    description = (
        "LLM code-generation: describe a task, an LLM writes Python, it runs "
        "sandboxed, results are cached, failures retried."
    )
    layer = 3
    tags = ["domain", "construction", "codegen", "llm", "sandbox", "reasoning"]
    requires = []

    default_config = {
        "max_retries": 2,        # extra attempts after the first
        "timeout_seconds": 10,
        "model": None,  # None -> active provider default_model
    }

    ui_schema = {
        "input": {
            "type": "json",
            "placeholder": '{"task": "concrete volume for a 10x8m slab 0.2m thick", "variables": {"length_m": 10, "width_m": 8, "thickness_m": 0.2}}',
            "multiline": True,
        },
        "output": {
            "type": "json",
            "fields": [
                {"name": "generated_code", "type": "code", "label": "Generated Code"},
                {"name": "result", "type": "text", "label": "Result"},
                {"name": "attempts", "type": "number", "label": "Attempts"},
            ],
        },
        "quick_actions": [
            {"icon": "", "label": "Calculate", "prompt": "Area of a 10 x 8 m room minus a 2 x 1 m void"},
        ],
    }

    async def _call_llm(self, prompt: str) -> str:
        """Send the code-gen prompt to the active LLM provider and return the reply.

        Routes via app.agents.runtime._llm_config so the block honours the same
        LLM_PROVIDER / GROQ_API_KEY precedence the agent runtime uses. Overridden
        by test doubles. Raises RuntimeError when no key is set so callers get a
        clear, non-secret error.
        """
        # Single provider HTTP egress (records to the model-call meter by
        # construction — see llm_client.record_provider_usage). Codegen wants
        # determinism (temperature 0.0); a provider's fixed_temperature still
        # wins inside simple_complete, which also raises on an unset key.
        from app.core import llm_client
        return await llm_client.simple_complete(
            prompt,
            temperature=0.0,
            model=self.config.get("model"),
            agent_name="formula_executor_v2",
        )

    async def process(self, input_data: Any, params: Dict = None) -> Dict:
        params = params or {}
        data = input_data if isinstance(input_data, dict) else {}
        # InputAdapter wraps a bare string as {"text": "..."}; accept that and
        # the legacy {"input": "..."} shape as the task description too.
        task = data.get("task") or data.get("formula_description") \
            or data.get("text") or data.get("input") \
            or params.get("task") \
            or (str(input_data) if not isinstance(input_data, dict) else "")
        variables = dict(data.get("variables") or data.get("input_values") or {})

        if not task.strip():
            return _error("No task description provided")

        # Kernel first: when a registered kernel formula covers the ask, the
        # model must not write its own -- refuse codegen and name the kernel.
        try:
            kernel = kernel_covering(task)
        except KernelCheckUnavailable as exc:
            return {
                "status": "error",
                "error": f"codegen refused: {exc}",
                "provenance": "refused",
                "certified": False,
                "task": task,
            }
        if kernel:
            return {
                "status": "error",
                "error": f"kernel {kernel} covers this; use construction_calc",
                "kernel": kernel,
                "use_action": "construction_calc",
                "provenance": "kernel",
                "task": task,
            }

        # Said before the model is asked: no code can take values it is not given.
        refusal = values_refusal(variables)
        if refusal:
            return _error(refusal, error_type="TypeError", attempts=0, task=task)

        timeout_seconds = int(self.config.get("timeout_seconds", 10))
        session = data.get("session") or params.get("session")
        key = _cache_key(task, variables)

        # --- cache hit: re-run the previously generated code, skip the LLM --
        if session is not None and key in session.code_cache:
            cached_code = session.code_cache[key]
            sandbox = await _run(cached_code, variables, timeout_seconds)
            if sandbox["success"]:
                return {
                    "status": "success",
                    "provenance": "improvised",
                    "certified": False,
                    "generated_code": cached_code,
                    "result": sandbox["result"],
                    "stdout": sandbox["stdout"],
                    **_cut_short(sandbox),
                    "attempts": 0,
                    "cache_hit": True,
                    "task": task,
                }
            if sandbox.get("error_type") in _NOT_THE_CODE:
                return _error(sandbox["error"], generated_code=cached_code,
                              error_type=sandbox["error_type"], attempts=0, task=task)
            # stale cache (e.g. variable set changed) — fall through to regen

        # --- generate -> run -> retry loop ---------------------------------
        max_attempts = 1 + int(self.config.get("max_retries", 2))
        prior_code: Optional[str] = None
        prior_error: Optional[str] = None
        last_code = ""
        last_error_type: Optional[str] = None
        last_error = "Code generation failed"

        for attempt in range(1, max_attempts + 1):
            prompt = build_codegen_prompt(
                task, variables,
                prior_code=prior_code, prior_error=prior_error,
            )
            try:
                raw = await self._call_llm(prompt)
            except Exception as e:
                # Transient LLM/network failure: record and retry until
                # ``max_attempts`` is exhausted, then surface the last error.
                last_error = f"Code generation failed: {e}"
                last_error_type = type(e).__name__
                prior_error = str(e)
                if attempt < max_attempts:
                    continue
                return _error(
                    last_error,
                    generated_code=last_code,
                    traceback=last_error,
                    error_type=last_error_type,
                    attempts=attempt,
                    task=task,
                )

            code = _strip_fences(raw)
            last_code = code
            sandbox = await _run(code, variables, timeout_seconds)
            if sandbox["success"]:
                if session is not None:
                    # Caching contract: this mutates the SAME ProjectSession
                    # object the caller passed in (threaded by reference
                    # reasoner -> plan_executor -> here). The caller MUST call
                    # ``store.save(session)`` after ``process()`` returns for
                    # this write to persist — process() does not save itself.
                    # See app/routers/project.py::project_ask for the real
                    # round trip.
                    session.code_cache[key] = code
                return {
                    "status": "success",
                    "provenance": "improvised",
                    "certified": False,
                    "generated_code": code,
                    "result": sandbox["result"],
                    "stdout": sandbox["stdout"],
                    **_cut_short(sandbox),
                    "attempts": attempt,
                    "cache_hit": False,
                    "task": task,
                }
            # failed — carry context into the next attempt
            last_error = sandbox.get("error") or "Sandbox execution failed"
            last_error_type = sandbox.get("error_type")
            if last_error_type in _NOT_THE_CODE:
                return _error(last_error, generated_code=code, error_type=last_error_type,
                              attempts=attempt, task=task)
            prior_code = code
            prior_error = last_error

        return _error(
            last_error,
            generated_code=last_code,
            traceback=last_error,
            error_type=last_error_type,
            attempts=max_attempts,
            task=task,
        )
