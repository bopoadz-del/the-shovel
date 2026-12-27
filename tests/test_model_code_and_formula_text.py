"""Code a model writes runs in the locked child process, never in the web
process, and a knowledge formula takes numbers and declared names only.

The first proof is the audit's own (25 Dec): the text ``sympify`` runs as
Python asks for an environment variable. The value is invented here."""

import json
import os
import threading
import time

import pytest

from app.blocks import _knowledge as kb
from app.blocks.formula_executor_v2 import FormulaExecutorV2Block

CANARY = "INVENTED-CANARY-4417"


class _Writer(FormulaExecutorV2Block):
    """The block with a model that answers with the code it was given."""

    def __init__(self, code, **config):
        super().__init__()
        self.config = {**self.config, "max_retries": 1, **config}
        self.code = code
        self.calls = 0

    async def _call_llm(self, prompt):
        self.calls += 1
        return self.code


async def _run(code, session=None, **config):
    writer = _Writer(code, **config)
    out = await writer.process({"task": "an invented sum", "variables": {}, "session": session})
    return out, writer


def _children():
    """The ids of this process's child processes, ended or not. A thread
    that ends between the listing and the read has no children to give."""
    found = set()
    for task in os.listdir("/proc/self/task"):
        try:
            with open(f"/proc/self/task/{task}/children", encoding="ascii") as f:
                found |= set(f.read().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
    return found


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [
    "import sympy\nresult = str(sympy.sympify(\"__import__('os').environ.get('CANARY')\"))",
    "import sympy\nresult = str(sympy.S(\"__import__('os').environ.get('CANARY')\"))",
    "import sympy\nx = sympy.Symbol('x')\nresult = str(x.subs(x, \"__import__('os').environ.get('CANARY')\"))",
])
async def test_text_run_as_code_is_refused_and_the_canary_stays(monkeypatch, code):
    monkeypatch.setenv("CANARY", CANARY)
    out, _ = await _run(code)
    assert out["status"] == "error", out
    assert "runs no text as code" in out["error"]
    assert CANARY not in json.dumps(out, default=str)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [
    "import math\nresult = math.floor(7.9) and __name__",
    "result = 6 * 7",
])
async def test_the_block_never_runs_code_in_this_process(monkeypatch, code):
    import app.core.sandbox as sandbox

    def here(*_a, **_k):
        raise AssertionError("run in the web process")

    monkeypatch.setattr(sandbox, "run_sandboxed", here)
    out, _ = await _run(code)
    assert "web process" not in str(out.get("error"))


@pytest.mark.asyncio
@pytest.mark.parametrize("past_result, past_print", [(11, 5), (3, 0)])
async def test_a_result_cut_short_says_by_how_much(past_result, past_print):
    from app.core.sandbox_child import OUTPUT_CHARS

    out, _ = await _run(f"print('y' * {OUTPUT_CHARS - 1 + past_print})\nresult = 'x' * {OUTPUT_CHARS + past_result}")
    assert out["result_cut_chars"] == past_result
    assert out.get("stdout_cut_chars", 0) == past_print


@pytest.mark.asyncio
@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="reads /proc")
@pytest.mark.parametrize("code, limit", [("while True:\n    pass", 2), ("n = 0\nwhile n < 10**12:\n    n = n + 1", 3)])
async def test_a_busy_loop_is_killed_and_nothing_is_left(code, limit):
    before = _children()
    started = time.monotonic()
    out, _ = await _run(code, timeout_seconds=limit)
    assert out["status"] == "error" and out["error_type"] == "TimeoutError", out
    assert time.monotonic() - started < limit + 10
    assert _children() <= before
    assert not [t for t in threading.enumerate() if t.name == "sandbox-reply"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["Busy", "SandboxUnavailable"])
async def test_a_sandbox_that_did_not_run_the_code_asks_for_no_new_code(monkeypatch, kind):
    import app.blocks.formula_executor_v2 as executor

    monkeypatch.setattr(executor, "run_in_process", lambda *_a, **_k: {
        "success": False, "error": "not run", "error_type": kind, "stdout": "", "result": None})
    out, writer = await _run("result = 1", max_retries=3)
    assert (out["error_type"], writer.calls) == (kind, 1)

    from app.blocks.formula_executor_v2 import _cache_key

    session = type("Session", (), {"code_cache": {_cache_key("an invented sum", {}): "result = 1"}})()
    out, writer = await _run("result = 2", session=session)
    assert (out["error_type"], writer.calls) == (kind, 0)


@pytest.mark.parametrize("text", [
    "__import__('os').environ.get('CANARY')", "a + b.__class__", "a + 'b'", "a if a else 2", "[a][0]",
    "sympify(a)", "Max(a, evaluate=2)", "a + undeclared", "lambda: a", "a(2)", "a +", None, 7,
])
def test_a_formula_line_takes_only_numbers_and_declared_names(text):
    with pytest.raises(ValueError):
        kb._formula(text, {"a": {}})


@pytest.mark.parametrize("text, value", [("2*a + pi - pi", 6.0), ("ceiling(a/2) + Max(0, -a)", 2.0),
                                         (" sqrt(a**2) ", 3.0)])
def test_a_formula_line_of_numbers_and_names_is_read(text, value):
    import sympy

    assert float(kb._formula(text, ["a"]).subs(sympy.Symbol("a"), 3)) == value


def _entry(rule_id, expression, variables):
    return {"id": rule_id, "type": "formula", "title": rule_id, "expression": expression, "variables": variables}


@pytest.mark.parametrize("bad", [
    _entry("bad.symbol", "a * other", {"a": {}}),
    _entry("bad.code", "__import__('os').getcwd()", {"a": {}}),
    _entry("bad.bound", "a", {"a": {"at_most": ["other / 2"]}}),
])
def test_an_entry_with_an_undeclared_name_is_refused_when_the_file_is_read(tmp_path, monkeypatch, caplog, bad):
    path = tmp_path / "kb.json"
    good = _entry("good.sum", "a + b", {"a": {}, "b": {"at_most": ["2*a"]}})
    path.write_text(json.dumps({"schema_version": "1", "kb_version": "t", "entries": [good, bad]}))
    monkeypatch.setenv("CONSTRUCTION_KB_FILE", str(path))
    assert [e["id"] for e in kb.load_knowledge()] == ["good.sum"]
    assert bad["id"] in caplog.text


@pytest.mark.parametrize("bad", [
    {"variables": {"a": {"at_most": 5}}},
    {"variables": [{"name": "a"}]},
    {"expression": "-" * 20_000 + "a"},
    {"expression": 7},
    {"variables": {"a": {"at_most": ["b"]}}},
])
def test_a_malformed_entry_is_refused_alone(tmp_path, monkeypatch, bad):
    path = tmp_path / "kb.json"
    good = _entry("invented.good", "a*2", {"a": {}})
    path.write_text(json.dumps({"entries": ["text", {**_entry("invented.bad", "a", {"a": {}}), **bad}, good]}))
    monkeypatch.setenv("CONSTRUCTION_KB_FILE", str(path))
    assert [entry["id"] for entry in kb.load_knowledge()] == ["invented.good"]


@pytest.mark.asyncio
@pytest.mark.parametrize("held_s, at_once", [(1.0, 2), (0.5, 3)])
async def test_a_run_waits_for_its_turn_past_the_tools_own_wait(monkeypatch, held_s, at_once):
    import asyncio

    from app.core import sandbox_process

    monkeypatch.setattr(sandbox_process, "BUSY_WAIT_S", 0.05)
    assert sandbox_process._slots.acquire(timeout=30)
    threading.Timer(held_s, sandbox_process._slots.release).start()
    outs = await asyncio.gather(*(_run(f"result = {n} + 1") for n in range(at_once)))
    assert [out["result"] for out, _ in outs] == [n + 1 for n in range(at_once)]


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [{1, 2}, 3 + 4j])
async def test_values_no_run_can_take_are_refused_before_the_model_is_asked(value):
    block = FormulaExecutorV2Block()
    asked = []
    block._call_llm = lambda prompt: asked.append(prompt)
    out = await block.process({"task": "double the invented figure", "variables": {"a": value}})
    assert (out["status"], out["error_type"], asked) == ("error", "TypeError", [])


@pytest.mark.parametrize("name", ["a", "b"])
@pytest.mark.parametrize("sent", ["1+40", "__import__('os').getpid()", True, float("nan")])
def test_a_value_that_is_not_a_number_never_reaches_the_formula(monkeypatch, name, sent):
    # The substitution holds by itself: here the input check is taken away.
    entry = _entry("invented.sum", "a + b", {"a": {}, "b": {}})
    monkeypatch.setattr(kb, "get_rule", lambda _id: entry)
    monkeypatch.setattr(kb, "_input_refusal", lambda *_a: None)
    with pytest.raises(ValueError, match=f"{name} needs a number"):
        kb.evaluate("invented.sum", **{"a": 1, "b": 2, name: sent})


def test_every_shipped_formula_is_taken():
    with open(kb._KB_PATH, encoding="utf-8") as f:
        shipped = json.load(f)["entries"]
    assert not [e["id"] for e in shipped if kb._entry_refusal(e)]


@pytest.mark.parametrize("value", [{1, 2}, 3 + 4j])
def test_the_sandbox_refuses_values_it_cannot_hand_over(value):
    from app.core.sandbox_process import run_in_process

    out = run_in_process("result = 1", {"a": value}, 5)
    assert (out["success"], out["error_type"]) == (False, "TypeError")
    assert "plain data" in out["error"]


@pytest.mark.parametrize("wait_s", [0.05, 0.1])
def test_a_run_that_gets_no_turn_in_its_wait_is_refused_as_busy(wait_s):
    from app.core import sandbox_process

    assert sandbox_process._slots.acquire(timeout=60)
    try:
        out = sandbox_process.run_in_process("result = 1", {}, 5, wait_s=wait_s)
    finally:
        sandbox_process._slots.release()
    assert (out["success"], out["error_type"]) == (False, "Busy")
