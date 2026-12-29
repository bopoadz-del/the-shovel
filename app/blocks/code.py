"""Code Block - Python run in the sandbox process, with an AST analysis first"""

import ast
import json
import time
from typing import Any, Dict

from app.core.universal_base import UniversalBlock
import logging

logger = logging.getLogger(__name__)

_TIMEOUT = 10  # seconds

_DANGEROUS_PATTERNS = [
    "os.system", "subprocess", "shutil.rmtree", "__import__",
    "open(", "os.remove", "os.unlink", "socket.connect",
]


def _in_json(value: Any) -> Any:
    """Infinity and not-a-number have no JSON form, and a reply that holds
    one cannot be sent: at any depth they go out as their names."""
    return json.loads(json.dumps(value), parse_constant=str)


def _analyze(code: str) -> Dict:
    issues = []
    for pat in _DANGEROUS_PATTERNS:
        if pat in code:
            issues.append(f"Potentially unsafe: {pat}")

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {"valid": False, "error": str(e), "issues": issues}

    imports = [
        node.names[0].name if hasattr(node, "names") and node.names else ""
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    funcs = [
        node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
    ]
    classes = [
        node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
    ]
    lines = code.splitlines()

    return {
        "valid": True,
        "lines": len(lines),
        "imports": list(set(filter(None, imports))),
        "functions": funcs,
        "classes": classes,
        "issues": issues,
    }


async def _run_python(code: str, timeout: int) -> Dict:
    """One run of ``code`` in the sandbox process the ``run_code`` tool uses
    (``app.core.sandbox_process``): no file, no network, no other process."""
    from app.core.offload import off_loop_in
    from app.core.sandbox_process import run_in_process

    start = time.monotonic()
    ran = await off_loop_in("sandbox", run_in_process, code, {}, float(timeout))
    reply = {
        "status": "success" if ran["success"] else "error",
        "output": ran.get("stdout") or "",
        "result": _in_json(ran.get("result")),
        "error": ran.get("error"),
        "error_type": ran.get("error_type"),
        "exit_code": 0 if ran["success"] else 1,
        "execution_time_ms": int((time.monotonic() - start) * 1000),
    }
    # The sandbox cuts long printing and a long text result, and says by how
    # much: a cut is passed on, so a cut list is never taken for a whole one.
    if ran.get("stdout_cut_chars"):
        reply["output_cut_chars"] = ran["stdout_cut_chars"]
    if ran.get("result_cut_chars"):
        reply["result_cut_chars"] = ran["result_cut_chars"]
    return reply


class CodeBlock(UniversalBlock):
    """Python run in the sandbox process, with static analysis first"""

    auto_validate = False
    name = "code"
    version = "2.0"
    description = "Run Python code in the sandbox; analyze code for issues"
    layer = 3
    tags = ["domain", "code", "execution"]
    requires = []

    ui_schema = {
        "input": {
            "type": "code",
            "accept": None,
            "placeholder": "Paste code to execute or describe code to analyze...",
            "multiline": True,
        },
        "output": {
            "type": "code",
            "fields": [
                {"name": "output", "type": "code", "label": "Result"},
                {"name": "language", "type": "text", "label": "Language"},
                {"name": "execution_time_ms", "type": "number", "label": "Time (ms)"},
            ],
        },
        "quick_actions": [
            {"icon": "🐍", "label": "Python", "prompt": "Write Python code to"},
        ],
    }

    async def process(self, input_data: Any, params: Dict = None) -> Dict:
        params = params or {}

        code = ""
        if isinstance(input_data, str):
            code = input_data
        elif isinstance(input_data, dict):
            code = (input_data.get("code") or input_data.get("text") or
                    input_data.get("input") or params.get("code", ""))
        else:
            code = params.get("code", "")

        language = params.get("language", "python").lower()
        operation = params.get("operation", "execute")
        timeout = min(int(params.get("timeout", _TIMEOUT)), 30)

        if not code or not code.strip():
            return {"status": "error", "error": "No code provided"}

        if operation == "analyze":
            analysis = _analyze(code)
            return {
                "status": "success",
                "operation": "analyze",
                "language": language,
                **analysis,
            }

        analysis = _analyze(code)
        if analysis.get("issues"):
            return {
                "status": "error",
                "error": "Refusing to execute: " + "; ".join(analysis["issues"]),
                "operation": operation,
                "issues": analysis["issues"],
            }

        # execute
        if language not in ("python", "py"):
            return {
                "status": "error",
                "error": f"Unsupported language: {language}. Supported: python",
            }
        result = await _run_python(code, timeout)

        return {
            **result,
            "language": language,
            "operation": operation,
            "lines_executed": len(code.splitlines()),
        }
