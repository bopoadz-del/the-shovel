"""Code a caller hands the platform is run in one place: the locked child
process of ``app.core.sandbox_process``. Nothing in the server runs a text
as code, and no block starts an interpreter of its own for it."""
import ast
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent / "app"
#: The one module that runs a text as code: the jail itself, inside the child.
THE_JAIL = "app/core/sandbox.py"


def _calls(tree: ast.AST, names: set[str]) -> list[int]:
    return [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in names]


def test_only_the_jail_runs_a_text_as_code():
    found = {}
    for path in sorted(APP.rglob("*.py")):
        where = _calls(ast.parse(path.read_text(encoding="utf-8")), {"exec", "eval"})
        if where:
            found[path.relative_to(APP.parent).as_posix()] = where
    assert set(found) == {THE_JAIL}, found


@pytest.mark.asyncio
async def test_the_code_block_runs_in_the_jail():
    from app.blocks.code import CodeBlock
    block = CodeBlock()
    ran = await block.process("result = sum(range(5))\nprint('done')", {"language": "python"})
    assert (ran["status"], ran["result"], ran["output"]) == ("success", 10, "done\n")
    # Passes the block's own reading of the text; the jail is what refuses it.
    kept = await block.process("import pathlib\nresult = pathlib.Path('/etc/hostname').read_text()",
                               {"language": "python"})
    assert kept["status"] == "error" and kept["error_type"] == "ImportError", kept


@pytest.mark.asyncio
@pytest.mark.parametrize("language", ["javascript", "js", "node", "bash", "sh"])
async def test_the_code_block_runs_python_only(language):
    from app.blocks.code import CodeBlock
    ran = await CodeBlock().process("console.log(1)", {"language": language})
    assert ran["status"] == "error" and "Supported: python" in ran["error"], ran


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["execute", "create_policy", "wrap_block", "get_stats"])
async def test_the_sandbox_block_reads_code_and_runs_none(action):
    from app.blocks.sandbox import SandboxBlock
    out = await SandboxBlock().process({"action": action, "code": "result = 1", "language": "python"})
    assert out == {"error": f"Unknown action: {action}"}


def test_what_a_library_prints_does_not_cost_the_answer():
    """scipy's ``fmin`` prints its own closing lines: they come back with
    what the code printed, and the result is kept."""
    from app.core.sandbox_process import run_in_process
    ran = run_in_process("from scipy.optimize import fmin\n"
                         "print('mine')\n"
                         "result = round(float(fmin(lambda v: (v[0] - 3.0) ** 2, [0.0])[0]), 3)", {}, 20)
    assert (ran["success"], ran["result"], ran["error"]) == (True, 3.0, None), ran
    assert ran["stdout"].startswith("mine\n") and "Optimization terminated successfully" in ran["stdout"]
