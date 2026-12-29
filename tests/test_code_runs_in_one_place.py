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


@pytest.mark.parametrize("runner", ["exec", "eval"])
def test_only_the_jail_runs_a_text_as_code(runner):
    found = {}
    for path in sorted(APP.rglob("*.py")):
        where = _calls(ast.parse(path.read_text(encoding="utf-8")), {runner})
        if where:
            found[path.relative_to(APP.parent).as_posix()] = where
    assert set(found) == ({THE_JAIL} if runner == "exec" else set()), found


@pytest.mark.asyncio
@pytest.mark.parametrize(("language", "count", "total"), [("python", 5, 10), ("py", 7, 21)])
async def test_the_code_block_runs_in_the_jail(language, count, total):
    from app.blocks.code import CodeBlock
    block = CodeBlock()
    ran = await block.process(f"result = sum(range({count}))\nprint('done')", {"language": language})
    assert (ran["status"], ran["result"], ran["output"]) == ("success", total, "done\n")
    # Passes the block's own reading of the text; the jail is what refuses it.
    kept = await block.process("import pathlib\nresult = pathlib.Path('/etc/hostname').read_text()",
                               {"language": language})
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


@pytest.mark.parametrize("target", [3.0, -7.0])
def test_what_a_library_prints_does_not_cost_the_answer(target):
    """scipy's ``fmin`` prints its own closing lines: they come back with
    what the code printed, and the result is kept."""
    from app.core.sandbox_process import run_in_process
    ran = run_in_process("from scipy.optimize import fmin\n"
                         "print('mine')\n"
                         "result = round(float(fmin(lambda v: (v[0] - target) ** 2, [0.0])[0]), 3)", {"target": target}, 20)
    assert (ran["success"], ran["result"], ran["error"]) == (True, target, None), ran
    assert ran["stdout"].startswith("mine\n") and "Optimization terminated successfully" in ran["stdout"]


@pytest.mark.parametrize(("name", "version"), [("sandbox", "2.0.0"), ("other", "9.1")])
def test_the_sandbox_block_says_which_block_it_is(name, version):
    from app.blocks.sandbox import SandboxBlock
    block = SandboxBlock()
    block.name, block.version = name, version
    assert block.health() == {"name": name, "version": version}


@pytest.mark.asyncio
@pytest.mark.parametrize(("printed", "cut"), [(7000, 1000), (9500, 3500)])
async def test_the_code_block_says_when_the_printing_was_cut(printed, cut):
    from app.blocks.code import CodeBlock
    from app.core.sandbox_child import OUTPUT_CHARS
    ran = await CodeBlock().process(f"print('x' * {printed - 1})\nresult = 1", {"language": "python"})
    assert (ran["status"], len(ran["output"]), ran["output_cut_chars"]) == ("success", OUTPUT_CHARS, cut), ran
    assert "result_cut_chars" not in ran


@pytest.mark.asyncio
@pytest.mark.parametrize(("length", "cut"), [(6001, 1), (8000, 2000)])
async def test_the_code_block_says_when_the_result_was_cut(length, cut):
    from app.blocks.code import CodeBlock
    from app.core.sandbox_child import OUTPUT_CHARS
    ran = await CodeBlock().process(f"result = 'y' * {length}", {"language": "python"})
    assert (ran["status"], len(ran["result"]), ran["result_cut_chars"]) == ("success", OUTPUT_CHARS, cut), ran
    assert "output_cut_chars" not in ran


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [10, 6000])
async def test_a_run_that_fits_carries_no_cut_notice(length):
    from app.blocks.code import CodeBlock
    ran = await CodeBlock().process(f"print('x' * {length - 1})\nresult = 'y' * {length}", {"language": "python"})
    assert (ran["status"], len(ran["output"]), len(ran["result"])) == ("success", length, length), ran
    assert "output_cut_chars" not in ran and "result_cut_chars" not in ran


@pytest.mark.parametrize("where", ["description", "__doc__", "ui_schema"])
def test_the_code_block_offers_python_only(where):
    from app.blocks.code import CodeBlock
    said = str(getattr(CodeBlock, where)).lower()
    assert "python" in said and "javascript" not in said, said


@pytest.mark.asyncio
@pytest.mark.parametrize(("code", "result"), [
    ("result = float('inf')", "Infinity"),
    ("result = [1.5, float('-inf')]", [1.5, "-Infinity"]),
    ("result = {'a': float('nan')}", {"a": "NaN"}),
])
async def test_a_result_with_no_json_form_is_still_sent(code, result):
    import json

    from app.blocks.code import CodeBlock
    ran = await CodeBlock().process(code, {"language": "python"})
    assert (ran["status"], ran["result"]) == ("success", result), ran
    json.dumps(ran, allow_nan=False)
