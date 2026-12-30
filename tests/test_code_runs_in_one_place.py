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


@pytest.mark.parametrize("name", ["code", "sandbox"])
def test_the_old_code_tools_are_gone(name):
    from app.blocks import BLOCK_REGISTRY
    from app.core.privileges import PRIVILEGED_BLOCKS
    assert name not in BLOCK_REGISTRY and name not in PRIVILEGED_BLOCKS
    assert not (APP / "blocks" / f"{name}.py").exists()


@pytest.mark.parametrize("name", ["self-coding", "self_coding"])
def test_no_agent_stands_between_the_model_and_the_sandbox(name):
    from app.agents.runtime import load_agents
    agents = load_agents()
    assert agents and name not in agents
    assert not (APP / "agents" / "configs" / f"{name}.md").exists()
    # No other agent is told of it either, however the name is written.
    plain = name.replace("_", "-")
    told = [a for a, agent in agents.items()
            if plain in agent.system_prompt.lower().replace("_", "-").replace(" ", "-")]
    assert told == []
