"""Tests for app.blocks.sandbox.SandboxBlock: the block reads code as text and
names what it finds. Nothing is run here or by the block.
"""


import pytest

from app.blocks.sandbox import SandboxBlock


@pytest.fixture
def block():
    return SandboxBlock()


# ---------------------------------------------------------------------------
# validate_code
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_validate_code_safe_code(block):
    result = await block.process({
        "action": "validate_code",
        "code": "result = 2 + 3",
        "language": "python",
    })
    assert result.get("safe") is True
    assert result.get("violations") == []


@pytest.mark.asyncio
async def test_validate_code_detects_eval(block):
    result = await block.process({
        "action": "validate_code",
        "code": "result = eval('1 + 1')",
        "language": "python",
    })
    assert result.get("safe") is False
    assert any(v.get("pattern") == "eval(" for v in result.get("violations", []))


@pytest.mark.asyncio
async def test_validate_code_detects_open(block):
    result = await block.process({
        "action": "validate_code",
        "code": "result = open('x.txt').read()",
        "language": "python",
    })
    assert result.get("safe") is False
    assert any(v.get("pattern") == "open(" for v in result.get("violations", []))


@pytest.mark.asyncio
async def test_validate_code_warnings_infinite_loop(block):
    result = await block.process({
        "action": "validate_code",
        "code": "while True:\n    pass",
        "language": "python",
    })
    warnings = result.get("warnings", [])
    assert any("infinite loop" in w for w in warnings)


@pytest.mark.asyncio
async def test_validate_code_warnings_recursion(block):
    result = await block.process({
        "action": "validate_code",
        "code": "def fib(n):\n    return fib(n - 1) + fib(n - 2)\nresult = fib(3)",
        "language": "python",
    })
    warnings = result.get("warnings", [])
    assert any("recursion" in w.lower() for w in warnings)


# ---------------------------------------------------------------------------
# check_safety
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_check_safety_clean_code(block):
    result = await block.process({
        "action": "check_safety",
        "code": "result = [x * 2 for x in range(3)]",
        "language": "python",
    })
    assert result.get("safe") is True
    assert result.get("score", 0) == 100


@pytest.mark.asyncio
async def test_check_safety_violations_reduce_score(block):
    result = await block.process({
        "action": "check_safety",
        "code": "result = eval('1 + 1') + open('x').read()",
        "language": "python",
    })
    assert result.get("safe") is False
    assert result.get("score", 100) < 100


# ---------------------------------------------------------------------------
# Unknown action
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_unknown_action_returns_error(block):
    result = await block.process({"action": "bad_action"})
    assert "error" in result
    assert "Unknown action" in result.get("error", "")
