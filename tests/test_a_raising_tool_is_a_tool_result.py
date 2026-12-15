"""A tool that RAISES is answered to the model as a failed tool result; it
never ends the chat stream. Synthetic tools only, registered for the test
and removed before it returns."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.core.tool_registry import _TOOLS, tool
from tests.lane5_core_support import agent, answer_text, call, drive


@pytest.fixture(autouse=True)
def _driver_stream(monkeypatch):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)


class _StoreGone(Exception):
    pass


class _WeightsMissing(RuntimeError):
    pass


def _register(name, behaviour):
    @tool(name, stores=False, owner="base", display_name="Probe tool")
    async def handle(_call):
        return behaviour()

    return handle


def _tool_messages(seen):
    return [m for m in seen[-1]["messages"] if m.get("role") == "tool"]


@pytest.mark.parametrize("name,exc,detail,reply", [
    ("probe_raise_a", _StoreGone, "C:/private/path/store.db is locked", "I could not read the register."),
    ("probe_raise_b", _WeightsMissing, "tensor qzx_weights absent", "The bill could not be opened this time."),
])
def test_a_raising_tool_goes_back_to_the_model_and_the_turn_answers(monkeypatch, name, exc, detail, reply):
    def boom():
        raise exc(detail)

    _register(name, boom)
    try:
        events, seen = drive(monkeypatch, "List the sections of the bill.", [
            {"content": "", "tool_calls": [call(name, {}, "c1")]},
            {"content": reply},
        ])
    finally:
        _TOOLS.pop(name, None)
    # The model was called again, with the failure as the tool's result.
    assert len(seen) == 2
    tool_msgs = _tool_messages(seen)
    assert tool_msgs, "the failed call must reach the model as a tool message"
    body = tool_msgs[-1]["content"]
    assert exc.__name__ in body
    assert "nothing is known from it" in body
    # Only the exception's class is stated; its text (paths, internals) is not.
    assert detail not in body
    # The stream did not crash and the model's own answer reached the user.
    assert not any(e.get("type") == "error" for e in events)
    assert reply in answer_text(events)


@pytest.mark.parametrize("payload", [
    {"rows": 3, "label": "first"},
    {"rows": 0, "label": "second"},
])
def test_a_tool_that_returns_is_passed_through_unchanged(payload):
    name = "probe_returns"
    out = {"name": name, "ok": True, "result": dict(payload)}
    _register(name, lambda: out)
    try:
        got = asyncio.run(agent()._run_tool_call(call(name, {}, "c1")))
    finally:
        _TOOLS.pop(name, None)
    assert got is out


@pytest.mark.parametrize("exc", [ValueError("x"), KeyError("y")])
def test_the_shared_dispatch_of_every_chat_loop_returns_a_failed_result(exc):
    """``_run_turn_tool_call`` is what the legacy and streaming loops call."""
    name = "probe_raise_turn"

    def boom():
        raise exc

    _register(name, boom)

    class _Turn:
        spent = False

        def admit(self):
            return True

    try:
        got = asyncio.run(agent()._run_turn_tool_call(call(name, {}, "c1"), search_turn=_Turn()))
    finally:
        _TOOLS.pop(name, None)
    assert got["name"] == name
    assert got["ok"] is False
    assert got["result"]["status"] == "error"
    assert type(exc).__name__ in got["result"]["error"]
    json.dumps(got)  # goes to the model as JSON


def test_cancellation_is_not_swallowed():
    name = "probe_cancelled"

    def cancel():
        raise asyncio.CancelledError()

    _register(name, cancel)
    try:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(agent()._run_tool_call(call(name, {}, "c1")))
    finally:
        _TOOLS.pop(name, None)


@pytest.mark.parametrize("tool_name,exc", [("alpha_probe", OSError("disk")), ("beta_probe", TypeError("t"))])
def test_raised_is_a_failed_result_wraps_any_run_directly(tool_name, exc):
    """app.agents.core.tools._raised_is_a_failed_result and the ``guarded`` dispatch it returns, called directly."""
    from app.agents.core.tools import _raised_is_a_failed_result

    async def run(_self, _tool_call, *_a, **_k):
        raise exc

    got = asyncio.run(_raised_is_a_failed_result(run)(None, call(tool_name, {}, "c1")))
    assert got == {"name": tool_name, "ok": False, "result": {
        "status": "error",
        "error": f"the tool failed before it returned ({type(exc).__name__}); nothing is known from it",
    }}


@pytest.mark.parametrize("value", [{"ok": True, "n": 1}, {"ok": False, "n": 2}])
def test_raised_is_a_failed_result_leaves_a_returned_value_alone(value):
    from app.agents.core.tools import _raised_is_a_failed_result

    async def run(_self, _tool_call, *_a, **_k):
        return value

    assert asyncio.run(_raised_is_a_failed_result(run)(None, call("gamma_probe", {}, "c1"))) is value
