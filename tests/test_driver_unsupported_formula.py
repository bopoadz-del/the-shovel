"""Fail-closed formula contract, plan-time half: a construction_calc call
naming a calculation the formula registry does not hold is refused before
anything runs (UNSUPPORTED), and the standing rules no longer permit an
improvised formula. Every input is synthetic; two unknown names and one
registered name per decision."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import llm, loop, render, tools
from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr

NAME = "syn_widget_area"
UNKNOWN_ONE = "syn_no_such_formula"
UNKNOWN_TWO = "syn_also_missing"
UNKNOWN_THREE = "syn_third_absent"
UNKNOWN_FOUR = "syn_fourth_absent"


@pytest.fixture(autouse=True)
def synthetic_formula():
    def syn_widget_area(widget_width_m: float, widget_depth_m: float):
        return {"widget_area_m2": widget_width_m * widget_depth_m}
    fr._REGISTRY.pop(NAME, None)
    fr.formula(owner="base", description="Area of a synthetic widget.",
               display_name="Synthetic widget area",
               inputs={"widget_width_m": fr.Param(unit="m", lo=0.01, hi=50, label="widget width"),
                       "widget_depth_m": fr.Param(unit="m", lo=0.01, hi=50, label="widget depth")},
               outputs={"widget_area_m2": "m2"})(syn_widget_area)
    cf.CALCULATORS[NAME] = syn_widget_area
    render._MAP.clear()
    yield
    fr._REGISTRY.pop(NAME, None)
    cf.CALCULATORS.pop(NAME, None)
    render._MAP.clear()


def test_an_unregistered_calculation_is_unsupported_and_a_registered_one_is_not():
    for unknown in (UNKNOWN_ONE, UNKNOWN_TWO):
        refusal = tools.unsupported_calculation(unknown)
        assert refusal is not None and refusal.startswith("UNSUPPORTED")
        assert unknown in refusal
    assert tools.unsupported_calculation(NAME) is None


def test_a_missing_or_blank_calculation_name_is_not_this_refusal():
    # The calculator's own missing-input ask answers a name that is absent;
    # this refusal fires only on a name the registry does not hold.
    for blank in (None, "", "   ", 42):
        assert tools.unsupported_calculation(blank) is None


def test_the_standing_rules_permit_no_improvised_formula():
    from app.agents.driver import context

    rules = context.standing_rules()
    assert "Never improvise a formula" in rules
    assert "improvised formula —" not in rules  # the old labelled-fallback licence is gone


@pytest.mark.parametrize("unknown_a,unknown_b", [
    (UNKNOWN_ONE, UNKNOWN_TWO),
    (UNKNOWN_THREE, UNKNOWN_FOUR),
])
def test_an_unknown_calculation_is_refused_before_anything_runs(monkeypatch, unknown_a, unknown_b):
    from tests.test_driver_mode import _agent, _call, _no_retrieval, _scripted

    _no_retrieval(monkeypatch)
    seen = []
    replies = [
        {"content": "", "tool_calls": [
            _call("construction_calc", {"calculation": unknown_a, "params": {}}, "c1"),
            _call("construction_calc", {"calculation": unknown_b, "params": {}}, "c2"),
            _call("construction_calc", {"calculation": NAME,
                                        "params": {"widget_width_m": "2 m", "widget_depth_m": "3 m"}}, "c3"),
        ]},
        {"content": "No registered formula covers the first two; the widget area is 6 m2."},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            for i in range(0, len(text), 7):
                yield "content", text[i:i + 7]
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)

    agent = _agent()
    ran = []
    real_run = agent._run_tool_call

    async def watched(call, *a, **k):
        ran.append((call.get("function") or {}).get("name"))
        return await real_run(call, *a, **k)

    monkeypatch.setattr(agent, "_run_tool_call", watched)

    async def go():
        return [e async for e in loop.stream(agent, "areas please", project_id=None)]

    events = asyncio.run(go())
    # Both unknown calculations were refused plan-time: nothing ran for them.
    assert ran.count("construction_calc") == 1  # only the registered one reached the executor
    tool_msgs = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    refusals = [json.loads(m["content"]) for m in tool_msgs
                if "UNSUPPORTED" in str(m.get("content"))]
    assert len(refusals) == 2
    for refusal, unknown in zip(refusals, (unknown_a, unknown_b)):
        assert refusal["ok"] is False and refusal["unsupported"] is True
        assert unknown in refusal["error"]
    # The registered calculation ran and computed.
    assert any("6" in str(m.get("content")) for m in tool_msgs if "UNSUPPORTED" not in str(m.get("content")))
