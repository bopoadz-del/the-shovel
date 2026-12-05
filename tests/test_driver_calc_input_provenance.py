"""A numeric calculator input the turn's record does not carry is reported
to the model as one fact line on the tool result (Advisor update 09:21Z
ruling 2, PR B): the line only reports; nothing is refused or rewritten.
Against a synthetic formula only."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import llm, loop, render
from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr

NAME = "syn_widget_area"
FACT = "is in no user message, retrieved passage or earlier tool result this turn."


@pytest.fixture(autouse=True)
def synthetic_formula():
    def syn_widget_area(widget_width_m: float, widget_depth_m: float, finish_layers: int = 1):
        return {"widget_area_m2": widget_width_m * widget_depth_m * finish_layers,
                "note": "Synthetic widget area."}
    fr._REGISTRY.pop(NAME, None)
    fr.formula(owner="base", description="Area of a synthetic widget.",
               display_name="Synthetic widget area",
               inputs={"widget_width_m": fr.Param(unit="m", lo=0.01, hi=500, label="widget width"),
                       "widget_depth_m": fr.Param(unit="m", lo=0.01, hi=500, label="widget depth"),
                       "finish_layers": fr.Param(unit="count", lo=1, hi=10, label="finish layers")},
               outputs={"widget_area_m2": "m2"})(syn_widget_area)
    cf.CALCULATORS[NAME] = syn_widget_area
    render._MAP.clear()
    yield
    fr._REGISTRY.pop(NAME, None)
    cf.CALCULATORS.pop(NAME, None)
    render._MAP.clear()


def _run(monkeypatch, user_message, replies):
    """Run one driver turn; return the tool messages the model was shown at
    each model call after the first."""
    from tests.test_driver_mode import _agent, _no_retrieval

    _no_retrieval(monkeypatch)
    seen = []

    async def fake_stream(agent, messages, offered, model=""):
        seen.append([dict(m) for m in messages])
        reply = replies.pop(0)
        if reply.get("content"):
            yield "content", reply["content"]
        yield "done", {"status": "success", "message": reply}

    monkeypatch.setattr(llm, "stream", fake_stream)

    async def go():
        return [e async for e in loop.stream(_agent(), user_message=user_message, project_id="p")]
    asyncio.run(go())
    return [[m for m in msgs if m.get("role") == "tool"] for msgs in seen[1:]]


def _call(call_id, **params):
    return {"id": call_id, "type": "function", "function": {
        "name": "construction_calc",
        "arguments": json.dumps({"calculation": NAME, "params": params})}}


def test_inputs_from_the_users_message_draw_no_fact_line(monkeypatch):
    tools_shown = _run(monkeypatch, "a widget 2 m by 3 m, what area?", [
        {"content": "", "tool_calls": [_call("c1", widget_width_m=2, widget_depth_m=3)]},
        {"content": "The widget area is 6 m2."},
    ])
    content = tools_shown[0][0]["content"]
    assert FACT not in content
    assert "widget area 6 m" in content  # the result itself is still shown


def test_an_input_from_an_earlier_tool_result_draws_no_fact_line(monkeypatch):
    tools_shown = _run(monkeypatch, "a widget 2 m by 3 m, then triple the width", [
        {"content": "", "tool_calls": [_call("c1", widget_width_m=2, widget_depth_m=3)]},
        {"content": "", "tool_calls": [_call("c2", widget_width_m=6, widget_depth_m=3)]},
        {"content": "With the width tripled the widget area is 18 m2."},
    ])
    assert FACT not in tools_shown[0][0]["content"]  # 2 and 3 are the user's
    second = tools_shown[1][-1]["content"]
    assert FACT not in second  # 6 is the first run's result, 3 the user's
    assert "widget area 18 m" in second


@pytest.mark.parametrize("width,depth", [(139, 7), (250, 11)])
def test_an_input_from_nowhere_gets_one_fact_line_each(monkeypatch, width, depth):
    tools_shown = _run(monkeypatch, "what is the widget area?", [
        {"content": "", "tool_calls": [_call("c1", widget_width_m=width, widget_depth_m=depth)]},
        {"content": "The widget area is computed."},
    ])
    content = tools_shown[0][0]["content"]
    assert f"The input widget width = {width} {FACT}" in content
    assert f"The input widget depth = {depth} {FACT}" in content
    assert content.count(FACT) == 2
    assert "widget area" in content  # reported, not refused: the run still shows


@pytest.mark.parametrize("layers", [1, 2])
def test_a_plain_constant_is_reported_as_a_fact_and_nothing_more(monkeypatch, layers):
    """A legitimate constant (a count with no source in the record) is in no
    message either, so the check says the same neutral line for it: a fact
    about the record, never a refusal and never a decision."""
    tools_shown = _run(monkeypatch, "a widget 4 m by 5 m with a finish allowance", [
        {"content": "", "tool_calls": [_call("c1", widget_width_m=4, widget_depth_m=5,
                                             finish_layers=layers)]},
        {"content": "The widget area is computed."},
    ])
    content = tools_shown[0][0]["content"]
    # 4 and 5 are the user's; the constant is nowhere in the record.
    assert content.count(FACT) == 1
    assert f"The input finish layers = {layers} {FACT}" in content
    for word in ("refus", "reject", "wrong", "do not"):
        assert word not in content.lower()


@pytest.mark.parametrize("bad,unmatched", [("wide", 7), ("broad", 12)])
def test_a_non_numeric_input_is_not_checked(bad, unmatched):
    from app.agents import citation_provenance as cp

    check = cp.given_check([{"role": "user", "content": "a widget 4 m by 5 m"}])
    facts = loop._unmatched_input_facts(
        {"calculation": NAME, "params": {"widget_width_m": bad, "widget_depth_m": unmatched}}, check)
    # A word is no figure: no line for it; the unmatched number gets one line.
    assert facts == [f"The input widget depth = {unmatched} {FACT}"]
    # A figure passed as a string is still a figure (4 is the user's); a
    # bool is not a figure and is never checked.
    facts = loop._unmatched_input_facts(
        {"calculation": NAME, "params": {"widget_width_m": "4", "widget_depth_m": True}}, check)
    assert facts == []
