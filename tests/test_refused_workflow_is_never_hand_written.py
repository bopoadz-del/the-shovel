"""A workflow that refused for a missing input goes back to the model as the
tool result, and the model places it: what the model writes is what is
shown, with no code-written request in its place, no held reply and no
second forced step. A refused workflow never gets an export offer; a
workflow that ran keeps its own. The workflows still refusing at exit are
recorded by name on the DRIVER_TURN line. Synthetic workflows, scripted
model."""
from __future__ import annotations

import json
import logging

import pytest

from tests.lane5_core_support import answer_text, call, drive, install_driver_stream

_CARDS = {
    "widget_register": {"produces": "A widget register of the fitted widgets",
                        "use_when": "The user asks to list the widgets fitted so far",
                        "needs": "The widget schedule or a list of widgets",
                        "inputs": {"widgets": "Widgets"}},
    "gadget_list": {"produces": "A gadget list of the stored gadgets",
                    "use_when": "The user asks to list the gadgets in store",
                    "needs": "The gadget store",
                    "inputs": {"store": "Store"}},
}
_EXPORT = {"filename": "gadget_list.xlsx", "url": "/v1/exports/gadget_list.xlsx"}


@pytest.fixture
def workflow(monkeypatch):
    from app.agents.driver import routes
    from app.core import predefined_reasoning

    install_driver_stream(monkeypatch)
    monkeypatch.setattr(routes, "catalogue", lambda: list(_CARDS))
    monkeypatch.setattr(routes, "cards", lambda: _CARDS)
    calls = []

    async def fake_run_workflow(action, ctx, session):
        calls.append((action, ctx.get("params") or {}))
        if action == "gadget_list":
            return {"handled": True, "status": "success", "answer": "Gadget list: 2 gadgets.",
                    "exports": [_EXPORT]}
        if not (ctx.get("params") or {}).get("widgets"):
            return {"handled": True, "status": "error", "answer": "No widget list supplied."}
        return {"handled": True, "status": "success", "answer": "Widget register: 3 widgets."}

    monkeypatch.setattr(predefined_reasoning, "run_workflow", fake_run_workflow)
    return calls


def _end(events):
    return [e for e in events if e.get("type") == "end"][-1]


def _driver_turn(caplog):
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("DRIVER_TURN ")]
    return json.loads(lines[-1][len("DRIVER_TURN "):])


@pytest.mark.parametrize("reply", [
    "The widget register did not run: it needs the widget schedule. Which document holds it?",
    "Widget register\n| widget | location |\n| A | level 1 |",
])
def test_the_models_reply_after_a_refusal_is_shown(monkeypatch, workflow, caplog, reply):
    caplog.set_level(logging.INFO)
    events, seen = drive(monkeypatch, "Make the widget register", [
        {"content": "", "tool_calls": [call("run_workflow", {"workflow": "widget_register"}, "w1")]},
        {"content": "{}"},  # reading the ask for the refused inputs: nothing stated
        {"content": reply},
    ])
    text = answer_text(events)
    first_line = reply.splitlines()[0]
    assert first_line in text
    # No code-written request for the refused workflow, and no second step.
    assert "please provide them" not in text.lower()
    assert len(seen) == 3
    assert not any("has not run yet" in str(m.get("content", "")) for s in seen for m in s["messages"])
    assert _end(events)["exports"] == []
    assert _driver_turn(caplog)["refused_open"] == ["widget_register"]


def test_a_successful_re_call_answers_as_usual(monkeypatch, workflow, caplog):
    caplog.set_level(logging.INFO)
    events, _ = drive(monkeypatch, "Make the widget register", [
        {"content": "", "tool_calls": [call("run_workflow", {"workflow": "widget_register"}, "w1")]},
        {"content": "{}"},  # reading the ask for the refused inputs: nothing stated
        {"content": "", "tool_calls": [call("run_workflow", {"workflow": "widget_register",
                                                              "params": {"widgets": ["A", "B", "C"]}}, "w2")]},
        {"content": "Widget register: 3 widgets."},
    ])
    assert "Widget register: 3 widgets." in answer_text(events)
    assert _driver_turn(caplog)["refused_open"] == []


@pytest.mark.parametrize("widgets", [["A", "B", "C"], ["Q"]])
def test_a_model_that_calls_again_on_its_own_runs_the_workflow(monkeypatch, workflow, widgets):
    """No reminder is sent: a re-call the model makes from the refusal it
    was handed runs the workflow, and its answer is shown."""
    events, seen = drive(monkeypatch, "Make the widget register for widgets " + ", ".join(widgets), [
        {"content": "", "tool_calls": [call("run_workflow", {"workflow": "widget_register"}, "w1")]},
        {"content": "{}"},  # reading the ask for the refused inputs: nothing stated
        {"content": "", "tool_calls": [call("run_workflow", {"workflow": "widget_register",
                                                              "params": {"widgets": widgets}}, "w2")]},
        {"content": "Widget register: 3 widgets."},
    ])
    assert "Widget register: 3 widgets." in answer_text(events)
    assert [a for a, _ in workflow] == ["widget_register", "widget_register"]
    assert not any(m.get("role") == "system" and "has not run yet" in str(m.get("content", ""))
                   for s in seen for m in s["messages"])


@pytest.mark.parametrize("order", [("gadget_list", "widget_register"), ("widget_register", "gadget_list")])
def test_one_refusing_workflow_does_not_hold_a_turn_where_another_ran(monkeypatch, workflow, caplog, order):
    """Two workflows in one turn, one runs and one refuses: the model's answer
    about the one that ran is shown, the one that ran keeps its export offer,
    the refused one gets none, and the refused name is recorded at exit."""
    caplog.set_level(logging.INFO)
    events, seen = drive(monkeypatch, "Make the gadget list and the widget register", [
        {"content": "", "tool_calls": [call("run_workflow", {"workflow": order[0]}, "a1"),
                                       call("run_workflow", {"workflow": order[1]}, "a2")]},
        {"content": "{}"},  # reading the ask for the refused inputs: nothing stated
        {"content": "The gadget list is ready. The widget register needs the widget schedule."},
    ])
    text = answer_text(events)
    assert "The gadget list is ready." in text and "needs the widget schedule" in text
    assert "please provide them" not in text.lower()
    assert _end(events)["exports"] == [_EXPORT]
    assert _driver_turn(caplog)["refused_open"] == ["widget_register"]
    assert len(seen) == 3
