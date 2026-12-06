"""Off the working sheet, a calculator that lacks an input does not end the
turn: its needs-input result goes back to the model as the tool result, and
the model decides -- supply the input and call again, or ask the user.
Synthetic calculator, scripted model; every figure is invented here."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import llm, loop
from app.lib import construction_formulas
from tests.lane5_core_support import (Param, agent, answer_text, call, install_driver_stream, no_retrieval,
                                      registered, scripted)

_NAME = "lane5_qxnet_span_load"
_INPUTS = {"span": Param("m", lo=0, hi=1000, label="span"),
           "load": Param("kN/m", lo=0, hi=10000, label="load")}


def _span_load(span: float, load: float) -> dict:
    return {"value": span * load}


def _calc(params, cid):
    return call("construction_calc", {"calculation": _NAME, "params": params}, cid)


def drive(monkeypatch, user, replies):
    """The driver's own loop.stream, with a scripted model and no retrieval."""
    no_retrieval(monkeypatch)
    seen: list = []
    monkeypatch.setattr(llm, "call", scripted(list(replies), seen))

    async def go():
        return [event async for event in loop.stream(agent(), user_message=user)]

    return asyncio.run(go()), seen


def _relay_question(messages):
    """The scripted model has nothing that holds the input: it asks the user
    the calculator's own question, read from the tool result it was given."""
    told = [m["content"] for m in messages if m.get("role") == "tool"][-1]
    return {"content": told.split("Its question: ", 1)[1].split(" Supply each input", 1)[0]}


def _tool_messages(seen, round_index):
    return [m["content"] for m in seen[round_index]["messages"] if m.get("role") == "tool"]


@pytest.mark.parametrize("span,load", [(4.0, 2.5), (6.0, 3.0)])
def test_a_later_round_that_supplies_the_input_ends_with_the_figure(monkeypatch, span, load):
    install_driver_stream(monkeypatch)
    figure = span * load
    with registered(_NAME, _span_load, "Qxnet span load", _INPUTS, {"value": "kN"}):
        events, seen = drive(monkeypatch, f"Qxnet span load for a {span} m span?", [
            {"content": "", "tool_calls": [_calc({"span": span}, "c1")]},
            {"content": "", "tool_calls": [_calc({"span": span, "load": load}, "c2")]},
            {"content": f"The span load is {figure:g} kN."},
        ])
    # The model had the rounds after the calculator asked: the turn did not end there.
    assert len(seen) == 3
    # The ask names the calculator, yet no note built from the ask's words is
    # sent (D8): the model chooses from the tool block alone.
    assert not any(m.get("role") == "system" and "names the platform calculator" in m["content"]
                   for m in seen[0]["messages"])
    told = _tool_messages(seen, 1)[-1]
    assert "did not run; needs input" in told and "load" in told
    assert "call it again, or ask the user for it." in told
    assert "record it under missing" not in told  # off the sheet there is no missing list
    text = answer_text(events)
    assert f"{figure:g}" in text
    end = [e for e in events if e.get("type") == "end"][0]
    assert end.get("stop") != "question"


@pytest.mark.parametrize("span", [4.0, 7.5])
def test_when_nothing_supplies_it_the_calculators_question_reaches_the_user(monkeypatch, span):
    install_driver_stream(monkeypatch)
    with registered(_NAME, _span_load, "Qxnet span load", _INPUTS, {"value": "kN"}):
        events, seen = drive(monkeypatch, f"Qxnet span load for a {span} m span?", [
            {"content": "", "tool_calls": [_calc({"span": span}, "c1")]},
            _relay_question,
        ])
        asked = construction_formulas.run_calculation(_NAME, {"span": span})["question"]
    assert len(seen) == 2  # the model read the needs-input result
    told = _tool_messages(seen, 1)[-1]
    assert "did not run; needs input" in told and "ask the user for it" in told
    assert asked and f"Its question: {asked}" in told
    assert asked in answer_text(events)  # the calculator's own question reached the user


@pytest.mark.parametrize("missing", [["load"], ["span", "load"]])
def test_a_bind_error_envelope_names_its_calculation(missing):
    with registered(_NAME, _span_load, "Qxnet span load", _INPUTS, {"value": "kN"}):
        env = construction_formulas._bind_error_envelope(_NAME, _span_load, list(missing))
    assert env["calculation"] == _NAME
    assert env["status"] == "needs_input" and env["needs_input"] is True
    assert env["missing"] == list(missing) and env["question"]
    assert "missing required" in env["error"] and all(m in env["error"] for m in missing)


@pytest.mark.parametrize("extra", ["", "unexpected keyword"])
def test_a_bind_error_with_nothing_missing_is_an_error_not_an_ask(extra):
    with registered(_NAME, _span_load, "Qxnet span load", _INPUTS, {"value": "kN"}):
        env = construction_formulas._bind_error_envelope(_NAME, _span_load, [], extra)
    assert env["calculation"] == _NAME
    assert env["status"] == "error" and "needs_input" not in env
    assert ("could not bind arguments" in env["error"]) and (extra in env["error"])


# ── the stand-in answer names a needs-input call's question, not a tool error ──

def _payload_msg(body, call_id="c9"):
    return {"role": "tool", "tool_call_id": call_id, "name": "construction_calc",
            "content": json.dumps(body)}


class _Spec:
    name = "construction_calc"
    display_name = "Platform calculator"
    reason_codes = ()
    error_language = ""

    @staticmethod
    def statement(body):
        return []


@pytest.mark.parametrize("ask", ["What span should I use?", "What load in kN should I use?"])
@pytest.mark.parametrize("flag", [{"needs_input": True}, {"status": "needs_input"}])
def test_a_needs_input_call_carries_its_question_as_the_reason(ask, flag):
    from app.agents import runtime
    from app.agents.core import computed_answer

    body = {"status": "error", "error": "Bad parameters: missing x", "question": ask, **flag}
    c = runtime._computed_call(_payload_msg(body), _Spec, [], "en")
    assert c.ask == ask
    shown = computed_answer.answer_turn([c], "en")
    assert ask in shown and computed_answer.LABELS["en"]["tool_error"] not in shown


@pytest.mark.parametrize("body", [
    # a plain failure that happens to carry a question key: not a request
    {"status": "error", "error": "Bad parameters: could not bind", "question": "What span?"},
    {"status": "error", "error": "Bad parameters: could not bind", "needs_input": False, "question": "What load?"},
    # needs input, but no question to show
    {"status": "needs_input", "needs_input": True, "error": "missing x", "question": "  "},
])
def test_no_question_or_no_needs_input_keeps_the_plain_sentence(body):
    from app.agents import runtime
    from app.agents.core import computed_answer

    c = runtime._computed_call(_payload_msg(body), _Spec, [], "en")
    assert c.ask == ""
    assert computed_answer.LABELS["en"]["tool_error"] in computed_answer.answer_turn([c], "en")


@pytest.mark.parametrize("ask", ["What span should I use?", "What load should I use?"])
def test_the_question_is_shown_only_where_the_failure_reads_in_the_default_language(ask):
    from app.agents.core import computed_answer

    assert computed_answer.asked_for(ask, computed_answer.DEFAULT_LANGUAGE) == ask
    assert computed_answer.asked_for(ask, "ar") == ""
    assert computed_answer.asked_for("", computed_answer.DEFAULT_LANGUAGE) == ""
    other = [l for l in computed_answer.LABELS if l != computed_answer.DEFAULT_LANGUAGE][0]
    c = computed_answer.Call(tool="t", heading="H", error="x", ask=ask)
    assert ask not in computed_answer.answer_turn([c], other)
    assert computed_answer.LABELS[other]["tool_error"] in computed_answer.answer_turn([c], other)
    # beside a result, the unanswered line names the question too
    from app.agents.core.tool_registry import Statement

    lead = computed_answer.Call(tool="u", heading="R", statements=(Statement(figure=3.0, what="area", unit="m2"),))
    both = computed_answer.answer_turn([lead, c], computed_answer.DEFAULT_LANGUAGE)
    assert ask in both and computed_answer.LABELS["en"]["tool_error"] not in both


@pytest.mark.parametrize("ask", ["What span should I use?", "What load should I use?"])
def test_a_tool_canonical_in_the_default_language_shows_the_question_to_any_question(ask):
    """A calculator whose errors are canonical in the default language names
    its question even when the user asked in another language; the answer
    opens with the call's own heading when no call returned a figure."""
    from app.agents.core import computed_answer

    other = [l for l in computed_answer.LABELS if l != computed_answer.DEFAULT_LANGUAGE][0]
    canon = computed_answer.Call(tool="t", heading="H", error="x", ask=ask,
                                 error_language=computed_answer.DEFAULT_LANGUAGE)
    shown = computed_answer.answer_turn([canon], other)
    assert shown.startswith("H:") and ask in shown, shown
    plain = computed_answer.Call(tool="t", heading="H", error="x", ask=ask)
    assert ask not in computed_answer.answer_turn([plain], other)


@pytest.mark.parametrize("ask", ["What span should I use?", "What load should I use?"])
def test_the_question_is_read_from_the_whole_result_when_the_content_was_cut(ask):
    from app.agents import runtime

    body = {"status": "needs_input", "needs_input": True, "error": "missing x", "question": ask}
    msg = {**_payload_msg({"truncated": True, "preview": "{"}), runtime.FULL_RESULT_KEY: body}
    assert runtime._computed_call(msg, _Spec, [], "en").ask == ask
    assert runtime._computed_call(_payload_msg({"truncated": True, "preview": "{"}), _Spec, [], "en").ask == ""
