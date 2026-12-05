"""Off the working sheet, a calculator that lacks an input does not end the
turn: its needs-input result goes back to the model as the tool result, and
the model decides -- supply the input and call again, or ask the user.
Synthetic calculator, scripted model; every figure is invented here."""
from __future__ import annotations

import pytest

from tests.lane5_core_support import (Param, answer_text, call, drive, install_driver_stream, registered,
                                      tool_envelope)

_NAME = "lane5_qxnet_span_load"
_INPUTS = {"span": Param("m", lo=0, hi=1000, label="span"),
           "load": Param("kN/m", lo=0, hi=10000, label="load")}


def _span_load(span: float, load: float) -> dict:
    return {"value": span * load}


def _calc(params, cid):
    return call("construction_calc", {"calculation": _NAME, "params": params}, cid)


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
        asked = str(tool_envelope(seen).get("question") or "")
    assert len(seen) == 2  # the model read the needs-input result
    told = _tool_messages(seen, 1)[-1]
    assert "did not run; needs input" in told and "ask the user for it" in told
    assert asked and f"Its question: {asked}" in told
    assert asked in answer_text(events)  # the calculator's own question reached the user
