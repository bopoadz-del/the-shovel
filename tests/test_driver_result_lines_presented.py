"""The platform's "Result:" block under an answer (loop.py, after "A result
the platform computed reaches the user") is added only when the reply holds no
words or stops on an empty heading. A written answer chose what to show and
which calculation it left behind (a first try with a wrong input is one);
nothing is added under it."""
from __future__ import annotations

import pytest

from app.agents.driver import loop
from tests.lane5_core_support import Param, answer_text, call, drive, registered


@pytest.fixture(autouse=True)
def _driver_stream(monkeypatch):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)


def _calc(span_m: float, breadth_m: float) -> dict:
    return {"value": span_m * breadth_m, "check": span_m + breadth_m}


_INPUTS = {
    "span_m": Param("m", lo=0, hi=1e6, label="span"),
    "breadth_m": Param("m", lo=0, hi=1e6, label="breadth"),
}


def _answer(monkeypatch, name, span, breadth, final):
    """The user-visible answer of one driven turn: ``loop.stream`` runs the
    calculator, then streams the model's ``final`` reply and what it adds."""
    assert callable(loop.stream)
    user = f"qxnet plover span {span} m breadth {breadth} m"
    with registered(name, _calc, "Qxnet plover", _INPUTS, {"value": "m2", "check": "m"}):
        events, _seen = drive(monkeypatch, user, [
            {"content": "", "tool_calls": [call("construction_calc", {"text": user}, "c1")]},
            {"content": final},
        ])
    return answer_text(events)


@pytest.mark.parametrize("span,breadth", [(4, 3), (7, 5)])
def test_loop_adds_no_result_block_under_an_answer_that_presents_the_result(monkeypatch, span, breadth):
    text = _answer(monkeypatch, f"lane5_present_{span}", span, breadth,
                   f"The area is {span * breadth} m2.")
    assert "Result:" not in text, text


@pytest.mark.parametrize("final", ["The first run used the wrong width; the plot is not yet measured.", "Here is the result."])
@pytest.mark.parametrize("span,breadth", [(4, 3), (7, 5)])
def test_loop_adds_no_result_block_under_a_written_answer_that_left_the_result_out(
        monkeypatch, span, breadth, final):
    text = _answer(monkeypatch, f"lane5_absent_{span}", span, breadth, final)
    assert "Result:" not in text and final in text, text


@pytest.mark.parametrize("span,breadth", [(4, 3), (7, 5)])
def test_loop_gives_the_result_when_the_reply_has_no_words(monkeypatch, span, breadth):
    text = _answer(monkeypatch, f"lane5_silent_{span}", span, breadth, "")
    assert str(span * breadth) in text, text


@pytest.mark.parametrize("span,breadth", [(4, 3), (7, 5)])
def test_loop_adds_the_result_block_under_an_answer_that_stops_on_an_empty_heading(
        monkeypatch, span, breadth):
    text = _answer(monkeypatch, f"lane5_heading_{span}", span, breadth,
                   f"The area is {span * breadth} m2.\n\n## Breakdown")
    assert "Result:" in text, text


@pytest.mark.parametrize("span,breadth", [(4, 3), (7, 5)])
def test_loop_stream_puts_the_named_calculator_note_before_the_ask(monkeypatch, span, breadth):
    """``loop.stream``'s first rule: an ask that names a registered calculator
    carries ``_named_calculator_note`` as a system message to the model."""
    user = f"qxnet plover span {span} m breadth {breadth} m"
    name = f"lane5_note_{span}"
    with registered(name, _calc, "Qxnet plover", _INPUTS, {"value": "m2", "check": "m"}):
        note = loop._named_calculator_note(user)
        _events, seen = drive(monkeypatch, user, [{"content": "noted"}])
    assert note, "the ask names the registered calculator"
    sent = [m.get("content") for m in seen[0]["messages"] if m.get("role") == "system"]
    assert note in sent
