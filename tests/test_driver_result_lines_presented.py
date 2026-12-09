"""The platform's "Result:" block under an answer (loop.py, after "A result
the platform computed reaches the user") is added only when the answer left
the result out: it writes none of the result's own figures, or it stops on an
empty heading. An answer that presents the result and leaves out a figure of
it (a check figure, a by-product) chose what to show; nothing is added under
it. ``render.presented`` is the test; ``render.carried`` is unchanged."""
from __future__ import annotations

import pytest

from app.agents.driver import loop, render
from tests.lane5_core_support import Param, answer_text, call, drive, registered


@pytest.fixture(autouse=True)
def _driver_stream(monkeypatch):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)


def _env(total: float, check: float) -> dict:
    return {"status": "success", "calculation": "zz_invented_no_such_formula",
            "result": {"total": total, "check": check}}


# (total, check): two different results, each with a by-product figure.
CASES = [(120.0, 7.5), (36.0, 2.25)]


@pytest.mark.parametrize("total,check", CASES)
def test_presented_when_the_answer_writes_one_of_the_results_own_figures(total, check):
    env = _env(total, check)
    assert render.presented(env, {}, f"The total comes to {total:g}.") is True
    assert render.presented(env, {}, f"The check is {check:g}.") is True
    # Writing one figure is not carrying the result: carried stays False.
    assert render.carried(env, {}, f"The total comes to {total:g}.") is False


@pytest.mark.parametrize("total,check", CASES)
def test_not_presented_when_the_answer_writes_none_of_its_figures(total, check):
    env = _env(total, check)
    assert render.presented(env, {}, "Here is the result.") is False
    assert render.presented(env, {}, f"The total comes to {total + 1000:g}.") is False
    assert render.presented(env, {}, "") is False


def test_a_zero_figure_written_does_not_count_as_presenting():
    env = _env(0.0, 0.0)
    assert render.presented(env, {}, "There are 0 items and 0 checks.") is False


@pytest.mark.parametrize("rows", [["north apron 4", "south apron 9"], ["east bay 2"]])
def test_a_listed_row_written_counts_as_presenting(rows):
    env = {"status": "success", "calculation": "zz_invented_no_such_formula",
           "result": {"rows": rows}}
    assert render.presented(env, {}, f"First: {rows[0]}.") is True
    assert render.presented(env, {}, "Nothing listed here.") is False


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


@pytest.mark.parametrize("span,breadth", [(4, 3), (7, 5)])
def test_loop_adds_the_result_block_when_the_answer_writes_none_of_it(monkeypatch, span, breadth):
    text = _answer(monkeypatch, f"lane5_absent_{span}", span, breadth, "Here is the result.")
    assert "Result:" in text, text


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
