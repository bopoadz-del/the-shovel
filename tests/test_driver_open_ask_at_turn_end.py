"""End of a driver turn with a calculation whose last result asked for an
input. The model got the needs-input result; the round went on. When the
turn ends:
- the model called again with an accepted input -> the computed figure is
  shown and code appends no question;
- otherwise (the model asked the user itself or not) -> the calculator's
  own question reaches the user once, and a figure the model worked by
  hand is not shown (the user's own figures stay);
- another tool's result backs a figure -> that figure is not removed.
Synthetic calculators, scripted model, driven through ``loop.stream``;
each piece of the reply passes ``loop._release``."""
from __future__ import annotations

import pytest

from app.agents.driver import loop  # noqa: F401  (the module under test)

from tests.lane5_core_support import Param, answer_text, call, drive, registered, tool_envelope


@pytest.fixture(autouse=True)
def _driver_stream(monkeypatch):
    from tests.lane5_core_support import install_driver_stream

    install_driver_stream(monkeypatch)


_NAME = "lane5_turn_end_gate"
_SPEC = {"blend": Param("ratio", lo=0, hi=1, label="blend")}


def _square(blend: float) -> dict:
    return {"value": blend * blend}


def _first(value, cid="c1"):
    return call("construction_calc", {"calculation": _NAME, "blend": value}, cid)


def _questions(seen):
    """Every calculator question the model was given this turn."""
    out = []
    for step in seen:
        for m in step["messages"]:
            if m.get("role") == "tool" and "needs input" in str(m.get("content") or ""):
                out.append(m["content"])
    return out


@pytest.mark.parametrize("bad,good", [(4, 0.5), (7, 0.2)])
def test_an_accepted_second_call_ends_with_the_figure_and_no_question(monkeypatch, bad, good):
    want = f"{good * good:g}"
    with registered(_NAME, _square, "Turn end gate", _SPEC, {"value": "ratio"}):
        events, seen = drive(monkeypatch, "calculate the turn end gate", [
            {"content": "", "tool_calls": [_first(bad)]},
            {"content": "", "tool_calls": [_first(good, "c2")]},
            {"content": f"The gate is {want}."},
        ])
    text = answer_text(events)
    assert _questions(seen), "the first call must have asked"
    assert want in text
    assert "?" not in text
    assert "needs input" not in text


@pytest.mark.parametrize("bad,ask", [
    (4, "Which blend between nought and one should I use?"),
    (7, "Could you give me a blend inside the accepted range?"),
])
def test_a_model_that_asks_the_user_itself_still_gets_the_question_once(monkeypatch, bad, ask):
    with registered(_NAME, _square, "Turn end gate", _SPEC, {"value": "ratio"}):
        events, seen = drive(monkeypatch, "calculate the turn end gate", [
            {"content": "", "tool_calls": [_first(bad)]},
            {"content": ask},
        ])
    env = tool_envelope(seen)
    text = answer_text(events)
    assert env.get("needs_input") is True
    assert ask in text
    question = str(env.get("question") or "").strip()
    assert question and text.count(question) == 1


@pytest.mark.parametrize("bad,closing,removed", [
    (4, "You gave 4 and squared it is 16.", "16"),
    (7, "The gate is 49 for the blend.", "49"),
])
def test_an_open_ask_keeps_the_question_and_drops_the_hand_figure(monkeypatch, bad, closing, removed):
    with registered(_NAME, _square, "Turn end gate", _SPEC, {"value": "ratio"}):
        events, seen = drive(monkeypatch, "calculate the turn end gate", [
            {"content": "", "tool_calls": [_first(bad)]},
            {"content": closing},
        ])
    env = tool_envelope(seen)
    text = answer_text(events)
    question = str(env.get("question") or "").strip()
    assert question and question in text
    assert text.count(question) == 1
    assert removed not in text


@pytest.mark.parametrize("bad", [4, 7])
def test_the_users_own_figure_is_not_removed_by_an_open_ask(monkeypatch, bad):
    with registered(_NAME, _square, "Turn end gate", _SPEC, {"value": "ratio"}):
        events, seen = drive(monkeypatch, f"calculate the turn end gate for blend {bad}", [
            {"content": "", "tool_calls": [_first(bad)]},
            {"content": f"The blend {bad} you gave is outside the range."},
        ])
    text = answer_text(events)
    assert f"blend {bad} you gave" in text
    assert str(tool_envelope(seen).get("question") or "").strip() in text


@pytest.mark.parametrize("bad,other", [(4, 3.0), (7, 5.0)])
def test_a_figure_another_calculation_backs_is_kept(monkeypatch, bad, other):
    other_name = "lane5_turn_end_double"
    want = f"{other * 2:g}"
    with registered(_NAME, _square, "Turn end gate", _SPEC, {"value": "ratio"}), \
            registered(other_name, lambda width: {"value": width * 2}, "Turn end double",
                       {"width": Param("m", lo=0, hi=100, label="width")}, {"value": "m"}):
        events, seen = drive(monkeypatch, "calculate the turn end gate and the double", [
            {"content": "", "tool_calls": [
                _first(bad),
                call("construction_calc", {"calculation": other_name, "width": other}, "c9"),
            ]},
            {"content": f"The double is {want} m."},
        ])
    text = answer_text(events)
    assert f"The double is {want} m" in text
    assert _questions(seen)


@pytest.mark.parametrize("bad,first,second", [
    (4, "That blend is outside the range.", "Give me another blend."),
    (7, "The blend was refused.", "Send a new blend."),
])
def test_a_paragraph_break_in_the_reply_survives_an_open_ask(monkeypatch, bad, first, second):
    with registered(_NAME, _square, "Turn end gate", _SPEC, {"value": "ratio"}):
        events, _seen = drive(monkeypatch, "calculate the turn end gate", [
            {"content": "", "tool_calls": [_first(bad)]},
            {"content": f"{first}\n\n{second}"},
        ])
    text = answer_text(events)
    assert f"{first}\n\n{second}" in text


@pytest.mark.parametrize("first,second", [
    ("The opening paragraph runs well past the short reply length. It has two sentences.", "Second paragraph."),
    ("- the first list item is written out at some length here\n- the second item", "Closing line."),
])
def test_a_blank_line_after_a_streamed_opening_is_sent_as_layout(monkeypatch, first, second):
    # The opening is past the short-reply length, so it streams before the
    # blank line arrives alone: that blank line is layout and goes out as is.
    events, _seen = drive(monkeypatch, "say hello", [{"content": f"{first}\n\n{second}"}])
    assert f"{first}\n\n{second}" in answer_text(events)
