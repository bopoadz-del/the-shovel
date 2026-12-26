"""When a turn has used its steps, the model is asked to answer with no tools
offered. A reply that is one more tool call typed out as text is not an answer:
live, 24 Dec, the markup itself was shown to the user. It is said to the model
once; if the second reply is a call as well, the plain stop line stands.

Every turn goes through the real HTTP route with the model stubbed at its last
hop. Invented words only.
"""
from __future__ import annotations

import pytest

from app.agents.driver import loop
from tests.test_driver_end_agrees_with_words import _turn, text_reply, tool_reply

DSML = ('<｜｜DSML｜｜tool_calls>\n<｜｜DSML｜｜invoke name="document_reader">\n'
        '<｜｜DSML｜｜parameter name="start" string="false">1531000</｜｜DSML｜｜parameter>\n'
        '</｜｜DSML｜｜invoke>\n</｜｜DSML｜｜tool_calls>')
XML = '<function_calls>\n<invoke name="list_memory">\n<parameter name="kind">terms</parameter>\n</invoke>\n</function_calls>'
ANSWER = "The plank rows are held in the north bay and the joist rows follow them."
LONG = ("The plank rows run along the north bay and the joist rows follow the same spacing "
        "throughout the frame as drawn, bundle after bundle.")
STOP = loop._STOP.split(".")[0]
MARKUP = ("DSML", "invoke", "function_calls", "1531000", "parameter")


def _ceiling_turn(monkeypatch, *closing):
    monkeypatch.setenv("DRIVER_SAFETY_MAX_ROUNDS", "1")
    return _turn(monkeypatch, "Where are the plank rows held?",
                 [tool_reply("list_memory", {}), *map(text_reply, closing)], driver="sheet")


@pytest.mark.parametrize("call", [DSML, XML, "Let me read the last page.\n\n" + DSML])
def test_a_typed_call_is_not_shown_and_the_model_is_asked_once_more(monkeypatch, call):
    text, end, _trace = _ceiling_turn(monkeypatch, call, ANSWER)
    assert ANSWER in text and STOP not in text
    assert not any(part in text for part in (*MARKUP, "Let me read"))
    assert end["complete"] is True and end["ended"] == "ceiling"


@pytest.mark.parametrize("first,second", [(DSML, DSML), (XML, "One more page.\n" + DSML)])
def test_a_second_typed_call_ends_with_the_plain_stop_line(monkeypatch, first, second):
    text, end, _trace = _ceiling_turn(monkeypatch, first, second, ANSWER)
    assert STOP in text and ANSWER not in text  # asked once more, not for ever
    assert not any(part in text for part in MARKUP)
    assert end["complete"] is False


@pytest.mark.parametrize("call", [DSML, XML])
def test_a_call_typed_under_a_written_answer_leaves_the_answer(monkeypatch, call):
    text, end, _trace = _ceiling_turn(monkeypatch, LONG + "\n\n" + call, ANSWER)
    assert LONG.split(",")[0] in text and ANSWER not in text and STOP not in text
    assert not any(part in text for part in MARKUP)
    assert end["complete"] is True


@pytest.mark.parametrize("closing,asks", [((ANSWER,), [loop._FINISH]),
                                          ((DSML, ANSWER), [loop._FINISH, loop._FINISH_IN_WORDS])])
def test_the_model_is_told_only_when_it_happened_and_is_offered_no_tool(monkeypatch, closing, asks):
    sent = []
    real = loop.llm.stream

    async def seen(agent, messages, tools, **kwargs):
        if not tools:
            sent.append([m["content"] for m in messages if m.get("content") in (loop._FINISH, loop._FINISH_IN_WORDS)])
        async for item in real(agent, messages, tools, **kwargs):
            yield item

    monkeypatch.setattr(loop.llm, "stream", seen)
    _ceiling_turn(monkeypatch, *closing)
    assert len(sent) == len(asks) and sent[-1] == asks
