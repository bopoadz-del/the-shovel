"""The end of a driver turn says what the user's words say.

When the model's reply is withheld (or carries no words) and the platform's
line "the reply to this question was incomplete" stands in for it, or the
step-ceiling stop stands in for an answer the turn could not finish, the
``end`` event says ``complete: false``; the sheet's trace ``ended`` and the
DRIVER_TURN log say ``withheld``. A turn whose words are an answer still says
``complete: true`` / ``answer``.

Every turn goes through the real HTTP route with the model stubbed at its
last hop (``llm_client.provider_stream``). Invented words and figures only;
two inputs per decision.
"""
from __future__ import annotations

import json
import logging

import pytest

from app.agents.core import computed_answer
from app.agents.driver import loop, trace_record
from app.core import llm_client
from tests._dev_key import DEV_KEY

EN = computed_answer.LABELS["en"]["incomplete"]
AR = computed_answer.LABELS["ar"]["incomplete"]


# -- turn_complete, the one decision ------------------------------------------

@pytest.mark.parametrize("shown,stood_in,expect", [
    ("Grade B", False, True),
    ("نعم معتمد", False, True),
    (EN + "\n", True, False),
    ("Larch\n\n" + AR, True, False),
    ("", False, False),
    ("**\n---\n", False, False),  # markdown alone carries no words
])
def test_turn_complete(shown, stood_in, expect):
    assert loop.turn_complete(shown, stood_in) is expect


@pytest.mark.parametrize("ended", ["withheld", "ceiling"])
def test_trace_record_takes_every_ending_the_loop_writes(ended):
    rec = trace_record.build(turn="t", question="q", rounds=[], final_answer="", figures=[],
                             ended=ended, question_set="frozen", seconds=1.0,
                             provider="p", model="m", temperature=0, seed=7)
    assert rec["ended"] == ended


# -- through the route ----------------------------------------------------------

class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _sse(choice):
    return "data: " + json.dumps({"choices": [choice]})


def text_reply(content, finish="stop"):
    lines = [_sse({"delta": {"content": content[i:i + 5]}}) for i in range(0, len(content), 5)]
    if finish is not None:
        lines.append(_sse({"delta": {}, "finish_reason": finish}))
    return lines


def _turn(monkeypatch, user, replies, driver="on"):
    """One turn through POST /v1/chat/stream. Returns (answer text, end
    event, DRIVER_TURN trace)."""
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.test_driver_mode import _no_retrieval

    _no_retrieval(monkeypatch)
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "invented-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("USAGE_DAILY_CAP_USD", raising=False)
    replies = list(replies)

    async def provider_stream(url, payload, headers, *, timeout=None, provider="", model="",
                              user_id=None, agent_name=""):
        for line in (replies.pop(0) if replies else text_reply("", finish=None)):
            yield line
        yield "data: [DONE]"

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)
    log = logging.getLogger(loop.__name__)
    monkeypatch.setattr(log, "disabled", False)
    seen = _Lines()
    log.addHandler(seen)
    log.setLevel(logging.INFO)
    try:
        with TestClient(app) as client:
            body = client.post("/v1/chat/stream", json={"message": user, "history": []},
                               headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": driver}).text
    finally:
        log.removeHandler(seen)
    events = [json.loads(line[len("data: "):]) for line in body.split("\n") if line.startswith("data: ")]
    assert any(e.get("type") == "start" and e.get("mode") == "driver" for e in events), body[:400]
    text = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    end = next(e for e in events if e.get("type") == "end" and e.get("mode") == "driver")
    line = next(entry for entry in seen.lines if entry.startswith("DRIVER_TURN "))
    return text, end, json.loads(line[len("DRIVER_TURN "):])


@pytest.mark.parametrize("user,stub,finish,expected", [
    ("What do the plank rows add up to?", "QRZ", "length", EN),
    ("ما مجموع بنود الألواح؟", "Vexl", "content_filter", AR),
])
def test_a_withheld_reply_ends_not_complete(monkeypatch, user, stub, finish, expected):
    text, end, trace = _turn(monkeypatch, user, [text_reply(stub, finish=finish)])
    assert expected in text
    assert end["complete"] is False
    assert trace["complete"] is False
    assert trace["ended"] == "withheld"


@pytest.mark.parametrize("user", ["What do the plank rows add up to?", "ما مجموع بنود الألواح؟"])
def test_an_empty_reply_ends_not_complete(monkeypatch, user):
    text, end, trace = _turn(monkeypatch, user, [text_reply("", finish=None)])
    assert end["complete"] is False
    assert trace["ended"] == "withheld"


@pytest.mark.parametrize("user,reply", [
    ("Is the plank log approved?", "Yes"),
    ("What grade is the plank timber?", "Grade B"),
])
def test_an_answer_ends_complete(monkeypatch, user, reply):
    text, end, trace = _turn(monkeypatch, user, [text_reply(reply)])
    assert text.strip() == reply
    assert end["complete"] is True
    assert trace["complete"] is True
    assert trace["ended"] == "answer"


@pytest.mark.parametrize("user,stub,reply", [
    ("What do the plank rows add up to?", "QRZ", "Grade B"),
    ("ما مجموع بنود الألواح؟", "Vexl", "Larch"),
])
def test_on_the_sheet_the_ending_is_withheld_or_answer(monkeypatch, user, stub, reply):
    _, end, _ = _turn(monkeypatch, user, [text_reply(stub, finish="length")], driver="sheet")
    assert end["complete"] is False and end["ended"] == "withheld"
    _, end, _ = _turn(monkeypatch, user, [text_reply(reply)], driver="sheet")
    assert end["complete"] is True and end["ended"] == "answer"


def tool_reply(name, args):
    return [_sse({"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                            "function": {"name": name, "arguments": json.dumps(args)}}]}}),
            _sse({"delta": {}, "finish_reason": "tool_calls"})]


@pytest.mark.parametrize("user,closing,complete", [
    ("What do the plank rows add up to?", "", False),
    ("ما مجموع بنود الألواح؟", "", False),
    ("What do the plank rows add up to?", "The plank rows are not in what I searched.", True),
    ("ما مجموع بنود الألواح؟", "لم أجد بنود الألواح فيما بحثت.", True),
])
def test_at_the_step_ceiling_the_stop_line_ends_not_complete(monkeypatch, user, closing, complete):
    # One step allowed: the model spends it on a tool, then the closing call
    # (no tools) writes ``closing``. Nothing written: the stop line stands in.
    monkeypatch.setenv("DRIVER_SHEET_MAX_ROUNDS", "1")
    text, end, trace = _turn(monkeypatch, user, [tool_reply("list_memory", {}),
                                                 text_reply(closing, finish=None)], driver="sheet")
    assert end["complete"] is complete
    assert end["ended"] == "ceiling"
    if complete:
        assert closing in text
    else:
        assert loop._STOP.split(".")[0] in text


# -- the heavy-reasoning stream's own end event (chat._stream_from_heavy_reasoning)

@pytest.mark.parametrize("answer,complete", [
    ("The plank rate is 31.62 USD/ft2.", True),
    ("Larch, grade B.", True),
    ("", False),
    ("   \n", False),
    (None, False),
])
def test_stream_from_heavy_reasoning_end_says_complete_only_with_an_answer(monkeypatch, answer, complete):
    import asyncio

    import app.agents as agents_mod
    from app.routers import chat as chat_router

    class _FakeAgent:
        async def chat(self, **kwargs):
            return {"status": "success", "answer": answer, "iterations": 1, "tool_calls": []}

    monkeypatch.setattr(agents_mod, "get_agent", lambda _n: _FakeAgent())

    async def drain():
        return [c async for c in chat_router._stream_from_heavy_reasoning(
            user_message="work out the plank rate", project_id=None, user_id=None,
            history=[], session_id="t1")]

    events = [json.loads(line[6:]) for c in asyncio.run(drain()) for line in c.splitlines()
              if line.startswith("data: ")]
    end = next(e for e in events if e.get("type") == "end")
    words = "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert end["complete"] is complete
    if complete:
        assert words.strip() == answer
    else:
        assert "(no answer produced)" in words
