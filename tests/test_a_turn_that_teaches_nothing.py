"""What was asked over a phone is never kept to learn from: not by a recorder,
not as a training row, and not later on the page, where the same chat is read
back to the model. A turn of the page or of the Scheduler teaches as before."""
from __future__ import annotations

import asyncio
import contextvars
import json
import uuid

import pytest

from app.agents.driver import loop, trace_record
from app.blocks import learning_engine, ml_loop
from app.core import agent_memory, learning_capture, turn_facts
from app.core.rag import dataset_log
from tests.lane5_core_support import agent, install_driver_stream, scripted

PHONE = turn_facts.WHATSAPP
TEACHES = [(turn_facts.PAGE, True), (turn_facts.TIMED, True), (PHONE, False)]


def _over(channel, fn, *args, **kwargs):
    ctx = contextvars.copy_context()
    ctx.run(turn_facts.set, turn_facts.Facts(channel=channel))
    return ctx.run(fn, *args, **kwargs)


@pytest.mark.parametrize("channel,teaches", TEACHES)
def test_only_the_phone_teaches_nothing(channel, teaches):
    assert _over(channel, turn_facts.may_teach) is teaches


@pytest.mark.parametrize("channel,teaches", TEACHES)
@pytest.mark.parametrize("switch", ["1", "0"])
def test_capture_is_on_only_when_switched_on_and_allowed(monkeypatch, channel, teaches, switch):
    monkeypatch.setenv("FORK_LEARNING_CAPTURE", switch)
    assert _over(channel, learning_capture.enabled) is (teaches and switch == "1")


@pytest.mark.parametrize("channel,teaches", TEACHES)
def test_no_correction_is_passed_on_from_a_phone(monkeypatch, channel, teaches):
    kept = []
    monkeypatch.setattr(ml_loop, "record", lambda *a, **k: kept.append((a, k)))
    _over(channel, learning_engine._forward_correction, {"project_id": "p1"}, {}, "steel", 1.0, 2.0)
    numeric = len(kept)
    _over(channel, learning_engine._forward_route_correction, "p1", "routing_decisions",
          {"corrected": True, "text": "What is late?", "action": "b", "original_action": "a"}, "page")
    assert (numeric, len(kept) - numeric) == ((1, 1) if teaches else (0, 0))


@pytest.mark.parametrize("channel,teaches", TEACHES)
def test_no_dataset_line_is_written_from_a_phone(tmp_path, channel, teaches):
    record = dataset_log.DatasetRecord(question="What is the retention?", answer="Ten percent.", verdict="project_document")
    path = _over(channel, dataset_log.append_dataset_record, "p1", record, base=tmp_path)
    assert (path is not None) is teaches
    assert [json.loads(line)["question"] for f in tmp_path.rglob("*") if f.is_file() for line in f.read_text().splitlines()] == (
        ["What is the retention?"] if teaches else [])


@pytest.mark.parametrize("channel,teaches", TEACHES)
def test_a_chat_with_one_question_from_a_phone_teaches_nothing_from_then_on(channel, teaches):
    chat = f"teach-{uuid.uuid4().hex}"
    agent_memory.get_or_create_conversation(chat, "driver", None)
    agent_memory.append_message(chat, "user", "Asked on the page.")
    assert agent_memory.taught_nothing(chat) == ""
    _over(channel, agent_memory.append_message, chat, "user", "What is late?")
    _over(channel, agent_memory.append_message, chat, "assistant", "Nothing.", turn_end={"complete": True, "ended": None})
    agent_memory.append_message(chat, "user", "Asked on the page again.")
    assert agent_memory.taught_nothing(chat) == ("" if teaches else PHONE) and agent_memory.taught_nothing("none") == ""
    assert agent_memory.last_answer(chat)["turn_end"] == {"complete": True, "ended": None}


@pytest.mark.parametrize("wrong", [{"ended": "somehow"}, {"question_set": "mine"}])
@pytest.mark.parametrize("channel", ["", PHONE])
def test_a_record_with_a_channel_is_never_a_training_row(channel, wrong):
    """trace_record.build, trace_record.gate_failures"""
    given = {"turn": "t", "question": "What is late?", "rounds": [], "final_answer": "It is 42 days.", "ended": "answer",
             "question_set": trace_record.UNSET, "channel": channel, "figures": [], "seconds": 1.0, "provider": "p",
             "model": "m", "private_tools": ["earlier_chats"],
             "target_calls": [{"tool": "earlier_chats", "args": {"q": "x"}, "result": "y"}]}
    kept = trace_record.build(**given)
    failed = trace_record.gate_failures(kept)
    assert kept.get("channel", "") == channel and kept["private"] is True
    assert "private" in failed and ("channel" in failed) is bool(channel) and "'q': 'x'" not in str(kept)
    assert trace_record.gate_failures({}) == ["verified", "path_right", "figures_from_tools", "question_set"]
    with pytest.raises(ValueError):
        trace_record.build(**{**given, **wrong})


@pytest.mark.parametrize("sheet", [False, True])
@pytest.mark.parametrize("first,then,marked", [
    (PHONE, turn_facts.PAGE, [PHONE, PHONE]), (turn_facts.PAGE, PHONE, [None, PHONE]),
    (turn_facts.PAGE, turn_facts.TIMED, [None, None])])
def test_each_answered_turn_carries_what_its_chat_may_not_teach(monkeypatch, tmp_path, first, then, marked, sheet):
    """loop.stream"""
    from app.agents.driver import llm

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    kept, build, seen, chat = [], trace_record.build, [], f"teach-{uuid.uuid4().hex}"
    monkeypatch.setattr(trace_record, "build", lambda **given: kept.append(build(**given)) or kept[-1])
    install_driver_stream(monkeypatch)
    monkeypatch.setattr(llm, "call", scripted([{"content": "Nothing is late."} for _ in range(8)], seen))

    async def ask():
        return [e async for e in loop.stream(agent(), user_message="What is late?", conversation_id=chat, sheet_mode=sheet)]
    for channel in (first, then):
        assert _over(channel, asyncio.run, ask())[-1]["type"] == "end"
    assert [k.get("channel") for k in kept] == (marked if sheet else [])  # only a sheet turn is recorded


@pytest.mark.parametrize("question", ["What is late?", "Who owes a reply?"])
def test_a_turn_with_no_chat_is_answered(monkeypatch, tmp_path, question):
    from app.agents.driver import llm

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    install_driver_stream(monkeypatch)
    monkeypatch.setattr(llm, "call", scripted([{"content": "Nothing."} for _ in range(4)], []))

    async def ask():
        return [e async for e in loop.stream(agent(), user_message=question)]
    assert asyncio.run(ask())[-1]["type"] == "end"
