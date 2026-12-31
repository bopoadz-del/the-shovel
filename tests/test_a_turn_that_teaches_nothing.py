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
from tests._fixture_values import PASSWORD, STUB_TOKEN_02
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
def test_the_learning_engine_keeps_and_passes_on_nothing_of_a_phone(monkeypatch, tmp_path, channel, teaches):
    """learning_engine._not_kept, LearningEngineBlock._record_pattern, LearningEngineBlock._record_correction,
    LearningEngineBlock._tune_coefficients"""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    passed_on, held = [], learning_engine.LearningEngineBlock()
    monkeypatch.setattr(ml_loop, "record", lambda *a, **_k: passed_on.append(a[0]))
    before = json.dumps(held._state, default=str)

    def asked(**given):
        return _over(channel, asyncio.run, held.process(given))["status"]
    said = [asked(operation="record_correction", formula_id="steel", predicted=1.0, actual=2.0),
            asked(operation="record_pattern", project_id="p1", category="routing_decisions", observation={
                "corrected": True, "text": "What is late?", "action": "b", "original_action": "a"}),
            asked(operation="tune", execution_history=[{"predicted": 1.0, "actual": 2.0}] * 3)]
    assert said == ["success" if teaches else "skipped"] * 3
    assert passed_on == (["record_correction", "record_route_correction"] if teaches else [])
    assert (json.dumps(held._state, default=str) == before) is not teaches


@pytest.mark.parametrize("channel,teaches", TEACHES)
def test_nothing_of_a_phone_is_passed_on_whoever_asks_for_it(monkeypatch, channel, teaches):
    """learning_engine._forward_correction, learning_engine._forward_route_correction: not only through the block"""
    passed_on = []
    monkeypatch.setattr(ml_loop, "record", lambda *a, **_k: passed_on.append(a[0]))
    _over(channel, learning_engine._forward_correction, {"project_id": "p1"}, {}, "steel", 1.0, 2.0)
    _over(channel, learning_engine._forward_route_correction, "p1", "routing_decisions",
          {"corrected": True, "text": "What is late?", "action": "b"}, "page")
    assert passed_on == (["record_correction", "record_route_correction"] if teaches else [])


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


DOORS = ["/v1/chat/stream", "/v1/agents/project-assistant/chat", "/v1/agents/project-assistant/chat/stream"]


@pytest.mark.parametrize("door", DOORS)
@pytest.mark.parametrize("earlier,taught", [(PHONE, PHONE), (turn_facts.PAGE, "")])
def test_a_page_turn_in_a_chat_with_a_phones_question_teaches_nothing_anywhere(monkeypatch, door, earlier, taught):
    """turn_facts.of_chat, turn_facts.unteachable: whatever the turn starts reads the same answer"""
    from fastapi.testclient import TestClient

    from app.agents import runtime
    from app.core import jwt_auth, projects, users
    from app.main import app

    seen = []

    async def say(self, messages, api_key, project_id=None, **kwargs):
        seen.append((turn_facts.unteachable(), turn_facts.may_teach()))
        return {"status": "success", "choice": {"message": {"content": "Nothing.", "tool_calls": []}}, "raw": {}}
    monkeypatch.setattr(runtime.Agent, "_call_llm", say)
    monkeypatch.setattr(runtime, "project_is_rag_ready", lambda _pid: True)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", STUB_TOKEN_02)
    with TestClient(app) as web:
        row = users.get_user_by_id(users.create_user(f"t{uuid.uuid4().hex[:10]}@example.com", PASSWORD)["id"])
        project = projects.create_project("Synthetic", user_id=row["id"])["id"]
        chat = f"ws-{project}-1700000000000"
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=row["id"])
        _over(earlier, agent_memory.append_message, chat, "user", "What is late?")
        reply = web.post(door, json={"message": "How deep is the trench?", "project_id": project, "conversation_id": chat},
                         headers={"Authorization": f"Bearer {jwt_auth.create_token(row['id'], pw_version=row['pw_version'])}"})
    assert reply.status_code == 200 and seen and set(seen) == {(taught, not taught)}
    assert turn_facts.may_teach()  # and nothing of it is left to the next turn


@pytest.mark.parametrize("channel,teaches", TEACHES)
def test_the_nightly_pass_leaves_out_a_chat_that_teaches_nothing(channel, teaches):
    """hydration._collect_project_messages"""
    from app.core import projects, users
    from app.core.learning import hydration

    row = users.create_user(f"n{uuid.uuid4().hex[:10]}@example.com", PASSWORD)
    project = projects.create_project("Synthetic", user_id=row["id"])["id"]
    for chat, asked_over in ((f"ws-{project}-1700000000001", turn_facts.PAGE), (f"ws-{project}-1700000000002", channel)):
        agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=row["id"])
        _over(asked_over, agent_memory.append_message, chat, "user", f"Asked over {asked_over}.")
    read = [m["content"] for m in hydration._collect_project_messages(project, "2000", "2999")]
    assert sorted(read) == sorted(["Asked over page."] + ([f"Asked over {channel}."] if teaches else []))


@pytest.mark.parametrize("chat", [None, ""])
def test_a_turn_with_no_chat_is_not_looked_up(monkeypatch, chat):
    """agent_memory.taught_nothing"""
    looked = []
    monkeypatch.setattr(agent_memory, "SessionLocal", lambda: looked.append(1))
    assert agent_memory.taught_nothing(chat) == "" and not looked
