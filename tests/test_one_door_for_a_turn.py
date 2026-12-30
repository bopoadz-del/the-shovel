"""One door for a turn: what runs without a web request asks a question the way
the page does, as one user, and leaves no trace of that user behind."""
from __future__ import annotations

import asyncio
import contextvars
import json
import time
import uuid

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app import dependencies
from app.agents import runtime
from app.core import agent_memory, privileges, projects as store, turn_gate, turn_timing, users
from app.routers import chat
from tests._fixture_values import PASSWORD, STUB_TOKEN_02

ASKED = ["How deep is the trench at grid B? (B2)", "ما هو عمق الحفر عند المحور ب؟"]


@pytest.fixture(scope="module", autouse=True)
def started():
    from app.main import app

    with TestClient(app):
        yield


@pytest.fixture(autouse=True)
def model(monkeypatch):
    """Answers with who the server says is asking, and with the question."""
    held = {"wait": 0.05}

    async def say(self, messages, api_key, project_id=None, **kwargs):
        await asyncio.sleep(held["wait"])
        asked = [m["content"] for m in messages if m["role"] == "user"][-1]
        text = f"{privileges.caller_user()} asked: {asked}"
        return {"status": "success", "choice": {"message": {"content": text, "tool_calls": []}}, "raw": {}}

    monkeypatch.setattr(runtime.Agent, "_call_llm", say)
    monkeypatch.setattr(runtime, "project_is_rag_ready", lambda _pid: True)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", STUB_TOKEN_02)
    return held


def _person(role="user"):
    row = users.create_user(f"d{uuid.uuid4().hex[:10]}@example.com", PASSWORD, role=role)
    return row, store.create_project("Synthetic", user_id=row["id"])["id"]


def _alone(work):
    """Run ``work`` as a task in a new, empty context."""
    return asyncio.get_running_loop().create_task(work, context=contextvars.Context())


async def _ask(row, project, chat_id, question, **more):
    auth = dependencies.act_as(row)
    frames = [f async for f in await chat.open_turn(
        auth, {"message": question, "project_id": project, "conversation_id": chat_id}, headers={}, **more)]
    events = [json.loads(f[6:]) for f in frames if f.startswith("data: ")]
    return events, privileges.caller_user()


@pytest.mark.parametrize("asked", [ASKED, ASKED[::-1]])
def test_two_users_ask_at_once_without_a_request(asked):
    people = [_person(), _person()]
    chats = [f"ws-{project}-{1700000000000 + n}" for n, (_row, project) in enumerate(people)]

    async def both():
        before = privileges.caller_user()
        out = await asyncio.gather(*[_alone(_ask(row, project, c, q)) for (row, project), c, q in zip(people, chats, asked)])
        assert privileges.caller_user() == before
        return out

    for (events, caller), (row, _project), chat_id, question in zip(asyncio.run(both()), people, chats, asked):
        kinds = [e["type"] for e in events]
        assert caller == row["id"] and kinds[-1] == "end"
        assert "start" in kinds and events[-1]["timings"]["since_arrival"] > 0
        kept = agent_memory.get_messages(chat_id)
        assert [m["role"] for m in kept] == ["user", "assistant"] and kept[0]["content"] == question
        # The answer ends with the coverage line of an empty project.
        assert kept[1]["content"].startswith(f"{row['id']} asked: {question}\n")
        assert agent_memory.get_conversation(chat_id)["owner_id"] == row["id"]


@pytest.mark.parametrize("ago", [0, 100, 300])
def test_a_turns_clock_starts_when_its_question_arrived(ago):
    row, project = _person()

    async def go():
        # A clock left in the caller's context by an earlier turn is not this turn's.
        turn_timing.mark_arrival(at=time.monotonic() - 1000)
        more = {"received_at": time.monotonic() - ago} if ago else {}
        return await _ask(row, project, f"ws-{project}-1700000000000", ASKED[0], **more)

    async def alone():
        return await _alone(go())

    events, _caller = asyncio.run(alone())
    assert ago <= events[-1]["timings"]["since_arrival"] < ago + 60


@pytest.mark.parametrize("body,status", [
    ("not an object", 422), ({}, 422), ({"message": "  "}, 422),
    ({"message": "x" * (chat.CHAT_MAX_PROMPT_CHARS + 1)}, 413)])
def test_a_turn_that_may_not_start_is_refused_at_the_door(body, status):
    row, _project = _person()

    async def refused():
        with pytest.raises(HTTPException) as no:
            await chat.open_turn(dependencies.act_as(row), body, headers={})
        return no.value.status_code

    async def go():
        return await _alone(refused())

    assert asyncio.run(go()) == status


@pytest.mark.parametrize("question", ASKED)
def test_another_users_chat_can_be_neither_asked_in_nor_stopped(question):
    (_owner, project), (other, _own) = _person(), _person()
    chat_id = f"ws-{project}-1700000000000"

    async def tried():
        auth = dependencies.act_as(other)
        with pytest.raises(HTTPException) as asked:
            await chat.open_turn(auth, {"message": question, "conversation_id": chat_id}, headers={})
        with pytest.raises(HTTPException) as stopped:
            await chat.stop_turn(auth, chat_id)
        return asked.value.status_code, stopped.value.status_code

    async def go():
        return await _alone(tried())

    assert asyncio.run(go()) == (404, 404)
    assert agent_memory.get_conversation(chat_id) is None


@pytest.mark.parametrize("question", ASKED)
def test_a_turn_without_a_request_is_stopped_like_the_pages(model, question):
    model["wait"] = 30
    row, project = _person()
    chat_id = f"ws-{project}-1700000000000"

    async def go():
        turn = _alone(_ask(row, project, chat_id, question))
        key = chat._stop_key(row["id"], chat_id)
        for _ in range(400):
            await asyncio.sleep(0.02)
            if turn_gate._BY_KEY.get(key):
                break
        said = await chat.stop_turn({"user_id": row["id"], "role": row["role"]}, chat_id)
        await asyncio.wait_for(turn, 5)
        return said, await chat.stop_turn({"user_id": row["id"], "role": row["role"]}, chat_id)

    first, second = asyncio.run(go())
    assert first == {"conversation_id": chat_id, "stopped": True}
    assert second == {"conversation_id": chat_id, "stopped": False}


@pytest.mark.parametrize("role", ["user", "admin"])
def test_act_as_is_the_user_as_they_are_now(role):
    row, _project = _person(role)

    def acted():
        who = dependencies.act_as(row)
        return who, privileges.caller_user()

    who, caller = contextvars.Context().run(acted)
    assert who == {"user_id": row["id"], "role": role, "email": row["email"], "auth_method": "jwt"}
    assert caller == row["id"]
