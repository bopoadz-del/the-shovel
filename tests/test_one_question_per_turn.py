"""A turn that is started again after the router decided stores its question once.

The page's door starts the answer before the router has decided. When the
router picks another assistant, or asks for the documents first, that answer is
cancelled and the turn starts again."""
from __future__ import annotations

import asyncio
import contextvars
import uuid

import pytest
from fastapi.testclient import TestClient

from app.agents import runtime
from app.core import agent_memory, jwt_auth, projects as store, users
from tests._fixture_values import PASSWORD, STUB_TOKEN_02

AGAIN = ["another assistant", "documents first"]
ASKED = ["How deep is the trench at grid B? (B2)", "ما هو عمق الحفر عند المحور ب؟"]


@pytest.fixture(scope="module")
def client():
    from app.main import app

    with TestClient(app) as held:
        yield held


@pytest.fixture(params=AGAIN)
def sent(monkeypatch, request):
    """What each model call was given; the router answers after the first start."""
    calls = []

    async def say(self, messages, api_key, project_id=None, **kwargs):
        calls.append([m["content"] for m in messages if m["role"] == "user"])
        return {"status": "success", "choice": {"message": {"content": "An answer.", "tool_calls": []}}, "raw": {}}

    real = runtime.select_agent_for_message

    async def late(message, agent):
        await asyncio.sleep(0.4)
        chosen, routing = await real(message, agent)
        if request.param == "documents first":
            return chosen, {**routing, "retrieve_first": True}
        other = runtime.get_agent("heavy-reasoning")
        return other, {**routing, "final": other.name}

    monkeypatch.setattr(runtime.Agent, "_call_llm", say)
    monkeypatch.setattr(runtime, "project_is_rag_ready", lambda _pid: True)
    monkeypatch.setattr(runtime, "select_agent_for_message", late)
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", STUB_TOKEN_02)
    return calls


def _chat(client):
    user = users.create_user(f"q{uuid.uuid4().hex[:10]}@example.com", PASSWORD)["id"]
    project = store.create_project("Synthetic", user_id=user)["id"]
    chat = f"ws-{project}-{uuid.uuid4().int % 10**13}"

    def ask(words):
        reply = client.post("/v1/chat/stream", headers={"Authorization": f"Bearer {jwt_auth.create_token(user)}"},
                            json={"message": words, "project_id": project, "conversation_id": chat})
        assert reply.status_code == 200, reply.text
        return [m["content"] for m in agent_memory.get_messages(chat) if m["role"] == "user"]

    return ask


@pytest.mark.parametrize("words", ASKED)
def test_a_turn_started_twice_stores_its_question_once(client, sent, words):
    ask = _chat(client)
    assert ask(words) == [words]
    # The model is told the question once: it is not an earlier turn too.
    assert all(sum(words in said for said in call) == 1 for call in sent) and sent


@pytest.mark.parametrize("words", ASKED)
def test_the_same_question_asked_again_is_stored_again(client, sent, words):
    ask = _chat(client)
    ask(words)
    sent.clear()
    assert ask(words) == [words, words]
    assert sum(words in said for said in sent[-1]) == 2


@pytest.mark.parametrize("words", ASKED)
def test_outside_a_turn_every_message_is_stored(words):
    chat = f"loose-{uuid.uuid4().hex}"
    agent_memory.get_or_create_conversation(chat, "project-assistant")
    for _ in range(2):
        agent_memory.append_message(chat, "user", words)
    assert [m["content"] for m in agent_memory.get_messages(chat)] == [words, words]


@pytest.mark.parametrize("words", ASKED)
def test_the_record_is_of_one_request_and_one_chat(words):
    chats = [f"loose-{uuid.uuid4().hex}" for _ in range(2)]
    for chat in chats:
        agent_memory.get_or_create_conversation(chat, "project-assistant")

    def request():
        agent_memory.one_question()
        assert agent_memory.question_stored(chats[0]) is None
        ids = [agent_memory.append_message(chat, "user", words)["id"] for chat in (*chats, *chats)]
        assert ids[:2] == ids[2:] and ids[0] != ids[1]
        assert [agent_memory.question_stored(chat) for chat in chats] == ids[:2]
        agent_memory.append_message(chats[0], "user", words + " again")

    for _ in range(2):
        contextvars.copy_context().run(request)
    assert [m["content"] for m in agent_memory.get_messages(chats[0])] == [words, words + " again"] * 2
    assert agent_memory.question_stored(chats[0]) is None
