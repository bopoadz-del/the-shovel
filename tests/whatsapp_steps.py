"""What the tests of a phone's messages share: Meta, the page, a scripted model,
stored answers, and the loop's looks."""
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.agents.driver import llm, trace_store
from app.core import agent_memory, deliveries, jwt_auth, privileges
from app.core.models import Delivery
from app.core.whatsapp import client, service, store
from tests import meta_on_this_machine as wa
from tests.lane5_core_support import install_driver_stream
from tests.meta_on_this_machine import Meta
from tests.whatsapp_people import NOW, change, person, place


@pytest.fixture
def on(kept, monkeypatch):
    monkeypatch.setattr(client, "_BASE", "http://127.0.0.1:9")  # never the real one, whatever a test forgets
    monkeypatch.setattr(service, "PAIR_S", 0.01)
    monkeypatch.setattr(service, "PRESS_S", 0.02)
    service._locks.clear(), service._shown.clear()


@pytest.fixture(scope="module")
def web():
    from app.main import app

    with TestClient(app) as held:
        yield held


@pytest.fixture
def meta(on, monkeypatch):
    held = Meta()
    monkeypatch.setattr(client, "_BASE", held.url)
    yield held
    held.close()


def signed_in(user):
    return {"Authorization": f"Bearer {jwt_auth.create_token(user['id'], pw_version=user['pw_version'])}"}


def work(clock=None, looks=1):
    """``looks`` looks, each to the end of what it started."""
    clock = clock or (lambda: datetime.now(timezone.utc))

    async def go():
        for _ in range(looks):
            await service.look(clock)
            while running := [*service._serving.values(), *service._sending.values(), *service._replying.values()]:
                await asyncio.wait(running)
                await asyncio.sleep(0)
    asyncio.run(asyncio.wait_for(go(), 30))  # work that starts itself again without end is a fault, not a wait


class Model:
    """Answers with who the server says is asking, or with what it is given."""

    def __init__(self):
        self.sent, self.replies, self.hold = [], [], None

    async def call(self, _agent, messages, offered, model="", timeout=120.0):
        self.sent.append([dict(m) for m in messages])
        if self.hold is not None:
            await self.hold()
        reply = self.replies.pop(0) if self.replies else {"content": f"Answer for {privileges.caller_user()}."}
        return {"status": "success", "message": reply}

    def asked(self):
        return [[m["content"] for m in turn if m["role"] == "user"][-1] for turn in self.sent]


@pytest.fixture
def model(on, monkeypatch, web):
    monkeypatch.setenv("DRIVER_MODE", "request")
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    held = Model()
    monkeypatch.setattr(llm, "call", held.call)
    yield held
    trace_store.forget_held()


def wholes(user):
    return deliveries.rows(Delivery.user_id == user["id"], Delivery.part == "", Delivery.message_id.is_not(None))


def stored_answer(user, project, answer, citations=None, question="What is it?"):
    """A question and its answer in a chat of the user, as a turn leaves them."""
    chat = agent_memory.new_workspace_chat_id(project)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    agent_memory.append_message(chat, "user", question)
    said = agent_memory.append_message(chat, "assistant", answer)
    agent_memory.attach_citations(said["id"], citations)
    return chat, said["id"]


def to_deliver(user, project, answer, citations=None, now=None):
    """The same, with its delivery waiting."""
    chat, answer_id = stored_answer(user, project, answer, citations)
    held = store.link_of(user["id"])
    return deliveries.add(deliveries.row_of(
        f"{answer_id}:whatsapp:{held['id']}", "whatsapp", user["id"], project_id=project, conversation_id=chat,
        message_id=answer_id, target=held["id"], now=now))


def died(user, web, question, stored=(), said=None):
    """A question whose process died; what its chat holds; the message's id."""
    held = store.link_of(user["id"])
    project = held["project_id"]
    message = wa.message(held["wa_user_id"], text=question)
    wa.post(web, message)
    chat = held["conversation_id"] or agent_memory.new_workspace_chat_id(project)
    place(held["id"], project, chat)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    store.move(store.about(message["id"]), store.NEW, state=store.RUNNING, conversation_id=chat)
    for role, words in stored:
        agent_memory.append_message(chat, role, words)
    return store.about(message["id"]), chat


def someone():
    """The user of a row whose owner does not matter."""
    return person()["id"]


def delivery(state=deliveries.WAITING, key=None, user=None, chat="c", **values):
    user = user or someone()
    made = deliveries.add(deliveries.row_of(key or f"k{os.urandom(5).hex()}", "whatsapp", user, project_id="p",
                                            conversation_id=chat, message_id="m", target="t", now=NOW))
    if values or state != deliveries.WAITING:
        change(Delivery, Delivery.id == made["id"], state=state, **values)
    return deliveries.get(made["id"], user)


def marks(meta, sender):
    """Our own mark on each message that went to a person, in order."""
    return [m["biz_opaque_callback_data"] for m in meta.to(sender) if "biz_opaque_callback_data" in m]
