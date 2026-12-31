"""What the WhatsApp tests share: Meta as a server on this machine, a scripted
model, and what the database holds of a phone."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update

from app.agents.driver import llm, trace_store
from app.core import agent_memory, confirm, deliveries, jwt_auth, privileges, timed_actions, timed_runner
from app.core.db import SessionLocal
from app.core.models import Delivery, WhatsAppInbound, WhatsAppStranger
from app.core.whatsapp import client as meta_client, service, store
from tests import whatsapp_support as wa
from tests.lane5_core_support import install_driver_stream


QUESTIONS = ["List the late submittals.", "ما هي المستندات المتأخرة؟"]


@pytest.fixture(scope="module")
def web():
    from app.main import app

    with TestClient(app) as held:
        yield held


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


@pytest.fixture(autouse=True)
def model(monkeypatch, tmp_path, web):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")
    for name, value in wa.SETTINGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(service, "PRESS_S", 0.05)
    monkeypatch.setattr(service, "PAIR_S", 0.01)
    service._locks.clear()
    with SessionLocal() as s:  # no user stands behind these, so no user's end removes them
        store.init_db()
        s.execute(delete(WhatsAppInbound))
        s.execute(delete(WhatsAppStranger))
        s.commit()
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    held = Model()
    monkeypatch.setattr(llm, "call", held.call)
    yield held
    trace_store.forget_held()


@pytest.fixture(autouse=True)
def meta(monkeypatch):
    held = wa.Meta()
    monkeypatch.setattr(meta_client, "_BASE", held.url)
    yield held
    held.close()


def _head(user):
    return {"Authorization": f"Bearer {jwt_auth.create_token(user['id'], pw_version=user['pw_version'])}"}


def _rows(table, *where):
    store.init_db()
    with SessionLocal() as s:
        return [{c.name: getattr(r, c.name) for c in table.__table__.columns}
                for r in s.execute(select(table).where(*where)).scalars()]


def _set(table, *where, **values):
    with SessionLocal() as s:
        s.execute(update(table).where(*where).values(**values))
        s.commit()


def _wholes(user):
    return deliveries.rows(Delivery.user_id == user["id"], Delivery.part == "", Delivery.message_id.is_not(None))


def _stored(user, project, answer, citations=None, question="What is it?"):
    """A question and its answer in a chat of the user, as a turn leaves them."""
    chat = agent_memory.new_workspace_chat_id(project)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    agent_memory.append_message(chat, "user", question)
    said = agent_memory.append_message(chat, "assistant", answer)
    agent_memory.attach_citations(said["id"], citations)
    return chat, said["id"]


def _to_deliver(user, project, answer, citations=None, now=None):
    """The same, with its delivery waiting."""
    chat, answer_id = _stored(user, project, answer, citations)
    held = store.link_of(user["id"])
    return deliveries.add(deliveries.row_of(
        f"{answer_id}:whatsapp:{held['id']}", "whatsapp", user["id"], project_id=project, conversation_id=chat,
        message_id=answer_id, target=held["id"], now=now))


LONG = "\n\n".join(f"{n}. The beam B{n} spans {n * 3 + 0.25} m and carries {n * 7} kN." for n in range(1, 620))


WIDE = ("| Ref | Work | Unit | Qty | Rate | Amount |\n|---|---|---|---:|---:|---:|\n"
        + "\n".join(f"| D{n} | Break out slab {n} | m² | {n * 13} | {n}.75 | {n * 1000 + 1} |" for n in range(1, 40)))


ARABIC = "الخلاصة: مدة العقد ٤٢٠ يومًا، وغرامة التأخير 0.1% عن كل يوم.\n\n" * 30


def _card(user, project, question="List the late submittals."):
    """What a turn leaves when it prepared a timed question."""
    from app.agents.base.timed_action_tools import card_for

    chat, _answer = _stored(user, project, "Press Start.")
    fields = {"title": "Late", "question": question.strip(), "first_local": f"{datetime.now():%Y}-12-31T08:00",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai"}
    return confirm.propose("timed_action", user["id"], project, chat, {
        "project_id": project, "fields": fields, "replaces": "", "deliver_to": []}, card_for(fields, [], ""))


def _show(user, card):
    asyncio.run(service._show_cards(store.link_of(user["id"])["id"], user["id"], card["conversation_id"]))


NOW = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


def _item(user, project, to=None, **more):
    fields = {"title": "Late", "question": QUESTIONS[0], "first_local": f"{NOW + timedelta(hours=5):%Y-%m-%dT%H:%M}",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai", **more}
    return timed_actions.save(user["id"], project, fields, now=NOW,
                              deliver_to=timed_actions.places_for(user["id"], to))


def _run_due():
    async def go():
        await timed_runner.look(lambda: NOW + timedelta(hours=1))
        while timed_runner._runs:
            await asyncio.wait(set(timed_runner._runs), timeout=60)
            await asyncio.sleep(0)
    asyncio.run(go())


def _died(user, web, question, stored=(), said=None):
    """A question whose process died; what its chat holds; the message's id."""
    held = store.link_of(user["id"])
    project = held["project_id"]
    message = wa.message(held["wa_user_id"], text=question)
    wa.post(web, message)
    chat = held["conversation_id"] or agent_memory.new_workspace_chat_id(project)
    wa.place(held["id"], project, chat)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    store.move(message["id"], store.NEW, state=store.RUNNING, conversation_id=chat)
    for role, words in stored:
        agent_memory.append_message(chat, role, words)
    return message["id"], chat
