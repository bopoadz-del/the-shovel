"""What the tests of WhatsApp's single steps (tests/test_a_phones_*.py) share."""
from __future__ import annotations

import functools
import os
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update

from app.core import agent_memory, deliveries, jwt_auth
from app.core.db import SessionLocal
from app.core.models import Delivery, WhatsAppInbound, WhatsAppStranger
from app.core.whatsapp import client, store
from tests import whatsapp_support as wa

NOW = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)
QUESTIONS = ["List the late submittals.", "ما هي المستندات المتأخرة؟"]


@pytest.fixture(autouse=True)
def on(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")
    for name, value in wa.SETTINGS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(client, "_BASE", "http://127.0.0.1:9")  # never the real one, whatever a test forgets
    someone.cache_clear()
    store.init_db()
    with SessionLocal() as s:
        s.execute(delete(WhatsAppInbound))
        s.execute(delete(WhatsAppStranger))
        s.commit()


@pytest.fixture(scope="module")
def web():
    from app.main import app

    with TestClient(app) as held:
        yield held


@pytest.fixture
def meta(monkeypatch):
    held = wa.Meta()
    monkeypatch.setattr(client, "_BASE", held.url)
    yield held
    held.close()


def signed_in(user):
    return {"Authorization": f"Bearer {jwt_auth.create_token(user['id'], pw_version=user['pw_version'])}"}


def rows_of(table):
    with SessionLocal() as s:
        return [{c.name: getattr(r, c.name) for c in table.__table__.columns} for r in s.execute(select(table)).scalars()]


def change(table, *where, **values):
    with SessionLocal() as s:
        s.execute(update(table).where(*where).values(**values))
        s.commit()


def phone(project=True):
    """A user, their project and their connected phone's row."""
    user = wa.person()
    place = wa.project_of(user) if project else None
    wa.connected(user, place)
    return user, place, store.link_of(user["id"])


@functools.cache
def someone():
    """One user for the rows of one test."""
    return wa.person()["id"]


def delivery(state=deliveries.WAITING, key=None, user=None, chat="c", **values):
    user = user or someone()
    made = deliveries.add(deliveries.row_of(key or f"k{os.urandom(5).hex()}", "whatsapp", user, project_id="p",
                                            conversation_id=chat, message_id="m", target="t", now=NOW))
    if values or state != deliveries.WAITING:
        change(Delivery, Delivery.id == made["id"], state=state, **values)
    return deliveries.get(made["id"], user)


def arrived(held, words, state=store.NEW, **values):
    """One message of the connected phone, as it is stored."""
    message_id = f"wamid.{os.urandom(6).hex()}"
    store.receive({"id": message_id, "sender": held["wa_user_id"], "kind": store.TEXT, "words": words, "moved": False},
                  "", "2026-03-02", 100)
    if values or state != store.NEW:
        change(WhatsAppInbound, WhatsAppInbound.message_id == message_id, state=state, **values)
    return store.inbound(WhatsAppInbound.message_id == message_id)[0]


def chat_of(user, project, *said):
    from app.core import agent_memory

    chat = agent_memory.new_workspace_chat_id(project)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    return chat, [agent_memory.append_message(chat, role, words)["id"] for role, words in said]
