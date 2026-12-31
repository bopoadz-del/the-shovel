"""People and their connected phones, for the tests of WhatsApp."""
from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from unittest import mock

import pytest
from sqlalchemy import delete, select, update

from app.core import projects, users
from app.core.db import SessionLocal
from app.core.models import WhatsAppInbound, WhatsAppLink, WhatsAppStranger
from app.core.whatsapp import store
from tests._fixture_values import PASSWORD
from tests.meta_on_this_machine import SETTINGS

NOW = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)
QUESTIONS = ["List the late submittals.", "ما هي المستندات المتأخرة؟"]
_HASHED = users.hash_password(PASSWORD)


def person(role="user"):
    with mock.patch.object(users, "hash_password", lambda *_: _HASHED):  # the same password: worked out once
        row = users.create_user(f"w{os.urandom(5).hex()}@example.com", PASSWORD, role=role, email_verified=True)
    return users.get_user_by_id(row["id"])


def project_of(user, name="Synthetic", allowed=True):
    made = projects.create_project(name, user_id=user["id"])["id"]
    if allowed:
        store.allow_project(made, user["id"], True)
    return made


def number_of(sender):
    """Each person has a number of their own, as on WhatsApp."""
    return f"971{int(hashlib.sha256(sender.encode()).hexdigest()[:8], 16) % 10 ** 8:08d}1234"


def connected(user, project=None, phone=None, now=None):
    """The user's phone, connected; what Meta calls the person."""
    sender = f"P.{os.urandom(5).hex()}"
    code = store.new_code(user["id"], users.password_fingerprint(user), "Asia/Dubai", now)
    store.receive({"id": f"wamid.{os.urandom(6).hex()}", "sender": sender, "kind": store.TEXT, "words": f"Connect {code}",
                   "moved": False}, number_of(sender) if phone is None else phone, "2026-01-01", 100, now)
    held = store.link_of(user["id"])
    for row in store.inbound(WhatsAppInbound.link_id == held["id"]):
        store.move(row["message_id"], store.NEW, state=store.DONE)
    assert store.move_link(held["id"], store.PENDING, state=store.CLAIMED) and store.connect(user["id"], now)
    if project:
        store.choose_project(held["id"], project)
    return sender


def place(link_id, project, chat):
    """The project and the chat the phone asks in from now on."""
    with SessionLocal() as s:
        s.execute(update(WhatsAppLink).where(WhatsAppLink.id == link_id).values(project_id=project, conversation_id=chat))
        s.commit()


@pytest.fixture
def kept(monkeypatch, tmp_path):
    """WhatsApp's settings, and none of what an earlier test left: no user
    stands behind these rows, so no user's end removes them."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    for name, value in SETTINGS.items():
        monkeypatch.setenv(name, value)
    store.init_db()
    with SessionLocal() as s:
        s.execute(delete(WhatsAppInbound))
        s.execute(delete(WhatsAppStranger))
        s.commit()


def rows_of(table):
    with SessionLocal() as s:
        return [{c.name: getattr(r, c.name) for c in table.__table__.columns} for r in s.execute(select(table)).scalars()]


def change(table, *where, **values):
    with SessionLocal() as s:
        s.execute(update(table).where(*where).values(**values))
        s.commit()


def phone(project=True):
    """A user, their project and their connected phone's row."""
    user = person()
    place = project_of(user) if project else None
    connected(user, place)
    return user, place, store.link_of(user["id"])


def arrived(held, words, state=store.NEW, **values):
    """One message of the connected phone, as it is stored."""
    message_id = f"wamid.{os.urandom(6).hex()}"
    store.receive({"id": message_id, "sender": held["wa_user_id"], "kind": store.TEXT, "words": words, "moved": False},
                  "", "2026-03-02", 100)
    message_id = store.about(message_id)
    if values or state != store.NEW:
        change(WhatsAppInbound, WhatsAppInbound.message_id == message_id, state=state, **values)
    return store.inbound(WhatsAppInbound.message_id == message_id)[0]


def chat_of(user, project, *said):
    from app.core import agent_memory

    chat = agent_memory.new_workspace_chat_id(project)
    agent_memory.get_or_create_conversation(chat, "project-assistant", project, owner_id=user["id"])
    return chat, [agent_memory.append_message(chat, role, words)["id"] for role, words in said]
