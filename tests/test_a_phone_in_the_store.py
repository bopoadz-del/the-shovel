"""What is kept of a phone (app/core/whatsapp/store.py), one step at a time."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from app.core import deliveries
from app.core.db import SessionLocal
from app.core.models import WhatsAppInbound
from app.core.whatsapp import store
from tests import whatsapp_support as wa
from tests._db_watch import RecordedSession, statements
from tests.whatsapp_steps import QUESTIONS, arrived, chat_of, on, phone  # noqa: F401 -- on, meta and web are fixtures


@pytest.mark.parametrize("init", [deliveries.init_db, store.init_db])
def test_the_tables_are_looked_for_once(init):
    init()
    with statements() as run:
        init()
    assert run == []


@pytest.mark.parametrize("dialect,locks", [("postgresql", ["whatsapp:link:u"]), ("sqlite", [])])
def test_one_transaction_at_a_time_where_the_database_needs_it(dialect, locks):
    asked = RecordedSession(dialect)
    store._alone(asked, "link:u")
    assert asked.locks == locks


@pytest.mark.parametrize("holder", ["mine", "another"])
def test_a_lease_is_given_back_by_its_holder_alone(holder):
    _user, _project, held = phone()
    now = datetime.now(timezone.utc)
    assert store.take_lease(held["id"], "mine", now) and not store.take_lease(held["id"], "third", now)
    store.give_lease_back(held["id"], holder)
    assert store.take_lease(held["id"], "third", now) is (holder == "mine")


@pytest.mark.parametrize("same", [True, False])
def test_a_chosen_project_opens_a_new_chat_only_when_it_is_another(same):
    user, project, held = phone()
    wa.place(held["id"], project, "chat-1")
    waits, over = arrived(held, QUESTIONS[0], store.HELD), arrived(held, QUESTIONS[1], store.DONE)
    chosen = project if same else wa.project_of(user, "Another")
    store.choose_project(held["id"], chosen)
    now = store.link(held["id"])
    assert now["project_id"] == chosen and (now["conversation_id"] == "chat-1") is same
    assert same or now["conversation_id"].startswith(f"ws-{chosen}-")
    assert [store.inbound(WhatsAppInbound.message_id == r["message_id"])[0]["state"] for r in (waits, over)] == [
        store.NEW, store.DONE]


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_forgotten_chat_leaves_no_word_of_the_phone(question):
    _user, _project, held = phone()
    gone = arrived(held, question, store.INTERRUPTED, conversation_id="chat-gone")
    kept = arrived(held, question, store.INTERRUPTED, conversation_id="chat-kept")
    store.forget_chat("chat-gone")
    states = [store.inbound(WhatsAppInbound.message_id == r["message_id"])[0] for r in (gone, kept)]
    assert [(r["state"], store.unseal(r["body_enc"])) for r in states] == [
        (store.DONE, ""), (store.INTERRUPTED, question)]


@pytest.mark.parametrize("state", [store.PENDING, store.SUSPENDED])
def test_a_new_code_takes_the_place_of_the_one_before_until_a_phone_is_connected(state):
    user, _project, held = phone()
    assert store.new_code(user["id"], "mark", "UTC") is None and store.link_of(user["id"])["id"] == held["id"]
    assert store.move_link(held["id"], store.ACTIVE, state=state)
    first, second = (store.new_code(user["id"], "mark", "UTC") for _ in range(2))
    assert first and second and first != second
    assert store.link(held["id"]) is None and store.link_of(user["id"])["state"] == store.PENDING


@pytest.mark.parametrize("state,kept", [(store.RUNNING, True), (store.DONE, False)])
def test_a_question_stored_in_its_chat_leaves_no_words_here(state, kept):
    _user, _project, held = phone()
    row = arrived(held, QUESTIONS[1], state)
    assert store.said(row["message_id"], "q-1") is kept
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert (after["said_id"], after["body_enc"] is None, after["state"]) == ("q-1" if kept else None, kept, state)


@pytest.mark.parametrize("most,replied", [(1, [True, False, False, True]), (2, [True, False, True, True])])
def test_a_stranger_gets_one_reply_a_day_and_all_of_them_so_many(most, replied):
    """store._may_reply"""
    asks = [("P.1", "2026-03-02"), ("P.1", "2026-03-02"), ("P.2", "2026-03-02"), ("P.1", "2026-03-03")]
    got = []
    for sender, today in asks:
        with SessionLocal() as session:
            got.append(store._may_reply(session, sender, today, most))
            session.commit()
    assert got == replied


@pytest.mark.parametrize("words", QUESTIONS)
def test_a_message_moves_once_and_only_from_where_it_is(words):
    """store.move, store.said"""
    user, project, held = phone()
    row = arrived(held, words, state=store.RUNNING)
    _chat, (asked,) = chat_of(user, project, ("user", words))
    assert not store.move(row["message_id"], store.NEW, state=store.DONE)
    assert store.said(row["message_id"], asked)
    assert store.move(row["message_id"], store.RUNNING, state=store.DONE)
    assert not store.move(row["message_id"], store.RUNNING, state=store.DONE)
    (now,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert (now["state"], now["said_id"], now["body_enc"]) == (store.DONE, asked, None)
