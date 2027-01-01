"""What is kept of a phone (app/core/whatsapp/store.py), one step at a time."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import event
from sqlalchemy.engine import Engine

from app.core import agent_memory, cleanup, deliveries, file_crypto, project_purge, projects, users
from app.core.confirm import utc
from app.core.db import SessionLocal
from app.core.models import Delivery, WhatsAppInbound, WhatsAppLink, WhatsAppStranger
from app.core.whatsapp import store
from tests._db_watch import RecordedSession, statements
from tests._fixture_values import PASSWORD
from tests.whatsapp_people import (NOW, QUESTIONS, arrived, change, chat_of, connected, kept, number_of, person, phone, place,  # noqa: F401 -- kept is a fixture
                                   project_of, rows_of)

pytestmark = pytest.mark.usefixtures("kept")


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
    place(held["id"], project, "chat-1")
    waits, over = arrived(held, QUESTIONS[0], store.HELD), arrived(held, QUESTIONS[1], store.DONE)
    chosen = project if same else project_of(user, "Another")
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


@pytest.mark.parametrize("words", QUESTIONS)
def test_a_purged_project_leaves_no_words_and_keeps_the_persons_phone(words):
    user, project, held = phone()
    other = project_of(user, "Another")
    chats = {p: f"ws-{p}-1700000000000" for p in (project, other)}
    rows = {p: arrived(held, words, store.HELD, project_id=p, conversation_id=c) for p, c in chats.items()}
    place(held["id"], project, chats[project])
    agent_memory.init_db()
    with SessionLocal() as s:
        project_purge.delete_project_rows(s, project, [chats[project]])
        s.commit()
    left = {p: store.inbound(WhatsAppInbound.message_id == r["message_id"])[0] for p, r in rows.items()}
    assert [(left[p]["state"], store.unseal(left[p]["body_enc"])) for p in (project, other)] == [
        (store.DONE, ""), (store.HELD, words)]
    now = store.link(held["id"])
    assert (now["state"], now["project_id"], now["conversation_id"]) == (store.ACTIVE, None, None)
    assert store.allowed_projects() & {project, other} == {other}


# -- connecting ------------------------------------------------------------------------------

def _send(sender, words, *, kind=store.TEXT, phone=None, moved=False, sent=None, message_id=None, now=NOW, most=100):
    message_id = message_id or f"wamid.{len(rows_of(WhatsAppInbound))}"
    store.receive({"id": message_id, "sender": sender, "kind": kind, "words": words, "moved": moved, "sent": sent},
                  number_of(sender) if phone is None else phone,
                  now.strftime("%Y-%m-%d"), most, now)
    return next(r for r in rows_of(WhatsAppInbound) if r["message_id"] == store.about(message_id))


@pytest.mark.parametrize("phone_number,tail", [("971500001234", "1234"), ("", None)])
@pytest.mark.parametrize("minutes,works", [(9, True), (11, False)])
def test_a_phone_is_connected_by_its_code_in_time_and_a_yes_on_both_sides(phone_number, tail, minutes, works):
    """store.receive, store._link_of_code, store.new_code, store.connect, store.move_link"""
    user, later = person(), NOW + timedelta(minutes=minutes)
    code = store.new_code(user["id"], users.password_fingerprint(user), "Asia/Dubai", NOW)
    assert store._CODE.fullmatch(code) and code not in str(store.link_of(user["id"])) and not store.connect(user["id"], NOW)
    row = _send("P.new", f"connect {code.lower()} please", phone=phone_number, now=later)
    held = store.link_of(user["id"])
    assert row["body_enc"] is None and (row["kind"] == store.CONNECT) is works
    assert (held["wa_user_id"], held["shown_tail"], held["code_hash"] is None) == (("P.new", tail, True) if works else (None, None, False))
    assert held["phone_enc"] is None or store.unseal(held["phone_enc"]) == phone_number and phone_number not in held["phone_enc"]
    assert not store.connect(user["id"], later)  # the phone has not said yes itself
    assert store.move_link(held["id"], store.PENDING, state=store.CLAIMED) and not store.move_link(held["id"], store.PENDING, state="x")
    assert store.connect(user["id"], later) is works
    assert _send("P.other", code, now=later)["kind"] == store.STRANGER  # a code works once
    store.unlink(user["id"])


@pytest.mark.parametrize("what", ["number", "moved", "password", "moved, nobody named"])
def test_a_phone_that_changed_hands_is_suspended_and_its_words_are_not_kept(what):
    user, _project, held = phone()
    if what == "password":
        users.set_password(user["id"], "another-" + PASSWORD)
    if what == "moved, nobody named":  # Meta sends the old number and no person
        _send("", "", kind=store.OTHER, phone="971500007777", moved=True)
        assert store.link(held["id"])["state"] == store.ACTIVE  # another's number
        _send("", "", kind=store.OTHER, phone=number_of(held["wa_user_id"]), moved=True)
        assert store.link(held["id"])["state"] == store.SUSPENDED
        return
    row = _send(held["wa_user_id"], QUESTIONS[0], phone="971500009999" if what == "number" else None, moved=what == "moved")
    assert store.link(held["id"])["state"] == store.SUSPENDED and store.may_use(held["id"]) is None
    assert (row["link_id"], row["body_enc"], row["kind"]) == (None, None, store.OTHER if what == "moved" else store.STRANGER)


@pytest.mark.parametrize("state", [store.PENDING, store.CLAIMED])
@pytest.mark.parametrize("what", ["number", "moved", "another person"])
def test_a_phone_that_changes_hands_while_it_is_connected_is_not_connected(state, what):
    user = person()
    code = store.new_code(user["id"], users.password_fingerprint(user), "Asia/Dubai", NOW)
    sender = f"P.{state}{what}"
    _send(sender, f"Connect {code}")
    held = store.link_of(user["id"])
    store.move_link(held["id"], store.PENDING, state=state)
    if what == "another person":
        _send("P.new owner", "Hello", phone=number_of(sender))
    else:
        _send(sender, "Hello", phone="971500009999" if what == "number" else None, moved=what == "moved")
    assert not store.move_link(held["id"], store.PENDING, state=store.CLAIMED) and not store.connect(user["id"], NOW)
    assert store.link_of(user["id"])["state"] == store.SUSPENDED
    store.clean_up(NOW + timedelta(minutes=9))
    assert store.link_of(user["id"]) is not None  # the page still says why
    store.clean_up(NOW + timedelta(minutes=11))
    assert store.link_of(user["id"]) is None  # and then neither the number nor Meta's id of the person stays


@pytest.mark.parametrize("what", ["moved, nobody named", "moved, one of them named", "another person writes"])
@pytest.mark.parametrize("before", [store.ACTIVE, store.SUSPENDED, store.CLAIMED])
def test_every_connection_of_a_number_that_changed_hands_is_suspended(before, what):
    """store._of_number: whichever of them is found first, and whatever became of the others"""
    number, held = "971500004321", []
    for _ in range(4):
        user = person()
        connected(user, phone=number)
        held.append(store.link_of(user["id"]))
    for i, one in enumerate(held):
        change(WhatsAppLink, WhatsAppLink.id == one["id"], state=store.ACTIVE if i % 2 else before)
    _user, _project, other = phone()
    named = {"moved, nobody named": "", "moved, one of them named": held[0]["wa_user_id"]}.get(what, "P.new owner")
    row = _send(named, "Hello", phone=number, moved=what.startswith("moved"))
    assert [store.link(one["id"])["state"] for one in held] == [store.SUSPENDED] * 4 and row["body_enc"] is None
    assert not any(store.may_use(one["id"]) for one in held) and store.may_use(other["id"])


@pytest.mark.parametrize("number,locks", [
    ("971500004321", ["sender:P.a", "number:971500004321"]), ("", ["sender:P.a"]),  # no number: nobody else waits for it
])
def test_a_message_is_taken_alone_for_its_person_and_for_its_number(monkeypatch, number, locks):
    taken = []
    monkeypatch.setattr(store, "_alone", lambda session, what: taken.append(what))
    monkeypatch.setattr(store, "_changed_hands", lambda *_: taken.append("looked"))
    _send("P.a", "Hello", phone=number, kind=store.OTHER, sent=NOW - timedelta(days=9))
    assert taken == [*locks, "looked"]


@pytest.mark.parametrize("state", [store.PENDING, store.CLAIMED, store.SUSPENDED])
def test_a_code_sent_from_a_phone_removes_what_was_not_connected_of_it(state):
    first, second = person(), person()
    sender = connected(first)
    old, others = store.link_of(first["id"]), phone()[2]
    store.move_link(old["id"], store.ACTIVE, state=state)
    code = store.new_code(second["id"], users.password_fingerprint(second), "Asia/Dubai", NOW)
    row = _send(sender, f"Connect {code}")
    new = store.link_of(second["id"])
    assert (row["link_id"], row["kind"], new["wa_user_id"]) == (new["id"], store.CONNECT, sender)
    assert store.link_of(first["id"]) is None and store.may_use(others["id"])


@pytest.mark.parametrize("phone_number", ["971500005678", "971500008765"])
def test_a_number_first_seen_after_the_phone_was_connected_counts_from_then_on(phone_number):
    user = person()
    sender = connected(user, phone="")
    held = store.link_of(user["id"])
    assert held["phone_enc"] is None and _send(sender, QUESTIONS[0], phone=phone_number)["link_id"] == held["id"]
    now = store.link(held["id"])
    assert (store.unseal(now["phone_enc"]), now["shown_tail"], now["state"]) == (phone_number, phone_number[-4:], store.ACTIVE)
    _send(sender, QUESTIONS[0], phone="")  # not sent along this time: nothing is known to have changed
    assert store.link(held["id"])["state"] == store.ACTIVE
    _send(sender, QUESTIONS[0], phone="971500000000")
    assert store.link(held["id"])["state"] == store.SUSPENDED


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_connected_phones_message_is_kept_once_sealed_and_for_where_it_asks(question):
    user, project, held = phone()
    change(WhatsAppLink, WhatsAppLink.id == held["id"], last_inbound_at=None)
    row = _send(held["wa_user_id"], question, message_id="wamid.same", sent=NOW - timedelta(hours=1))
    assert _send(held["wa_user_id"], "Something else.", message_id="wamid.same") == row
    assert (row["state"], row["kind"], row["project_id"], row["conversation_id"]) == (
        store.NEW, store.TEXT, project, store.link(held["id"])["conversation_id"])
    assert store.unseal(row["body_enc"]) == question and question not in str(row)
    assert (row["sent_at"], row["received_at"][:19]) == (utc(NOW - timedelta(hours=1)), utc(NOW)[:19])
    assert store.link(held["id"])["last_inbound_at"] == utc(NOW - timedelta(hours=1))
    _send(held["wa_user_id"], "Sent before, came later.", sent=NOW - timedelta(hours=5))
    _send(held["wa_user_id"], "By a clock that is ahead.", sent=NOW + timedelta(hours=5))
    assert store.link(held["id"])["last_inbound_at"] == utc(NOW)


@pytest.mark.parametrize("words", QUESTIONS)
def test_what_is_sealed_opens_with_the_services_key_alone(monkeypatch, words):
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    _user, _project, held = phone()
    sealed = _send(held["wa_user_id"], words)["body_enc"]
    stranger = _send("P.unknown", words)["reply_to_enc"]
    for kept_as, said in ((sealed, words), (stranger, "P.unknown"), (held["phone_enc"], number_of(held["wa_user_id"]))):
        assert store.unseal(kept_as) == said and said.encode() not in base64.b64decode(kept_as)
    monkeypatch.setenv("DATA_ENCRYPTION_KEY", Fernet.generate_key().decode())
    with pytest.raises(file_crypto.DecryptionError):
        store.unseal(sealed)


@pytest.mark.parametrize("sender", ["mine", "P.unknown"])
def test_another_accounts_code_from_a_connected_phone_is_not_used_up(sender):
    _user, _project, held = phone()
    other = person()
    code = store.new_code(other["id"], "mark", "", NOW)
    row = _send(held["wa_user_id"] if sender == "mine" else sender, f"Connect {code}")
    assert (row["kind"], row["body_enc"]) == (store.CONNECT, None)
    assert store.link_of(other["id"])["wa_user_id"] == (None if sender == "mine" else sender)
    store.unlink(other["id"])


@pytest.mark.parametrize("state,words,taken", [
    (store.PENDING, "connect:", True), (store.CLAIMED, "notme:", True), (store.SUSPENDED, "notme:", True),
    (store.SUSPENDED, "connect:", False)])
def test_only_its_own_buttons_are_taken_from_a_phone_not_yet_connected(state, words, taken):
    _user, _project, held = phone()
    change(WhatsAppLink, WhatsAppLink.id == held["id"], state=state)
    row = _send(held["wa_user_id"], words + held["id"], kind=store.BUTTON)
    assert (row["link_id"], store.unseal(row["body_enc"])) == ((held["id"], words + held["id"]) if taken else (None, ""))
    assert _send(held["wa_user_id"], QUESTIONS[0])["body_enc"] is None  # its words are not kept yet


@pytest.mark.parametrize("hours,sender,replied", [(1, "P.x", True), (25, "P.x", False), (1, "", False)])
def test_of_an_unknown_sender_only_the_address_for_one_reply_is_kept(hours, sender, replied):
    row = _send(sender, "Hello, who is this?", sent=NOW - timedelta(hours=hours))
    assert row["body_enc"] is None and (row["kind"] == store.STRANGER) is replied is (row["state"] == store.NEW)
    assert store.unseal(row["reply_to_enc"]) == (sender if replied else "") and "P.x" not in str(rows_of(WhatsAppStranger))
    assert _send(sender, "Hello again")["reply_to_enc"] is None or not replied
    assert "wamid" not in str(rows_of(WhatsAppInbound))  # Meta's id of a message holds the number


@pytest.mark.parametrize("what,may", [("connected", True), ("suspended", False), ("password", False), ("none", False)])
def test_a_phone_may_be_used_while_connected_and_the_password_stands(what, may):
    user, _project, held = phone()
    if what == "suspended":
        store.move_link(held["id"], store.ACTIVE, state=store.SUSPENDED)
    elif what == "password":
        users.set_password(user["id"], "another-" + PASSWORD)
    found = store.may_use("none" if what == "none" else held["id"])
    assert (found is not None) is may and (not may or found["id"] == held["id"])
    assert store.link(held["id"])["state"] == (store.ACTIVE if what in ("connected", "none") else store.SUSPENDED)
    assert store.unlink(user["id"]) and not store.unlink(user["id"]) and store.link(None) is None


@pytest.mark.parametrize("most,to", [(5, "P.no"), (0, None)])
def test_a_phone_that_says_not_me_ends_the_code(most, to):
    user = person()
    store.new_code(user["id"], "mark", "UTC")
    held = store.link_of(user["id"])
    assert store.refuse(held["id"], "2026-03-02", most) is None  # no phone sent the code yet
    change(WhatsAppLink, WhatsAppLink.id == held["id"], wa_user_id="P.no")
    assert store.refuse(held["id"], "2026-03-02", most) == to and store.link_of(user["id"]) is None
    assert store.refuse(held["id"], "2026-03-02", most) is None


# -- projects, questions and what is over ---------------------------------------------------------

@pytest.mark.parametrize("allowed", [True, False])
def test_a_project_goes_there_only_while_it_is_allowed(allowed):
    user = person()
    project = project_of(user, allowed=allowed)
    assert (project in store.allowed_projects()) is allowed is store.allowed(project) and not store.allowed(None)
    for wish in (True, True, False, False):
        store.allow_project(project, user["id"], wish)
        assert store.allowed(project) is wish


@pytest.mark.parametrize("own", [True, False])
def test_a_project_removed_for_good_leaves_the_phone_connected(own):
    user = person()
    project = project_of(user)
    connected(user, project if own else project_of(user, "Another"))
    asks_in = store.link_of(user["id"])["project_id"]
    projects.archive_project(project)
    projects.purge_archived_project(project)
    held = store.link_of(user["id"])
    assert held["state"] == "active" and held["project_id"] == (None if own else asks_in) and not store.allowed(project)


@pytest.mark.parametrize("processes", [2, 4])
def test_an_answered_question_leaves_no_words_and_one_delivery(processes):
    """store.answered"""
    user, _project, held = phone()
    row = arrived(held, QUESTIONS[0], store.RUNNING)
    with ThreadPoolExecutor(processes) as pool:
        done = list(pool.map(lambda _n: store.answered({**row, "said_id": "q"}, held, "a-1", NOW), range(processes)))
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert done.count(True) == 1 and (after["state"], after["body_enc"], after["said_id"]) == (store.DONE, None, "q")
    (sent,) = deliveries.rows(Delivery.user_id == user["id"])
    assert (sent["key"], sent["message_id"], sent["target"], sent["state"]) == (
        f"a-1:whatsapp:{held['id']}", "a-1", held["id"], deliveries.WAITING)
    other = arrived(held, QUESTIONS[1], store.RUNNING)
    assert store.answered({**other, "said_id": "q2"}, held, "a-1", NOW) and len(deliveries.rows(Delivery.user_id == user["id"])) == 1


@pytest.mark.parametrize("stored", ["q-1", None])
def test_an_interrupted_question_keeps_its_words_only_when_the_chat_has_none(stored):
    """store.interrupted, store.again_key, store.about"""
    user, _project, held = phone()
    row = arrived(held, QUESTIONS[0], store.RUNNING)
    for nth in (1, 2):
        change(WhatsAppInbound, WhatsAppInbound.message_id == row["message_id"], state=store.RUNNING)
        assert store.interrupted(row, held, stored, NOW) and not store.interrupted(row, held, stored, NOW)
        asked = deliveries.rows(Delivery.user_id == user["id"])
        assert sorted(d["key"] for d in asked) == [f"{store.again_key(row['message_id'])}{n}" for n in range(1, nth + 1)]
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert (after["state"], after["said_id"], after["body_enc"] is None) == (store.INTERRUPTED, stored, bool(stored))
    assert "wamid.1" not in store.about("wamid.1") == store.about("wamid.1") != store.about("another")


@pytest.mark.parametrize("project", [True, False])
def test_what_was_written_after_a_press_goes_where_it_leads(project):
    """store.new_chat, store._asked_since, store.choose_project"""
    user, _project, held = phone(project)
    before, after = arrived(held, QUESTIONS[0]), arrived(held, QUESTIONS[1])
    store.new_chat(held["id"], before["received_at"])
    now, rows = store.link(held["id"]), store.inbound(WhatsAppInbound.link_id == held["id"], WhatsAppInbound.kind == store.TEXT)
    chats = {r["message_id"]: r["conversation_id"] for r in rows}
    assert chats[before["message_id"]] == held["conversation_id"]
    assert chats[after["message_id"]] == now["conversation_id"] and (now["conversation_id"] != held["conversation_id"]) is project
    other = project_of(user, "Another")
    store.choose_project(held["id"], other, before["received_at"])
    rows = {r["message_id"]: r["project_id"] for r in store.inbound(WhatsAppInbound.link_id == held["id"], WhatsAppInbound.kind == store.TEXT)}
    assert (rows[before["message_id"]], rows[after["message_id"]]) == (held["project_id"] or other, other)
    store.new_chat("none")
    store.choose_project("none", other)


@pytest.mark.parametrize("state,said,goes_on", [(store.NEW, None, True), (store.HELD, None, True), (store.RUNNING, None, False), (store.RUNNING, "q", False)])
def test_a_deleted_chat_moves_what_was_still_to_be_asked_to_a_new_one(state, said, goes_on):
    user, project, held = phone()
    chat, _ids = chat_of(user, project, ("user", "Before."))
    place(held["id"], project, chat)
    row = arrived(store.link(held["id"]), QUESTIONS[0], state, said_id=said)
    agent_memory.delete_conversation(chat)
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    fresh = store.link(held["id"])["conversation_id"]
    assert fresh != chat and fresh.startswith(f"ws-{project}-")
    assert (after["state"], store.unseal(after["body_enc"])) == ((state, QUESTIONS[0]) if goes_on else (store.DONE, ""))
    assert after["conversation_id"] == (fresh if goes_on else None)


@pytest.mark.parametrize("on", ["true", "false"])
def test_old_rows_go_after_thirty_days_on_or_off(monkeypatch, on):
    """store.clean_up"""
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    for days in (31, 29):
        _send(f"P.{days}", "hello", message_id=f"m{days}", now=now - timedelta(days=days))
    monkeypatch.setenv("WHATSAPP_ENABLED", on)
    assert dict(cleanup._PARTS)["whatsapp"](now) == {"unfinished": 0, "inbound": 1, "strangers": 1}
    assert [r["message_id"] for r in rows_of(WhatsAppInbound)] == [store.about("m29")] and len(rows_of(WhatsAppStranger)) == 1


@pytest.mark.parametrize("state", [store.PENDING, store.CLAIMED])
@pytest.mark.parametrize("minutes,left", [(9, True), (11, False)])
def test_a_connection_that_was_not_finished_goes_when_its_code_ran_out(state, minutes, left):
    user, later = person(), NOW + timedelta(minutes=minutes)
    _send(f"P.{state}{minutes}", f"Connect {store.new_code(user['id'], 'mark', '', NOW)}")
    store.move_link(store.link_of(user["id"])["id"], store.PENDING, state=state)
    _other, _project, finished = phone()
    store.clean_up(later)
    assert (store.link_of(user["id"]) is not None) is left and store.link(finished["id"])["state"] == store.ACTIVE
    store.unlink(user["id"])


@pytest.mark.parametrize("words", QUESTIONS)
def test_a_message_that_comes_while_its_project_is_purged_leaves_no_words(words):
    """project_purge.delete_project_rows: the phone is moved before its messages are cleared"""
    _user, project, held = phone()
    agent_memory.init_db()
    came = []

    def purge_statement(_conn, _cursor, statement, *_rest):
        if statement.startswith("UPDATE whatsapp_links") and not came:
            came.append(1)  # what was being stored until now is there when the next statement looks
            _conn.exec_driver_sql("UPDATE whatsapp_inbound SET project_id = '%s'" % project)
    row = arrived(held, words, project_id="not seen yet")
    event.listen(Engine, "after_cursor_execute", purge_statement)
    try:
        with SessionLocal() as s:
            project_purge.delete_project_rows(s, project, [])
            s.commit()
    finally:
        event.remove(Engine, "after_cursor_execute", purge_statement)
    (after,) = store.inbound(WhatsAppInbound.message_id == row["message_id"])
    assert came and (after["state"], after["body_enc"], after["project_id"]) == (store.DONE, None, None)
