"""What went out (app/core/deliveries.py), one step at a time."""
from __future__ import annotations

import asyncio
import os
from datetime import timedelta

import pytest

from app.core import deliveries
from app.core.models import Delivery
from app.core.whatsapp import client
from tests import whatsapp_support as wa
from tests.whatsapp_steps import NOW, change, on, someone, delivery  # noqa: F401 -- on, meta and web are fixtures


@pytest.mark.parametrize("kind", ["one", "two"])
def test_a_kind_of_delivery_is_declared_once(monkeypatch, kind):
    monkeypatch.setattr(deliveries, "_SENDERS", {})
    first = deliveries.Sender(kind, "whatsapp", lambda _u: None, None, None, {})
    assert deliveries.register(first) is first and deliveries.register(first) is first
    with pytest.raises(ValueError, match=kind):
        deliveries.register(deliveries.Sender(kind, "another", lambda _u: None, None, None, {}))
    assert deliveries._SENDERS == {kind: first}


@pytest.mark.parametrize("newest", [0, 2])
def test_the_latest_is_the_one_changed_last(newest):
    user = wa.person()["id"]
    made = [delivery(user=user, updated_at=f"2026-03-0{9 if n == newest else n + 1}T00:00:00Z") for n in range(3)]
    assert deliveries.latest(Delivery.user_id == user)["id"] == made[newest]["id"]
    assert deliveries.latest(Delivery.user_id == "nobody") is None


@pytest.mark.parametrize("sent", [0, 1])
def test_a_delivery_that_breaks_off_fails_what_has_not_left(sent):
    whole = delivery(deliveries.WRITING, worker="w", beat_at="2026-03-02T06:00:00Z")
    parts = deliveries.split(whole, ("1", "2"), NOW) if sent else []
    if sent:
        assert deliveries.take(parts[0], NOW) and deliveries.report(parts[0]["id"], 1, deliveries.SENT)
    asyncio.run(deliveries.break_off(whole, client.NO_PAYMENT))
    after = deliveries.get(whole["id"], someone())
    assert (after["state"], after["error_code"]) == (deliveries.FAILED, client.NO_PAYMENT)
    assert [p["state"] for p in deliveries.parts(whole)] == ([deliveries.SENT, deliveries.FAILED] if sent else [])


@pytest.mark.parametrize("silent_s,seen", [(170, False), (190, True)])
def test_what_is_to_be_sent_is_what_waits_and_what_a_dead_process_left(silent_s, seen):
    beat = (NOW - timedelta(seconds=silent_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
    waiting = delivery()
    left, over = (delivery(deliveries.WRITING, worker="w", beat_at=beat) for _ in range(2))
    bare = delivery(deliveries.WRITING, worker="w", beat_at=beat)
    deliveries.split(left, ("1", "2"), NOW)
    for part in deliveries.split(over, ("1", "2"), NOW):
        change(Delivery, Delivery.id == part["id"], state=deliveries.SENT)
    of_another_kind = delivery(key=f"o{os.urandom(4).hex()}")
    change(Delivery, Delivery.id == of_another_kind["id"], kind="another")
    found = {r["id"] for r in deliveries.to_send("whatsapp", NOW)}
    ours = {r["id"] for r in (waiting, left, over, bare, of_another_kind)}
    assert found & ours == ({waiting["id"], left["id"], bare["id"]} if seen else {waiting["id"]})


@pytest.mark.parametrize("bad", [deliveries.FAILED, deliveries.UNKNOWN])
def test_a_second_try_takes_only_the_parts_that_did_not_arrive_and_once(bad):
    whole = delivery(bad, worker="w")
    good, lost = deliveries.split(whole, ("1", "2"), NOW)
    change(Delivery, Delivery.id == good["id"], state=deliveries.READ)
    change(Delivery, Delivery.id == lost["id"], state=bad, error_code="refused")
    row = deliveries.get(whole["id"], someone())
    assert deliveries._take_again(row) and not deliveries._take_again({**row, "state": bad, "attempt": 1})
    assert (row["state"], row["attempt"]) == (deliveries.WRITING, 2)
    assert [(p["state"], p["attempt"], p["error_code"]) for p in deliveries.parts(row)] == [
        (deliveries.READ, 1, None), (deliveries.WAITING, 2, None)]


@pytest.mark.parametrize("how_many", [1, 3])
def test_a_deleted_chat_takes_back_what_has_not_left(how_many):
    chat, other = f"c{os.urandom(4).hex()}", delivery()
    waiting = [delivery(chat=chat) for _ in range(how_many)]
    gone = delivery(deliveries.SENT, chat=chat)
    assert deliveries.forget_chat(chat) == how_many and deliveries.forget_chat(chat) == 0
    assert {deliveries.get(r["id"], someone())["error_code"] for r in waiting} == {deliveries.CHAT_DELETED}
    assert deliveries.get(gone["id"], someone())["state"] == deliveries.SENT
    assert deliveries.get(other["id"], someone())["state"] == deliveries.WAITING


@pytest.mark.parametrize("state,code", [(deliveries.SENT, None), (deliveries.FAILED, "refused")])
def test_each_end_is_in_the_audit_log_by_ids_alone(monkeypatch, state, code):
    written = []

    async def record(event, **fields):
        written.append((event, fields))
    monkeypatch.setattr(deliveries.audit, "arecord", record)
    row = delivery(state, error_code=code)
    asyncio.run(deliveries.noted(row))
    assert written == [("delivery", {"delivery_id": row["id"], "kind": "whatsapp", "user_id": someone(), "project_id": "p",
                                     "conversation_id": "c", "part": "", "attempt": 1, "state": state, "error_code": code})]


@pytest.mark.parametrize("chat,mine", [("c-one", True), ("c-two", True), ("c-one", False)])
def test_a_chats_deliveries_are_listed_to_their_own_user_whole(chat, mine):
    user = wa.person()["id"]
    whole = delivery(user=user, chat=chat)
    deliveries.split(whole, ("1", "2"), NOW)
    delivery(user=user, chat="c-another")
    found = deliveries.listing(user if mine else wa.person()["id"], chat)
    assert [r["id"] for r in found] == ([whole["id"]] if mine else [])


@pytest.mark.parametrize("kind,code,words", [("whatsapp", client.NO_PAYMENT, None), ("none", "never_heard_of", "never_heard_of")])
def test_what_may_not_go_now_says_why_in_words(kind, code, words):
    """NotNow.__init__"""
    held = deliveries.NotNow(kind, code)
    assert (held.status_code, held.code, held.detail) == (409, code, words or deliveries.words(kind)[code])
