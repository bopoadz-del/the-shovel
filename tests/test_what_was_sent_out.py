"""The record of what was sent off the platform (app/core/deliveries.py), with
a sender of the test's own: written before it leaves, never sent twice, and
what became of it only ever moves forward."""
from __future__ import annotations

import asyncio
import dataclasses
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from sqlalchemy import update

from app.core import agent_memory, cleanup, confirm, deliveries, features, users
from app.core.db import SessionLocal
from app.core.models import Delivery
from tests._fixture_values import PASSWORD

NOW = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)
SWITCH = "DELIVERY_TEST_ENABLED"
WAITING, WRITING, SENT, DELIVERED, READ, FAILED, UNKNOWN = (
    deliveries.WAITING, deliveries.WRITING, deliveries.SENT, deliveries.DELIVERED, deliveries.READ,
    deliveries.FAILED, deliveries.UNKNOWN)


def _user():
    return users.create_user(f"d{os.urandom(5).hex()}@example.com", PASSWORD)["id"]


@pytest.fixture
def out(monkeypatch, tmp_path):
    """A kind "test" whose place, check and send are the test's own."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv(SWITCH, "true")
    monkeypatch.setitem(features._FEATURES, "delivery_test", features.Feature("delivery_test", SWITCH))
    held = type("Held", (), {})()
    held.user, held.sent, held.refuse, held.places = _user(), [], None, {}

    async def check(row, auth):
        if held.refuse:
            raise deliveries.NotNow("test", held.refuse)

    async def send(row):
        held.sent.append(row["id"])
        await deliveries.ended(row, SENT)

    monkeypatch.setitem(deliveries._SENDERS, "test", deliveries.Sender(
        "test", "delivery_test", lambda u: held.places.get(u), check, send, {"no_room": "There is no room there."}))

    def row(state=WAITING, user=None, chat="c", kind="test", now=NOW, message="m", **values):
        user = user or held.user
        made = deliveries.add(deliveries.row_of(f"k{os.urandom(5).hex()}", kind, user, project_id="p",
                                                conversation_id=chat, message_id=message, target="t", now=now))
        _set(made, state=state, **values)
        return deliveries.get(made["id"], user)
    held.row = row
    return held


def _set(row, **values):
    with SessionLocal() as s:
        s.execute(update(Delivery).where(Delivery.id == row["id"]).values(**values))
        s.commit()


def _now(row):
    return deliveries.get(row["id"], row["user_id"])


def _ago(**ago):
    return deliveries.utc(datetime.now(timezone.utc) - timedelta(**ago))


@pytest.mark.parametrize("kind", ["one", "two"])
def test_a_kind_is_declared_once(monkeypatch, kind):
    monkeypatch.setattr(deliveries, "_SENDERS", {})
    first = deliveries.Sender(kind, "f", lambda _u: None, None, None, {})
    assert deliveries.register(first) is first and deliveries.register(first) is first
    with pytest.raises(ValueError, match=kind):
        deliveries.register(deliveries.Sender(kind, "another", lambda _u: None, None, None, {}))
    assert deliveries._SENDERS == {kind: first}


@pytest.mark.parametrize("is_on", [True, False])
def test_while_a_block_is_off_none_of_its_places_or_rows_is_shown(out, monkeypatch, is_on):
    place = deliveries.Place("test", "t", "Phone ending 34", "a phone")
    out.places[out.user] = place
    row = out.row(FAILED)
    monkeypatch.setenv(SWITCH, str(is_on).lower())
    assert (deliveries.on("test"), deliveries.any_on(), deliveries.on("fax")) == (is_on, is_on, False)
    assert deliveries.places(out.user) == ([place] if is_on else []) and deliveries.places("nobody") == []
    assert [r["id"] for r in deliveries.listing(out.user, "c")] == ([row["id"]] if is_on else [])
    assert deliveries.shown(row)["again"] is is_on
    pressed = deliveries.again(row["id"], {"user_id": out.user})
    if is_on:
        assert asyncio.run(pressed)["state"] == SENT and out.sent == [row["id"]]
    else:
        with pytest.raises(HTTPException) as no:
            asyncio.run(pressed)
        assert no.value.status_code == 409 and out.sent == [] and _now(row)["state"] == FAILED


@pytest.mark.parametrize("url", ["sqlite:///one", "sqlite:///two"])
def test_the_table_is_made_once_for_a_database(monkeypatch, url):
    made = []
    monkeypatch.setattr(deliveries, "_initialized_for_url", None)
    monkeypatch.setattr(deliveries, "get_database_url", lambda: url)
    monkeypatch.setattr("app.core.users.init_db", lambda: made.append(url))
    deliveries.init_db()
    deliveries.init_db()
    assert made == [url] and deliveries._initialized_for_url == url


@pytest.mark.parametrize("state,held", [(WAITING, False), (WRITING, True)])
def test_a_row_is_written_once_and_only_its_user_reads_it(out, state, held):
    def write():
        return deliveries.add(deliveries.row_of(f"same-{state}-{out.user}", "test", out.user, project_id=None,
                                                conversation_id="c", message_id="m", target="t", state=state, now=NOW))
    row = write()
    assert (row["state"], bool(row["worker"]), row["beat_at"]) == (state, held, deliveries.utc(NOW) if held else None)
    assert write() is None and deliveries.get(row["id"], _user()) is None


@pytest.mark.parametrize("newest", [0, 2])
def test_the_latest_is_the_one_changed_last(out, newest):
    made = [out.row(updated_at=f"2026-03-0{9 if n == newest else n + 1}T00:00:00Z") for n in range(3)]
    assert deliveries.latest(Delivery.user_id == out.user)["id"] == made[newest]["id"]
    assert deliveries.latest(Delivery.user_id == "nobody") is None


@pytest.mark.parametrize("processes", [2, 4])
def test_one_process_takes_a_row(out, processes):
    row = out.row()
    with ThreadPoolExecutor(processes) as pool:
        took = list(pool.map(lambda _n: deliveries.take(dict(row), NOW), range(processes)))
    assert took.count(True) == 1 and _now(row)["state"] == WRITING
    assert deliveries.change(row, state=SENT) is False  # as it was read, it is no more


@pytest.mark.parametrize("names", [("1", "2"), tuple(str(n) for n in range(1, 13))])
def test_the_parts_are_written_once_and_read_in_order(out, names):
    whole = out.row(WRITING)
    first = deliveries.split(whole, names, NOW)
    assert [p["part"] for p in first] == list(names) and deliveries.split(whole, names, NOW) == first
    again = deliveries.split(whole, ("a",), NOW, instead_of=first)
    assert [p["part"] for p in again] == ["a"]
    assert [r["id"] for r in deliveries.listing(out.user, "c")] == [whole["id"]]


@pytest.mark.parametrize("ends,shown", [
    ((READ, READ), READ), ((READ, SENT), SENT), ((DELIVERED, UNKNOWN), UNKNOWN), ((UNKNOWN, FAILED), FAILED)])
def test_the_whole_shows_the_weakest_of_its_parts_once_all_are_settled(out, ends, shown):
    whole = out.row(WRITING)
    one, two = deliveries.split(whole, ("1", "2"), NOW)
    for part, state in ((one, ends[0]), (two, ends[1])):
        assert _now(whole)["state"] == WRITING
        assert deliveries.take(part, NOW)
        assert asyncio.run(deliveries.ended(part, state, "no_room" if state == FAILED else None))
    now = _now(whole)
    assert (now["state"], sum(now["counts"].values())) == (shown, 2)
    assert deliveries.reason(now) == ("There is no room there." if shown == FAILED else None)


@pytest.mark.parametrize("reports,ends", [
    ((SENT, DELIVERED, READ), READ), ((READ, SENT, DELIVERED), READ), ((DELIVERED, FAILED), DELIVERED),
    ((FAILED, SENT), FAILED), ((SENT, FAILED), FAILED)])
def test_reports_in_any_order_only_move_forward(out, reports, ends):
    row = out.row(WRITING)
    took = [deliveries.report(row["id"], 1, state, "outside-1") for state in reports]
    assert _now(row)["state"] == ends and _now(row)["outside_id"] == "outside-1" and took[0] is True


@pytest.mark.parametrize("attempt,state,counts", [(1, READ, True), (1, FAILED, False), (2, FAILED, True), (3, READ, False)])
def test_a_report_on_an_earlier_try_counts_only_when_it_arrived(out, attempt, state, counts):
    row = out.row(WRITING, attempt=2)
    assert deliveries.report(row["id"], attempt, state) is counts
    assert _now(row)["state"] == (state if counts else WRITING)


@pytest.mark.parametrize("state", [SENT, FAILED])
def test_a_later_report_on_a_part_moves_the_whole(out, state):
    whole = out.row(WRITING)
    (part,) = deliveries.split(whole, ("1",), NOW)
    deliveries.take(part, NOW)
    asyncio.run(deliveries.ended(part, SENT))
    assert deliveries.report(part["id"], 1, state if state == FAILED else READ, None, "refused" if state == FAILED else None)
    assert _now(whole)["state"] == (FAILED if state == FAILED else READ)


@pytest.mark.parametrize("sent", [0, 1])
def test_one_that_breaks_off_fails_what_has_not_left(out, sent):
    whole = out.row(WRITING)
    parts = deliveries.split(whole, ("1", "2"), NOW) if sent else []
    if sent:
        assert deliveries.take(parts[0], NOW) and deliveries.report(parts[0]["id"], 1, SENT)
    asyncio.run(deliveries.break_off(whole, "no_room"))
    assert (_now(whole)["state"], _now(whole)["error_code"]) == (FAILED, "no_room")
    assert [p["state"] for p in deliveries.parts(whole)] == ([SENT, FAILED] if sent else [])


@pytest.mark.parametrize("held", [True, False])
def test_only_the_process_that_holds_it_says_how_it_ended(out, monkeypatch, held):
    written = []

    async def record(event, **fields):
        written.append((event, fields["state"], fields["delivery_id"]))
    monkeypatch.setattr(deliveries.audit, "arecord", record)
    row = out.row()
    deliveries.take(row, NOW)
    if not held:
        _set(row, worker="another")
    assert asyncio.run(deliveries.ended(row, SENT)) is held
    assert written == ([("delivery", SENT, row["id"])] if held else [])


@pytest.mark.parametrize("state,code", [(SENT, None), (FAILED, "refused")])
def test_each_end_is_in_the_audit_log_by_ids_alone(out, monkeypatch, state, code):
    written = []

    async def record(event, **fields):
        written.append((event, fields))
    monkeypatch.setattr(deliveries.audit, "arecord", record)
    row = out.row(state, error_code=code)
    asyncio.run(deliveries.noted(row))
    assert written == [("delivery", {"delivery_id": row["id"], "kind": "test", "user_id": out.user, "project_id": "p",
                                     "conversation_id": "c", "part": "", "attempt": 1, "state": state, "error_code": code})]


@pytest.mark.parametrize("silent_s,seen", [(170, False), (190, True)])
def test_what_is_to_be_sent_is_what_waits_and_what_a_dead_process_left(out, silent_s, seen):
    beat = deliveries.utc(NOW - timedelta(seconds=silent_s))
    waiting = out.row()
    left, over, bare = (out.row(WRITING, worker="w", beat_at=beat) for _ in range(3))
    deliveries.split(left, ("1", "2"), NOW)
    for part in deliveries.split(over, ("1", "2"), NOW):
        _set(part, state=SENT)
    out.row(kind="another")
    found = {r["id"] for r in deliveries.to_send("test", NOW) if r["user_id"] == out.user}
    assert found == ({waiting["id"], left["id"], bare["id"]} if seen else {waiting["id"]})


@pytest.mark.parametrize("bad", [FAILED, UNKNOWN])
def test_a_second_try_takes_only_the_parts_that_did_not_arrive_and_once(out, bad):
    whole = out.row(bad, worker="w")
    good, lost = deliveries.split(whole, ("1", "2"), NOW)
    _set(good, state=READ)
    _set(lost, state=bad, error_code="refused")
    row = _now(whole)
    assert deliveries._take_again(row) and not deliveries._take_again({**row, "state": bad, "attempt": 1})
    assert (row["state"], row["attempt"]) == (WRITING, 2)
    assert [(p["state"], p["attempt"], p["error_code"]) for p in deliveries.parts(row)] == [(READ, 1, None), (WAITING, 2, None)]


@pytest.mark.parametrize("why,status", [("gone", 404), ("sent", 409), ("no_answer", 409), ("refused", 409), ("pressed", 409)])
def test_what_may_not_be_sent_again_is_not(out, monkeypatch, why, status):
    row = out.row(SENT if why == "sent" else FAILED, message=None if why == "no_answer" else "m")
    if why == "refused":
        out.refuse = "no_room"
    if why == "pressed":
        monkeypatch.setattr(deliveries, "_take_again", lambda _r: False)
    with pytest.raises(HTTPException) as no:
        asyncio.run(deliveries.again(row["id"], {"user_id": _user() if why == "gone" else out.user}))
    assert no.value.status_code == status and out.sent == []
    assert (no.value.detail == "There is no room there.") is (why == "refused")


@pytest.mark.parametrize("kind,code,said", [("test", "no_room", "There is no room there."), ("test", "odd", "odd"),
                                            ("none", "too_late", "It waited too long and was not sent.")])
def test_what_may_not_go_now_says_why_in_words(out, kind, code, said):
    """NotNow.__init__"""
    held = deliveries.NotNow(kind, code)
    assert (held.status_code, held.code, held.detail) == (409, code, said)


@pytest.mark.parametrize("how_many", [1, 3])
def test_a_deleted_chat_takes_back_what_has_not_left(out, how_many):
    chat = agent_memory.new_workspace_chat_id("p")
    agent_memory.get_or_create_conversation(chat, "a", owner_id=out.user)
    waiting = [out.row(chat=chat) for _ in range(how_many)]
    gone, other = out.row(SENT, chat=chat), out.row(chat="another")
    agent_memory.delete_conversation(chat)
    assert {_now(r)["error_code"] for r in waiting} == {"chat_deleted"} and deliveries.forget_chat(chat) == 0
    assert (_now(gone)["state"], _now(other)["state"]) == (SENT, WAITING)


@pytest.mark.parametrize("names", [("1",), ("1", "2")])
def test_a_deleted_chat_takes_back_an_answer_whose_parts_are_not_written(out, names):
    """deliveries.forget_chat, deliveries.split"""
    chat = agent_memory.new_workspace_chat_id("p")
    agent_memory.get_or_create_conversation(chat, "a", owner_id=out.user)
    early = datetime.now(timezone.utc) - timedelta(minutes=5)
    held, silent, going = (out.row(chat=chat) for _ in range(3))
    alone = out.row(WRITING, chat=chat, message_id=None)  # one message by itself: it may have left
    assert deliveries.take(held) and deliveries.take(silent, early) and deliveries.take(going)
    sent, *_ = deliveries.split(going, ("1", "2"))
    assert deliveries.take(sent)
    agent_memory.delete_conversation(chat)
    assert [_now(r)["error_code"] for r in (held, silent)] == ["chat_deleted"] * 2
    assert deliveries.split(held, names) == [] and deliveries.split(silent, names) == []
    assert not {held["id"], silent["id"], going["id"]} & {r["id"] for r in deliveries.to_send(held["kind"], datetime.now(timezone.utc))}
    assert [p["state"] for p in deliveries.parts(going)] == [WRITING, FAILED]
    assert (_now(alone)["state"], _now(going)["state"]) == (WRITING, WRITING)


@pytest.mark.parametrize("names", [("1",), ("1", "2")])
def test_only_who_holds_a_delivery_writes_its_parts(out, names):
    row = out.row()
    late = dict(row)
    assert deliveries.take(late, datetime.now(timezone.utc) - timedelta(minutes=5))
    row = _now(row)
    assert deliveries.take(row)  # its process went silent and another took it
    assert deliveries.split(late, names) == []
    assert [p["part"] for p in deliveries.split(row, names)] == list(names)


def _race(*steps):
    """Each step in a thread of its own, all let go at the same moment."""
    with ThreadPoolExecutor(len(steps)) as pool:
        gate = threading.Barrier(len(steps))
        for done in [pool.submit(lambda step=step: (gate.wait(), step())) for step in steps]:
            done.result()


@pytest.mark.parametrize("first", ["waits", "held by a process that went silent"])
@pytest.mark.parametrize("step", ["taken", "taken and split"])
def test_an_answer_taken_while_its_chat_is_deleted_does_not_leave(out, step, first):
    """Another process takes it, or takes it over, at the moment its chat goes:
    whichever of the two is first, nothing of it waits afterwards and no part
    is written later."""
    for round_ in range(25):
        chat = f"gone{round_}"
        row = out.row(chat=chat)
        if "held" in first:
            assert deliveries.take(row, NOW - timedelta(minutes=5))
        other = dict(row)

        def taken():
            if deliveries.take(other) and "split" in step:
                deliveries.split(other, ("1", "2"))
        _race(taken, lambda: deliveries.forget_chat(chat))
        assert _now(row)["state"] == FAILED and _now(row)["error_code"] == "chat_deleted"
        assert {p["error_code"] for p in deliveries.parts(row)} <= {"chat_deleted"}
        before = deliveries.parts(row)
        assert deliveries.split(other, ("1", "2")) == before  # whoever has it writes nothing now
        assert deliveries.rows(Delivery.conversation_id == chat, Delivery.state == WAITING) == []
        assert not [r for r in deliveries.to_send("test", datetime.now(timezone.utc)) if r["conversation_id"] == chat]


@pytest.mark.parametrize("holder", ["the first process", "one that took it over"])
@pytest.mark.parametrize("call", ["clear", "delete"])
def test_a_cleared_or_deleted_chat_takes_back_an_answer_whoever_holds_it(out, holder, call):
    chat = _chat(out)
    row = out.row(chat=chat)
    assert deliveries.take(row, NOW - timedelta(minutes=5))
    if "over" in holder:
        assert deliveries.take(row)  # the first went silent
    getattr(agent_memory, f"{call}_conversation")(chat)
    assert (_now(row)["state"], _now(row)["error_code"]) == (FAILED, "chat_deleted")
    assert deliveries.split(row, ("1",)) == [] and deliveries.to_send("test", datetime.now(timezone.utc)) == []


@pytest.mark.parametrize("call", ["clear", "delete"])
@pytest.mark.parametrize("message", ["m", None])
@pytest.mark.parametrize("state", [WAITING, WRITING, FAILED, UNKNOWN, SENT])
def test_no_row_a_chat_had_when_it_went_is_taken_however_it_is_read(out, call, message, state):
    """Read before the chat went or after it, an answer's row or a message of
    the service itself, whatever became of it: the mark is on the row."""
    chat, another = _chat(out), _chat(out)
    row, elsewhere = out.row(state, chat=chat, message=message), out.row(state, chat=another, message=message)
    getattr(agent_memory, f"{call}_conversation")(chat)
    after = _now(row)
    assert after["gone_at"] and not _now(elsewhere)["gone_at"]
    assert not deliveries.take(dict(row)) and not deliveries.take(dict(after)) and deliveries.split(after, ("1",)) == []
    assert (_now(row)["state"], _now(row)["error_code"]) == (after["state"], after["error_code"])  # and nothing of it changed
    assert deliveries.take(elsewhere) and [p["part"] for p in deliveries.split(elsewhere, ("1",))] == ["1"]


@pytest.mark.parametrize("call", ["clear", "delete"])
def test_a_chat_that_was_cleared_goes_on_with_what_is_agreed_after_that(out, call):
    """A row written after the chat went is a later answer's: it is not marked."""
    chat = _chat(out)
    before = out.row(chat=chat)
    getattr(agent_memory, f"{call}_conversation")(chat)
    later = out.row(chat=chat)
    assert not deliveries.take(_now(before)) and deliveries.take(later) and not _now(later)["gone_at"]
    assert [r["id"] for r in deliveries.to_send("test", datetime.now(timezone.utc) + timedelta(hours=1))] == [later["id"]]


def _chat(out):
    chat = agent_memory.new_workspace_chat_id("p")
    agent_memory.get_or_create_conversation(chat, "a", owner_id=out.user)
    return chat


@pytest.mark.parametrize("holder", ["the first process", "one that took it over"])
@pytest.mark.parametrize("call", ["clear", "delete"])
def test_a_part_on_its_way_when_the_chat_goes_is_the_last_of_that_answer(out, holder, call):
    """The process that holds the answer may not put a new part in the place
    of one that was taken back."""
    chat = _chat(out)
    whole = out.row(chat=chat)
    assert deliveries.take(whole)
    one, two = deliveries.split(whole, ("1", "2"))
    assert deliveries.take(one)  # on its way
    if "over" in holder:
        _set(whole, beat_at=_ago(minutes=5))
        whole = _now(whole)
        assert deliveries.take(whole)
    late = {**whole, "beat_at": _ago(minutes=5)}  # as another process read it, to take it over
    _set(whole, beat_at=late["beat_at"])
    getattr(agent_memory, f"{call}_conversation")(chat)
    # However and whenever each row is read: before the chat went, or after it.
    for read in (late, _now(whole), dict(one), _now(one), dict(two), _now(two)):
        assert not deliveries.take(read)
    assert [p["part"] for p in deliveries.split(whole, ("a",), instead_of=[two])] == ["1", "2"]
    for read in (late, _now(whole)):
        assert [p["part"] for p in deliveries.split(read, ("b",))] == ["1", "2"]
    assert deliveries.rows(Delivery.conversation_id == chat, Delivery.state == WAITING) == []
    assert (_now(one)["state"], _now(two)["state"], _now(two)["error_code"]) == (WRITING, FAILED, "chat_deleted")
    assert deliveries.report(one["id"], 1, SENT) and (_now(whole)["state"], _now(whole)["error_code"]) == (FAILED, "chat_deleted")
    assert deliveries.to_send("test", datetime.now(timezone.utc) + timedelta(hours=1)) == []


@pytest.mark.parametrize("state", [FAILED, UNKNOWN])
@pytest.mark.parametrize("call", ["clear", "delete"])
def test_what_did_not_arrive_is_not_sent_again_once_its_chat_is_gone(out, state, call):
    chat = _chat(out)
    row = out.row(state, chat=chat)
    assert deliveries.shown(row)["again"]
    getattr(agent_memory, f"{call}_conversation")(chat)
    assert not deliveries.shown(_now(row))["again"]
    with pytest.raises(HTTPException) as no:
        asyncio.run(deliveries.again(row["id"], {"user_id": out.user}))
    assert (no.value.status_code, no.value.detail, out.sent) == (409, "Prepare it again.", [])


@pytest.mark.parametrize("state", [FAILED, UNKNOWN])
@pytest.mark.parametrize("call", ["clear", "delete"])
def test_a_chat_that_goes_while_one_is_pressed_again_sends_nothing(out, monkeypatch, state, call):
    """Between the sender's check and the take."""
    chat = _chat(out)
    row = out.row(state, chat=chat)

    async def meanwhile(_row, _auth):
        getattr(agent_memory, f"{call}_conversation")(chat)
    monkeypatch.setitem(deliveries._SENDERS, "test", dataclasses.replace(deliveries._SENDERS["test"], check=meanwhile))
    with pytest.raises(HTTPException) as no:
        asyncio.run(deliveries.again(row["id"], {"user_id": out.user}))
    assert (no.value.status_code, no.value.detail, out.sent) == (409, "Prepare it again.", [])
    assert (_now(row)["state"], _now(row)["attempt"]) == (state, 1)


@pytest.mark.parametrize("last", [SENT, DELIVERED])
def test_reports_that_come_at_the_same_moment_never_take_the_whole_back(out, last):
    """The whole is what the user is shown: it ends where its part does, also
    where the database holds nothing for a read."""
    for _ in range(25):
        whole = out.row()
        assert deliveries.take(whole)
        (part,) = deliveries.split(whole, ("1",))
        assert deliveries.take(part)
        _race(lambda: deliveries.report(part["id"], 1, last), lambda: deliveries.report(part["id"], 1, READ))
        assert _now(part)["state"] == READ and _now(whole)["state"] == READ


@pytest.mark.parametrize("fails", ["confirm", "deliveries"])
def test_a_fault_in_one_keeps_nothing_waiting_in_the_other(out, monkeypatch, fails):
    """agent_memory._clear_chat_scratch"""
    chat, asked = agent_memory.new_workspace_chat_id("p"), []
    agent_memory.get_or_create_conversation(chat, "a", owner_id=out.user)

    def broken(_chat):
        raise RuntimeError("the database is away")
    for name, module in (("confirm", confirm), ("deliveries", deliveries)):
        monkeypatch.setattr(module, "forget_chat", broken if name == fails else lambda c, n=name: asked.append((n, c)))
    assert agent_memory.delete_conversation(chat)
    assert asked == [("deliveries" if fails == "confirm" else "confirm", chat)]


@pytest.mark.parametrize("hours", [5, 7])
@pytest.mark.parametrize("parted", [False, True])
def test_the_clean_up_closes_what_waited_too_long(out, hours, parted):
    """deliveries.clean_up: parts written late are as old as what they are parts of"""
    at, late = _ago(hours=hours), hours == 7
    waiting = out.row(created_at=at)
    held = out.row(WRITING, created_at=at, beat_at=at)
    going = out.row(WRITING, created_at=at, beat_at=at)
    assert deliveries.take(deliveries.split(going, ("1",))[0])  # on its way: its report decides
    if parted:
        for row in (waiting, held):
            deliveries.split(row, ("1", "2"))
    assert cleanup.run()["deliveries"]["too_late"] >= 2 * late
    of = [p for r in (waiting, held) for p in deliveries.parts(r)]
    assert {p["error_code"] for p in of} == ({"too_late" if late else None} if parted else set())
    assert [_now(r)["error_code"] for r in (waiting, held)] == ["too_late" if late else None] * 2
    assert _now(going)["state"] == WRITING


@pytest.mark.parametrize("minutes,ends", [(9, WRITING), (11, UNKNOWN)])
def test_with_no_report_in_time_it_is_not_known(out, minutes, ends):
    whole = out.row(WRITING, beat_at=_ago(minutes=minutes))
    (part,) = deliveries.split(whole, ("1",))
    _set(part, state=WRITING, beat_at=_ago(minutes=minutes))
    deliveries.give_up_waiting()
    assert (_now(part)["state"], _now(whole)["state"]) == (ends, ends)
    over = out.row(WRITING, beat_at=_ago(minutes=5))
    _set(deliveries.split(over, ("1",))[0], state=READ)
    deliveries.give_up_waiting()
    assert _now(over)["state"] == READ  # its process died after the last report


@pytest.mark.parametrize("came", [DELIVERED, READ])
def test_a_senders_late_word_does_not_take_back_a_report(out, came):
    """deliveries.change"""
    row = out.row(WRITING, worker="w")
    assert deliveries.report(row["id"], row["attempt"], came)
    assert not asyncio.run(deliveries.ended(row, SENT)) and _now(row)["state"] == came


@pytest.mark.parametrize("came", [DELIVERED, READ])
def test_one_that_arrived_after_all_is_not_sent_again(out, came):
    """deliveries.report"""
    row = out.row(WAITING, attempt=2)
    assert deliveries.report(row["id"], 1, came) and _now(row)["state"] == came
    assert not deliveries.take(row)
