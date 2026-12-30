"""The confirm step itself, with a kind of its own: nothing happens before the
press, a press happens once, and an over card holds nothing."""
from __future__ import annotations

import asyncio
import os
from dataclasses import replace

import pytest
from fastapi import HTTPException
from sqlalchemy import update

from app.core import byte_store, cleanup, confirm, features, file_crypto, users
from app.core.db import SessionLocal
from app.core.models import Confirmation, Message
from tests._db_watch import RecordedSession, statements
from tests._fixture_values import PASSWORD

SWITCH = "CONFIRM_TEST_ENABLED"
PAYLOADS = [({"n": 1}, {"title": "one"}), ({"n": 2, "to": "ب"}, {"title": "اثنان"})]


@pytest.fixture
def step(monkeypatch, tmp_path):
    """A kind whose ``do`` is the test's own, and a user."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DOCUMENT_STORE_ROOT", raising=False)
    monkeypatch.setenv(SWITCH, "true")
    monkeypatch.setitem(features._FEATURES, "confirm_test", features.Feature("confirm_test", SWITCH))
    held = type("Held", (), {})()
    held.did, held.check, held.do = [], lambda _p, _a: None, None

    async def do(row, auth):
        held.did.append(row["payload"])
        return await held.do(row, auth) if held.do else {"result": {"ok": row["payload"]}, "counts": {"n": 1}}

    monkeypatch.setitem(confirm._KINDS, "test", confirm.Kind(
        "test", "confirm_test", lambda p, a: held.check(p, a), do))
    held.user = users.create_user(f"c{os.urandom(5).hex()}@example.com", PASSWORD)["id"]
    held.auth = {"user_id": held.user}
    held.propose = lambda payload=None, card=None, data=b"file", chat="ws-p-1": confirm.propose(
        "test", held.user, "p", chat, payload or {"n": 1}, card or {"title": "one"}, data)
    return held


def _set(row, **values):
    with SessionLocal() as s:
        s.execute(update(Confirmation).where(Confirmation.id == row["id"]).values(**values))
        s.commit()


def _empty(row, user):
    now = confirm.get(row["id"], user)
    return (now["payload"], now["card"], now["file"]) == (None, None, None) and not os.path.exists(row["file"])


@pytest.mark.asyncio
@pytest.mark.parametrize("payload,card", PAYLOADS)
async def test_the_press_does_what_was_shown_once(step, payload, card):
    row = step.propose(payload, card)
    assert step.did == [] and file_crypto.read_document(row["file"]) == b"file"
    shown = confirm.shown(row)
    assert shown["card"] == card and shown["version"] == confirm.version_of(payload, card)
    assert not {"payload", "file", "worker", "user_id"} & set(shown)
    ends = await asyncio.gather(*(confirm.confirm(row["id"], row["version"], step.auth) for _ in range(4)),
                                return_exceptions=True)
    assert step.did == [payload]
    assert sorted(getattr(e, "status_code", 200) for e in ends) == [200, 409, 409, 409]
    done = confirm.shown(confirm.get(row["id"], step.user))
    assert (done["state"], done["result"], done["counts"]) == ("done", {"ok": payload}, {"n": 1})
    assert _empty(row, step.user)


@pytest.mark.parametrize("changed", ["payload", "card"])
def test_the_version_covers_the_payload_and_the_card(changed):
    (payload, card), (payload2, card2) = PAYLOADS[:2]
    other = (payload2, card) if changed == "payload" else (payload, card2)
    assert confirm.version_of(payload, card) == confirm.version_of(dict(payload), dict(card))
    assert confirm.version_of(*other) != confirm.version_of(payload, card)


@pytest.mark.asyncio
@pytest.mark.parametrize("why,status", [("version", 409), ("owner", 404), ("expired", 409), ("off", 409), ("check", 403),
                                        ("awaited check", 403)])
async def test_a_press_that_may_not_happen_does_nothing_and_leaves_the_card(step, monkeypatch, why, status):
    row = step.propose()
    version, auth = row["version"], step.auth
    if why == "version":
        version = "x"
    elif why == "owner":
        auth = {"user_id": "someone-else"}
    elif why == "expired":
        _set(row, expires_at="2020-01-01T00:00:00Z")
    elif why == "off":
        monkeypatch.setenv(SWITCH, "false")
    else:
        def refuse(_p, _a):
            raise HTTPException(403, "no")
        step.check = refuse
        if why == "awaited check":
            async def refuse_later(p, a):
                refuse(p, a)
            monkeypatch.setitem(confirm._KINDS, "test", replace(confirm._KINDS["test"], check=refuse_later))
    with pytest.raises(HTTPException) as stop:
        await confirm.confirm(row["id"], version, auth)
    assert stop.value.status_code == status and step.did == []
    assert confirm.get(row["id"], step.user)["state"] == "waiting"


@pytest.mark.asyncio
@pytest.mark.parametrize("fault,said", [
    (confirm.NotDone("Your Drive is full."), "Your Drive is full."), (HTTPException(404, "Gone."), "Gone."),
    (RuntimeError("secret inner words"), None)])
async def test_a_fault_ends_the_card_in_words_for_the_user(step, fault, said):
    async def do(_row, _auth):
        raise fault
    step.do = do
    row = step.propose()
    after = confirm.shown(await confirm.confirm(row["id"], row["version"], step.auth))
    assert after["state"] == "failed" and _empty(row, step.user)
    assert after["result"]["reason"] == said if said else "secret" not in after["result"]["reason"]


@pytest.mark.asyncio
@pytest.mark.parametrize("beats", [True, False])
async def test_slow_work_is_shown_as_working_while_it_beats_and_unknown_once_silent(step, monkeypatch, beats):
    monkeypatch.setattr(confirm, "PRESS_WAIT_S", 0.05)
    monkeypatch.setattr(confirm, "BEAT_S", 0.02 if beats else 60)
    go = asyncio.Event()

    async def do(_row, _auth):
        await go.wait()
        return {}
    step.do = do
    row = step.propose()
    assert (await confirm.confirm(row["id"], row["version"], step.auth))["state"] == "working"
    _set(row, beat_at="2020-01-01T00:00:00Z")
    await asyncio.sleep(0.3)
    assert confirm.listing(step.user, "ws-p-1")[0]["state"] == ("working" if beats else "unknown")
    go.set()
    await asyncio.gather(*confirm._running)
    assert confirm.get(row["id"], step.user)["state"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("other", ["another-process", ""])
async def test_work_that_lost_its_card_does_not_end_it(step, other):
    async def do(row, _auth):
        _set(row, worker=other)
        return {"result": {"ok": 1}}
    step.do = do
    row = step.propose()
    await confirm.confirm(row["id"], row["version"], step.auth)
    assert confirm.get(row["id"], step.user)["state"] == "working"


@pytest.mark.parametrize("how", ["cancel", "chat"])
def test_a_card_taken_back_holds_nothing(step, how):
    mine, other = step.propose(), step.propose(chat="ws-p-2")
    if how == "cancel":
        assert not confirm.cancel(mine["id"], "someone-else") and confirm.cancel(mine["id"], step.user)
        assert not confirm.cancel(mine["id"], step.user)
    else:
        assert confirm.forget_chat("ws-p-1") == 1 and confirm.forget_chat("ws-p-1") == 0
    assert _empty(mine, step.user) and confirm.listing(step.user, "ws-p-1") == []
    assert os.path.exists(other["file"]) and len(confirm.listing(step.user, "ws-p-2")) == 1


@pytest.mark.parametrize("switch", ["true", "false"])
def test_the_clean_up_closes_what_is_over_and_nothing_else(step, monkeypatch, switch):
    old, stuck, fresh = step.propose(), step.propose(), step.propose()
    _set(old, expires_at="2020-01-01T00:00:00Z")
    _set(stuck, state="working", worker="w", expires_at="2020-01-01T00:00:00Z")
    orphan, young = byte_store.allocate_path("confirmation-orphan"), byte_store.allocate_path("confirmation-young")
    for path in (orphan, young):
        byte_store.write_bytes(path, b"x")
    os.utime(orphan, (0, 0))
    monkeypatch.setenv(SWITCH, switch)
    assert confirm.clean_up() == {"expired": 1, "lost": 1, "files": 1}
    assert confirm.clean_up() == {"expired": 0, "lost": 0, "files": 0}
    assert _empty(old, step.user) and _empty(stuck, step.user)
    assert "not known" in confirm.get(stuck["id"], step.user)["result"]["reason"]
    assert confirm.get(fresh["id"], step.user)["state"] == "waiting" and os.path.exists(fresh["file"])
    assert not os.path.exists(orphan) and os.path.exists(young)


@pytest.mark.parametrize("most", [2, 3])
def test_only_so_many_wait_at_once_and_a_refused_one_leaves_no_file(step, monkeypatch, most):
    monkeypatch.setattr(confirm, "MAX_WAITING", most)
    rows = [step.propose() for _ in range(most)]
    before = set(os.listdir(byte_store.store_root()))
    with pytest.raises(HTTPException) as stop:
        step.propose()
    assert stop.value.status_code == 409 and set(os.listdir(byte_store.store_root())) == before
    _set(rows[0], expires_at="2020-01-01T00:00:00Z")
    assert step.propose()["state"] == "waiting"


@pytest.mark.parametrize("who,status", [("", 403), ("system", 403)])
def test_nobody_but_a_signed_in_user_gets_a_card(step, monkeypatch, who, status):
    from app.core.users import SYSTEM_USER_ID

    with pytest.raises(HTTPException) as stop:
        confirm.propose("test", SYSTEM_USER_ID if who else "", None, None, {}, {})
    assert stop.value.status_code == status
    monkeypatch.setenv(SWITCH, "false")
    with pytest.raises(HTTPException) as stop:
        step.propose()
    assert stop.value.status_code == 404


def test_a_kind_is_declared_once(step):
    kind = confirm._KINDS["test"]
    assert confirm.register(kind) is kind
    for other in (confirm.Kind("test", "x", kind.check, kind.do), confirm.Kind("test", "confirm_test", print, kind.do)):
        with pytest.raises(ValueError):
            confirm.register(other)


@pytest.mark.parametrize("before,after", [(0, 1), (2, 2), (1, 0)])
def test_a_card_stands_under_the_first_answer_stored_after_it(step, before, after):
    from app.core import agent_memory

    agent_memory.get_or_create_conversation("ws-p-1", "a", owner_id=step.user)
    row = step.propose()
    said = [agent_memory.append_message("ws-p-1", "assistant", f"answer {n}")["id"] for n in range(before + after)]
    agent_memory.append_message("ws-p-1", "user", "a question")
    with SessionLocal() as s:
        for n, mid in enumerate(said):
            s.execute(update(Message).where(Message.id == mid).values(
                created_at=f"20{'20' if n < before else '90'}-01-01T00:00:0{n}.5+00:00"))
        s.commit()
    assert confirm.listing(step.user, "ws-p-1")[0]["message_id"] == (said[before] if after else None)
    assert [mid for mid, _at in agent_memory.answers_from("ws-p-1", "2050")] == said[before:]
    assert confirm.get(row["id"], step.user)["state"] == "waiting"


@pytest.mark.asyncio
@pytest.mark.parametrize("passes", [2, 4])
async def test_clean_ups_at_the_same_time_do_each_thing_once(step, passes):
    from concurrent.futures import ThreadPoolExecutor

    rows = [step.propose() for _ in range(4)]
    for n, row in enumerate(rows):
        _set(row, expires_at="2020-01-01T00:00:00Z", **({"state": "working", "worker": "w"} if n % 2 else {}))
    orphans = [byte_store.allocate_path(f"confirmation-gone{n}") for n in range(5)]
    for path in orphans:
        byte_store.write_bytes(path, b"x")
        os.utime(path, (0, 0))
    with ThreadPoolExecutor(passes) as pool:
        done = list(pool.map(lambda _n: confirm.clean_up(), range(passes)))
    assert {k: sum(d[k] for d in done) for k in done[0]} == {"expired": 2, "lost": 2, "files": 5}
    assert all(_empty(row, step.user) for row in rows)


@pytest.mark.parametrize("silent_for,state,taken", [(179, "working", 0), (181, "unknown", 1), (4000, "unknown", 1)])
def test_silence_is_measured_by_the_clock_given(step, silent_for, state, taken):
    from datetime import datetime, timedelta, timezone

    then = datetime(2031, 5, 1, 9, 0, tzinfo=timezone.utc)
    row = step.propose()
    _set(row, state="working", worker="w", beat_at=confirm.utc(then), expires_at=confirm.utc(then))
    now = then + timedelta(seconds=silent_for)
    assert confirm.listing(step.user, "ws-p-1", now)[0]["state"] == state
    assert confirm.clean_up(now)["lost"] == taken


@pytest.mark.parametrize("fault", [RuntimeError("one"), OSError("two")])
def test_a_fault_in_one_part_of_the_clean_up_does_not_stop_the_next(monkeypatch, fault):
    def broken():
        raise fault
    monkeypatch.setattr(cleanup, "_PARTS", [("a", broken), ("b", lambda: 3)])
    assert cleanup.run() == {"a": None, "b": 3}


@pytest.mark.asyncio
@pytest.mark.parametrize("how,state", [("press", "done"), ("cancel", "cancelled")])
async def test_a_card_with_no_file_ends_the_same_way(step, how, state):
    row = step.propose(data=None)
    assert row["file"] is None
    if how == "press":
        await confirm.confirm(row["id"], row["version"], step.auth)
    else:
        assert confirm.cancel(row["id"], step.user)
    over = confirm.get(row["id"], step.user)
    assert (over["state"], over["payload"], over["card"]) == (state, None, None)


@pytest.mark.parametrize("dialect,locks", [("postgresql", ["confirmations:u-1:test"]), ("sqlite", [])])
def test_two_proposals_of_one_user_wait_for_each_other(dialect, locks):
    asked = RecordedSession(dialect)
    confirm._one_proposal_at_a_time(asked, "u-1", "test")
    assert asked.locks == locks


@pytest.mark.parametrize("times", [1, 3])
def test_the_table_is_looked_for_once(step, times):
    confirm.init_db()
    with statements() as run:
        for _ in range(times):
            confirm.init_db()
    assert run == []


@pytest.mark.parametrize("fault", [None, RuntimeError("one bad pass")])
def test_a_server_that_starts_cleans_up_and_a_fault_does_not_stop_it(monkeypatch, fault):
    """app/main.py's hourly pass (``_plaintext_sweep_loop``) runs it from the start."""
    import threading

    from fastapi.testclient import TestClient

    from app.main import app

    passed = threading.Barrier(2)

    def run():
        passed.wait(20)
        if fault:
            raise fault
    monkeypatch.setattr(cleanup, "run", run)
    with TestClient(app) as web:
        passed.wait(20)
        assert web.get("/livez").status_code == 200
