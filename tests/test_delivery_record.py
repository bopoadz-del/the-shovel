"""The record of what was sent off the platform: whose it is, that it is kept
alive while it is written, and that nothing old goes out later."""
from __future__ import annotations

import asyncio
import dataclasses
import os

import pytest
from sqlalchemy import update

from app.core import confirm, deliveries, users
from app.core.db import SessionLocal
from app.core.models import Delivery
from tests._fixture_values import PASSWORD

CHATS = ["ws-p-1", "ws-p-2"]


@pytest.fixture
def written(monkeypatch, tmp_path):
    """A user, and how to write a delivery of theirs."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    user = users.create_user(f"d{os.urandom(5).hex()}@example.com", PASSWORD)["id"]

    def write(chat=CHATS[0], **values):
        row = deliveries.start("record_test", os.urandom(8).hex(), user, project_id="p", conversation_id=chat,
                               message_id=None)
        with SessionLocal() as s:
            s.execute(update(Delivery).where(Delivery.id == row["id"]).values(**values or {"part": ""}))
            s.commit()
        return deliveries.get(row["id"], user)

    write.user = user
    return write


@pytest.mark.parametrize("kind", ["one_kind", "another_kind"])
def test_a_kind_of_delivery_is_declared_once(monkeypatch, kind):
    monkeypatch.setattr(deliveries, "_SENDERS", {})
    sender = deliveries.Sender(kind, "f", find=len, remake=max, send=min, words={"a": "b"})
    assert deliveries.register(sender) is sender and deliveries.register(dataclasses.replace(sender)) is not None
    with pytest.raises(ValueError, match=kind):
        deliveries.register(dataclasses.replace(sender, feature="other"))
    assert deliveries._SENDERS == {kind: sender}


@pytest.mark.parametrize("chat", CHATS)
def test_a_users_deliveries_in_a_chat_are_listed_oldest_first(written, chat):
    late = written(chat, created_at="2026-02-02T00:00:00Z")
    early = written(chat, created_at="2026-01-01T00:00:00Z")
    written([c for c in CHATS if c != chat][0])
    assert [r["id"] for r in deliveries.listing(written.user, chat)] == [early["id"], late["id"]]
    assert deliveries.listing("someone-else", chat) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("chat", CHATS)
async def test_a_delivery_beats_while_it_is_written(written, monkeypatch, chat):
    monkeypatch.setattr(deliveries, "BEAT_S", 0.01)
    old = "2026-01-01T00:00:00Z"
    row = written(chat, beat_at=old)

    async def slow():
        for _ in range(300):
            await asyncio.sleep(0.02)
            if deliveries.get(row["id"], written.user)["beat_at"] != old:
                return deliveries.Outcome(deliveries.SENT)
        return deliveries.Outcome(deliveries.FAILED)

    assert (await deliveries.carry_out(row, slow))["state"] == deliveries.SENT


@pytest.mark.parametrize("old", [1, 3])
def test_what_waited_too_long_is_closed_and_never_sent(written, old):
    late = [written(state=deliveries.WAITING, created_at="2026-01-01T00:00:00Z") for _ in range(old)]
    young, sent = written(state=deliveries.WAITING), written(state=deliveries.SENT, created_at="2026-01-01T00:00:00Z")
    assert deliveries.clean_up() == {"too_late": old} and deliveries.clean_up() == {"too_late": 0}
    after = {r["id"]: (r["state"], r["error_code"]) for r in deliveries.listing(written.user, CHATS[0])}
    assert {after[r["id"]] for r in late} == {(deliveries.FAILED, deliveries.TOO_LATE)}
    assert after[young["id"]] == (deliveries.WAITING, None) and after[sent["id"]] == (deliveries.SENT, None)


@pytest.mark.parametrize("name", ["a", "ب"])
def test_a_cards_file_is_removed_and_no_file_is_no_fault(tmp_path, name):
    path = tmp_path / name
    path.write_text("x")
    for _ in range(2):  # the second time it is already gone
        confirm._remove_file(str(path))
        assert not path.exists()
    confirm._remove_file(None)
