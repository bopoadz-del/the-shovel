"""One record of what was sent off the platform for a user.

A row is written BEFORE the request leaves, so nothing goes out unrecorded. It
holds ids, counts and a state, never contents. A reply that was lost is
``unknown``: it is never sent again blindly. Each kind (``Sender``) knows how
to ask the other side whether it arrived.

``waiting`` is agreed and not started; a press on a card starts at
``writing``. One conditional update decides who sends, and only the process
that holds the row (``worker`` and ``attempt``) may end it.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional

from fastapi import HTTPException
from sqlalchemy import select, update

from app.core import audit, features
from app.core.confirm import BEAT_S, PRESS_WAIT_S, SILENT_S, utc
from app.core.db import SessionLocal, engine, get_database_url
from app.core.models import Delivery
from app.core.offload import off_loop

logger = logging.getLogger(__name__)

WAITING, WRITING, SENT, DELIVERED, READ, FAILED, UNKNOWN = (
    "waiting", "writing", "sent", "delivered", "read", "failed", "unknown")
#: A waiting row older than this is closed, never sent: nothing old goes out
#: when a block is turned on again.
TOO_LATE_S = 6 * 3600.0
TOO_LATE, CHAT_DELETED, NOT_KNOWN = "too_late", "chat_deleted", "not_known"
_WORDS = {NOT_KNOWN: "It is not known whether this arrived.",
          TOO_LATE: "It waited too long and was not sent.",
          CHAT_DELETED: "The chat was deleted before it was sent."}

_initialized_for_url: Optional[str] = None
_running: set = set()


@dataclass(frozen=True)
class Outcome:
    """How one attempt ended."""
    state: str
    outside_id: Optional[str] = None
    url: Optional[str] = None
    error_code: Optional[str] = None


@dataclass(frozen=True)
class Sender:
    kind: str
    feature: str
    #: async (row) -> Outcome when the other side has it, None when it says
    #: it has not. Raises when it could not be asked.
    find: Callable[[Dict[str, Any]], Awaitable[Optional[Outcome]]]
    #: async (row, auth) -> what ``send`` takes, made again from the stored
    #: answer with today's access; raises HTTPException when it may not be.
    remake: Callable[[Dict[str, Any], Dict[str, Any]], Awaitable[Any]]
    #: async (row, made) -> Outcome.
    send: Callable[[Dict[str, Any], Any], Awaitable[Outcome]]
    #: What each of its error codes means, for the user.
    words: Dict[str, str]


_SENDERS: Dict[str, Sender] = {}


def register(sender: Sender) -> Sender:
    existing = _SENDERS.get(sender.kind)
    if existing is not None and existing != sender:
        raise ValueError(f"delivery kind {sender.kind!r} is declared twice")
    _SENDERS[sender.kind] = sender
    return sender


def init_db() -> None:
    """Create the table if absent (SQLite and tests; Postgres uses Alembic)."""
    global _initialized_for_url
    url = get_database_url()
    if _initialized_for_url == url:
        return
    from app.core.users import init_db as init_users

    init_users()
    Delivery.__table__.create(bind=engine, checkfirst=True)
    _initialized_for_url = url


def _as_dict(row: Delivery) -> Dict[str, Any]:
    out = {c.name: getattr(row, c.name) for c in Delivery.__table__.columns}
    out["counts"] = json.loads(out["counts"]) if out["counts"] else None
    return out


def shown(row: Dict[str, Any]) -> Dict[str, Any]:
    sender = _SENDERS.get(row["kind"])
    words = {**_WORDS, **(sender.words if sender else {})}
    return {**{k: row[k] for k in ("id", "kind", "conversation_id", "message_id", "state", "url",
                                   "error_code", "counts", "created_at", "updated_at")},
            "reason": words.get(row["error_code"] or ""),
            "again": row["state"] in (FAILED, UNKNOWN) and bool(row["message_id"])}


def start(kind: str, key: str, user_id: str, *, project_id: Optional[str], conversation_id: Optional[str],
          message_id: Optional[str], target: str = "", part: str = "",
          counts: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Write the row of a delivery that leaves now. A second one for the same
    ``key`` cannot be written."""
    init_db()
    now = utc()
    row = Delivery(id=uuid.uuid4().hex, key=key, user_id=user_id, project_id=project_id,
                   conversation_id=conversation_id, message_id=message_id, kind=kind, target=target, part=part,
                   state=WRITING, attempt=1, worker=uuid.uuid4().hex, beat_at=now,
                   counts=json.dumps(counts) if counts else None, created_at=now, updated_at=now)
    with SessionLocal() as session:
        session.add(row)
        session.commit()
        return _as_dict(row)


def get(delivery_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.get(Delivery, delivery_id)
        return _as_dict(row) if row is not None and row.user_id == user_id else None


def _rows(*where: Any) -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        return [_as_dict(r) for r in session.execute(select(Delivery).where(*where).order_by(
            Delivery.created_at, Delivery.id)).scalars().all()]


def listing(user_id: str, conversation_id: str) -> List[Dict[str, Any]]:
    return _rows(Delivery.user_id == user_id, Delivery.conversation_id == conversation_id)


def _change(row: Dict[str, Any], **values: Any) -> bool:
    """One conditional update on the row as it was read: its state, its
    attempt and the process that holds it."""
    with SessionLocal() as session:
        changed = session.execute(update(Delivery).where(
            Delivery.id == row["id"], Delivery.state == row["state"], Delivery.attempt == row["attempt"],
            Delivery.worker.is_(None) if row["worker"] is None else Delivery.worker == row["worker"],
        ).values(updated_at=utc(), **values)).rowcount
        session.commit()
        return changed == 1


def _take(row: Dict[str, Any], attempt: int) -> Optional[Dict[str, Any]]:
    """Hold the row for this process, or None when another took it."""
    values = {"state": WRITING, "attempt": attempt, "worker": uuid.uuid4().hex, "beat_at": utc(),
              "error_code": None}
    return {**row, **values} if _change(row, **values) else None


async def carry_out(row: Dict[str, Any], leave: Callable[[], Awaitable[Outcome]]) -> Dict[str, Any]:
    """Run one attempt on a row this process holds, and write how it ended.
    A fault in it leaves the outcome unknown: the request may have left."""
    beat = asyncio.create_task(_beat(row))
    try:
        outcome = await leave()
    except Exception:  # noqa: BLE001 -- the row must end in an honest state
        logger.exception("delivery %s (%s) broke off", row["id"], row["kind"])
        outcome = Outcome(UNKNOWN, error_code=NOT_KNOWN)
    finally:
        beat.cancel()
    values = {"state": outcome.state, "error_code": outcome.error_code}
    if outcome.outside_id:
        values.update(outside_id=outcome.outside_id, url=outcome.url)
    if not await off_loop(_change, row, **values):
        logger.warning("delivery %s was taken by another process", row["id"])
        return await off_loop(get, row["id"], row["user_id"]) or row
    await audit.arecord("delivery", delivery_id=row["id"], kind=row["kind"], user_id=row["user_id"],
                        project_id=row["project_id"], conversation_id=row["conversation_id"],
                        attempt=row["attempt"], state=outcome.state, error_code=outcome.error_code,
                        counts=row["counts"])
    return {**row, **values}


async def _beat(row: Dict[str, Any]) -> None:
    while True:
        await asyncio.sleep(BEAT_S)
        try:
            await off_loop(_change, row, beat_at=utc())
        except Exception:  # noqa: BLE001 -- a missed beat is read as silence, the work goes on
            logger.warning("delivery %s: beat not written", row["id"], exc_info=True)


async def settle(row: Dict[str, Any]) -> Dict[str, Any]:
    """A row whose process went silent while it wrote: ask the other side
    once. One that is still being written, or is over, is returned as it is."""
    sender = _SENDERS.get(row["kind"])
    silent = utc(datetime.now(timezone.utc) - timedelta(seconds=SILENT_S))
    if row["state"] != WRITING or (row["beat_at"] or "") >= silent or sender is None \
            or not features.on(sender.feature):
        return row
    held = await off_loop(_take, row, row["attempt"])
    if held is None:
        return await off_loop(get, row["id"], row["user_id"]) or row

    async def ask() -> Outcome:
        return await sender.find(held) or Outcome(UNKNOWN, error_code=NOT_KNOWN)

    return await carry_out(held, ask)


async def again(delivery_id: str, auth: Dict[str, Any]) -> Dict[str, Any]:
    """The user's press on one that failed, or is not known to have arrived:
    made again from the stored answer, with today's access, and sent once."""
    row = await off_loop(get, delivery_id, auth["user_id"])
    if row is None:
        raise HTTPException(404, "Not found")
    sender = _SENDERS.get(row["kind"])
    if row["state"] not in (FAILED, UNKNOWN) or not row["message_id"]:
        raise HTTPException(409, "Prepare it again.")
    if sender is None or not features.on(sender.feature):
        raise HTTPException(409, "This is switched off.")
    made = await sender.remake(row, auth)
    held = await off_loop(_take, row, row["attempt"] + 1)
    if held is None:
        raise HTTPException(409, "This was already pressed.")

    async def send() -> Outcome:
        # It may have arrived since: then there is nothing to send.
        there = await sender.find(held) if row["state"] == UNKNOWN else None
        return there or await sender.send(held, made)

    work = asyncio.create_task(carry_out(held, send))
    _running.add(work)
    work.add_done_callback(_running.discard)
    await asyncio.wait({work}, timeout=PRESS_WAIT_S)
    return await off_loop(get, delivery_id, auth["user_id"]) or held


def forget_chat(conversation_id: str) -> int:
    """The chat was cleared or deleted: what has not left yet does not leave."""
    return _close_waiting(CHAT_DELETED, Delivery.conversation_id == conversation_id)


def clean_up() -> Dict[str, int]:
    late = utc(datetime.now(timezone.utc) - timedelta(seconds=TOO_LATE_S))
    return {"too_late": _close_waiting(TOO_LATE, Delivery.created_at < late)}


def _close_waiting(code: str, *where: Any) -> int:
    return sum(_change(row, state=FAILED, error_code=code)
               for row in _rows(Delivery.state == WAITING, *where))
