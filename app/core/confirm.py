"""The one step before anything is saved, written or sent for a user.

Code that wants to do such a thing prepares it (``propose``): a card saying
exactly what will happen, and the payload that will be used. Nothing happens
until the user presses the button on that card. ``version`` is a hash of the
two, so what was shown is what goes. Each kind of card declares two functions
(``Kind``): ``check``, which raises when it may not happen now, and ``do``.

A press is one conditional update from waiting to working, so two presses, or
two processes, do it once. Nothing is ever run a second time by itself: a card
whose process died is shown as not known to have finished.

What a card holds goes when it is over: the payload, the card's text and its
file are cleared, and the id, kind, state, result and counts stay.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

from fastapi import HTTPException
from sqlalchemy import func, select, text as sql_text, update

from app.core import features
from app.core.db import SessionLocal, engine, get_database_url
from app.core.models import Confirmation
from app.core.offload import off_loop

logger = logging.getLogger(__name__)

WAITING, WORKING, DONE, FAILED, CANCELLED, EXPIRED = (
    "waiting", "working", "done", "failed", "cancelled", "expired")
#: How a working card is shown once its process has gone silent.
UNKNOWN = "unknown"

MAX_WAITING = 5
KEEP_DAYS = 7
BEAT_S = 30.0
SILENT_S = 180.0
#: How long a press waits for the work before it answers "working"; the page
#: then reads the card again. Kept under what a proxy allows one request.
PRESS_WAIT_S = 20.0

_FILE_PREFIX = "confirmation-"
_initialized_for_url: Optional[str] = None
#: The running work, held so that it is not collected while it runs.
_running: set = set()


class NotDone(Exception):
    """``do`` could not do it. The words are for the user."""


@dataclass(frozen=True)
class Kind:
    name: str
    #: The feature it belongs to (app/core/features.py): off, nothing happens.
    feature: str
    #: (payload, auth): raises when it may not happen now.
    check: Callable[[Dict[str, Any], Dict[str, Any]], Any]
    #: async (row, auth) -> {"result": ..., "counts": ...}: what is shown after.
    do: Callable[[Dict[str, Any], Dict[str, Any]], Any]


_KINDS: Dict[str, Kind] = {}


def register(kind: Kind) -> Kind:
    existing = _KINDS.get(kind.name)
    if existing is not None and existing != kind:
        raise ValueError(f"confirmation kind {kind.name!r} is declared twice")
    _KINDS[kind.name] = kind
    return kind


def utc(moment: Optional[datetime] = None) -> str:
    return (moment or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ago(seconds: float) -> str:
    return utc(datetime.now(timezone.utc) - timedelta(seconds=seconds))


def init_db() -> None:
    """Create the table if absent (SQLite and tests; Postgres uses Alembic)."""
    global _initialized_for_url
    url = get_database_url()
    if _initialized_for_url == url:
        return
    from app.core.users import init_db as init_users

    init_users()
    Confirmation.__table__.create(bind=engine, checkfirst=True)
    _initialized_for_url = url


def version_of(payload: Dict[str, Any], card: Dict[str, Any]) -> str:
    whole = json.dumps([payload, card], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(whole.encode("utf-8")).hexdigest()


def _as_dict(row: Confirmation) -> Dict[str, Any]:
    out = {c.name: getattr(row, c.name) for c in Confirmation.__table__.columns}
    for name in ("payload", "card", "result", "counts"):
        out[name] = json.loads(out[name]) if out[name] else None
    return out


def shown(row: Dict[str, Any]) -> Dict[str, Any]:
    """The card as the page reads it: never the payload, the file's path or
    the process. Working with no beat for ``SILENT_S`` is ``unknown``."""
    state = row["state"]
    if state == WORKING and (row["beat_at"] or row["started_at"] or "") < _ago(SILENT_S):
        state = UNKNOWN
    elif state == WAITING and row["expires_at"] <= utc():
        state = EXPIRED
    return {**{k: row[k] for k in ("id", "kind", "project_id", "conversation_id", "card", "version",
                                   "result", "counts", "created_at", "expires_at")}, "state": state}


def _one_proposal_at_a_time(session, user_id: str, kind: str) -> None:
    """The count and the insert below are one step. On Postgres two proposals
    at once would both read the same count; SQLite has one writer at a time."""
    if session.get_bind().dialect.name == "postgresql":
        session.execute(sql_text("SELECT pg_advisory_xact_lock(hashtextextended(:who, 0))"),
                        {"who": f"confirmations:{user_id}:{kind}"})


def propose(kind: str, user_id: str, project_id: Optional[str], conversation_id: Optional[str],
            payload: Dict[str, Any], card: Dict[str, Any], data: Optional[bytes] = None) -> Dict[str, Any]:
    """Prepare it and return the waiting row. ``data`` is the file that will
    go; it lies encrypted in the document store until the card is over."""
    from app.core import byte_store
    from app.core.users import SYSTEM_USER_ID

    declared = _KINDS[kind]
    if not features.on(declared.feature):
        raise HTTPException(404, "Not found")
    if not user_id or user_id == SYSTEM_USER_ID:
        raise HTTPException(403, "Only a signed-in user can confirm this.")
    init_db()
    row_id = uuid.uuid4().hex
    path = None
    if data is not None:
        path = byte_store.allocate_path(f"{_FILE_PREFIX}{row_id}")
        byte_store.write_bytes(path, data)
    now = datetime.now(timezone.utc)
    try:
        with SessionLocal() as session:
            _one_proposal_at_a_time(session, user_id, kind)
            waiting = session.execute(select(func.count()).select_from(Confirmation).where(
                Confirmation.user_id == user_id, Confirmation.kind == kind,
                Confirmation.state == WAITING, Confirmation.expires_at > utc(now))).scalar_one()
            if waiting >= MAX_WAITING:
                raise HTTPException(409, f"{waiting} of these are already waiting for you. "
                                         "Press or remove one of them first.")
            row = Confirmation(
                id=row_id, user_id=user_id, project_id=project_id, conversation_id=conversation_id,
                kind=kind, payload=json.dumps(payload, ensure_ascii=False),
                card=json.dumps(card, ensure_ascii=False), version=version_of(payload, card),
                state=WAITING, file=path, created_at=utc(now), expires_at=utc(now + timedelta(days=KEEP_DAYS)))
            session.add(row)
            session.commit()
            return _as_dict(row)
    except BaseException:
        _remove_file(path)
        raise


def get(row_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.get(Confirmation, row_id)
        return _as_dict(row) if row is not None and row.user_id == user_id else None


def listing(user_id: str, conversation_id: str) -> List[Dict[str, Any]]:
    """This user's cards in one chat, oldest first. One that was taken back or
    ran out of time is not shown."""
    init_db()
    with SessionLocal() as session:
        rows = session.execute(select(Confirmation).where(
            Confirmation.user_id == user_id, Confirmation.conversation_id == conversation_id,
            Confirmation.state.not_in((CANCELLED, EXPIRED))).order_by(
                Confirmation.created_at, Confirmation.id)).scalars().all()
        cards = [shown(_as_dict(r)) for r in rows]
    return [c for c in cards if c["state"] != EXPIRED]


def _change(row_id: str, was: str, held_by: Optional[str], **values: Any) -> bool:
    """One conditional update: True only for the caller that changed the row."""
    with SessionLocal() as session:
        stmt = update(Confirmation).where(Confirmation.id == row_id, Confirmation.state == was)
        if held_by is not None:
            stmt = stmt.where(Confirmation.worker == held_by)
        changed = session.execute(stmt.values(**values)).rowcount
        session.commit()
        return changed == 1


def _remove_file(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.unlink(path)
    except FileNotFoundError:
        logger.debug("a card's file was already gone")
    except OSError:
        logger.warning("a card's file could not be removed; the clean-up tries again", exc_info=True)


def _close(row: Dict[str, Any], was: str, state: str, worker: Optional[str] = None,
           result: Any = None, counts: Any = None) -> bool:
    """End a card. Everything it held goes with the same update."""
    closed = _change(row["id"], was, worker, state=state, payload=None, card=None, file=None,
                     result=json.dumps(result, ensure_ascii=False) if result is not None else None,
                     counts=json.dumps(counts) if counts is not None else None)
    if closed:
        _remove_file(row["file"])
    return closed


async def _check(kind: Kind, payload: Dict[str, Any], auth: Dict[str, Any]) -> None:
    if inspect.iscoroutinefunction(kind.check):
        await kind.check(payload, auth)
    else:
        await off_loop(kind.check, payload, auth)


async def confirm(row_id: str, version: str, auth: Dict[str, Any]) -> Dict[str, Any]:
    """The user's press. Returns the row, finished or still working."""
    row = await off_loop(get, row_id, auth["user_id"])
    if row is None:
        raise HTTPException(404, "Not found")
    kind = _KINDS.get(row["kind"])
    if row["state"] != WAITING:
        raise HTTPException(409, "This was already pressed or is over.")
    if row["expires_at"] <= utc():
        raise HTTPException(409, "This is too old. Prepare it again.")
    if version != row["version"]:
        raise HTTPException(409, "This is not the card you were shown. Read it again.")
    if kind is None or not features.on(kind.feature):
        raise HTTPException(409, "This is switched off.")
    await _check(kind, row["payload"], auth)
    worker, now = uuid.uuid4().hex, utc()
    if not await off_loop(_change, row_id, WAITING, None, state=WORKING, worker=worker,
                          started_at=now, beat_at=now):
        raise HTTPException(409, "This was already pressed or is over.")
    row.update(state=WORKING, worker=worker, started_at=now, beat_at=now)
    work = asyncio.create_task(_work(kind, row, auth))
    _running.add(work)
    work.add_done_callback(_running.discard)
    await asyncio.wait({work}, timeout=PRESS_WAIT_S)
    return await off_loop(get, row_id, auth["user_id"]) or row


async def _work(kind: Kind, row: Dict[str, Any], auth: Dict[str, Any]) -> None:
    beat = asyncio.create_task(_beat(row["id"], row["worker"]))
    try:
        after = await kind.do(row, auth) or {}
        state, result, counts = DONE, after.get("result"), after.get("counts")
    except NotDone as exc:
        state, result, counts = FAILED, {"reason": str(exc)}, None
    except HTTPException as exc:
        state, result, counts = FAILED, {"reason": str(exc.detail)}, None
    except Exception:  # noqa: BLE001 -- the card must end, and say that it failed
        logger.exception("confirmation %s (%s) failed", row["id"], kind.name)
        state, result, counts = FAILED, {"reason": "It could not be done because of a fault. Prepare it again."}, None
    finally:
        beat.cancel()
    await off_loop(_close, row, WORKING, state, row["worker"], result, counts)


async def _beat(row_id: str, worker: str) -> None:
    while True:
        await asyncio.sleep(BEAT_S)
        try:
            await off_loop(_change, row_id, WORKING, worker, beat_at=utc())
        except Exception:  # noqa: BLE001 -- a missed beat is shown as silence, the work goes on
            logger.warning("confirmation %s: beat not written", row_id, exc_info=True)


def cancel(row_id: str, user_id: str) -> bool:
    """The user takes a card away: one that waits, one that failed, or one
    whose process went silent. False when it is being done, or is over."""
    row = get(row_id, user_id)
    if row is None or not (row["state"] in (WAITING, FAILED) or shown(row)["state"] == UNKNOWN):
        return False
    return _close(row, row["state"], CANCELLED, row["worker"])


def waiting(user_id: str, kind: str) -> List[Dict[str, Any]]:
    return _rows(Confirmation.user_id == user_id, Confirmation.kind == kind, Confirmation.state == WAITING)


def restate(row: Dict[str, Any], payload: Dict[str, Any], card: Dict[str, Any]) -> bool:
    """A waiting card says something else now. Its version changes with it, so
    a press on the card as it was shown before does nothing."""
    init_db()
    with SessionLocal() as session:
        changed = session.execute(update(Confirmation).where(
            Confirmation.id == row["id"], Confirmation.state == WAITING, Confirmation.version == row["version"],
        ).values(payload=json.dumps(payload, ensure_ascii=False), card=json.dumps(card, ensure_ascii=False),
                 version=version_of(payload, card))).rowcount
        session.commit()
        return changed == 1


def _rows(*where: Any) -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        return [_as_dict(r) for r in session.execute(select(Confirmation).where(*where)).scalars().all()]


def forget_chat(conversation_id: str) -> int:
    """The chat was cleared or deleted: its waiting cards go with it."""
    return _take_back(Confirmation.conversation_id == conversation_id)


def forget_project(project_id: str) -> int:
    """The project was deleted: its waiting cards and their files go with it."""
    return _take_back(Confirmation.project_id == project_id)


def _take_back(*where: Any) -> int:
    return sum(_close(row, WAITING, CANCELLED) for row in _rows(Confirmation.state == WAITING, *where))


def clean_up() -> Dict[str, int]:
    """Close what ran out of time and delete every file no open card holds.
    Safe to run in several processes at once, and with every feature off."""
    from app.core import byte_store

    now = utc()
    expired = sum(_close(r, WAITING, EXPIRED)
                  for r in _rows(Confirmation.state == WAITING, Confirmation.expires_at <= now))
    lost = sum(_close(r, WORKING, FAILED, r["worker"], {"reason": "It is not known whether this finished."})
               for r in _rows(Confirmation.state == WORKING, Confirmation.expires_at <= now))
    root, files = byte_store.store_root(), 0
    names = [n for n in os.listdir(root) if n.startswith(_FILE_PREFIX)] if os.path.isdir(root) else []
    if names:
        held = {os.path.basename(r["file"]) for r in _rows(Confirmation.file.is_not(None))}
        # A file is written before its row: one this young may still get it.
        young = datetime.now(timezone.utc).timestamp() - 3600
        for name in names:
            path = os.path.join(root, name)
            try:
                if name not in held and os.path.getmtime(path) < young:
                    os.unlink(path)
                    files += 1
            except FileNotFoundError:
                continue  # another process's clean-up took it
    return {"expired": expired, "lost": lost, "files": files}
