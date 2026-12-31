"""One record of what was sent off the platform for a user.

A row is written BEFORE the request leaves, so nothing goes out unrecorded. It
holds ids, counts and a state, never contents. A reply that was lost is
``unknown``: it is never sent again by itself, only on the user's own press.

``waiting`` is agreed and not started. One conditional update decides who
sends, and only the process that holds the row (``worker`` and ``attempt``)
may go on with it. A delivery of several messages is one row that stands for
the whole (``part`` "") and one row for each part, whose key begins with the
whole's. The parts are what goes out; the whole shows the weakest of them. A
stored answer always goes as parts, also when it is one message: while none is
written, nothing of it has left.
"""
from __future__ import annotations

import json
import logging
import threading
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

from fastapi import HTTPException
from sqlalchemy import delete, or_, select, update
from sqlalchemy.exc import IntegrityError

from app.core import audit, features
from app.core.confirm import SILENT_S, utc
from app.core.db import SessionLocal, engine, get_database_url
from app.core.models import Delivery
from app.core.offload import off_loop

logger = logging.getLogger(__name__)

WAITING, WRITING, SENT, DELIVERED, READ, FAILED, UNKNOWN = (
    "waiting", "writing", "sent", "delivered", "read", "failed", "unknown")
OPEN = (WAITING, WRITING)
#: Weakest first: what a whole shows once each of its parts is settled.
_WEAKEST = (FAILED, UNKNOWN, SENT, DELIVERED, READ)
#: What a state may be reached from. Reports arrive repeated and out of order,
#: and never take a message back: one that was delivered did not fail.
_FROM = {SENT: (WRITING, UNKNOWN), FAILED: (WRITING, UNKNOWN, SENT),
         DELIVERED: (WRITING, UNKNOWN, SENT, FAILED), READ: (WRITING, UNKNOWN, SENT, FAILED, DELIVERED)}
#: A waiting row agreed (``created_at``) longer ago than this is closed, never sent: nothing old goes out
#: when a block is turned on again.
TOO_LATE = timedelta(hours=6)
#: With no report this long after the request, it is not known what became of it.
NO_REPORT = timedelta(minutes=10)
TOO_LATE_CODE, CHAT_DELETED, NOT_KNOWN = "too_late", "chat_deleted", "not_known"
_WORDS = {NOT_KNOWN: "It is not known whether this arrived.",
          TOO_LATE_CODE: "It waited too long and was not sent.",
          CHAT_DELETED: "The chat was deleted before it was sent."}

_initialized_for_url: Optional[str] = None
_init_lock = threading.Lock()


class NotNow(HTTPException):
    """It may not go out now. ``code`` is one of its sender's, or of ours."""

    def __init__(self, kind: str, code: str):
        super().__init__(409, words(kind).get(code) or code)
        self.code = code


@dataclass(frozen=True)
class Place:
    """Somewhere outside a user has connected, as they are told of it."""
    kind: str
    target: str
    shown: str  # which one it is: for the card and the user's own page
    name: str   # what it is: all that the model is told


@dataclass(frozen=True)
class Sender:
    kind: str
    feature: str
    #: (user_id) -> the place of this kind the user has connected, or None.
    place: Callable[[str], Optional[Place]]
    #: async (row, auth): raises ``NotNow`` when it may not go out now.
    check: Callable[[Dict[str, Any], Dict[str, Any]], Awaitable[None]]
    #: async (row): send what the row, held by this process, still lacks.
    send: Callable[[Dict[str, Any]], Awaitable[None]]
    #: What each of its error codes means, for the user.
    words: Dict[str, str]


_SENDERS: Dict[str, Sender] = {}


def register(sender: Sender) -> Sender:
    existing = _SENDERS.get(sender.kind)
    if existing is not None and existing != sender:
        raise ValueError(f"delivery kind {sender.kind!r} is declared twice")
    _SENDERS[sender.kind] = sender
    return sender


def on(kind: str) -> bool:
    """Whether the block that sends this kind is on. What it sent before is
    not shown while it is off."""
    sender = _SENDERS.get(kind)
    return sender is not None and features.on(sender.feature)


def any_on() -> bool:
    return any(on(kind) for kind in _SENDERS)


def places(user_id: str) -> List[Place]:
    """What this user has connected, of the blocks that are on."""
    found = [s.place(user_id) for s in _SENDERS.values() if on(s.kind)]
    return [p for p in found if p is not None]


def init_db() -> None:
    """Create the table if absent (SQLite and tests; Postgres uses Alembic)."""
    global _initialized_for_url
    url = get_database_url()
    if _initialized_for_url == url:
        return
    from app.core.users import init_db as init_users

    with _init_lock:  # two first calls at once must not both create it
        init_users()
        Delivery.__table__.create(bind=engine, checkfirst=True)
        _initialized_for_url = url


def _now(now: Optional[datetime]) -> datetime:
    return now or datetime.now(timezone.utc)


def _as_dict(row: Delivery) -> Dict[str, Any]:
    out = {c.name: getattr(row, c.name) for c in Delivery.__table__.columns}
    out["counts"] = json.loads(out["counts"]) if out["counts"] else None
    return out


def words(kind: str) -> Dict[str, str]:
    sender = _SENDERS.get(kind)
    return {**_WORDS, **(sender.words if sender else {})}


def reason(row: Dict[str, Any]) -> Optional[str]:
    return words(row["kind"]).get(row["error_code"] or "")


def shown(row: Dict[str, Any]) -> Dict[str, Any]:
    return {**{k: row[k] for k in ("id", "kind", "conversation_id", "message_id", "state",
                                   "error_code", "counts", "created_at", "updated_at")},
            "reason": reason(row), "again": _may_go_again(row)}


async def shown_to(row: Dict[str, Any], auth: Dict[str, Any]) -> Dict[str, Any]:
    """``shown``, with ``again`` only where the press would be taken now."""
    out = shown(row)
    if out["again"]:
        try:
            await _SENDERS[row["kind"]].check(row, auth)
        except HTTPException:
            out["again"] = False
    return out


def _may_go_again(row: Dict[str, Any]) -> bool:
    return row["state"] in (FAILED, UNKNOWN) and bool(row["message_id"]) and not row["part"] and on(row["kind"])


def row_of(key: str, kind: str, user_id: str, *, project_id: Optional[str], conversation_id: Optional[str],
           message_id: Optional[str], target: str, part: str = "", state: str = WAITING,
           now: Optional[datetime] = None) -> Delivery:
    """A row to be written in the caller's own transaction."""
    at = utc(_now(now))
    return Delivery(id=uuid.uuid4().hex, key=key, user_id=user_id, project_id=project_id,
                    conversation_id=conversation_id, message_id=message_id, kind=kind, target=target, part=part,
                    state=state, attempt=1, worker=uuid.uuid4().hex if state == WRITING else None,
                    beat_at=at if state == WRITING else None, created_at=at, updated_at=at)


def add(row: Delivery) -> Optional[Dict[str, Any]]:
    """Write one row now. None when its key is there already: it was sent, or
    is being sent, and is not sent twice."""
    init_db()
    try:
        with SessionLocal() as session:
            session.add(row)
            session.commit()
            return _as_dict(row)
    except IntegrityError:
        logger.info("a delivery of kind %s is recorded already; it is not sent twice", row.kind)
        return None


def get(delivery_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.get(Delivery, delivery_id)
        return _as_dict(row) if row is not None and row.user_id == user_id else None


def rows(*where: Any) -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        return [_as_dict(r) for r in session.execute(select(Delivery).where(*where).order_by(
            Delivery.created_at, Delivery.id)).scalars().all()]


def latest(*where: Any) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.execute(select(Delivery).where(*where).order_by(
            Delivery.updated_at.desc(), Delivery.id).limit(1)).scalar_one_or_none()
        return _as_dict(row) if row is not None else None


def of_answers(user_id: str, *where: Any) -> List[Dict[str, Any]]:
    """The user's deliveries of stored answers by the blocks that are on, each
    as one: never the parts."""
    return rows(Delivery.user_id == user_id, Delivery.part == "", Delivery.message_id.is_not(None),
                Delivery.kind.in_([k for k in _SENDERS if on(k)]), *where)


def listing(user_id: str, conversation_id: str) -> List[Dict[str, Any]]:
    return of_answers(user_id, Delivery.conversation_id == conversation_id)


def parts(whole: Dict[str, Any]) -> List[Dict[str, Any]]:
    found = rows(Delivery.user_id == whole["user_id"], Delivery.kind == whole["kind"], Delivery.part != "",
                 Delivery.key.startswith(f"{whole['key']}:", autoescape=True))
    return sorted(found, key=lambda r: (not r["part"].isdigit(), r["part"].zfill(9)))


def split(whole: Dict[str, Any], names: Sequence[str], now: Optional[datetime] = None,
          instead_of: Sequence[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """The rows of the parts of these names, all written at once before the
    first one goes, in the place of those (``instead_of``) that still wait but
    are not what goes out now. Parts are of an answer: none are written once
    the whole was closed or another process has it, and none, whenever the
    whole was read, once its chat was cleared or deleted."""
    try:
        with SessionLocal() as session:
            # Written first, so it is held until the parts are there: ``forget_chat`` comes before or after.
            if not session.execute(update(Delivery).where(
                    Delivery.id == whole["id"], Delivery.state == whole["state"], Delivery.attempt == whole["attempt"],
                    Delivery.worker.is_(None) if whole["worker"] is None else Delivery.worker == whole["worker"],
                    Delivery.message_id.is_not(None), _same_answer(whole)).values(updated_at=utc())).rowcount:
                logger.info("delivery %s is no longer held here, or its chat is gone; no part is written", whole["id"])
                return parts(whole)
            session.execute(delete(Delivery).where(
                Delivery.id.in_([p["id"] for p in instead_of]), Delivery.state == WAITING))
            for name in names:
                part = row_of(f"{whole['key']}:{name}", whole["kind"], whole["user_id"], project_id=whole["project_id"],
                              conversation_id=whole["conversation_id"], message_id=whole["message_id"],
                              target=whole["target"], part=name, now=now)
                part.created_at = whole["created_at"]  # agreed when the whole was: ``TOO_LATE`` does not start again
                session.add(part)
            session.commit()
    except IntegrityError:  # a process that died after this step wrote them
        logger.info("the parts of delivery %s are there already", whole["id"])
    return parts(whole)


def _same_answer(row: Dict[str, Any]) -> Any:
    """True of a row that is still of the answer it was read with. The rows of
    a chat that was cleared or deleted are no answer's any more
    (``forget_chat``): nothing is started or written for one from then on."""
    return Delivery.message_id.is_(None) if row["message_id"] is None else Delivery.message_id == row["message_id"]


def change(row: Dict[str, Any], *also: Any, **values: Any) -> bool:
    """One conditional update on the row as it was read: its state, its
    attempt and the process that holds it. ``row`` follows when it was made."""
    values.setdefault("updated_at", utc())
    with SessionLocal() as session:
        changed = session.execute(update(Delivery).where(
            Delivery.id == row["id"], Delivery.state == row["state"], Delivery.attempt == row["attempt"],
            Delivery.worker.is_(None) if row["worker"] is None else Delivery.worker == row["worker"],
            Delivery.beat_at.is_(None) if row["beat_at"] is None else Delivery.beat_at == row["beat_at"],
            *also).values(**values)).rowcount
        session.commit()
    if changed == 1:
        row.update(values)
    return changed == 1


def take(row: Dict[str, Any], now: Optional[datetime] = None, attempt: Optional[int] = None) -> bool:
    """Hold the row for this process, from now on writing. False: another has
    it, or its chat went since it was read."""
    return change(row, _same_answer(row), state=WRITING, worker=uuid.uuid4().hex, beat_at=utc(_now(now)),
                  error_code=None, attempt=attempt or row["attempt"])


async def ended(row: Dict[str, Any], state: str, error_code: Optional[str] = None) -> bool:
    """Write how it ended. False: this process no longer has it."""
    if not await off_loop(change, row, state=state, error_code=error_code):
        return False
    if row["part"]:
        await off_loop(settle, row["key"].rpartition(":")[0])
    await noted(row)
    return True


async def break_off(whole: Dict[str, Any], error_code: str) -> None:
    """It cannot go on: what has not left yet does not leave."""
    waiting = [p for p in await off_loop(parts, whole) if p["state"] == WAITING]
    for part in waiting:
        await ended(part, FAILED, error_code)
    if not waiting:
        await ended(whole, FAILED, error_code)


async def noted(row: Dict[str, Any]) -> None:
    """The row in the audit log: ids and codes only."""
    await audit.arecord("delivery", delivery_id=row["id"], kind=row["kind"], user_id=row["user_id"],
                        project_id=row["project_id"], conversation_id=row["conversation_id"], part=row["part"],
                        attempt=row["attempt"], state=row["state"], error_code=row["error_code"])


def report(delivery_id: str, attempt: int, state: str, outside_id: Optional[str] = None,
           error_code: Optional[str] = None) -> bool:
    """What the other side says became of one attempt. Forward only. One that
    arrived has arrived, whichever attempt it was: then the next does not go."""
    init_db()
    arrived = state in (DELIVERED, READ)
    with SessionLocal() as session:
        row = session.execute(update(Delivery).where(
            Delivery.id == delivery_id, Delivery.attempt >= attempt if arrived else Delivery.attempt == attempt,
            Delivery.state.in_((*_FROM[state], WAITING) if arrived else _FROM[state])).values(
                state=state, error_code=error_code, updated_at=utc(),
                **({"outside_id": outside_id} if outside_id else {})).returning(
                    Delivery.key, Delivery.part, Delivery.user_id)).first()
        session.commit()
    if row is not None and row.part:
        settle(row.key.rpartition(":")[0])
    return row is not None


def settle(key: str) -> None:
    """The whole shows the weakest of its parts once each of them is settled,
    and follows them when a later report says more."""
    with SessionLocal() as session:
        # Written first, so it is held while its parts are read and the last report is the one shown: a
        # database with one writer at a time holds nothing for a read.
        held = session.execute(update(Delivery).where(Delivery.key == key).values(
            updated_at=Delivery.updated_at)).rowcount
        whole = session.execute(select(Delivery).where(Delivery.key == key)).scalar_one_or_none()
        of = session.execute(select(Delivery).where(
            Delivery.part != "", Delivery.key.startswith(f"{key}:", autoescape=True))).scalars().all()
        if not held or not of or whole.state == WAITING or any(p.state in OPEN for p in of):
            return
        weakest = min(of, key=lambda p: _WEAKEST.index(p.state))
        whole.state, whole.error_code, whole.updated_at = weakest.state, weakest.error_code, utc()
        whole.counts = json.dumps(Counter(p.state for p in of))
        session.commit()


def to_send(kind: str, now: datetime) -> List[Dict[str, Any]]:
    """The wholes of this kind to send now: those that wait, and those whose
    process went silent with parts still to go, or before it wrote any."""
    silent = utc(now - timedelta(seconds=SILENT_S))
    late = rows(Delivery.kind == kind, Delivery.part == "", Delivery.message_id.is_not(None),
                Delivery.state == WRITING, Delivery.beat_at < silent)
    return rows(Delivery.kind == kind, Delivery.part == "", Delivery.message_id.is_not(None),
                Delivery.state == WAITING) + [
        r for r in late if not (of := parts(r)) or any(p["state"] == WAITING for p in of)]


async def again(delivery_id: str, auth: Dict[str, Any]) -> Dict[str, Any]:
    """The user's press on one that failed, or is not known to have arrived:
    made again from the stored answer, with today's access. Only the parts
    that failed or are not known go out."""
    row = await off_loop(get, delivery_id, auth["user_id"])
    if row is None:
        raise HTTPException(404, "Not found")
    if not on(row["kind"]):
        raise HTTPException(409, "This is switched off.")
    if not _may_go_again(row):
        raise HTTPException(409, "Prepare it again.")
    sender = _SENDERS[row["kind"]]
    await sender.check(row, auth)
    if not await off_loop(_take_again, row):
        still = await off_loop(get, delivery_id, auth["user_id"])
        raise HTTPException(409, "This was already pressed." if still and still["message_id"] else "Prepare it again.")
    await sender.send(row)
    return await off_loop(get, delivery_id, auth["user_id"]) or row


def _take_again(row: Dict[str, Any]) -> bool:
    """The whole and its failed or unknown parts start their next attempt in
    one transaction, so a crash or a late report never finds half of it."""
    at = utc()
    values = {"state": WRITING, "worker": uuid.uuid4().hex, "beat_at": at, "error_code": None,
              "attempt": row["attempt"] + 1, "created_at": at, "updated_at": at}
    with SessionLocal() as session:
        if not session.execute(update(Delivery).where(
                Delivery.id == row["id"], Delivery.state == row["state"], Delivery.attempt == row["attempt"],
                Delivery.message_id.is_not(None), _same_answer(row)).values(**values)).rowcount:  # not once its chat is gone
            return False
        session.execute(update(Delivery).where(
            Delivery.part != "", Delivery.key.startswith(f"{row['key']}:", autoescape=True),
            Delivery.state.in_((FAILED, UNKNOWN))).values(
                state=WAITING, attempt=Delivery.attempt + 1, worker=None, beat_at=None, error_code=None,
                created_at=at, updated_at=at).execution_options(synchronize_session=False))
        session.commit()
    row.update(values)
    return True


def _close(found: Sequence[Dict[str, Any]], state: str, code: str) -> int:
    closed = [r for r in found if change(r, state=state, error_code=code)]
    for key in {r["key"].rpartition(":")[0] for r in closed if r["part"]}:
        settle(key)
    return len(closed)


def forget_chat(conversation_id: str) -> int:
    """The chat was cleared or deleted: what has not left yet does not leave,
    whoever holds it at that moment, and nothing of the chat is sent later.

    One transaction, and nothing in it asks who holds a row or what a process
    is about to do with it. Every row of the chat stops being an answer's
    (``message_id``): the answers are gone, and nothing gives a row an answer
    again. So from here on none of them is offered to be sent (``to_send``),
    taken by a process that read it before (``take``), given a part
    (``split``) or sent again (``again``), also one with a part on its way.
    What waits is closed, and an answer that is held with no part written. A
    part that left before this still gets its reports.

    The wholes come first and their parts after them, as everywhere else that
    writes both, so two processes never wait for one another. A process that
    is writing the parts of one right now, or starting it again, is waited
    for; one that comes after finds no answer."""
    init_db()
    of_chat, gone = Delivery.conversation_id == conversation_id, {
        "state": FAILED, "error_code": CHAT_DELETED, "updated_at": utc()}
    with SessionLocal() as session:
        wholes = session.execute(update(Delivery).where(
            of_chat, Delivery.part == "", Delivery.message_id.is_not(None)).values(message_id=None).returning(
                Delivery.id, Delivery.key, Delivery.state)).all()
        held = [w.id for w in wholes if w.state == WRITING and session.execute(select(Delivery.id).where(
            Delivery.part != "", Delivery.key.startswith(f"{w.key}:", autoescape=True)).limit(1)).first() is None]
        closed = session.execute(update(Delivery).where(of_chat, Delivery.part == "", or_(
            Delivery.state == WAITING, Delivery.id.in_(held))).values(**gone)).rowcount
        keys = session.execute(update(Delivery).where(
            of_chat, Delivery.part != "", Delivery.state == WAITING).values(**gone).returning(Delivery.key)).scalars().all()
        session.execute(update(Delivery).where(of_chat, Delivery.message_id.is_not(None)).values(message_id=None))
        session.commit()
    for key in {k.rpartition(":")[0] for k in keys}:
        settle(key)
    return closed + len(keys)


def give_up_waiting(now: Optional[datetime] = None) -> int:
    """What is still being sent and got no report in time: not known. A whole
    whose process died after its last part was settled is settled here."""
    silent = utc(_now(now) - timedelta(seconds=SILENT_S))
    for whole in rows(Delivery.state == WRITING, Delivery.part == "", Delivery.message_id.is_not(None),
                      Delivery.beat_at < silent):
        settle(whole["key"])
    return _close(rows(Delivery.state == WRITING, (Delivery.part != "") | Delivery.message_id.is_(None),
                       Delivery.beat_at < utc(_now(now) - NO_REPORT)), UNKNOWN, NOT_KNOWN)


def clean_up(now: Optional[datetime] = None) -> Dict[str, int]:
    late, silent = utc(_now(now) - TOO_LATE), utc(_now(now) - timedelta(seconds=SILENT_S))
    old = rows(Delivery.state == WAITING, Delivery.created_at < late) + [
        r for r in rows(Delivery.state == WRITING, Delivery.part == "", Delivery.message_id.is_not(None),
                        Delivery.created_at < late, Delivery.beat_at < silent) if not parts(r)]  # it never got to its parts
    return {"too_late": _close(old, FAILED, TOO_LATE_CODE),
            "not_known": give_up_waiting(now)}
