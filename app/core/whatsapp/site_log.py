"""A project's site log: what people on site send to the project over
WhatsApp, kept as they wrote it, with who sent it and when.

A project's owner or an admin opens it and gets a link with the project's
code in it. Whoever opens the link in WhatsApp and sends the message that
stands there writes to that project from then on: they need no account. A
phone writes to one project at a time. Nothing is asked of the model when a
message comes in, and no answer of a project goes back: the phone is told
that it was logged, and nothing else.

An entry is a report from site and not verified. It is read through the
project's own routes (app/routers/site_log.py).

Off by default; on only while WhatsApp is on too.
"""
from __future__ import annotations

import re
import secrets
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError

from app.core import features
from app.core.confirm import utc
from app.core.db import SessionLocal
from app.core.models import Project, SiteEntry, SiteLog, SiteSender, WhatsAppInbound as Inbound
from app.core.whatsapp import FEATURE as WHATSAPP, client, store

FEATURE = features.register(features.Feature(
    "site_log", "SITE_LOG_ENABLED", needs=WHATSAPP.needs, outside=True, requires=(WHATSAPP.name,)))

ACTIVE, LEFT, BLOCKED = "active", "left", "blocked"
#: What an inbound row of the site log is, which is also what its phone is told.
JOINED, ENTRY, NOT_TEXT, LEFT_NOW, FULL, CONNECTED = (
    "site_joined", "site_entry", "site_not_text", "site_left", "site_full", "site_connected")
#: Those answered without a connected account behind them.
REPLIED = (JOINED, ENTRY, NOT_TEXT, LEFT_NOW, FULL)
LEAVE = "site:leave:"
WORDS = {
    ENTRY: "Logged.",
    NOT_TEXT: "The site log takes text for now. This was not logged.",
    LEFT_NOW: "This phone no longer writes to the site log.",
    FULL: "No more messages from this phone are logged today.",
    CONNECTED: "This phone is connected to an account, so what it sends is a question. "
               "A site log takes messages from phones that are not connected.",
}
_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
#: What every code begins with, and the message that stands in a project's link before its code.
_BEGINS, _HELLO = "SITE-", "Site log "
_CODE = re.compile(rf"{_BEGINS}[{_LETTERS}]{{4}}-[{_LETTERS}]{{4}}")
#: A message in the form of a link's. It is one by how it is written, not by
#: whether its code opens anything: the link's words and then a word that
#: begins as a code does (whatever follows), the link's words and one word,
#: or one word alone that begins as a code does. A report that names a code
#: or a drawing ("See SITE-PLAN-REV2 for grid C.") has none of these forms.
_LINK = re.compile(
    rf"{_HELLO.split()[0]}\s+{_HELLO.split()[1]}\b\s*:?\s*(?:({_BEGINS}\S*)(?:\s.*)?|(\S+))|({_BEGINS}\S*)",
    re.IGNORECASE | re.DOTALL)
MAX_NAME = 120


def on() -> bool:
    return features.on(FEATURE.name)


def most_a_day() -> int:
    """How many messages of one phone are logged in one day."""
    try:
        return max(1, int(client.setting("SITE_LOG_MAX_A_DAY") or 200))
    except ValueError:
        return 200


def _now(now: Optional[datetime]) -> datetime:
    return now or datetime.now(timezone.utc)


def _new_code() -> str:
    letters = "".join(secrets.choice(_LETTERS) for _ in range(8))
    return f"{_BEGINS}{letters[:4]}-{letters[4:]}"


def _mark(code: str) -> str:
    return store._keyed("site", code)


# -- the project's side ---------------------------------------------------------

def _shown(log: Optional[SiteLog]) -> Dict[str, Any]:
    if log is None:
        return {"open": False, "url": None, "opened_at": None}
    number = "".join(c for c in client.setting("WHATSAPP_NUMBER") if c.isdigit())
    return {"open": True, "opened_at": log.opened_at,
            "url": f"https://wa.me/{number}?text={quote(_HELLO + store.unseal(log.code_enc))}"}


def state(project_id: str) -> Dict[str, Any]:
    """Whether the project's site log is open, and its link."""
    store.init_db()
    with SessionLocal() as session:
        return _shown(session.get(SiteLog, project_id))


def set_open(project_id: str, user_id: str, is_open: bool, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Open it, with a link of its own, or close it. Closing keeps what was
    logged; its phones write nowhere until they open a new link."""
    store.init_db()
    with SessionLocal() as session:
        log = session.get(SiteLog, project_id, with_for_update=True)
        if is_open and log is None:
            code = _new_code()
            log = SiteLog(project_id=project_id, code_hash=_mark(code), code_enc=store.seal(code),
                          opened_by=user_id, opened_at=utc(_now(now)))
            session.add(log)
        elif not is_open and log is not None:
            session.execute(update(SiteSender).where(
                SiteSender.project_id == project_id, SiteSender.state == ACTIVE).values(state=LEFT, left_at=utc(_now(now))))
            session.delete(log)
            log = None
        try:
            session.commit()
        except IntegrityError:  # opened by another request at the same moment: its link is the one
            session.rollback()
            log = session.get(SiteLog, project_id)
        return _shown(log)


def new_link(project_id: str) -> Optional[Dict[str, Any]]:
    """A new code: the old link stops working. The phones that write keep
    writing; one that should not is blocked by itself. None while it is closed."""
    with SessionLocal() as session:
        log = session.get(SiteLog, project_id, with_for_update=True)
        if log is None:
            return None
        code = _new_code()
        log.code_hash, log.code_enc = _mark(code), store.seal(code)
        session.commit()
        return _shown(log)


def _sender(row: SiteSender, whole: bool = False) -> Dict[str, Any]:
    """A sender as the page and the model get them. ``whole``: with the
    number itself, for the project's owner or an admin."""
    return {"id": row.id, "name": store.unseal(row.name_enc), "phone_ending": row.shown_tail, "state": row.state,
            "joined_at": row.joined_at, **({"phone": store.unseal(row.phone_enc)} if whole else {})}


def senders(project_id: str) -> List[Dict[str, Any]]:
    """Everyone who writes or wrote to it, for its owner or an admin."""
    store.init_db()
    with SessionLocal() as session:
        return [_sender(r, whole=True) for r in session.execute(select(SiteSender).where(
            SiteSender.project_id == project_id).order_by(SiteSender.joined_at, SiteSender.id)).scalars()]


def set_blocked(project_id: str, sender_id: str, blocked: bool, now: Optional[datetime] = None) -> bool:
    """A blocked phone writes nothing to this project, also through a new
    link, and nothing it sent before that comes in late. Unblocked, it has
    left: it writes again once it opens the link."""
    with SessionLocal() as session:
        changed = session.execute(update(SiteSender).where(
            SiteSender.id == sender_id, SiteSender.project_id == project_id,
            SiteSender.state != BLOCKED if blocked else SiteSender.state == BLOCKED).values(
                state=BLOCKED if blocked else LEFT, left_at=utc(_now(now)))).rowcount
        session.commit()
        return changed == 1


def entries(project_id: str, since: Optional[str] = None, until: Optional[str] = None,
            limit: int = 50) -> Dict[str, Any]:
    """The newest ``limit`` entries sent from ``since`` up to, not including,
    ``until`` (UTC, as stored), oldest first, and how many there are in all in
    that time."""
    store.init_db()
    within = [SiteEntry.project_id == project_id,
              *([SiteEntry.sent_at >= since] if since else []), *([SiteEntry.sent_at < until] if until else [])]
    with SessionLocal() as session:
        count = session.execute(select(func.count()).select_from(SiteEntry).where(*within)).scalar_one()
        found = session.execute(select(SiteEntry, SiteSender).join(SiteSender, SiteSender.id == SiteEntry.sender_id).where(
            *within).order_by(SiteEntry.sent_at.desc(), SiteEntry.received_at.desc()).limit(limit)).all()
        return {"count": count, "entries": [
            {"id": e.id, "sent_at": e.sent_at, "received_at": e.received_at, "words": store.unseal(e.body_enc),
             "from": {k: v for k, v in _sender(s).items() if k in ("id", "name", "phone_ending")}}
            for e, s in reversed(found)]}


def summary(project_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """How many entries the project has and when the last one was sent; None
    when it has none."""
    if not project_id:
        return None
    store.init_db()
    with SessionLocal() as session:
        count, last = session.execute(select(func.count(), func.max(SiteEntry.sent_at)).where(
            SiteEntry.project_id == project_id)).one()
        return {"count": count, "last_sent_at": last} if count else None


# -- what comes in: inside the transaction of ``store.receive`` --------------------

def _asked(words: str) -> Optional[str]:
    """The word that stands where a link has its code, when the message has
    the form of a link's; None for a report."""
    found = _LINK.fullmatch((words or "").strip())
    return next(w for w in found.groups() if w).strip(".,;:!?()[]<>\"'").upper() if found else None


def log_of_code(session, words: str) -> Optional[SiteLog]:
    """The open site log a message asks for: it has the form of a link's, and its code is that log's."""
    code = _asked(words)
    if code is None or not _CODE.fullmatch(code):
        return None
    return session.execute(_open_logs(select(SiteLog)).where(SiteLog.code_hash == _mark(code))).scalar_one_or_none()


def _open_logs(query):
    """Without the logs of projects that were deleted and can still be restored."""
    return query.join(Project, Project.id == SiteLog.project_id).where(Project.status != "archived")


def leave(session, sender: str, at: str) -> Optional[str]:
    """The phone writes to no log from ``at`` on. The project it wrote to, or
    None. Also when it connects to an account: what it sends from then on is
    that account's question, and is kept for no project's team."""
    held = session.execute(select(SiteSender).where(
        SiteSender.wa_user_id == sender, SiteSender.state == ACTIVE).with_for_update()).scalars().all()
    for one in held:
        one.state, one.left_at = LEFT, at
    return held[0].project_id if held else None


def _changed_last(session, sender: str) -> str:
    """When the phone last joined or left a log, by the messages that did it; "" when it never did."""
    times = session.execute(select(SiteSender.joined_at, SiteSender.left_at).where(SiteSender.wa_user_id == sender)).all()
    return max((t for pair in times for t in pair if t), default="")


def _wrote_to(session, sender: str, at: str) -> Optional[SiteSender]:
    """The phone's place in the log it wrote to at ``at``: the one it writes
    to now, when it had joined by then; else one it has left since and was in
    at that time. Only in a log that is open now, of a project that is there;
    never one it is blocked in."""
    held = session.execute(_open_logs(select(SiteSender).join(SiteLog, SiteLog.project_id == SiteSender.project_id)).where(
        SiteSender.wa_user_id == sender, SiteSender.state.in_((ACTIVE, LEFT)), SiteSender.joined_at <= at).order_by(
            SiteSender.joined_at.desc()).with_for_update(of=SiteSender)).scalars().all()
    return next((one for one in held if one.state == ACTIVE or (one.left_at or "") > at), None)


def _answer(row: Inbound, kind: str, project_id: str, sender: str, in_time: bool) -> bool:
    """The row is the site log's. Its phone is told what became of it, unless
    the message is older than the 24 hours in which WhatsApp takes a reply."""
    row.kind, row.project_id = kind, project_id
    if in_time:
        row.state, row.reply_to_enc = store.NEW, store.seal(sender)
    return True


def _known(held: SiteSender, name: str, phone: str) -> None:
    if name:
        held.name_enc = store.seal(name[:MAX_NAME])
    if phone:
        held.phone_enc, held.shown_tail = store.seal(phone), phone[-4:]


def take(session, row: Inbound, message: Dict[str, Any], phone: str, today: str,
         sent: datetime, now: datetime) -> bool:
    """What the site log does with a message from a phone that is tied to no
    account. False: it is not the site log's, and the phone is an unknown
    sender. A blocked phone and a code that opens nothing are that too: they
    are told nothing about the project.

    A message is taken as it would have been when it was sent, since one can
    come late and after a later one. A link or a Leave that is older than
    what the phone has done since changes nothing, and nothing is said. A
    report is the log's that its phone wrote to when it sent it. A phone that
    asks for another project and does not get in leaves the one it wrote to:
    what it sends next is meant for the other, and is logged in neither."""
    if not on():
        return False
    sender, words, name = message["sender"], message["words"], message.get("name") or ""
    in_time, at = sent > now - store.WINDOW, utc(sent)
    if message["kind"] == store.BUTTON and words.startswith(LEAVE):
        held = session.execute(select(SiteSender).where(
            SiteSender.id == words[len(LEAVE):], SiteSender.wa_user_id == sender,
            SiteSender.state == ACTIVE).with_for_update()).scalar_one_or_none()
        if held is None:
            return False
        if at < held.joined_at:
            return True  # pressed before it joined again
        held.state, held.left_at = LEFT, at
        return _answer(row, LEFT_NOW, held.project_id, sender, in_time)
    if message["kind"] == store.TEXT and _asked(words) is not None:
        if at < _changed_last(session, sender):
            return True  # a link sent before what the phone has done since
        log = log_of_code(session, words)
        held = log and session.execute(select(SiteSender).where(
            SiteSender.project_id == log.project_id, SiteSender.wa_user_id == sender).with_for_update()).scalar_one_or_none()
        left = leave(session, sender, at)
        if log is None or (held is not None and held.state == BLOCKED):
            return left is not None and _answer(row, LEFT_NOW, left, sender, in_time)
        if held is None:
            held = SiteSender(id=uuid.uuid4().hex, project_id=log.project_id, wa_user_id=sender)
            session.add(held)
        held.state, held.joined_at, held.left_at = ACTIVE, at, None
        _known(held, name, phone)
        return _answer(row, JOINED, log.project_id, sender, in_time)
    held = _wrote_to(session, sender, at)
    if held is None:
        return False
    if held.state == ACTIVE:
        _known(held, name, phone)
    if message["kind"] != store.TEXT:
        return _answer(row, NOT_TEXT, held.project_id, sender, in_time)
    logged = session.execute(select(func.count()).select_from(SiteEntry).where(
        SiteEntry.sender_id == held.id, SiteEntry.received_at >= today)).scalar_one()
    if logged >= most_a_day():
        told, held.told_full_on = held.told_full_on == today, today
        return _answer(row, FULL, held.project_id, sender, in_time and not told)
    session.add(SiteEntry(id=uuid.uuid4().hex, project_id=held.project_id, sender_id=held.id, message_id=row.message_id,
                          body_enc=store.seal(words[:store.MAX_WORDS]), sent_at=at, received_at=row.received_at))
    return _answer(row, ENTRY, held.project_id, sender, in_time)


# -- what the phone is told ---------------------------------------------------------

def reply(row: Dict[str, Any], to: str) -> Dict[str, Any]:
    """The words for the phone, and the button under them when it just joined."""
    if row["kind"] != JOINED:
        return {"words": WORDS[row["kind"]], "buttons": []}
    with SessionLocal() as session:
        project = session.get(Project, row["project_id"])
        held = session.execute(select(SiteSender).where(
            SiteSender.project_id == row["project_id"], SiteSender.wa_user_id == to)).scalar_one_or_none()
    return {"words": f"This phone now writes to the site log of {project.name if project else 'the project'}. "
                     "Every message you send here is kept there for the project's team, with your WhatsApp name "
                     "and number. No answer comes back.",
            "buttons": [(f"{LEAVE}{held.id}", "Leave")] if held else []}
