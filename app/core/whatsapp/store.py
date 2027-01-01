"""What WhatsApp keeps: connected phones, allowed projects, what came in.

Every change that decides something is one conditional update or one
transaction, so a webhook that comes twice, a second process or a restart does
nothing twice. Addresses and words are encrypted. Of an unknown sender only a
keyed hash is kept, and that they got the fixed reply that day.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import re
import secrets
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import and_, delete, event, false, func, or_, select, text as sql_text, update
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError, StatementError

from app.core import agent_memory, deliveries, features, file_crypto, users
from app.core.confirm import utc
from app.core.db import SessionLocal, engine, get_database_url
from app.core.models import (Project, SiteEntry, SiteLog, SiteSender, WhatsAppInbound as Inbound, WhatsAppLink as Link,
                             WhatsAppProject, WhatsAppStranger as Stranger, User)
from app.core.whatsapp import LINE, client

logger = logging.getLogger(__name__)

PENDING, CLAIMED, ACTIVE, SUSPENDED = "pending", "claimed", "active", "suspended"
NEW, HELD, RUNNING, INTERRUPTED, DONE = "new", "held", "running", "interrupted", "done"
TEXT, BUTTON, CONNECT, STRANGER, OTHER = "text", "button", "connect", "stranger", "other"

CODE_MINUTES = 10
LEASE = timedelta(minutes=3)
WINDOW = timedelta(hours=24)
KEEP = timedelta(days=30)
MAX_WORDS = 20_000

_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_CODE = re.compile(r"\b[A-HJ-NP-Z2-9]{5}-[A-HJ-NP-Z2-9]{5}\b")
_TABLES = (Link, WhatsAppProject, Inbound, Stranger, SiteLog, SiteSender, SiteEntry)
_initialized_for_url: Optional[str] = None
_init_lock = threading.Lock()


def init_db() -> None:
    """Create the tables if absent (SQLite and tests; Postgres uses Alembic)."""
    global _initialized_for_url
    url = get_database_url()
    if _initialized_for_url == url:
        return
    from app.core import projects

    with _init_lock:  # two first calls at once must not both create them
        users.init_db()
        projects.init_db()
        deliveries.init_db()
        for table in _TABLES:
            table.__table__.create(bind=engine, checkfirst=True)
        _initialized_for_url = url


def _now(now: Optional[datetime]) -> datetime:
    return now or datetime.now(timezone.utc)


def _dict(row: Any) -> Dict[str, Any]:
    return {c.name: getattr(row, c.name) for c in row.__table__.columns}


def seal(text: str) -> str:
    return base64.b64encode(file_crypto.encrypt_bytes(text.encode("utf-8"))).decode("ascii")


def unseal(sealed: Optional[str]) -> str:
    return file_crypto.decrypt_bytes(base64.b64decode(sealed)).decode("utf-8") if sealed else ""


def _keyed(what: str, value: str) -> str:
    key = client.setting("WHATSAPP_APP_SECRET").encode("utf-8")
    return hmac.new(key, f"{what}:{value}".encode("utf-8"), hashlib.sha256).hexdigest()


def mark_of(sender: str) -> str:
    """How a person who is connected to no account is named where their
    address may not stand."""
    return _keyed("sender", sender)


def about(message_id: str) -> str:
    """How a message is named here, and nowhere otherwise: Meta's own id of it
    can be read back to the phone number."""
    return _keyed("message", message_id)


def _alone(session, what: str) -> None:
    """One transaction at a time from here on. SQLite has one writer anyway."""
    if session.get_bind().dialect.name == "postgresql":
        session.execute(sql_text("SELECT pg_advisory_xact_lock(hashtextextended(:what, 0))"),
                        {"what": f"whatsapp:{what}"})


@event.listens_for(Engine, "handle_error")
def _no_words_in_an_error(context: Any) -> None:
    """While the number is connected, the values of a statement that failed
    do not stand in the error's text, and so in no log: they can be a
    person's words."""
    if isinstance(context.sqlalchemy_exception, StatementError) and features.on(LINE.name):
        context.sqlalchemy_exception.hide_parameters = True


# -- the phone a user connects --------------------------------------------

def link_of(user_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.execute(select(Link).where(Link.user_id == user_id)).scalar_one_or_none()
        return _dict(row) if row is not None else None


def link(link_id: Optional[str]) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.get(Link, link_id) if link_id else None
        return _dict(row) if row is not None else None


def new_code(user_id: str, password_mark: str, time_zone: str, now: Optional[datetime] = None) -> Optional[str]:
    """A one-use code; only its hash is kept. None while a phone is connected:
    it is taken off first."""
    init_db()
    now = _now(now)
    code = "".join(secrets.choice(_LETTERS) for _ in range(10))
    code = f"{code[:5]}-{code[5:]}"
    with SessionLocal() as session:
        _alone(session, f"link:{user_id}")
        session.execute(delete(Link).where(Link.user_id == user_id, Link.state != ACTIVE))
        if session.execute(select(Link.id).where(Link.user_id == user_id)).first():
            return None
        session.add(Link(id=uuid.uuid4().hex, user_id=user_id, state=PENDING, code_hash=_keyed("code", code),
                         code_expires_at=utc(now + timedelta(minutes=CODE_MINUTES)), password_mark=password_mark,
                         time_zone=time_zone, created_at=utc(now)))
        session.commit()
    return code


def unlink(user_id: str) -> bool:
    init_db()
    with SessionLocal() as session:
        gone = session.execute(delete(Link).where(Link.user_id == user_id)).rowcount
        session.commit()
        return bool(gone)


def move_link(link_id: str, was: str, **values: Any) -> bool:
    with SessionLocal() as session:
        moved = session.execute(update(Link).where(Link.id == link_id, Link.state == was).values(**values)).rowcount
        session.commit()
        return moved == 1


def connect(user_id: str, now: Optional[datetime] = None) -> bool:
    """The user's last yes on the page, to a phone that said yes itself."""
    held = link_of(user_id)
    return bool(held and held["code_expires_at"] and held["code_expires_at"] > utc(_now(now))
                and move_link(held["id"], CLAIMED, state=ACTIVE, code_expires_at=None))


def _suspended_by_password(session, held: Link) -> bool:
    """A password changed since the phone was connected suspends it. Signing
    out does not: it ends the sessions of the page (``users.end_sessions``)."""
    user = session.get(User, held.user_id)
    if user is not None and users.password_fingerprint({"salt": user.salt, "password_hash": user.password_hash}) == held.password_mark:
        return False
    held.state = SUSPENDED
    return True


def may_use(link_id: str) -> Optional[Dict[str, Any]]:
    """The link while its phone is connected and the password is still the
    one it was connected under, else None."""
    init_db()
    with SessionLocal() as session:
        held = session.get(Link, link_id)
        if held is None or held.state != ACTIVE:
            return None
        if _suspended_by_password(session, held):
            session.commit()
            return None
        return _dict(held)


def refuse(link_id: str, today: str, most_a_day: int) -> Optional[str]:
    """The phone said that it is not theirs, or said yes too late: the
    connection is gone, also a finished one. The address of the fixed reply when one may still go."""
    with SessionLocal() as session:
        held = session.execute(select(Link).where(Link.id == link_id).with_for_update()).scalar_one_or_none()
        if held is None or not held.wa_user_id:
            return None
        sender = held.wa_user_id
        session.delete(held)
        session.flush()
        to = sender if _may_reply(session, sender, today, most_a_day) else None
        session.commit()
        return to


# -- the projects whose content may go there -------------------------------

def allow_project(project_id: str, user_id: str, allowed: bool, now: Optional[datetime] = None) -> bool:
    """Asked many times at once, each is done and none breaks another. False:
    there is no such project any more."""
    init_db()
    with SessionLocal() as session:
        if allowed:
            insert = postgresql.insert if session.get_bind().dialect.name == "postgresql" else sqlite.insert
            wish = insert(WhatsAppProject).values(
                project_id=project_id, allowed_by=user_id, allowed_at=utc(_now(now))).on_conflict_do_nothing()
        else:
            wish = delete(WhatsAppProject).where(WhatsAppProject.project_id == project_id)
        try:
            session.execute(wish)
            session.commit()
        except IntegrityError:  # it stands on a project, and that one went
            logger.info("a project went while it was allowed on WhatsApp")
            return False
        return session.get(Project, project_id) is not None


def allowed_projects() -> set:
    init_db()
    with SessionLocal() as session:
        return set(session.execute(select(WhatsAppProject.project_id)).scalars())


def allowed(project_id: Optional[str]) -> bool:
    init_db()
    with SessionLocal() as session:
        return bool(project_id) and session.get(WhatsAppProject, project_id) is not None


# -- what comes in ----------------------------------------------------------

def receive(message: Dict[str, Any], phone: str, today: str, most_a_day: int,
            now: Optional[datetime] = None, asking: bool = True) -> None:
    """Store one message, once, and decide in the same transaction what may
    answer it. ``message``: ``id``, ``sender`` (Meta's id of the person),
    ``kind``, ``words`` and ``sent``, when the person sent it, or None: a
    message can come days late. ``phone`` may be missing. ``asking`` off:
    users do not ask from their phones, so nothing is asked, connected or
    answered, and no reply goes to an unknown sender; a site log still takes
    what is its own."""
    from app.core.whatsapp import site_log

    init_db()
    now = _now(now)
    sent = min(message.get("sent") or now, now)
    sender, words = message["sender"], message["words"]
    with SessionLocal() as session:
        row = Inbound(message_id=about(message["id"]), kind=OTHER, state=DONE, sent_at=utc(sent),
                      received_at=now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"))
        session.add(row)
        try:
            session.flush()  # the second time ends here
        except IntegrityError:
            session.rollback()
            return
        _alone(session, f"sender:{sender}")
        if phone:
            _alone(session, f"number:{phone}")
        held = _changed_hands(session, sender, phone, message["moved"])
        if asking and held is not None and held.state == ACTIVE:
            if not _suspended_by_password(session, held):
                row.link_id, row.kind, row.state = held.id, message["kind"], NEW
                if _link_of_code(session, words, now) is not None:
                    row.kind = CONNECT  # another account's code: no question, and that code is not used up
                elif site_log.on() and message["kind"] == TEXT and site_log.log_of_code(session, words) is not None:
                    row.kind = site_log.CONNECTED  # a site log's link: no question, and this phone joins nothing
                else:
                    row.project_id, row.conversation_id = held.project_id, held.conversation_id
                    row.body_enc = seal(words[:MAX_WORDS]) if words else None
                held.last_inbound_at = max(held.last_inbound_at or "", utc(sent))
                session.commit()
                return
        if asking and held is not None and message["kind"] == BUTTON and (
                held.state in (PENDING, CLAIMED) or held.state == SUSPENDED and words == f"notme:{held.id}"):
            row.link_id, row.kind, row.state, row.body_enc = held.id, BUTTON, NEW, seal(words)
        elif sender and not message["moved"]:
            asked = _link_of_code(session, words, now) if asking else None
            if asked is not None:
                session.flush()  # a connection just suspended here is one of those that go
                session.execute(delete(Link).where(Link.wa_user_id == sender, Link.state != ACTIVE,
                                                   Link.id != asked.id))
                asked.wa_user_id, asked.code_hash = sender, None
                asked.phone_enc, asked.shown_tail = (seal(phone), phone[-4:]) if phone else (None, None)
                asked.last_inbound_at = utc(sent)
                row.link_id, row.kind, row.state = asked.id, CONNECT, NEW
                site_log.leave(session, sender, utc(sent))  # it asks for an account now: no log keeps what it sends
            elif held is None and site_log.take(session, row, message, phone, today, sent):
                pass  # the site log of a project has it; never of a phone that is tied to an account, in whatever state
            elif asking and sent > now - WINDOW and _may_reply(session, sender, today, most_a_day):
                row.kind, row.state, row.reply_to_enc = STRANGER, NEW, seal(sender)
        session.commit()


def _changed_hands(session, sender: str, phone: str, moved: bool) -> Optional[Link]:
    """The sender's connection, after every connection this message speaks
    against is suspended, finished or not: Meta says the person or the number
    ``moved``, the person writes from another number, or another person writes
    from the number."""
    held = None
    for one in session.execute(select(Link).where(or_(
            Link.wa_user_id == sender if sender else false(), Link.id.in_(_of_number(session, phone)))).order_by(
                Link.id).with_for_update()).scalars().all():  # a press just taken moves the phone
        own = bool(sender) and one.wa_user_id == sender
        held = one if own else held
        if moved or (phone and one.phone_enc and unseal(one.phone_enc) != phone if own else sender):
            one.state, one.code_hash = SUSPENDED, None
        elif own and phone and not one.phone_enc:
            one.phone_enc, one.shown_tail = seal(phone), phone[-4:]  # it was not sent along until now
    return held


def _of_number(session, phone: str) -> List[str]:
    """Every connection of a number. Numbers are kept sealed, so those that
    end the same are opened."""
    return [link_id for link_id, sealed in session.execute(select(Link.id, Link.phone_enc).where(
        Link.shown_tail == phone[-4:], Link.phone_enc.is_not(None))) if unseal(sealed) == phone] if phone else []


def _link_of_code(session, words: str, now: datetime) -> Optional[Link]:
    """The waiting connection whose code is in the message. A code works once,
    until it runs out, and not from a phone another person has connected."""
    for code in _CODE.findall((words or "").upper())[:3]:
        found = session.execute(select(Link).where(
            Link.code_hash == _keyed("code", code), Link.state == PENDING,
            Link.code_expires_at > utc(now)).with_for_update()).scalar_one_or_none()
        if found is not None:
            return found
    return None


def _may_reply(session, sender: str, today: str, most: int) -> bool:
    """One fixed reply a day to one unknown sender, and ``most`` to all."""
    _alone(session, "strangers")
    who = mark_of(sender)
    known = session.get(Stranger, who)
    if known is not None and known.replied_on == today:
        return False
    if session.execute(select(func.count()).select_from(Stranger).where(
            Stranger.replied_on == today)).scalar_one() >= most:
        return False
    if known is None:
        session.add(Stranger(sender_hash=who, replied_on=today))
    else:
        known.replied_on = today
    return True


def inbound(*where: Any, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        return [_dict(r) for r in session.execute(select(Inbound).where(*where).order_by(
            Inbound.received_at, Inbound.message_id).limit(limit)).scalars().all()]


def move(message_id: str, was: str, **values: Any) -> bool:
    with SessionLocal() as session:
        moved = session.execute(update(Inbound).where(
            Inbound.message_id == message_id, Inbound.state == was).values(**values)).rowcount
        session.commit()
        return moved == 1


class NoRoom(Exception):
    """So many questions of phones run already."""


def begin(message_id: str, most: int, now: datetime) -> Optional[Dict[str, Any]]:
    """Take one new question to ask it now: its row as it stands then, None
    when it does not wait any more. ``NoRoom`` when ``most`` run, whichever
    process asks them; one whose process died is not counted."""
    with SessionLocal() as session:
        _alone(session, "turns")
        taken = session.execute(update(Inbound).where(  # first, so that SQLite counts with no other writer beside it
            Inbound.message_id == message_id, Inbound.state == NEW).values(state=RUNNING)).rowcount
        if not taken:
            return None
        runs = session.execute(select(func.count()).select_from(Inbound).join(Link, Link.id == Inbound.link_id).where(
            Inbound.kind == TEXT, Inbound.state == RUNNING, Inbound.message_id != message_id,
            Link.turn_lease_until > utc(now))).scalar_one()
        if runs >= most:
            session.rollback()
            raise NoRoom
        row = _dict(session.get(Inbound, message_id))
        session.commit()
        return row


def end_waiting(link_id: str, message_id: str) -> bool:
    """End one question of this phone that is not asked yet, whatever it waits for."""
    with SessionLocal() as session:
        ended = session.execute(update(Inbound).where(
            Inbound.message_id == message_id, Inbound.link_id == link_id, Inbound.state.in_((NEW, HELD))).values(
                state=DONE, body_enc=None)).rowcount
        session.commit()
        return ended == 1


def said(message_id: str, question_id: str) -> bool:
    """The question is stored in the chat: its words are not kept here."""
    return move(message_id, RUNNING, said_id=question_id, body_enc=None)


def answered(row: Dict[str, Any], held: Dict[str, Any], answer_id: str, now: Optional[datetime] = None) -> bool:
    """The question is done and its answer is to go to the phone, in one
    transaction."""
    with SessionLocal() as session:
        if not session.execute(update(Inbound).where(
                Inbound.message_id == row["message_id"], Inbound.state == RUNNING).values(
                    state=DONE, body_enc=None, said_id=row["said_id"])).rowcount:
            return False
        key = f"{answer_id}:whatsapp:{held['id']}"
        if session.execute(select(deliveries.Delivery.id).where(deliveries.Delivery.key == key)).first() is None:
            session.add(deliveries.row_of(
                key, "whatsapp", held["user_id"], project_id=row["project_id"],
                conversation_id=row["conversation_id"], message_id=answer_id, target=held["id"], now=now))
        session.commit()
        return True


# -- one process answers one user -------------------------------------------

def take_lease(link_id: str, worker: str, now: datetime) -> bool:
    """Also how a lease is kept: the holder takes it again."""
    with SessionLocal() as session:
        taken = session.execute(update(Link).where(Link.id == link_id, or_(
            Link.turn_owner.is_(None), Link.turn_owner == worker, Link.turn_lease_until < utc(now))).values(
                turn_owner=worker, turn_lease_until=utc(now + LEASE))).rowcount
        session.commit()
        return taken == 1


def give_lease_back(link_id: str, worker: str) -> None:
    with SessionLocal() as session:
        session.execute(update(Link).where(Link.id == link_id, Link.turn_owner == worker).values(
            turn_owner=None, turn_lease_until=None))
        session.commit()


def _asked_since(link_id: str, pressed_at: Optional[str]):
    """The questions written after a press that is only now taken: they were
    meant for where it leads."""
    return and_(Inbound.link_id == link_id, Inbound.kind == TEXT, Inbound.state == NEW,
                Inbound.received_at > pressed_at if pressed_at else false())


def choose_project(link_id: str, project_id: str, pressed_at: Optional[str] = None) -> bool:
    """The user's choice, on the phone (``pressed_at``: when that press came)
    or on the page: a new chat when it is another project. The questions that
    waited for a choice are asked there now; one that came before it, while a
    project was chosen, stays with that one. Whether any is asked there now."""
    with SessionLocal() as session:
        held = session.execute(select(Link).where(Link.id == link_id).with_for_update()).scalar_one_or_none()
        if held is None:
            return False
        if held.project_id != project_id:
            held.project_id, held.conversation_id = project_id, agent_memory.new_workspace_chat_id(project_id)
        asked = session.execute(update(Inbound).where(Inbound.link_id == link_id, Inbound.kind == TEXT, or_(
            Inbound.state == HELD, and_(Inbound.state == NEW, Inbound.project_id.is_(None)),
            _asked_since(link_id, pressed_at))).values(
                state=NEW, project_id=project_id, conversation_id=held.conversation_id)).rowcount
        session.commit()
        return bool(asked)


def new_chat(link_id: str, pressed_at: Optional[str] = None) -> None:
    """What the phone asks after this press goes in a new chat of its project."""
    with SessionLocal() as session:
        held = session.execute(select(Link).where(Link.id == link_id).with_for_update()).scalar_one_or_none()
        if held is not None and held.project_id:
            held.conversation_id = agent_memory.new_workspace_chat_id(held.project_id)
            session.execute(update(Inbound).where(_asked_since(link_id, pressed_at)).values(
                project_id=held.project_id, conversation_id=held.conversation_id))
        session.commit()


def forget_chat(conversation_id: str) -> None:
    """The chat was cleared or deleted: no word of it stays here. The rows do,
    because they stop a message that comes twice. What was still to be asked
    there, now or later, goes in a new chat. A question that runs there ends:
    its process finds its row done and without a chat."""
    init_db()
    with SessionLocal() as session:
        links = Link.conversation_id == conversation_id
        waiting = and_(Inbound.conversation_id == conversation_id, Inbound.state.in_((NEW, HELD)))
        project_id = session.execute(select(Link.project_id).where(links)).scalars().first() or session.execute(
            select(Inbound.project_id).where(waiting)).scalars().first()
        if project_id:
            fresh = agent_memory.new_workspace_chat_id(project_id)
            session.execute(update(Link).where(links).values(conversation_id=fresh))
            session.execute(update(Inbound).where(waiting).values(conversation_id=fresh))
        session.execute(update(Inbound).where(
            Inbound.conversation_id == conversation_id, Inbound.state.in_((INTERRUPTED, RUNNING))).values(
                state=DONE, body_enc=None, conversation_id=None))
        session.commit()


def interrupted(row: Dict[str, Any], held: Dict[str, Any], question_id: Optional[str],
                now: Optional[datetime] = None) -> bool:
    """The process of a running question died before an answer was stored. The
    question whether to ask again is written down in the same transaction."""
    with SessionLocal() as session:
        if not session.execute(update(Inbound).where(
                Inbound.message_id == row["message_id"], Inbound.state == RUNNING).values(
                    state=INTERRUPTED, said_id=question_id,
                    **({"body_enc": None} if question_id else {}))).rowcount:
            return False
        nth = session.execute(select(func.count()).select_from(deliveries.Delivery).where(
            deliveries.Delivery.key.startswith(again_key(row["message_id"]), autoescape=True))).scalar_one()
        session.add(deliveries.row_of(
            f"{again_key(row['message_id'])}{nth + 1}", "whatsapp", held["user_id"], project_id=row["project_id"],
            conversation_id=row["conversation_id"], message_id=None, target=held["id"], now=now))
        session.commit()
        return True


def again_key(message_id: str) -> str:
    return f"{message_id}:again:"


def clean_up(now: Optional[datetime] = None) -> Dict[str, int]:
    """Rows older than ``KEEP``, and each connection that was not finished
    while its code was good, with the number and Meta's id of who sent it. Only
    a finished one has no time on it any more (``connect``), so what became of
    it meanwhile is not asked."""
    init_db()
    old = _now(now) - KEEP
    with SessionLocal() as session:
        gone = {"unfinished": session.execute(delete(Link).where(
                    Link.code_expires_at < utc(_now(now)))).rowcount,
                "inbound": session.execute(delete(Inbound).where(Inbound.received_at < utc(old))).rowcount,
                "strangers": session.execute(delete(Stranger).where(
                    Stranger.replied_on < old.strftime("%Y-%m-%d"))).rowcount}
        session.commit()
        return gone
