"""Answers the phones: takes what came in, connects a phone to its user, and
sends the stored answers out.

The webhook only stores (``take_in``). A loop in the server process takes the
rows from the database. One process answers one user at a time (the lease on
their link), and each message of ours is written down before it goes, so
nothing is sent twice.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Coroutine, Dict, List, Optional, Sequence, Set, Tuple

from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from app.core import audit, deliveries, features, projects, users
from app.core.confirm import utc
from app.core.models import Delivery, WhatsAppInbound as Inbound
from app.core.offload import off_loop
from app.core.whatsapp import FEATURE, client, render, store

logger = logging.getLogger(__name__)

KIND = FEATURE.name
LOOK_S, PAIR_S = 3.0, 6.0
MAX_NAME = 512
NO_ACCESS, NOT_ALLOWED, NOT_CONNECTED, ANSWER_GONE = (
    "no_access", "project_not_allowed", "not_connected", "answer_gone")
WORDS = {
    NO_ACCESS: "You can no longer open this project.",
    NOT_ALLOWED: "This project's content may not go over WhatsApp. Its owner can allow it.",
    NOT_CONNECTED: "The phone it was to go to is no longer connected.",
    ANSWER_GONE: "The answer is no longer stored.",
    client.WINDOW_CLOSED: "WhatsApp takes free messages only for 24 hours after your last one. "
                          "Write to the number first.",
    client.NO_PAYMENT: "The WhatsApp account has no payment method.",
    client.TOO_FAST: "WhatsApp takes no more messages to this phone for now.",
    client.NO_TOKEN: "WhatsApp did not accept the service's sign-in.",
    client.TOO_LONG: "The message is longer than WhatsApp takes.",
    client.REFUSED: "WhatsApp did not take the message.",
}
#: The part that is the approved notice; those of an answer are numbered.
NOTICE = "notice"
_WORKER = uuid.uuid4().hex

_task: Optional[asyncio.Task] = None
_serving: Dict[str, asyncio.Task] = {}
_sending: Dict[str, asyncio.Task] = {}
_replying: Dict[str, asyncio.Task] = {}  # to unknown senders
_locks: Dict[str, asyncio.Lock] = {}
_woken: Optional[asyncio.Event] = None

Message = Callable[[str, Optional[str]], Awaitable[str]]


def _clock() -> datetime:
    return datetime.now(timezone.utc)


def _number(name: str, default: int) -> int:
    try:
        return max(0, int(client.setting(name) or default))
    except ValueError:
        logger.warning("%s is not a whole number; %d is used", name, default)
        return default


def site() -> str:
    from app.routers.exports import _public_base_url

    return _public_base_url()


# -- the webhook's part: store, and nothing else ----------------------------

def _part(of: Dict[str, Any], name: str) -> Dict[str, Any]:
    """One object of a webhook; what is not one is taken for empty."""
    return of[name] if isinstance(of.get(name), dict) else {}


def _list(of: Dict[str, Any], name: str) -> List[Dict[str, Any]]:
    found = of.get(name)
    return [x for x in found if isinstance(x, dict)] if isinstance(found, list) else []


def _said(of: Dict[str, Any], name: str) -> str:
    """The words or the number under a name, "" for anything else, and without
    what no database can hold: half of a character pair, and NUL."""
    found = of.get(name)
    return str(found).encode("utf-8", "ignore").decode().replace("\0", "") if isinstance(found, (str, int)) else ""


def _who(of: Dict[str, Any], name: str) -> str:
    """Meta's name or number of somebody; one longer than any of Meta's is none."""
    found = _said(of, name)
    return found if len(found) <= MAX_NAME else ""


def _message(raw: Dict[str, Any], people: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """One of Meta's messages as this service reads it, and the phone number
    when it was sent along."""
    phone = _who(raw, "from")
    sender = _who(raw, "from_user_id") or _who(people.get(phone, {}), "user_id")
    phone = phone if phone.isdigit() else ""
    kind, words = store.OTHER, ""
    if raw.get("type") == "text":
        kind, words = store.TEXT, _said(_part(raw, "text"), "body").strip()
    elif raw.get("type") == "interactive":
        part = _part(raw, "interactive")
        kind, words = store.BUTTON, _said(_part(part, "button_reply") or _part(part, "list_reply"), "id")
    try:
        sent = datetime.fromtimestamp(int(_said(raw, "timestamp")), timezone.utc)
    except (ValueError, OverflowError, OSError):
        sent = None
    moved = raw.get("type") == "system" and _said(_part(raw, "system"), "type").startswith("user_changed")
    return {"id": _said(raw, "id"), "sender": sender, "kind": kind if words else store.OTHER, "words": words,
            "moved": moved, "sent": sent}, phone


def take_in(payload: Dict[str, Any], now: Optional[datetime] = None) -> None:
    """Store each message and each report of one webhook, once. Only what was
    sent to our own number, of our own account at Meta, counts."""
    now, nth = now or _clock(), 0
    for change in (c for e in _list(payload, "entry") if _said(e, "id") == client.setting("WHATSAPP_BUSINESS_ACCOUNT_ID")
                   for c in _list(e, "changes")):
        value = _part(change, "value")
        if _said(_part(value, "metadata"), "phone_number_id") != client.setting("WHATSAPP_PHONE_NUMBER_ID"):
            continue
        people = {_said(c, "wa_id"): c for c in _list(value, "contacts")}
        for raw in _list(value, "messages"):
            if _said(raw, "id"):
                message, phone = _message(raw, people)
                store.receive(message, phone, today(now), _number("WHATSAPP_UNKNOWN_REPLIES_PER_DAY", 100),
                              now + timedelta(microseconds=nth))
                nth += 1
        for status in _list(value, "statuses"):
            ours, _, attempt = _said(status, "biz_opaque_callback_data").partition(":")
            if attempt.isdecimal() and len(attempt) < 10 and status.get("status") in (
                    deliveries.SENT, deliveries.DELIVERED, deliveries.READ, deliveries.FAILED):
                failed = status["status"] == deliveries.FAILED
                deliveries.report(ours, int(attempt), status["status"], _who(status, "id") or None,
                                  client.code_of(status.get("errors")) if failed else None)


def today(now: datetime) -> str:
    return now.astimezone(timezone.utc).strftime("%Y-%m-%d")


def wake() -> None:
    """Something came in: look now and not at the next turn of the clock."""
    if _woken is not None:
        _woken.set()


# -- sending -----------------------------------------------------------------

async def _go(row: Dict[str, Any], message: Message, to: str,
              still: Optional[Callable[[], Awaitable[Any]]] = None) -> bool:
    """Send one message for a row this process holds. True when Meta took it;
    how it ends is told by Meta's reports. Without a reply the row stays as it
    is: a report settles it, or it is not known. A message that could not be
    made never left, so its row waits again. ``still`` is asked before each
    later try and raises ``NotNow`` when it may not go any more."""
    for wait in (PAIR_S, 2 * PAIR_S, None):
        try:
            outside_id = await message(to, f"{row['id']}:{row['attempt']}")
        except client.Refused as exc:
            if exc.code == client.TOO_FAST and wait is not None:
                await asyncio.sleep(wait)
                try:
                    if still is not None:
                        await still()
                except deliveries.NotNow as no:
                    await deliveries.ended(row, deliveries.FAILED, no.code)
                    raise
                continue
            await deliveries.ended(row, deliveries.FAILED, exc.code)
            return False
        except client.Lost:
            await deliveries.noted(row)
            return False
        except Exception:
            await off_loop(deliveries.change, row, state=deliveries.WAITING, worker=None, beat_at=None)
            raise
        await off_loop(deliveries.change, row, outside_id=outside_id)
        await deliveries.noted(row)
        return True
    return False


async def _tell(held: Dict[str, Any], about: str, message: Message, place: Optional[Dict[str, Any]] = None) -> bool:
    """A message of the service itself, once for what it is about, and with the
    chat (``place``) when it belongs to one. Whether Meta has it, from this
    call or an earlier one."""
    place = place or {}
    key = f"{about}:{KIND}:{held['id']}"
    row = await off_loop(deliveries.add, deliveries.row_of(
        key, KIND, held["user_id"], project_id=place.get("project_id"),
        conversation_id=place.get("conversation_id"), message_id=None, target=held["id"], state=deliveries.WRITING))
    if row is not None:
        return await _go(row, message, held["wa_user_id"])
    (row,) = await off_loop(deliveries.rows, Delivery.key == key)
    return row["state"] in (deliveries.SENT, deliveries.DELIVERED, deliveries.READ) or (
        row["state"] == deliveries.WRITING and bool(row["outside_id"]))


def _text(words: str) -> Message:
    return lambda to, mark: client.send_text(to, words, mark)


def _buttons(words: str, buttons: Sequence[client.Button]) -> Message:
    return lambda to, mark: client.send_buttons(to, words, buttons, mark)


def _window_open(held: Dict[str, Any], now: datetime) -> bool:
    return (held["last_inbound_at"] or "") > utc(now - store.WINDOW)


async def _open_to(link_id: str, user_id: str, project_id: str, conversation_id: str,
                   auth: Dict[str, Any]) -> Dict[str, Any]:
    """The phone, when something of this chat may go to it now: it is still
    connected and the user's, and they still have the project, the export
    right and the project's allowance."""
    from app.core import agent_memory
    from app.routers import exports

    held = await off_loop(store.may_use, link_id)
    if held is None or held["user_id"] != user_id:
        raise deliveries.NotNow(KIND, NOT_CONNECTED)
    if await off_loop(agent_memory.get_conversation, conversation_id) is None:
        raise deliveries.NotNow(KIND, ANSWER_GONE)
    try:
        await off_loop(exports._check_owner, project_id, user_id)
        await off_loop(exports._require_conversation_in_project, project_id, conversation_id, auth)
    except HTTPException as exc:
        raise deliveries.NotNow(KIND, NO_ACCESS) from exc
    if not await off_loop(store.allowed, _stored_as(project_id)):
        raise deliveries.NotNow(KIND, NOT_ALLOWED)
    return held


async def _may_go(row: Dict[str, Any], auth: Dict[str, Any]) -> Dict[str, Any]:
    """The phone, when the delivery may go out now."""
    held = await _open_to(row["target"], row["user_id"], row["project_id"], row["conversation_id"], auth)
    if not _window_open(held, _clock()) and not client.setting("WHATSAPP_READY_TEMPLATE"):
        raise deliveries.NotNow(KIND, client.WINDOW_CLOSED)
    return held


async def _may_go_again(row: Dict[str, Any], auth: Dict[str, Any]) -> None:
    """Whether a press would send anything: outside the 24 hours the notice is
    all that goes, and it goes once."""
    held = await _may_go(row, auth)
    if not _window_open(held, _clock()) and any(
            p["part"] == NOTICE and p["state"] not in (deliveries.FAILED, deliveries.UNKNOWN)
            for p in await off_loop(deliveries.parts, row)):
        raise deliveries.NotNow(KIND, client.WINDOW_CLOSED)


async def _user_of(user_id: str) -> Dict[str, Any]:
    """The user as they are now, as the caller of what follows."""
    from app.dependencies import act_as

    user = await off_loop(users.get_user_by_id, user_id)
    if user is None:
        raise deliveries.NotNow(KIND, NO_ACCESS)
    return act_as(user)


async def _messages(row: Dict[str, Any]) -> List[Message]:
    """The messages of a stored answer, the same ones every time. What is
    stored has not passed the project's identity rule, which the page applies
    on the way out: it is applied here, to the words and to the sources."""
    from app.core import agent_memory
    from app.routers import exports
    from app.routers.chat import _turn_identity

    stored = await off_loop(agent_memory.get_message, row["conversation_id"], row["message_id"])
    if stored is None:
        raise deliveries.NotNow(KIND, ANSWER_GONE)
    rule = await _turn_identity(row["project_id"])
    words, cited = stored["content"] or "", stored.get("citations") or []
    if rule is not None:
        words, cited = rule.text(words), rule.deep(cited)
    project = await off_loop(exports._check_owner, row["project_id"], row["user_id"])
    pieces, in_file = render.answer(words)
    out = [_text(p) for p in pieces]
    if in_file:
        async def file(to: str, mark: Optional[str]) -> str:
            data, name = await off_loop(exports.answer_as_word, project.get("name") or "Project", words, cited,
                                        row["conversation_id"])
            return await client.send_file(to, data, name, exports.DOCX_MEDIA, mark)
        out.append(file)
    url = f"{site()}/projects/{row['project_id']}?chat={row['conversation_id']}" if site() else ""
    *before, foot = render.foot(exports.cited_lines(cited), project.get("name") or "Project", url, client.MAX_BUTTONS_TEXT)
    out += [_text(p) for p in before]
    out.append(_buttons(foot, [("projects:", "Other project")]))
    return out


async def _send(row: Dict[str, Any]) -> None:
    """One answer at a time to one phone, so its messages stay together. After
    a fault what waits still waits: it is tried again once this process is
    silent, until it is too old (``deliveries.TOO_LATE``)."""
    async with _locks.setdefault(row["target"], asyncio.Lock()):
        try:
            await _send_parts(row)
        except deliveries.NotNow as exc:
            await deliveries.break_off(row, exc.code)
            await _say_why(row, exc.code)
        except Exception:  # noqa: BLE001 -- logged; the row keeps what is left to do
            logger.exception("whatsapp: delivery %s broke off", row["id"])


async def _say_why(row: Dict[str, Any], code: str) -> None:
    """An answer asked for from the phone that may not go there any more: the
    phone is told so once, where it may still be written to."""
    held = await off_loop(store.may_use, row["target"])
    if held is not None and _window_open(held, _clock()):
        await _tell(held, f"{row['id']}:why", _text(WORDS[code]), row)


async def _send_parts(row: Dict[str, Any]) -> None:
    """Send what a whole, held by this process, still lacks: its parts in
    order, each written down before it goes. Outside the 24 hours the one part
    is the approved notice, which carries nothing of the project. What goes is
    decided by the time now: a notice that still waits makes room for the
    answer. The parts of the answer are written down beside the notice and end
    as not sent, so that the whole never shows as arrived when only the notice
    did, and a later press sends them."""
    async def may() -> Dict[str, Any]:  # the user is read anew each time: a role may be taken away too
        return await _may_go(row, await _user_of(row["user_id"]))

    held = await may()
    in_time = _window_open(held, _clock())
    messages: Dict[str, Message] = {str(n): m for n, m in enumerate(await _messages(row), 1)}
    answer = list(messages)
    if not in_time:
        messages = {NOTICE: lambda to, mark: client.send_notice(to, client.setting("WHATSAPP_READY_TEMPLATE"), mark)}

    async def still() -> None:
        now_held = await may()
        if in_time and not _window_open(now_held, _clock()):
            raise deliveries.NotNow(KIND, client.WINDOW_CLOSED)
    parts = await off_loop(deliveries.parts, row)
    other = [p for p in parts if p["state"] == deliveries.WAITING and p["part"] not in messages]
    there = {p["part"] for p in parts}
    if other or not there.intersection(answer):
        parts = await off_loop(deliveries.split, row, [n for n in dict.fromkeys([*answer, *messages]) if n not in there], None,
                               other if in_time else [])
    # After the notice, not before it: what breaks off in between still waits.
    later = [p for p in parts if p["state"] == deliveries.WAITING and p["part"] not in messages]
    for part in parts:
        if part["state"] != deliveries.WAITING or part in later:
            continue
        if not await off_loop(deliveries.change, row, beat_at=utc()):
            return  # another process has it
        held = await may()  # each part is asked anew: much can change between two
        if in_time and not _window_open(held, _clock()):
            await _send_parts(row)  # the 24 hours ended between two parts: the notice goes now
            return
        if await off_loop(deliveries.take, part):
            await _go(part, messages[part["part"]], held["wa_user_id"], still)
    for part in later:
        await deliveries.ended(part, deliveries.FAILED, client.WINDOW_CLOSED)
    await off_loop(deliveries.settle, row["key"])


async def deliver(row: Dict[str, Any], clock=_clock) -> None:
    """One whole, once: the process that takes it sends it."""
    if not await off_loop(deliveries.take, row, clock()):
        return
    await _send(row)


def _place(user_id: str) -> Optional[deliveries.Place]:
    held = store.link_of(user_id)
    held = store.may_use(held["id"]) if held else None
    if held is None:
        return None
    return deliveries.Place(KIND, held["id"], "WhatsApp" + (
        f", the phone ending {held['shown_tail']}" if held["shown_tail"] else ""), "WhatsApp")


deliveries.register(deliveries.Sender(KIND, KIND, _place, _may_go_again, _send, WORDS))


# -- unknown senders and connecting -------------------------------------------

def _fixed_reply() -> str:
    return ("This number answers people who use The Shovel. To connect this phone, sign in"
            f"{' at ' + site() if site() else ''}, open WhatsApp there, and send the code it shows.")


async def _reply_to_stranger(row: Dict[str, Any]) -> None:
    """The one fixed reply. A process that dies here sends no second one."""
    if not await off_loop(store.move, row["message_id"], store.NEW, state=store.RUNNING):
        return
    await _send_fixed(store.unseal(row["reply_to_enc"]))
    await off_loop(store.move, row["message_id"], store.RUNNING, state=store.DONE, reply_to_enc=None)


async def _send_fixed(to: str) -> None:
    outcome = "sent"
    try:
        await client.send_text(to, _fixed_reply())
    except (client.Refused, client.Lost) as exc:
        outcome = type(exc).__name__.lower()
    await audit.arecord("whatsapp_fixed_reply", outcome=outcome)


async def _ask_to_connect(held: Dict[str, Any], row: Dict[str, Any]) -> None:
    user = await off_loop(users.get_user_by_id, held["user_id"])
    await _tell(held, row["message_id"], _buttons(
        f"Connect this phone to {render.hidden(user and user['email'])}?",
        [(f"connect:{held['id']}", "Connect"), (f"notme:{held['id']}", "Not me")]))


async def _connecting(held: Dict[str, Any], row: Dict[str, Any], now: datetime) -> None:
    """What the phone answered while it is not connected yet. A yes that comes
    after the code ran out ends as a no: a new code is needed either way."""
    what = store.unseal(row["body_enc"])
    if what == f"connect:{held['id']}" and held["state"] in (store.PENDING, store.CLAIMED):
        if (held["code_expires_at"] or "") <= utc(now):
            await _not_theirs(held, now)
            return
        await off_loop(store.move_link, held["id"], store.PENDING, state=store.CLAIMED)
        await _tell(held, row["message_id"], _text("Now press Yes on the page to finish."))
    elif what == f"notme:{held['id']}":
        await _not_theirs(held, now)


async def _not_theirs(held: Dict[str, Any], now: datetime) -> None:
    """Take the phone off, and send it the one fixed reply when it may go."""
    to = await off_loop(store.refuse, held["id"], today(now), _number("WHATSAPP_UNKNOWN_REPLIES_PER_DAY", 100))
    if to:
        await _send_fixed(to)


# -- the projects it asks in -----------------------------------------------------

def _stored_as(project_id: Optional[str]) -> str:
    return projects.storage_project_id(project_id) if project_id else ""


def open_projects(user_id: str) -> List[Dict[str, Any]]:
    """The user's projects whose content may go over WhatsApp, one that the
    page's list leaves out included: it was allowed by hand."""
    may, found = store.allowed_projects(), {}
    for p in projects.list_projects(user_id, include_admin_approved=True, include_hidden=True):
        if (stored := _stored_as(p["id"])) in may:
            found.setdefault(stored, p)  # one project can be listed under two names
    return list(found.values())


async def _offer_projects(held: Dict[str, Any], about: str) -> None:
    found = await off_loop(open_projects, held["user_id"])
    if not found:
        await _tell(held, about, _text(
            "None of your projects may be read on WhatsApp yet. A project's owner allows it under Calendar, on the project's page."))
        return
    more = (f" These are {client.MAX_LIST} of your {len(found)}; choose another one on the page."
            if len(found) > client.MAX_LIST else "")
    rows = [(f"project:{p['id']}", p["name"]) for p in found]
    await _tell(held, about, lambda to, mark: client.send_list(
        to, f"Which project is this about?{more}", "Projects", rows, mark))


async def _in_an_open_project(project_id: Optional[str], user_id: str) -> bool:
    return bool(project_id) and await off_loop(store.allowed, _stored_as(project_id)) \
        and await off_loop(projects.can_access_project, project_id, user_id, True)


async def _press(held: Dict[str, Any], row: Dict[str, Any], now: datetime) -> None:
    """A button of ours on a connected phone. Its id says what it is about; a
    typed word never does."""
    what, _, rest = store.unseal(row["body_enc"]).partition(":")
    about = row["message_id"]
    if what == "project":
        found = next((p for p in await off_loop(open_projects, held["user_id"]) if p["id"] == rest), None)
        if found is not None:
            await off_loop(store.choose_project, held["id"], rest, row["received_at"])
        await _tell(held, about, _text(f"This phone asks in {found['name']} now." if found else WORDS[NOT_ALLOWED]))
    elif what == "projects":
        await _offer_projects(held, about)
    elif what == "notme" and rest == held["id"]:
        await _not_theirs(held, now)


# -- one user, by one process ---------------------------------------------------

async def _serve(link_id: str, clock) -> None:
    """Everything that waits for this link, in the order it came. Each is
    looked at anew: the one before it can have changed the link."""
    try:
        while True:
            held = await off_loop(store.link, link_id)
            rows = await off_loop(store.inbound, Inbound.link_id == link_id, Inbound.state == store.NEW)
            if held is None or not rows:
                return
            connected = await off_loop(store.may_use, link_id) is not None
            row = rows[0]
            try:
                await _quick(held, row, connected, clock())
            except OperationalError as exc:  # the database is away: it is taken at a later look
                logger.warning("whatsapp: message %s waits (%s)", row["message_id"], type(exc).__name__)
                return
            except Exception:  # noqa: BLE001 -- one message that broke never holds up the rest
                logger.exception("whatsapp: message %s broke off", row["message_id"])
            await off_loop(store.move, row["message_id"], store.NEW, state=store.DONE, body_enc=None)
    finally:
        await off_loop(store.give_lease_back, link_id, _WORKER)


async def _quick(held: Dict[str, Any], row: Dict[str, Any], connected: bool, now: datetime) -> None:
    about = row["message_id"]
    if row["kind"] == store.CONNECT and connected:
        await _tell(held, about, _text(
            "This phone is already connected to an account. Disconnect it there first, then send the code again."))
    elif row["kind"] == store.CONNECT:
        if held["state"] == store.PENDING:
            await _ask_to_connect(held, row)
    elif row["kind"] == store.BUTTON:
        await (_press if connected else _connecting)(held, row, now)
    elif connected and not await _in_an_open_project(held["project_id"], held["user_id"]):
        await _offer_projects(held, about)
    elif connected:
        await _tell(held, about, _text("This phone is connected. Questions are answered on the page, not here."))


# -- the loop ---------------------------------------------------------------------

def _start(held: Dict[str, asyncio.Task], key: str, work: Coroutine[Any, Any, None]) -> None:
    """In a context of its own and empty: nothing of another user reaches it.
    What is still at work on ``key`` is left to it."""
    if key in held:
        work.close()
        return

    async def carry() -> None:
        try:
            await work
        except Exception:  # noqa: BLE001 -- the rows say where it stands; the next look goes on
            logger.exception("whatsapp: work on %s broke off", key)

    task = asyncio.create_task(carry(), name=f"whatsapp-{key}", context=contextvars.Context())
    held[key] = task
    task.add_done_callback(lambda t: held.pop(key, None) if held.get(key) is t else None)


async def look(clock=_clock) -> None:
    """One look: close what is too old, then take what waits."""
    now = clock()
    await off_loop(deliveries.clean_up, now)
    for row in await off_loop(store.inbound, Inbound.kind == store.STRANGER, Inbound.state.in_((store.NEW, store.RUNNING))):
        silent = row["received_at"] < utc(now - store.LEASE)
        if row["state"] == store.NEW and not (silent and row["received_at"][:10] != today(now)):
            _start(_replying, row["message_id"], _reply_to_stranger(row))
        elif silent:  # its process died, or its day is over: no second reply, and not two in one day
            await off_loop(store.move, row["message_id"], row["state"], state=store.DONE, reply_to_enc=None)
    open_rows = await off_loop(store.inbound, Inbound.link_id.is_not(None), Inbound.state == store.NEW)
    for link_id in dict.fromkeys(r["link_id"] for r in open_rows):
        if link_id not in _serving and await off_loop(store.take_lease, link_id, _WORKER, now):
            _start(_serving, link_id, _serve(link_id, clock))
    for whole in await off_loop(deliveries.to_send, KIND, now):
        if whole["id"] not in _sending and whole["target"] not in _serving:
            _start(_sending, whole["id"], deliver(whole, clock))


async def _loop() -> None:
    global _woken
    _woken = asyncio.Event()
    logger.info("whatsapp started")
    while True:
        _woken.clear()
        try:
            await look()
        except Exception:  # noqa: BLE001 -- the loop outlives one bad look
            logger.exception("whatsapp: a look failed; the next one tries again")
        try:
            await asyncio.wait_for(_woken.wait(), LOOK_S)
        except asyncio.TimeoutError:
            continue


def start() -> None:
    global _task
    if features.on(KIND) and (_task is None or _task.done()):
        _task = asyncio.create_task(_loop(), name="whatsapp")


async def stop() -> None:
    """Stop looking and stop what runs: the rows stay, and the next process
    reads them back."""
    global _task
    tasks: Set[asyncio.Task] = {t for t in (_task, *_serving.values(), *_sending.values(), *_replying.values()) if t is not None}
    _task = None
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
