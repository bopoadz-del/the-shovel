"""Answers the phones: takes what came in, asks through the one door of a turn,
and sends the stored answers out.

The webhook only stores (``take_in``). A loop in the server process, because a
running turn and its Stop live there, takes the rows from the database. One
process answers one user at a time (the lease on their link), so nothing is
asked or sent twice, and whatever dies half way is read back before anything
is done again.
"""
from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Coroutine, Dict, List, Optional, Sequence, Set, Tuple

from fastapi import HTTPException
from sqlalchemy.exc import OperationalError

from app.core import ask, audit, confirm, deliveries, features, projects, turn_facts, turn_gate, users
from app.core.confirm import utc
from app.core.models import Delivery, WhatsAppInbound as Inbound
from app.core.offload import off_loop
from app.core.whatsapp import FEATURE, client, render, site_log, store

logger = logging.getLogger(__name__)

KIND = FEATURE.name
LOOK_S, BEAT_S, PAIR_S = 3.0, 30.0, 6.0
NO_ACCESS, NOT_ALLOWED, NOT_CONNECTED, NO_ITEM, ANSWER_GONE = (
    "no_access", "project_not_allowed", "not_connected", "item_gone", "answer_gone")
WORDS = {
    NO_ACCESS: "You can no longer open this project.",
    NOT_ALLOWED: "This project's content may not go over WhatsApp. Its owner can allow it.",
    NOT_CONNECTED: "The phone it was to go to is no longer connected.",
    NO_ITEM: "The timed question was paused, stopped or removed, or no longer sends to this phone.",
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
MAX_NAME = 512
_WORKER = uuid.uuid4().hex

_task: Optional[asyncio.Task] = None
_serving: Dict[str, asyncio.Task] = {}
_sending: Dict[str, asyncio.Task] = {}
_replying: Dict[str, asyncio.Task] = {}  # to unknown senders, and whether to ask again
_turns: Dict[str, Dict[str, Any]] = {}  # link id -> the row whose question runs here
_shown: Set[str] = set()  # the cards this process has shown on a phone, or may not show there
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
    who = people.get(phone) or next((c for c in people.values() if sender and _said(c, "user_id") == sender), {})
    name = _said(_part(who, "profile"), "name").strip()
    return {"id": _said(raw, "id"), "sender": sender, "kind": kind if words else store.OTHER, "words": words,
            "moved": moved, "sent": sent, "name": name}, phone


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


async def _tell(held: Dict[str, Any], about: str, message: Message, place: Optional[Dict[str, Any]] = None) -> Optional[bool]:
    """A message of the service itself, once for what it is about, and with the
    chat (``place``) when it belongs to one. Whether Meta has it, from this
    call or an earlier one; None while another is at it."""
    place = place or {}
    key = f"{about}:{KIND}:{held['id']}"
    row = await off_loop(deliveries.add, deliveries.row_of(
        key, KIND, held["user_id"], project_id=place.get("project_id"),
        conversation_id=place.get("conversation_id"), message_id=None, target=held["id"], state=deliveries.WRITING))
    if row is not None:
        return await _go(row, message, held["wa_user_id"])
    (row,) = await off_loop(deliveries.rows, Delivery.key == key)
    if row["state"] == deliveries.WRITING and not row["outside_id"] and row["beat_at"] and row["beat_at"] >= utc(
            _clock() - timedelta(seconds=deliveries.SILENT_S)):
        return None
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
    """The phone, when the delivery may go out now. For a timed result its
    item must still want it there too."""
    from app.core import timed_actions

    held = await _open_to(row["target"], row["user_id"], row["project_id"], row["conversation_id"], auth)
    whose = row["key"].partition(":")[0]
    if whose != row["message_id"] and not await off_loop(timed_actions.still_goes_to, whose, KIND, row["target"]):
        raise deliveries.NotNow(KIND, NO_ITEM)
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


def _asked_here(row: Dict[str, Any]) -> bool:
    """The answer to a question from the phone, not a timed result."""
    return row["key"].startswith(f"{row['message_id']}:")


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
    out.append(_buttons(foot, [("chat:new", "New chat"), ("projects:", "Other project")]) if _asked_here(row)
               else _text(foot))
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
    held = await off_loop(store.may_use, row["target"]) if _asked_here(row) else None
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
    """One whole, once: the process that takes it sends it, and then what
    waits for the user's press in the chat they asked in."""
    if not await off_loop(deliveries.take, row, clock()):
        return
    await _send(row)
    if _asked_here(row):
        await _show_cards(row["target"], row["user_id"], row["conversation_id"])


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
    """The one fixed reply, or what the site log says to its phone. A process
    that dies here sends no second one."""
    if not await off_loop(store.move, row["message_id"], store.NEW, state=store.RUNNING):
        return
    to = store.unseal(row["reply_to_enc"])
    if row["kind"] == store.STRANGER:
        await _send_fixed(to)
    else:
        await _send_from_site_log(row, to)
    await off_loop(store.move, row["message_id"], store.RUNNING, state=store.DONE, reply_to_enc=None)


async def _reply_in_order(rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        await _reply_to_stranger(row)


async def _send_from_site_log(row: Dict[str, Any], to: str) -> None:
    said, outcome = await off_loop(site_log.reply, row, to), "sent"
    try:
        if said["buttons"]:
            await client.send_buttons(to, said["words"], said["buttons"])
        else:
            await client.send_text(to, said["words"])
    except (client.Refused, client.Lost) as exc:
        outcome = type(exc).__name__.lower()
    await audit.arecord("whatsapp_site_log_reply", outcome=outcome, kind=row["kind"], project_id=row["project_id"])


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


# -- what a connected user sends ------------------------------------------------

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


async def _stop_turn(row: Dict[str, Any]) -> None:
    """End the turn of this question and no other of its chat, from the moment
    it is taken. The words that were out are stored as by the page's Stop."""
    from app.routers.chat import _keep_stopped_answer

    row["turn"].stop()
    door = row["turn"].door
    if door is not None:
        await off_loop(_keep_stopped_answer, door, row["conversation_id"], list(door.words))


async def _press(held: Dict[str, Any], row: Dict[str, Any], auth: Dict[str, Any], now: datetime) -> None:
    """A button of ours. Its id says what it is about; a typed word never does."""
    what, _, rest = store.unseal(row["body_enc"]).partition(":")
    about, said = row["message_id"], ""
    if what == "stop":
        running = _turns.get(held["id"])
        if running and running["message_id"] == rest:
            await _stop_turn(running)
        elif await off_loop(store.end_waiting, held["id"], rest):
            said = "Stopped."  # it waited for room, or for a project
        else:
            said = "That answer is already over."
    elif what == "again":
        said = await off_loop(_again, held, rest)
    elif what == "project":
        found = next((p for p in await off_loop(open_projects, held["user_id"]) if p["id"] == rest), None)
        if found is None:
            said = WORDS[NOT_ALLOWED]
        elif not await off_loop(store.choose_project, held["id"], rest, row["received_at"]):
            said = f"This phone asks in {found['name']} now."
    elif what == "projects":
        await _offer_projects(held, about)
    elif what == "chat":
        await off_loop(store.new_chat, held["id"], row["received_at"])
        said = "Your next question opens a new chat."
    elif what == "card":
        said = await _press_card(rest, auth)
    elif what == "notme" and rest == held["id"]:
        await _not_theirs(held, now)
    if said:
        await _tell(held, about, _text(said))


async def _press_card(rest: str, auth: Dict[str, Any]) -> str:
    """The same confirm step as on the page (app/core/confirm.py)."""
    verb, card_id, version = (rest.split(":") + ["", ""])[:3]
    if verb != "yes":
        taken_back = await off_loop(confirm.cancel, card_id, auth["user_id"])
        return "Cancelled. Nothing was done." if taken_back else "This was already pressed or is over."
    try:
        card = confirm.shown(await confirm.confirm(card_id, version, auth))
    except HTTPException as exc:
        return str(exc.detail)
    result = card["result"] or {}
    if card["state"] == confirm.DONE:
        return str(result.get("said") or "Done.")
    return str(result.get("reason") or "It is still being done. The page shows how it ends.")


async def _show_cards(link_id: str, user_id: str, conversation_id: str) -> None:
    """What waits for the user's press in this chat, whole, with its buttons.
    Each message is checked like an answer; a card that may not go, or did not
    go whole, waits on the page alone. One at a time to one phone, as ``_send``."""
    async with _locks.setdefault(link_id, asyncio.Lock()):
        for card in await off_loop(confirm.listing, user_id, conversation_id):
            if card["state"] != confirm.WAITING:
                continue
            try:
                if await _show_card(card, link_id, user_id):
                    _shown.add(card["id"])
            except deliveries.NotNow as exc:
                logger.info("card %s is not shown on the phone: %s", card["id"], exc.code)
                _shown.add(card["id"])
                return


def _cards_owed(now: datetime) -> List[Tuple[str, str, str]]:
    """Where a card waits that came with what a phone asked, and whose process
    went before it was shown there: the phone, its user and the chat."""
    owed = []
    for card in confirm.waiting(now):
        held = store.link_of(card["user_id"]) if card["id"] not in _shown and card["conversation_id"] else None
        if held is None or held["state"] != store.ACTIVE or not _window_open(held, now):
            continue
        since = deliveries.rows(Delivery.kind == KIND, Delivery.target == held["id"], Delivery.created_at >= card["created_at"],
                                Delivery.conversation_id == card["conversation_id"])
        keys = {r["key"]: r for r in since}
        last = keys.get(f"{_card_key(card)}:{KIND}:{held['id']}")
        begun = {r["message_id"] for r in since if r["part"]}
        if not since or any(r["state"] == deliveries.WAITING or (
                r["state"] == deliveries.WRITING and r["message_id"] and r["message_id"] not in begun) for r in since) or (
                f"{_card_key(card)}:page:{KIND}:{held['id']}" in keys or last and last["outside_id"]):
            continue  # not from the phone, not yet, or shown
        owed.append((held["id"], card["user_id"], card["conversation_id"]))
    return list(dict.fromkeys(owed))


def _card_key(card: Dict[str, Any]) -> str:
    return f"{card['id']}:{card['version'][:12]}"


async def _show_card(card: Dict[str, Any], link_id: str, user_id: str) -> bool:
    """False while another process is at it."""
    auth = await _user_of(user_id)

    async def tell(about: str, message: Message) -> Optional[bool]:
        held = await _open_to(link_id, user_id, card["project_id"], card["conversation_id"], auth)
        return await _tell(held, about, message, card)

    about, went = _card_key(card), True
    title, button = str(card["card"].get("title") or ""), str(card["card"].get("button") or "Yes")
    pieces = render.card(card["card"])
    words = pieces[0]
    if len(pieces) > 1 or len(words) > client.MAX_BUTTONS_TEXT:
        for nth, piece in enumerate(render.numbered(pieces), 1):
            went = await tell(f"{about}:{nth}", _text(piece))
            if not went:
                break
        words = f"The buttons are for: {title[:900]}"
    if went:
        went = await tell(about, _buttons(words, [
            (f"card:yes:{card['id']}:{card['version']}", button), (f"card:no:{card['id']}", "Cancel")]))
    if went is False:
        await tell(f"{about}:page", _text("This could not be shown here in full. It waits for you on the page."))
    return went is not None


def _asked_and_answered(row: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """The row's question as the chat stores it, and the answer under it. A
    question that another message of this phone is known to have asked is not
    this one, however equal its words."""
    from app.core import agent_memory

    words, chat = store.unseal(row["body_enc"]), agent_memory.get_messages(row["conversation_id"], limit=None)
    others = {r["said_id"] for r in store.inbound(Inbound.link_id == row["link_id"], Inbound.said_id.is_not(None),
                                                  Inbound.message_id != row["message_id"])}
    asked = next((i for i in range(len(chat) - 1, -1, -1) if chat[i]["role"] == "user" and (
        chat[i]["id"] == row["said_id"] or (not row["said_id"] and chat[i]["id"] not in others and chat[i]["content"] == words
                                            and chat[i]["created_at"][:19] >= row["received_at"][:19]))), None)
    if asked is None:
        return None, None
    answer_id = agent_memory.answer_under(row["conversation_id"], chat[asked]["id"])
    return chat[asked], next((m for m in chat if m["id"] == answer_id), None)


def _again(held: Dict[str, Any], message_id: str) -> str:
    """Ask it again; what to tell the phone when it is not."""
    row = next(iter(store.inbound(Inbound.message_id == message_id, Inbound.link_id == held["id"])), None)
    if row is None or row["conversation_id"] is None:
        return "That question is no longer here. Send it again if you still need it."
    already = "That question was already asked again."
    if row["state"] != store.INTERRUPTED:
        return already
    asked, answer = _asked_and_answered(row)
    if asked and answer:  # it came after all: it is read back and sent, not paid for again
        moved = store.move(message_id, store.INTERRUPTED, state=store.RUNNING, said_id=asked["id"])
    else:
        words = store.unseal(row["body_enc"]) or (asked["content"] if asked else "")
        moved = bool(words) and store.move(message_id, store.INTERRUPTED, state=store.NEW, said_id=None,
                                           body_enc=store.seal(words))
    return "" if moved else already


async def _recover(held: Dict[str, Any], row: Dict[str, Any], clock) -> None:
    """A question that was running when its process died. The chat is read
    first: an answer there is sent, and nothing is paid for twice silently."""
    asked, answer = await off_loop(_asked_and_answered, row)
    if asked is not None:
        row["said_id"] = asked["id"]
    if answer is not None:
        await off_loop(store.answered, row, held, answer["id"], clock())
    elif await off_loop(store.interrupted, row, held, row["said_id"], clock()):
        await _ask_again(row, clock())


async def _ask_again(row: Dict[str, Any], now: datetime) -> None:
    """Send the question whether to ask again when it is known not to have
    gone: it waits, or Meta refused it a while ago. One that may have arrived
    is not repeated, and one that waited too long is over."""
    asked = await off_loop(deliveries.latest, Delivery.key.startswith(store.again_key(row["message_id"]), autoescape=True))
    held = await off_loop(store.may_use, row["link_id"])
    if asked is None or held is None or not _window_open(held, now) \
            or not await _in_an_open_project(row["project_id"], held["user_id"]):
        return
    refused = asked["state"] == deliveries.FAILED and asked["error_code"] not in (
        deliveries.TOO_LATE_CODE, deliveries.CHAT_DELETED) and asked["updated_at"] < utc(now - deliveries.NO_REPORT)
    if (asked["state"] == deliveries.WAITING or refused) and await off_loop(
            deliveries.take, asked, now, asked["attempt"] + int(refused)):
        await _go(asked, _buttons("The service stopped while it worked on your question. Ask it again?",
                                  [(f"again:{row['message_id']}", "Ask again")]), held["wa_user_id"])


def _chat_went(row: Dict[str, Any]) -> bool:
    """The question's chat was cleared or deleted since it was taken."""
    return any(r["conversation_id"] is None for r in store.inbound(Inbound.message_id == row["message_id"]))


async def _question(held: Dict[str, Any], row: Dict[str, Any], auth: Dict[str, Any], clock) -> bool:
    """One question, from the phone to the stored answer, in the project and
    the chat the phone was in when it came. False: no room now."""
    from app.core import agent_memory, usage_tracker

    message_id = about = row["message_id"]
    try:
        began = await off_loop(store.begin, message_id, _number("WHATSAPP_MAX_TURNS", 2), clock())
    except store.NoRoom:
        logger.info("whatsapp: the question of %s waits for room", about)
        return False
    if began is None:
        return True
    row.update(began)
    words, chat = store.unseal(row["body_enc"]), row["conversation_id"]
    turn_gate.MINE.set(row.setdefault("turn", turn_gate.Mine()))
    if await off_loop(usage_tracker.is_over_cap, held["user_id"], float(os.getenv("USAGE_DAILY_CAP_USD") or "0")):
        await off_loop(store.move, message_id, store.RUNNING, state=store.DONE, body_enc=None)
        await _tell(held, f"{about}:end", _text("Today's limit for the use of the assistant was reached."), row)
        return True
    await _tell(held, f"{about}:start", _buttons("Working on it.", [(f"stop:{message_id}", "Stop")]), row)
    turn_facts.set(turn_facts.Facts(channel=turn_facts.WHATSAPP, zone=held["time_zone"]))
    history = [{"role": m["role"], "content": m["content"]}
               for m in await off_loop(agent_memory.get_messages, chat, None)]
    reason, stopped = "", False

    async def note_the_question() -> None:
        stored = agent_memory.question_stored(chat) if not row["said_id"] else None
        if stored:
            try:
                await off_loop(store.said, message_id, stored)
            except Exception:  # noqa: BLE001 -- the turn is paid for: it goes on, and this is tried at the next frame
                logger.warning("whatsapp: the question of %s is not noted yet", about, exc_info=True)
                return
            row["said_id"] = stored

    mine = row["turn"]
    if not mine.stopped:
        try:
            reason, stopped = await ask.put(auth, words, row["project_id"], chat, history, note_the_question)
            await note_the_question()
        except HTTPException as exc:
            if exc.status_code == 503 and not mine.stopped and await off_loop(
                    store.move, message_id, store.RUNNING, state=store.NEW):
                if not mine.stopped:
                    return False  # no room now: it is asked at a later look
                await off_loop(store.move, message_id, store.NEW, state=store.RUNNING)  # pressed meanwhile: it ends
            reason = str(exc.detail)
    gone = await off_loop(_chat_went, row)
    asked, answer = await off_loop(_asked_and_answered, row)
    if answer is not None and not gone:
        row["said_id"] = asked["id"]
        if await off_loop(store.answered, row, held, answer["id"], clock()):
            return True
        gone = await off_loop(_chat_went, row)
        if not gone:
            return True  # another process has it
    await off_loop(store.move, message_id, store.RUNNING, state=store.DONE, body_enc=None)
    if await off_loop(store.may_use, held["id"]) is None:
        return True
    words = f"No answer came. {reason}".strip()
    if gone:
        words = "The chat was cleared or deleted on the page while this was worked on. Send the question again if you still need it."
    elif stopped or mine.stopped:
        words = "Stopped."
    await _tell(held, f"{about}:end", _text(words), row)
    return True


# -- one user, by one process ---------------------------------------------------

async def _turn(held: Dict[str, Any], row: Dict[str, Any], auth: Dict[str, Any], clock) -> bool:
    """False: the server had no room, and the question waits for a later look."""
    try:
        if not await _question(held, row, auth, clock):
            return False
    finally:
        if _turns.get(held["id"]) is row:
            del _turns[held["id"]]
    done = await off_loop(deliveries.rows, Delivery.target == held["id"],
                          Delivery.state == deliveries.WAITING, Delivery.part == "", Delivery.message_id.is_not(None))
    for whole in done:
        await deliver(whole, clock)
    if row["conversation_id"]:
        await _show_cards(held["id"], held["user_id"], row["conversation_id"])
    return True


def _in_a_turn(held: Dict[str, Any], row: Dict[str, Any]) -> bool:
    """A turn of the question's chat is in this process."""
    return turn_gate.at_door(turn_gate.turn_key(held["user_id"], row["conversation_id"])) is not None


async def _serve(link_id: str, clock) -> None:
    """Everything that waits for this link, in the order it came. A button is
    taken at once, also while a question runs: Stop is one."""
    turn: Optional[asyncio.Task] = None
    running: Dict[str, Any] = {}  # the question of ``turn``; the link and the chat can go under it
    beat = asyncio.create_task(_keep_lease(link_id, clock))
    try:
        while not beat.done():
            if turn is not None and turn.done():
                if not turn.result():
                    return
                turn = None
            try:
                held = await off_loop(store.link, link_id)
                if held is None:
                    return
                rows, auth = await _waiting(held, clock)
                if turn is None:
                    row = await _next_question(held, rows, auth, clock)
                    if row is None and not rows or row is not None and _in_a_turn(held, row):
                        return
                    if row is not None:
                        running = {**row, "turn": turn_gate.Mine()}
                        _turns[link_id] = running
                        turn = asyncio.create_task(_turn(held, running, auth, clock))
                    continue
                if not auth:
                    return  # the phone may not be used any more: what runs for it is stopped
                if await off_loop(_chat_went, running):  # the turn ends, and says so
                    running["turn"].stop()
            except OperationalError as exc:  # the database is away: what waits is taken at a later look
                logger.warning("whatsapp: a look for %s failed (%s)", link_id, type(exc).__name__)
                if turn is None:
                    return
            except Exception:  # noqa: BLE001 -- a paid turn is not lost to one failed look; the lease bounds it
                if turn is None:
                    raise
                logger.warning("whatsapp: a look beside the running question of %s failed", link_id, exc_info=True)
            await asyncio.wait({turn, beat}, timeout=PRESS_S, return_when=asyncio.FIRST_COMPLETED)
    finally:
        beat.cancel()
        if turn is not None and not turn.done():
            turn.cancel()
            running["turn"].stop()
        if _turns.get(link_id) is running:  # one that never began gives nothing back itself
            del _turns[link_id]
        await off_loop(store.give_lease_back, link_id, _WORKER)


async def _waiting(held: Dict[str, Any], clock) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """What of this link is not done, once every button and the like of it is
    taken; and the user as the caller, empty while the phone is not connected.
    All of it is read again after each: it can have changed the rest."""
    from app.dependencies import act_as

    while True:
        rows = await off_loop(store.inbound, Inbound.link_id == held["id"], Inbound.state.in_((store.NEW, store.RUNNING)))
        now_held = await off_loop(store.link, held["id"])
        user = await off_loop(users.get_user_by_id, held["user_id"])
        connected = user is not None and await off_loop(store.may_use, held["id"]) is not None
        auth = act_as(user) if connected else {}
        row = next((r for r in rows if r["kind"] != store.TEXT and r["state"] == store.NEW), None)
        if row is None or now_held is None:
            return rows, auth
        try:
            await _quick(now_held, row, auth, clock())
        except OperationalError:
            raise  # the database is away: it is taken at a later look
        except Exception:  # noqa: BLE001 -- one press that broke never holds up the rest
            logger.exception("whatsapp: press %s broke off", row["message_id"])
        await off_loop(store.move, row["message_id"], store.NEW, state=store.DONE, body_enc=None)


async def _next_question(held: Dict[str, Any], rows: List[Dict[str, Any]], auth: Dict[str, Any],
                         clock) -> Optional[Dict[str, Any]]:
    """The question to ask now. None when there is none, or after a step that
    changed what waits: the rows are read again then. One that ran is read back
    only once no turn of its chat is left in this process."""
    row = rows[0] if rows else None
    if row is None:
        return None
    if not auth:
        await off_loop(store.move, row["message_id"], row["state"], state=store.DONE, body_enc=None)
    elif row["state"] == store.RUNNING:
        if _in_a_turn(held, row):
            return row
        await _recover(held, row, clock)
    elif row["sent_at"] < utc(clock() - store.WINDOW):
        if await off_loop(store.move, row["message_id"], store.NEW, state=store.DONE, body_enc=None) \
                and _window_open(held, clock()):
            await _tell(held, f"{row['message_id']}:end", _text(
                "A question from more than 24 hours ago was not asked. Send it again if you still need it."), row)
    elif await _in_an_open_project(row["project_id"], held["user_id"]):
        return row
    elif await off_loop(store.move, row["message_id"], store.NEW, state=store.HELD):
        await _offer_projects(held, row["message_id"])
    return None


async def _quick(held: Dict[str, Any], row: Dict[str, Any], auth: Dict[str, Any], now: datetime) -> None:
    """What needs no turn. ``auth`` is empty while the phone is not connected."""
    if row["kind"] == store.CONNECT and auth:
        await _tell(held, row["message_id"], _text(
            "This phone is already connected to an account. Disconnect it there first, then send the code again."))
    elif row["kind"] == store.CONNECT:
        if held["state"] == store.PENDING:
            await _ask_to_connect(held, row)
    elif not auth:
        await _connecting(held, row, now)
    elif row["kind"] == store.BUTTON:
        await _press(held, row, auth, now)
    elif row["kind"] == site_log.CONNECTED:
        await _tell(held, row["message_id"], _text(site_log.WORDS[site_log.CONNECTED]))
    else:
        await _tell(held, row["message_id"], _text("I can read text here, nothing else yet."))


#: How soon a button pressed while a question runs is seen.
PRESS_S = 1.0


async def _in_an_open_project(project_id: Optional[str], user_id: str) -> bool:
    return bool(project_id) and await off_loop(store.allowed, _stored_as(project_id)) \
        and await off_loop(projects.can_access_project, project_id, user_id, True)


async def _held_no_more(now: datetime) -> None:
    """A question that waits for a project is asked when its own opened again,
    and is closed like any other when it is too old."""
    for row in await off_loop(store.inbound, Inbound.state == store.HELD):
        held = await off_loop(store.link, row["link_id"])
        if held is not None and (row["sent_at"] < utc(now - store.WINDOW)
                                 or await _in_an_open_project(row["project_id"], held["user_id"])):
            await off_loop(store.move, row["message_id"], store.HELD, state=store.NEW)


async def _keep_lease(link_id: str, clock) -> None:
    """Returns when the link is no longer this process's."""
    while True:
        await asyncio.sleep(BEAT_S)
        try:
            if not await off_loop(store.take_lease, link_id, _WORKER, clock()):
                return
        except Exception:  # noqa: BLE001 -- one missed beat is not the end of the lease
            logger.warning("whatsapp: lease of %s not kept", link_id, exc_info=True)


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
    to_tell: Dict[str, List[Dict[str, Any]]] = {}
    for row in await off_loop(store.inbound, Inbound.kind.in_((store.STRANGER, *site_log.REPLIED)),
                              Inbound.state.in_((store.NEW, store.RUNNING))):
        silent = row["received_at"] < utc(now - store.LEASE)
        if row["state"] == store.NEW and not (silent and row["received_at"][:10] != today(now)):
            to_tell.setdefault(store.mark_of(store.unseal(row["reply_to_enc"])), []).append(row)
        elif silent:  # its process died, or its day is over: no second reply, and not two in one day
            await off_loop(store.move, row["message_id"], row["state"], state=store.DONE, reply_to_enc=None)
    for who, rows in to_tell.items():  # one phone is told one thing at a time, in the order it wrote
        _start(_replying, who, _reply_in_order(rows))
    await _held_no_more(now)
    open_rows = await off_loop(store.inbound, Inbound.link_id.is_not(None),
                               Inbound.state.in_((store.NEW, store.RUNNING)))
    for link_id in dict.fromkeys(r["link_id"] for r in open_rows):
        if link_id not in _serving and await off_loop(store.take_lease, link_id, _WORKER, now):
            _start(_serving, link_id, _serve(link_id, clock))
    for row in await off_loop(store.inbound, Inbound.state == store.INTERRUPTED,
                              Inbound.received_at > utc(now - store.WINDOW)):
        _start(_replying, row["message_id"], _ask_again(row, now))
    for link_id, user_id, chat in await off_loop(_cards_owed, now):
        if link_id not in _serving:
            _start(_sending, f"cards:{chat}", _show_cards(link_id, user_id, chat))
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
