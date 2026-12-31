"""Meta's Cloud API, as far as this service uses it: one function for each kind
of message, over ``httpx``, with the settings read at call time.

A message goes to Meta's id of the person (``recipient``), never to a phone
number. Our delivery id travels with it (``biz_opaque_callback_data``) and
comes back in the reports on it, which is how a lost reply is settled.

There is no silent failure: a refusal raises ``Refused`` with a code of ours, a
reply that never came raises ``Lost``. No text of a message, no number and no
token is ever put in an error or a log.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx

logger = logging.getLogger(__name__)

_BASE = "https://graph.facebook.com"
_TIMEOUT_S = 25.0

#: Meta's limits on one message.
MAX_TEXT, MAX_BUTTONS_TEXT, MAX_BUTTON, MAX_BUTTONS, MAX_LIST, MAX_LIST_TITLE = 4096, 1024, 20, 3, 10, 24

WINDOW_CLOSED, NO_PAYMENT, TOO_FAST, NO_TOKEN, TOO_LONG, REFUSED = (
    "window_closed", "no_payment_method", "too_fast", "token_not_accepted", "too_long", "refused")
_CODES = {131047: WINDOW_CLOSED, 131042: NO_PAYMENT, 131056: TOO_FAST, 190: NO_TOKEN}

Button = Tuple[str, str]  # its id, its words


class Refused(Exception):
    """Meta said no, or it was not asked. ``code`` is one of the names above; nothing went out."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class Lost(Exception):
    """No reply came: it is not known whether the message went out."""


def code_of(errors: Any) -> str:
    """Our name for the first of Meta's errors."""
    first = errors[0] if isinstance(errors, list) and errors else errors
    number = first.get("code") if isinstance(first, dict) else None
    number = number if isinstance(number, int) else None  # only a number is one of Meta's codes
    logger.warning("WhatsApp refused a message: Meta's code %s", number)
    return _CODES.get(number, REFUSED)


def setting(name: str) -> str:
    return (os.getenv(name) or "").strip()


async def _post(path: str, **request: Any) -> Dict[str, Any]:
    url = f"{_BASE}/{setting('WHATSAPP_GRAPH_VERSION')}/{setting('WHATSAPP_PHONE_NUMBER_ID')}/{path}"
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_S) as client:
            reply = await client.post(
                url, headers={"Authorization": f"Bearer {setting('WHATSAPP_ACCESS_TOKEN')}"}, **request)
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError) as exc:
        raise Refused(REFUSED) from exc  # it never reached Meta
    except httpx.HTTPError as exc:
        raise Lost(type(exc).__name__) from exc
    try:
        body = reply.json()
    except ValueError:
        body = None
    if reply.status_code >= 500 or not isinstance(body, dict):
        raise Lost(f"HTTP {reply.status_code}")
    if reply.status_code >= 400 or "error" in body:
        raise Refused(code_of(body.get("error")))
    return body


async def _send(to: str, content: Dict[str, Any], mark: Optional[str]) -> str:
    """Meta's id of the message it accepted."""
    body = await _post("messages", json={
        "messaging_product": "whatsapp", "recipient_type": "individual", "recipient": to, **content,
        **({"biz_opaque_callback_data": mark} if mark else {})})
    try:
        taken = body["messages"][0]["id"]
    except (KeyError, IndexError, TypeError) as exc:
        raise Lost("no message id") from exc
    if not taken:
        raise Lost("no message id")
    return str(taken)


def _fits(text: str, most: int) -> str:
    """The words of one message. Longer ones are not sent: Meta would refuse
    them, and cut short they would lose what the user is owed."""
    if len(text) > most:
        logger.error("a WhatsApp message of %d characters is over the %d it may have; it is not sent", len(text), most)
        raise Refused(TOO_LONG)
    return text


async def send_text(to: str, text: str, mark: Optional[str] = None) -> str:
    return await _send(to, {"type": "text", "text": {"body": _fits(text, MAX_TEXT), "preview_url": False}}, mark)


async def send_buttons(to: str, text: str, buttons: Sequence[Button], mark: Optional[str] = None) -> str:
    return await _send(to, {"type": "interactive", "interactive": {
        "type": "button", "body": {"text": _fits(text, MAX_BUTTONS_TEXT)},
        "action": {"buttons": [{"type": "reply", "reply": {"id": key, "title": words[:MAX_BUTTON]}}
                               for key, words in buttons[:MAX_BUTTONS]]}}}, mark)


async def send_list(to: str, text: str, open_words: str, rows: List[Button], mark: Optional[str] = None) -> str:
    """At most ten rows; a name longer than a row's title stands below it, as
    much of it as a row holds."""
    return await _send(to, {"type": "interactive", "interactive": {
        "type": "list", "body": {"text": _fits(text, MAX_TEXT)},
        "action": {"button": open_words[:MAX_BUTTON], "sections": [{"rows": [
            {"id": key, "title": words[:MAX_LIST_TITLE],
             **({"description": words[:72]} if len(words) > MAX_LIST_TITLE else {})}
            for key, words in rows[:MAX_LIST]]}]}}}, mark)


async def send_file(to: str, data: bytes, name: str, media_type: str, mark: Optional[str] = None) -> str:
    try:
        uploaded = await _post("media", data={"messaging_product": "whatsapp", "type": media_type},
                               files={"file": (name, data, media_type)})
    except Lost as exc:
        raise Refused(REFUSED) from exc  # an upload alone reaches nobody
    if not uploaded.get("id"):
        raise Refused(REFUSED)
    return await _send(to, {"type": "document", "document": {"id": str(uploaded["id"]), "filename": name}}, mark)


async def send_notice(to: str, template: str, mark: Optional[str] = None) -> str:
    """An approved notice: its words are Meta's copy, and carry none of ours."""
    return await _send(to, {"type": "template", "template": {
        "name": template, "language": {"code": setting("WHATSAPP_TEMPLATE_LANGUAGE") or "en"}}}, mark)
