"""WhatsApp (app/core/whatsapp): Meta's webhook and the user's own phone.
Every route answers 404 while the block is off.

- ``GET``, ``POST /v1/whatsapp/webhook``: Meta's, with no sign-in; the
  signature over the raw bytes guards it. It stores and answers, and nothing
  is asked of Meta inside the request.
- ``GET /v1/whatsapp``: the phone.
- ``POST``, ``DELETE /v1/whatsapp/link`` and ``POST /v1/whatsapp/link/confirm``.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
from typing import Any, Dict
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from app.core import features, turn_facts, users
from app.core.offload import off_loop
from app.core.whatsapp import FEATURE, client, service, store
from app.dependencies import require_user

logger = logging.getLogger(__name__)

#: Meta sends up to 3 MB.
MAX_WEBHOOK = 3 * 1024 * 1024
WEBHOOK = "/v1/whatsapp/webhook"


def _without_the_query(record: logging.LogRecord) -> bool:
    """What Meta asks this address with stands in no line of the server's log."""
    if isinstance(record.args, tuple):
        record.args = tuple(WEBHOOK if isinstance(a, str) and a.startswith(f"{WEBHOOK}?") else a for a in record.args)
    return True


logging.getLogger("uvicorn.access").addFilter(_without_the_query)


def _on() -> None:
    if not features.on(FEATURE.name):
        raise HTTPException(404, "Not found")


async def _person(auth: Dict[str, Any] = Depends(require_user)) -> Dict[str, Any]:
    if auth.get("auth_method") == "api_key":
        raise HTTPException(403, "Only a signed-in user can do this.")
    return auth


async def _connected(_is_on: None = Depends(_on), auth: Dict[str, Any] = Depends(_person)) -> Dict[str, Any]:
    return auth


router = APIRouter()


@router.get(WEBHOOK, dependencies=[Depends(_on)])
async def webhook_check(request: Request):
    """Meta asks once whether this address is ours."""
    asked = request.query_params
    if asked.get("hub.mode") != "subscribe" or not hmac.compare_digest(
            (asked.get("hub.verify_token") or "").encode(), client.setting("WHATSAPP_VERIFY_TOKEN").encode()):
        raise HTTPException(403, "Not accepted")
    return PlainTextResponse(asked.get("hub.challenge") or "")


@router.post(WEBHOOK, dependencies=[Depends(_on)])
async def webhook(request: Request):
    body = b""
    async for piece in request.stream():
        body += piece
        if len(body) > MAX_WEBHOOK:
            raise HTTPException(413, "Too large")
    ours = "sha256=" + hmac.new(client.setting("WHATSAPP_APP_SECRET").encode(), body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(ours.encode(), (request.headers.get("X-Hub-Signature-256") or "").encode()):
        raise HTTPException(401, "Not accepted")
    try:
        payload = json.loads(body)
    except ValueError as exc:
        raise HTTPException(400, "Not JSON") from exc
    if isinstance(payload, dict):
        try:
            await off_loop(service.take_in, payload)
        except SQLAlchemyError as exc:  # its text can carry who wrote: only its kind is logged
            logger.error("a WhatsApp webhook was not stored (%s); Meta sends it again", type(exc).__name__)
            raise HTTPException(503, "Not stored") from None
        service.wake()
    return {"status": "ok"}


def _shown(user_id: str) -> Dict[str, Any]:
    held = store.link_of(user_id)
    if held and held["state"] == store.ACTIVE and store.may_use(held["id"]) is None:
        held = store.link_of(user_id)
    return {"state": held["state"] if held else None,
            "code_expires_at": held["code_expires_at"] if held else None,
            "phone_ending": held["shown_tail"] if held else None}


@router.get("/v1/whatsapp")
async def read(auth: dict = Depends(_connected)):
    return await off_loop(_shown, auth["user_id"])


class NewLink(BaseModel):
    time_zone: str = ""


@router.post("/v1/whatsapp/link")
async def begin(new: NewLink, auth: dict = Depends(_connected)):
    """A one-use code, and the link that opens WhatsApp with it written."""
    user = await off_loop(users.get_user_by_id, auth["user_id"])
    code = await off_loop(store.new_code, auth["user_id"], users.password_fingerprint(user), turn_facts.known_zone(new.time_zone))
    if code is None:
        raise HTTPException(409, "A phone is connected. Disconnect it first.")
    number = "".join(c for c in client.setting("WHATSAPP_NUMBER") if c.isdigit())
    return {"code": code, "minutes": store.CODE_MINUTES, "url": f"https://wa.me/{number}?text={quote('Connect ' + code)}"}


@router.post("/v1/whatsapp/link/confirm")
async def finish(auth: dict = Depends(_connected)):
    """The last yes, once the phone gave its own."""
    if not await off_loop(store.connect, auth["user_id"]):
        raise HTTPException(409, "The phone has not said yes in time. Start again with a new code.")
    return await off_loop(_shown, auth["user_id"])


@router.delete("/v1/whatsapp/link")
async def disconnect(auth: dict = Depends(_connected)):
    if not await off_loop(store.unlink, auth["user_id"]):
        raise HTTPException(404, "Not found")
    return {"status": "ok"}
