"""WhatsApp (app/core/whatsapp): Meta's webhook, the user's own phone, and
which projects may go there. Every route answers 404 while the block is off.

- ``GET``, ``POST /v1/whatsapp/webhook``: Meta's, with no sign-in; the
  signature over the raw bytes guards it. It stores and answers, and nothing
  is asked of the model or of Meta inside the request.
- ``GET``, ``PATCH /v1/whatsapp``: the phone, and the project it asks in.
- ``POST``, ``DELETE /v1/whatsapp/link`` and ``POST /v1/whatsapp/link/confirm``.
- ``GET``, ``PUT /v1/projects/{id}/whatsapp``: its owner or an admin allows it.
- ``GET /v1/deliveries``, ``GET /v1/deliveries/{id}``, ``POST .../again``: what
  went out for the user (app/core/deliveries.py).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
from typing import Any, Dict, Optional
from urllib.parse import quote, unquote

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from app.core import deliveries, features, projects, turn_facts, users
from app.core.models import Delivery
from app.core.offload import off_loop
from app.core.whatsapp import FEATURE, LINE, client, service, store
from app.dependencies import require_user

logger = logging.getLogger(__name__)

#: Meta sends up to 3 MB.
MAX_WEBHOOK = 3 * 1024 * 1024
WEBHOOK = "/v1/whatsapp/webhook"


#: Meta's address as the server takes it: more slashes between its parts or after it, any letter case, and
#: nothing else after it. "/webhook/other" and "/webhook.json" are other addresses.
_OURS = re.compile("/+".join(["", *WEBHOOK.strip("/").split("/")]) + "/*", re.IGNORECASE)
#: How often an address is read through its escapes. One written deeper is not read further.
_DEEP = 8
_ASKED = re.compile(r"hub\.verify_token.*", re.IGNORECASE | re.DOTALL)


def _logged(address: str) -> str:
    """An address as the log may show it. Read as it is meant, however it is
    escaped: ours goes without what follows its "?", and any other without
    Meta's check word and what follows it. One escaped deeper than anything
    sends it is shown up to its first escape, and that part as any address
    is: reading on would cost the server more with every layer."""
    meant = address
    for _ in range(_DEEP + 1):  # the last reading only finds that nothing is left to read
        meant, was = unquote(meant), meant
        if meant == was:
            break
    else:
        return _logged(address.partition("%")[0])
    path = meant.partition("?")[0]
    shown = _ASKED.sub("", path if _OURS.fullmatch(path) else meant)
    return address if shown == meant else quote(shown, safe="/?&=:")


def _without_the_query(record: logging.LogRecord) -> bool:
    """What Meta asks this address with stands in no line of the server's log."""
    if isinstance(record.args, tuple):
        record.args = tuple(_logged(a) if isinstance(a, str) else a for a in record.args)
    return True


def _whole(digits: str) -> Any:
    """A whole number of a webhook; one longer than any of Meta's stays text."""
    return int(digits) if len(digits) < 20 else digits


logging.getLogger("uvicorn.access").addFilter(_without_the_query)


def _on() -> None:
    """The number is connected: what is sent to it is taken in."""
    if not features.on(LINE.name):
        raise HTTPException(404, "Not found")


def _asking() -> None:
    """Users connect their own phones and ask from them."""
    if not features.on(FEATURE.name):
        raise HTTPException(404, "Not found")


async def _person(auth: Dict[str, Any] = Depends(require_user)) -> Dict[str, Any]:
    if auth.get("auth_method") == "api_key":
        raise HTTPException(403, "Only a signed-in user can do this.")
    return auth


async def _connected(_is_on: None = Depends(_asking), auth: Dict[str, Any] = Depends(_person)) -> Dict[str, Any]:
    return auth


def _something_sends() -> None:
    if not deliveries.any_on():
        raise HTTPException(404, "Not found")


async def _of_deliveries(_is_on: None = Depends(_something_sends), auth: Dict[str, Any] = Depends(_person)) -> Dict[str, Any]:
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
        payload = json.loads(body, parse_int=_whole)
    except (ValueError, RecursionError) as exc:  # the second: too deep to be Meta's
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
            "phone_ending": held["shown_tail"] if held else None,
            "project_id": held["project_id"] if held else None,
            "projects": [{"id": p["id"], "name": p["name"]} for p in service.open_projects(user_id)]}


def _trouble() -> Optional[Dict[str, Any]]:
    """The last thing WhatsApp refused, for an admin: the reason and when."""
    refused = deliveries.latest(Delivery.kind == FEATURE.name, Delivery.state == deliveries.FAILED,
                                Delivery.error_code.in_((client.NO_PAYMENT, client.NO_TOKEN, client.REFUSED)))
    return {"reason": deliveries.reason(refused), "at": refused["updated_at"]} if refused else None


@router.get("/v1/whatsapp")
async def read(auth: dict = Depends(_connected)):
    shown = await off_loop(_shown, auth["user_id"])
    return {**shown, **({"trouble": await off_loop(_trouble)} if auth.get("role") == "admin" else {})}


class Change(BaseModel):
    project_id: str


@router.patch("/v1/whatsapp")
async def choose_project(change: Change, auth: dict = Depends(_connected)):
    """The project the phone asks in from now on, in a new chat."""
    held = await off_loop(store.link_of, auth["user_id"])
    if held is None or held["state"] != store.ACTIVE:
        raise HTTPException(409, "No phone is connected.")
    if not any(p["id"] == change.project_id for p in await off_loop(service.open_projects, auth["user_id"])):
        raise HTTPException(404, "Not found")
    await off_loop(store.choose_project, held["id"], change.project_id)
    service.wake()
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


async def _project(project_id: str, auth: Dict[str, Any]) -> bool:
    """Whether this user may change it; 404 when they cannot open it."""
    if not await off_loop(projects.can_access_project, project_id, auth["user_id"], True):
        raise HTTPException(404, "Not found")
    if await off_loop(projects.may_change_calendar, project_id, auth["user_id"], auth.get("role")):
        return True
    if not await off_loop(projects.can_access_project, project_id, auth["user_id"], True):
        raise HTTPException(404, "Not found")  # it went between the two
    return False


@router.get("/v1/projects/{project_id}/whatsapp")
async def read_project(project_id: str, auth: dict = Depends(_connected)):
    may_change = await _project(project_id, auth)
    return {"allowed": await off_loop(store.allowed, projects.storage_project_id(project_id)), "may_change": may_change}


class Allow(BaseModel):
    allowed: bool


@router.put("/v1/projects/{project_id}/whatsapp")
async def allow_project(project_id: str, allow: Allow, auth: dict = Depends(_connected)):
    if not await _project(project_id, auth):
        raise HTTPException(403, "Only the project's owner or an admin can change this.")
    if not await off_loop(store.allow_project, projects.storage_project_id(project_id), auth["user_id"], allow.allowed):
        raise HTTPException(404, "Not found")
    return {"allowed": allow.allowed, "may_change": True}


@router.get("/v1/deliveries")
async def list_deliveries(conversation_id: str = Query(..., min_length=1), auth: dict = Depends(_of_deliveries)):
    found = await off_loop(deliveries.listing, auth["user_id"], conversation_id)
    return {"deliveries": [await deliveries.shown_to(r, auth) for r in found]}


@router.get("/v1/deliveries/{delivery_id}")
async def read_delivery(delivery_id: str, auth: dict = Depends(_of_deliveries)):
    row = await off_loop(deliveries.get, delivery_id, auth["user_id"])
    if row is None or not deliveries.on(row["kind"]):
        raise HTTPException(404, "Not found")
    return await deliveries.shown_to(row, auth)


@router.post("/v1/deliveries/{delivery_id}/again")
async def send_again(delivery_id: str, auth: dict = Depends(_of_deliveries)):
    return await deliveries.shown_to(await deliveries.again(delivery_id, auth), auth)
