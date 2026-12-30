"""The user's own cards (app/core/confirm.py).

- ``GET /v1/confirmations?conversation_id=``: what waits for their press.
- ``POST /v1/confirmations/{id}/confirm``: the press.
- ``DELETE /v1/confirmations/{id}``: take it back.

Only a signed-in person's own rows; anyone else's id is not there.
"""
from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core import confirm
from app.core.offload import off_loop
from app.dependencies import require_user

router = APIRouter()


async def _person(auth: Dict[str, Any] = Depends(require_user)) -> Dict[str, Any]:
    if auth.get("auth_method") == "api_key":
        raise HTTPException(403, "Only a signed-in user can do this.")
    return auth


class Press(BaseModel):
    version: str


@router.get("/v1/confirmations")
async def list_confirmations(conversation_id: str = Query(..., min_length=1), auth: dict = Depends(_person)):
    return {"confirmations": await off_loop(confirm.listing, auth["user_id"], conversation_id)}


@router.post("/v1/confirmations/{confirmation_id}/confirm")
async def press_confirmation(confirmation_id: str, press: Press, auth: dict = Depends(_person)):
    return confirm.shown(await confirm.confirm(confirmation_id, press.version, auth))


@router.delete("/v1/confirmations/{confirmation_id}")
async def remove_confirmation(confirmation_id: str, auth: dict = Depends(_person)):
    row = await off_loop(confirm.get, confirmation_id, auth["user_id"])
    if row is None:
        raise HTTPException(404, "Not found")
    if not await off_loop(confirm.cancel, confirmation_id, auth["user_id"]):
        raise HTTPException(409, "This was already pressed or is over.")
    return {"status": "ok"}

