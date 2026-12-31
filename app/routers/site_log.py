"""A project's site log (app/core/whatsapp/site_log.py). Every route answers
404 while the block is off, and for a project the caller cannot open.

- ``GET /v1/projects/{id}/site-log``: whether it is open; for its owner or an
  admin also its link, the same link as a code to print, and the phones
  that write to it.
- ``PUT /v1/projects/{id}/site-log``: its owner or an admin opens or closes it.
- ``POST /v1/projects/{id}/site-log/link``: a new link; the old one stops.
- ``PUT /v1/projects/{id}/site-log/senders/{sender_id}``: block or unblock.
- ``GET /v1/projects/{id}/site-log/entries``: what was logged, for everyone
  who can open the project.
"""
from __future__ import annotations

import io
from typing import Any, Dict, Optional, Tuple

import segno
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core import projects
from app.core.offload import off_loop
from app.core.whatsapp import site_log
from app.dependencies import require_user

router = APIRouter()


async def _project(project_id: str, auth: Dict[str, Any] = Depends(require_user)) -> Tuple[str, bool, Dict[str, Any]]:
    """The id its rows are under, whether this caller may change it, and the caller."""
    if not site_log.on() or auth.get("auth_method") == "api_key" or not await off_loop(
            projects.can_access_project, project_id, auth["user_id"], True):
        raise HTTPException(404, "Not found")
    may_change = await off_loop(projects.may_change_calendar, project_id, auth["user_id"], auth.get("role"))
    return projects.storage_project_id(project_id), may_change, auth


async def _owned(found: Tuple[str, bool, Dict[str, Any]] = Depends(_project)) -> Tuple[str, bool, Dict[str, Any]]:
    if not found[1]:
        raise HTTPException(403, "Only the project's owner or an admin can do this.")
    return found


def _whole(stored: str, may_change: bool, held: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    held = held or site_log.state(stored)
    if not may_change:
        return {"open": held["open"], "may_change": False}
    return {**held, "qr": _drawn(held["url"]) if held["open"] else None, "may_change": True,
            "senders": site_log.senders(stored)}


def _drawn(url: str) -> str:
    """The link as a QR code, an SVG to show and to print."""
    out = io.BytesIO()
    segno.make(url, error="m").save(out, kind="svg", scale=8, border=4)
    return out.getvalue().decode("utf-8")


@router.get("/v1/projects/{project_id}/site-log")
async def read(found: tuple = Depends(_project)):
    return await off_loop(_whole, found[0], found[1])


class Open(BaseModel):
    open: bool


@router.put("/v1/projects/{project_id}/site-log")
async def set_open(change: Open, found: tuple = Depends(_owned)):
    held = await off_loop(site_log.set_open, found[0], found[2]["user_id"], change.open)
    return await off_loop(_whole, found[0], True, held)


@router.post("/v1/projects/{project_id}/site-log/link")
async def new_link(found: tuple = Depends(_owned)):
    held = await off_loop(site_log.new_link, found[0])
    if held is None:
        raise HTTPException(409, "The site log is closed. Open it first.")
    return await off_loop(_whole, found[0], True, held)


class Block(BaseModel):
    blocked: bool


@router.put("/v1/projects/{project_id}/site-log/senders/{sender_id}")
async def block(sender_id: str, change: Block, found: tuple = Depends(_owned)):
    if not await off_loop(site_log.set_blocked, found[0], sender_id, change.blocked):
        raise HTTPException(404, "Not found")
    return await off_loop(_whole, found[0], True)


@router.get("/v1/projects/{project_id}/site-log/entries")
async def entries(since: Optional[str] = Query(None, max_length=20), until: Optional[str] = Query(None, max_length=20),
                  limit: int = Query(50, ge=1, le=200), found: tuple = Depends(_project)):
    return await off_loop(site_log.entries, found[0], since, until, limit)
