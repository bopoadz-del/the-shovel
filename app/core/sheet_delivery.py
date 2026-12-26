"""A workbook the platform made, on its way into the user's own Google Sheets.

``offer`` keeps the workbook as a card's file (app/core/confirm.py) and says
what is in it. The press writes that same file, once, as one delivery
(app/core/deliveries.py). A delivery that failed is made again from the
stored answer, never from a copy kept here.
"""
from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from app.core import agent_memory, confirm, deliveries, drive_auth, file_crypto, google_sheets
from app.core.deliveries import Outcome
from app.core.offload import off_loop

if TYPE_CHECKING:
    from app.lib import sheet_cells

_LOG = logging.getLogger(__name__)

KIND = google_sheets.FEATURE.name
_HERE = "Write this to Google Sheets"


def _connected(user_id: str) -> Tuple[str, bool]:
    """The Google account connected now, and whether it may make sheets: only
    one that is known by name may, as the card must name it."""
    token = drive_auth.load_token(user_id)
    account = (token or {}).get("email") or ""
    return account, bool(account) and drive_auth.FILE in drive_auth.scopes_of(token)


def may_write(user_id: str) -> bool:
    return _connected(user_id)[1]


def name_account(user_id: str) -> int:
    """The user came back from Google: their cards that were prepared with no
    account connected now name this one, before Write can be pressed."""
    account, allowed = _connected(user_id)
    if not allowed:
        return 0
    try:
        return sum(
            confirm.restate(row, {**row["payload"], "account": account}, {**row["card"], "account": account})
            for row in confirm.waiting(user_id, KIND) if not row["payload"]["account"])
    except SQLAlchemyError:  # the connection stands; a card left without an account is refused at the press
        _LOG.warning("the waiting sheet cards of user %s do not name the account yet", user_id, exc_info=True)
        return 0


def _allowed(project_id: str, conversation_id: Optional[str], message_id: Optional[str],
             auth: Dict[str, Any]) -> None:
    """Whether this user may export this now: the rule of the Excel routes."""
    from app.routers import exports

    exports._check_owner(project_id, auth["user_id"])
    if conversation_id:
        exports._require_conversation_in_project(project_id, conversation_id, auth)
    if message_id and agent_memory.get_message(conversation_id, message_id) is None:
        raise HTTPException(404, "That answer is not stored in this conversation")


def _check(payload: Dict[str, Any], auth: Dict[str, Any]) -> None:
    _allowed(payload["project_id"], payload["conversation_id"], payload["message_id"], auth)
    account, allowed = _connected(auth["user_id"])
    if not allowed:
        raise HTTPException(409, "Connect Google and allow the Shovel to make sheets first.")
    if account != payload["account"]:
        raise HTTPException(409, "Another Google account is connected now. Prepare it again." if payload["account"]
                            else "Google was connected after this card was made. Prepare it again.")


def _measure(data: bytes) -> Dict[str, Any]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), read_only=True)
    tabs, rows, cells = [], 0, 0
    for ws in wb.worksheets:
        tabs.append(ws.title)
        for row in ws.iter_rows(values_only=True):
            filled = sum(v is not None for v in row)
            cells += filled
            rows += bool(filled)
    return {"tabs": tabs, "rows": rows, "cells": cells}


async def offer(data: bytes, name: str, auth: Dict[str, Any], project_id: str, *,
                conversation_id: Optional[str] = None, message_id: Optional[str] = None,
                part: str = "", text_cells: int = 0) -> JSONResponse:
    """The card for this workbook, as the answer of an export route (202)."""
    if auth.get("auth_method") == "api_key":
        raise HTTPException(403, "Only a signed-in user can do this.")
    size = await off_loop(_measure, data)
    if size["cells"] > google_sheets.max_cells():
        raise HTTPException(422, f"This workbook has {size['cells']:,} filled cells. A sheet is written with "
                                 f"at most {google_sheets.max_cells():,}. Download the Excel file instead.")
    account, _ = await off_loop(_connected, auth["user_id"])
    title = name.removesuffix(".xlsx")
    row = await off_loop(
        confirm.propose, KIND, auth["user_id"], project_id, conversation_id,
        {"project_id": project_id, "conversation_id": conversation_id, "message_id": message_id,
         "part": part, "title": title, "account": account},
        {"title": _HERE, "name": title, "account": account, "tabs": size["tabs"], "rows": size["rows"],
         "cells": size["cells"], "text_cells": text_cells, "button": "Write",
         "message_id": message_id,
         "note": "The sheet will sit in your own Google account and follow its sharing."},
        data)
    return JSONResponse(confirm.shown(row), status_code=202)


async def _write(delivery: Dict[str, Any], made: Tuple[str, bytes]) -> Outcome:
    title, data = made
    try:
        token = await drive_auth.get_access_token(delivery["user_id"], drive_auth.FILE)
        there = await google_sheets.create(delivery["id"], title, data, token)
    except (drive_auth.DriveNotConnected, drive_auth.DriveAuthError):
        return Outcome(deliveries.FAILED, error_code=google_sheets.NOT_CONNECTED)
    except google_sheets.SheetNotWritten as exc:
        return Outcome(deliveries.FAILED, error_code=exc.code)
    except google_sheets.ReplyLost:
        return Outcome(deliveries.UNKNOWN, error_code=google_sheets.NOT_KNOWN)
    return Outcome(deliveries.SENT, there["id"], there["url"])


async def _find(delivery: Dict[str, Any]) -> Optional[Outcome]:
    token = await drive_auth.get_access_token(delivery["user_id"], drive_auth.FILE)
    there = await google_sheets.find(delivery["id"], token)
    return Outcome(deliveries.SENT, there["id"], there["url"]) if there else None


async def _do(row: Dict[str, Any], auth: Dict[str, Any]) -> Dict[str, Any]:
    payload = row["payload"]
    data = await off_loop(file_crypto.read_document, row["file"])
    counts = {k: row["card"][k] for k in ("rows", "cells", "text_cells")}
    delivery = await off_loop(
        lambda: deliveries.start(
            KIND, f"confirmation:{row['id']}", row["user_id"], project_id=payload["project_id"],
            conversation_id=payload["conversation_id"], message_id=payload["message_id"],
            target=payload["account"], part=payload["part"], counts=counts))
    done = await deliveries.carry_out(delivery, lambda: _write(delivery, (payload["title"], data)))
    return {"result": {"delivery": deliveries.shown(done)}, "counts": counts}


async def _remake(delivery: Dict[str, Any], auth: Dict[str, Any]) -> Tuple[str, bytes]:
    """The stored answer as a workbook again, with today's access."""
    from app.routers import exports

    payload = {"project_id": delivery["project_id"], "conversation_id": delivery["conversation_id"],
               "message_id": delivery["message_id"], "account": delivery["target"]}
    await off_loop(_check, payload, auth)
    data, name, _text = await off_loop(
        exports.answer_sheet, delivery["project_id"], delivery["conversation_id"],
        delivery["message_id"], delivery["part"], auth)
    return name.removesuffix(".xlsx"), data


def for_sheet(data: bytes, placed: List[sheet_cells.Placed], tables: Set[str], cited: List[str]) -> Tuple[bytes, int]:
    """An answer's workbook with the figures of its ``tables`` as numbers and
    the sources of all of them on a last tab, and how many cells that hold a digit stayed text."""
    from openpyxl import load_workbook

    from app.lib import sheet_cells

    wb = load_workbook(io.BytesIO(data))
    stayed = sum(sheet_cells.set_numbers(wb[tab]) for tab in sorted(tables))
    sheet_cells.add_sources(wb, placed, source_of, cited)
    for ws in wb.worksheets:
        sheet_cells.set_direction(ws)
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue(), stayed


MESSAGE_TAB = "Message"


def source_of(entry: Dict[str, Any]) -> Tuple[str, str]:
    """A stored figure's source in words, and its page."""
    from app.agents import provenance_trail as pt

    page = str(entry.get("page_or_section") or entry.get("page") or "")
    if entry.get("doc_name"):
        return str(entry["doc_name"]), page
    said = entry.get("said_in") or {}
    words = {pt.SOURCE_USER: "Your own words", pt.SOURCE_OWN: "Own working",
             pt.SOURCE_GENERAL: "General knowledge", pt.SOURCE_USER_NOTE: pt.USER_NOTE_LABEL,
             pt.SOURCE_CALCULATOR: "Calculation"}.get(entry.get("source") or "")
    if words is None:
        words = f"Said in your earlier chat of {said['on']}. No source." if said.get("on") else "No source"
    if entry.get("traces_to") and entry.get("source") in (pt.SOURCE_CALCULATOR, pt.SOURCE_OWN):
        words += f": {entry['traces_to']}"
    return words, page


confirm.register(confirm.Kind(KIND, google_sheets.FEATURE.name, _check, _do))
deliveries.register(deliveries.Sender(KIND, google_sheets.FEATURE.name, _find, _remake, _write, google_sheets.WORDS))
