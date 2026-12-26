"""Google Sheets: one workbook the platform made, written once into the
user's own Drive as a Google Sheet.

One resumable upload that Google converts, so there is one file or none and
the formulas stay. Every file carries a mark with the delivery's id
(``appProperties``). The mark answers two questions: whether a file whose
reply was lost is there (``find``), and whether a file somebody imports is the
platform's own output, which is not evidence (``made_here``).

Only the two fixed Google addresses below are called, through ``_request``.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import Any, Dict, Optional
from urllib.parse import urlsplit

import httpx

from app.core import features

logger = logging.getLogger(__name__)

FEATURE = features.register(features.Feature(
    "google_sheets", "GOOGLE_SHEETS_ENABLED",
    needs=("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET"), outside=True))

MARK = "shovel_delivery"
#: The longest name a sheet is given.
TITLE_MAX = 120
REFUSED_IMPORT = "This sheet was made by the Shovel, so it is not added as a source."

_FILES = "https://www.googleapis.com/drive/v3/files"
_UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_SHEET = "application/vnd.google-apps.spreadsheet"
#: Seconds between tries when Google is busy, and between looks for a file
#: whose reply was lost.
_BUSY_WAITS = (1.0, 4.0, 10.0)
_FIND_WAITS = (5.0, 25.0, 60.0)
_LONGEST_WAIT = 60.0
#: The reasons Google gives with a 403 that mean "slower", not "no".
_SLOWER = frozenset({"rateLimitExceeded", "userRateLimitExceeded"})

NOT_CONNECTED, NOT_ALLOWED, DRIVE_FULL, BUSY, REFUSED, NOT_KNOWN = (
    "not_connected", "not_allowed", "drive_full", "google_busy", "google_refused", "not_known")
WORDS = {
    NOT_CONNECTED: "Google no longer accepts the connection. Connect Google again.",
    NOT_ALLOWED: "Google did not allow it for this account.",
    DRIVE_FULL: "The Google Drive of this account is full.",
    BUSY: "Google was busy or could not be reached. Nothing was written.",
    REFUSED: "Google refused the file. Nothing was written.",
    NOT_KNOWN: "It is not known whether the sheet was written. Look in your Google Drive.",
}


class SheetNotWritten(Exception):
    """Google said no; there is no file. ``code`` is a key of ``WORDS``."""

    def __init__(self, code: str):
        super().__init__(WORDS[code])
        self.code = code


class ReplyLost(Exception):
    """The file left and nothing is known of what became of it."""


def on() -> bool:
    return features.on(FEATURE.name)


def max_cells() -> int:
    return int(os.getenv("GOOGLE_SHEETS_MAX_CELLS") or 500_000)


def made_here(meta: Optional[Dict[str, Any]]) -> bool:
    """Whether a Drive file's metadata carries the platform's own mark."""
    return bool(((meta or {}).get("appProperties") or {}).get(MARK))


async def _request(method: str, url: str, **kwargs: Any) -> httpx.Response:
    """The one door to Google here. Overridable seam for tests."""
    async with httpx.AsyncClient(timeout=120) as client:
        return await client.request(method, url, **kwargs)


def _reasons(resp: httpx.Response) -> set:
    try:
        errors = (resp.json().get("error") or {}).get("errors") or []
        return {str(e.get("reason")) for e in errors}
    except (ValueError, AttributeError):
        return set()


def _busy(resp: httpx.Response) -> bool:
    return resp.status_code == 429 or resp.status_code >= 500 or (
        resp.status_code == 403 and bool(_reasons(resp) & _SLOWER))


def _refusal(resp: httpx.Response) -> SheetNotWritten:
    if resp.status_code == 401:
        return SheetNotWritten(NOT_CONNECTED)
    if resp.status_code == 403:
        return SheetNotWritten(DRIVE_FULL if "storageQuotaExceeded" in _reasons(resp) else NOT_ALLOWED)
    logger.warning("Google refused a sheet: HTTP %s", resp.status_code)
    return SheetNotWritten(REFUSED)


async def _wait(seconds: float, resp: Optional[httpx.Response] = None) -> None:
    asked = str(resp.headers.get("Retry-After") or "") if resp is not None else ""
    await asyncio.sleep(min(max(seconds, float(asked)) if asked.isdigit() else seconds, _LONGEST_WAIT))


async def _open_upload(delivery_id: str, title: str, size: int, token: str) -> str:
    """The address this one file is sent to. Nothing is written by asking."""
    for wait in (*_BUSY_WAITS, None):
        resp = None
        try:
            resp = await _request(
                "POST", _UPLOAD, params={"uploadType": "resumable", "fields": "id,webViewLink"},
                headers={"Authorization": f"Bearer {token}", "X-Upload-Content-Type": _XLSX,
                         "X-Upload-Content-Length": str(size)},
                json={"name": title, "mimeType": _SHEET, "appProperties": {MARK: delivery_id}})
        except httpx.HTTPError:
            logger.warning("Google could not be reached to open an upload", exc_info=True)
        if resp is not None and resp.status_code == 200:
            where = resp.headers.get("Location") or ""
            if urlsplit(where)[:2] != urlsplit(_UPLOAD)[:2]:
                raise SheetNotWritten(REFUSED)  # the file goes to Google and nowhere else
            return where
        if resp is not None and not _busy(resp):
            raise _refusal(resp)
        if wait is not None:
            await _wait(wait, resp)
    raise SheetNotWritten(BUSY)


async def _send(where: str, data: bytes, token: str) -> httpx.Response:
    """Send the bytes to that one address. It makes one file however often it
    is asked, so a busy answer is asked how far it came and carried on."""
    total, start = len(data), 0
    headers = {"Authorization": f"Bearer {token}"}
    try:
        for wait in (*_BUSY_WAITS, None):
            resp = await _request("PUT", where, content=data[start:], headers={
                **headers, "Content-Range": f"bytes {start}-{total - 1}/{total}" if start < total else f"bytes */{total}"})
            if not _busy(resp):
                break
            if wait is None:
                raise ReplyLost
            await _wait(wait, resp)
            resp = await _request("PUT", where, content=b"", headers={**headers, "Content-Range": f"bytes */{total}"})
            if resp.status_code == 308:
                got = re.fullmatch(r"bytes=0-(\d+)", resp.headers.get("Range") or "")
                start = int(got.group(1)) + 1 if got else 0
            elif not _busy(resp):
                break
    except httpx.HTTPError as exc:
        raise ReplyLost from exc
    if resp.status_code in (200, 201):
        return resp
    if resp.status_code in (308, 404, 410):
        raise ReplyLost  # the address is spent: it may have made the file
    raise _refusal(resp)


async def create(delivery_id: str, title: str, data: bytes, token: str) -> Dict[str, str]:
    """Write the workbook. Returns ``{"id", "url"}``; raises
    ``SheetNotWritten`` when there is no file, ``ReplyLost`` when that is not
    known after looking for it."""
    where = await _open_upload(delivery_id, title, len(data), token)
    try:
        body = (await _send(where, data, token)).json()
        if body.get("id"):
            return _file(body)
    except (ReplyLost, ValueError):
        logger.warning("the reply for sheet %s was lost; looking for the file", delivery_id)
    for wait in _FIND_WAITS:
        await _wait(wait)
        try:
            there = await find(delivery_id, token)
        except (httpx.HTTPError, ReplyLost):
            logger.warning("Google could not be asked for sheet %s", delivery_id, exc_info=True)
            continue
        if there:
            return there
    raise ReplyLost


def _file(meta: Dict[str, Any]) -> Dict[str, str]:
    return {"id": str(meta["id"]), "url": str(meta.get("webViewLink")
                                              or f"https://docs.google.com/spreadsheets/d/{meta['id']}/edit")}


async def find(delivery_id: str, token: str) -> Optional[Dict[str, str]]:
    """The file that carries this delivery's mark, or None when Google says
    there is none. Raises ``ReplyLost`` when Google did not look everywhere."""
    resp = await _request("GET", _FILES, headers={"Authorization": f"Bearer {token}"}, params={
        "q": f"appProperties has {{ key='{MARK}' and value='{delivery_id}' }}",
        "fields": "incompleteSearch,files(id,webViewLink)"})
    body = resp.json() if resp.status_code == 200 else {}
    if body.get("files"):
        return _file(body["files"][0])
    if resp.status_code != 200 or body.get("incompleteSearch") is not False:
        raise ReplyLost
    return None
