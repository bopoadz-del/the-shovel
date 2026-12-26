"""Where trace records (``trace/1``) are kept, and the last working sheet of
each conversation.

One JSON line per answered turn in ``$DATA_DIR/trace_records/<UTC date>.jsonl``
(on live, DATA_DIR is the shared file system), appended under a lock. The
owner and the testers download them through the admin route; nothing here
reads a record's contents to decide anything.

The last sheet of a conversation is what the next turn's sheet starts from
(its givens and the inputs already asked for carry over). It is the last
record's sheet for that user, project AND conversation -- never the
conversation id alone -- held in memory and read back from the day's file
after a restart. ``carried_sheet`` hands it over only for a stored
conversation the user passes the conversation access check on.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
#: Last sheets held in memory, keyed (conversation, user, project); oldest
#: dropped first.
_MAX_HELD = 512
_LAST_SHEET: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()


def _key(conversation_id: Any, user_id: Any, project_id: Any) -> Tuple[str, str, str]:
    return (str(conversation_id or ""), str(user_id or ""), str(project_id or ""))


def directory() -> Path:
    return Path(os.getenv("DATA_DIR") or "./data") / "trace_records"


def _day_file(day: str) -> Path:
    _dt.date.fromisoformat(day)  # a day that is not a date never becomes a path
    return directory() / f"{day}.jsonl"


def save(record: Dict[str, Any], conversation_id: Optional[str] = None,
         now: Optional[_dt.datetime] = None, user_id: Optional[str] = None,
         project_id: Optional[str] = None) -> Optional[str]:
    """Append ``record`` to today's file; returns its id (``<day>/<uuid>``)
    or None when it could not be written (the turn's answer is never lost
    for a record that was not kept; the failure is logged). The row carries
    the user and project ids the sheet is keyed by (ids, never words)."""
    stamp = (now or _dt.datetime.now(_dt.timezone.utc)).astimezone(_dt.timezone.utc)
    day = stamp.date().isoformat()
    record_id = f"{day}/{uuid.uuid4().hex}"
    key = _key(conversation_id, user_id, project_id)
    row = dict(record, record_id=record_id, conversation=key[0], user=key[1], project=key[2],
               saved_at=stamp.isoformat())
    line = json.dumps(row, ensure_ascii=False, default=str, sort_keys=True)
    try:
        with _LOCK:
            path = _day_file(day)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if conversation_id and isinstance(record.get("sheet"), dict):
                _LAST_SHEET[key] = record["sheet"]
                _LAST_SHEET.move_to_end(key)
                while len(_LAST_SHEET) > _MAX_HELD:
                    _LAST_SHEET.popitem(last=False)
    except OSError:
        _LOG.warning("trace record not written", exc_info=True)
        return None
    return record_id


def _rows(day: str) -> Iterator[Dict[str, Any]]:
    path = _day_file(day)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                _LOG.warning("trace record line in %s is not JSON; skipped", path.name)
                continue
            if isinstance(row, dict):
                yield row


def records(day: str, conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """The records of one UTC day (``YYYY-MM-DD``), in the order written;
    only one conversation's when ``conversation_id`` is given. These carry the
    full turn (the user's own words and their documents' text): for internal
    use -- the gated export (``export_rows``) and the carried sheet -- never a
    download. A scorer's download takes ``masked_records``."""
    return [r for r in _rows(day) if not conversation_id or r.get("conversation") == conversation_id]


def masked_records(day: str, conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """The records a scorer downloads: the masked ``rounds`` form, with the
    full turn stripped. The full turn never travels on this ungated path --
    only through the gated export, which puts the user's own words and their
    documents' text behind the four gates. Stripping it here is why a record
    is safe to hand to any tester."""
    out: List[Dict[str, Any]] = []
    for record in records(day, conversation_id):
        masked = dict(record)
        masked.pop("full", None)
        out.append(masked)
    return out


def last_sheet(conversation_id: Optional[str], user_id: Optional[str] = None,
               project_id: Optional[str] = None,
               now: Optional[_dt.datetime] = None) -> Optional[Dict[str, Any]]:
    """The last sheet the turns of this user, project and conversation wrote
    (today or yesterday, UTC), or None. A sheet another user or another
    project wrote under the same conversation id is never returned."""
    if not conversation_id:
        return None
    key = _key(conversation_id, user_id, project_id)
    held = _LAST_SHEET.get(key)
    if held is not None:
        return held
    today = (now or _dt.datetime.now(_dt.timezone.utc)).astimezone(_dt.timezone.utc).date()
    for day in (today, today - _dt.timedelta(days=1)):
        found = None
        for row in records(day.isoformat(), conversation_id):
            if (str(row.get("user") or ""), str(row.get("project") or "")) != key[1:]:
                continue
            if isinstance(row.get("sheet"), dict):
                found = row["sheet"]
        if found is not None:
            return found
    return None


def carried_sheet(conversation_id: Optional[str], user_id: Optional[str],
                  project_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """The sheet the next turn starts from, or None. Handed over only when
    the conversation is stored and ``user_id`` passes the same access check
    the conversation itself passes on the public routes; then the sheet is
    the one this user wrote on this project in this conversation."""
    if not conversation_id:
        return None
    from fastapi import HTTPException

    from app.core import agent_memory
    from app.routers.agents import _enforce_conversation_access

    if agent_memory.get_conversation(str(conversation_id)) is None:
        return None  # an id with no stored conversation carries nothing
    try:
        _enforce_conversation_access(str(conversation_id), {"user_id": user_id})
    except HTTPException as refused:
        # Not an error: this user may not open the conversation, so no
        # sheet is carried. Ids only, never the conversation's words.
        _LOG.info("sheet not carried: conversation %s refused for user %s (%s)",
                  conversation_id, user_id, refused.status_code)
        return None
    return last_sheet(conversation_id, user_id, project_id)


#: A system-message hash: 64 lowercase hex, as ``trace_record.system_digest``
#: writes it. Nothing else becomes a path under the store.
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")


def _system_dir() -> Path:
    return directory() / "system_messages"


def put_system(digest: str, text: str) -> None:
    """Keep the system message ``text`` once, under its hash ``digest``. A hash
    already kept is left as it is (same content, same hash), so a record that
    references it carries only the hash, never the message again."""
    d = str(digest or "")
    if not _DIGEST.match(d):
        return
    try:
        with _LOCK:
            path = _system_dir() / f"{d}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_text(str(text or ""), encoding="utf-8")
    except OSError:
        _LOG.warning("system message not kept", exc_info=True)


def get_system(digest: str) -> Optional[str]:
    """The system message kept under ``digest``, or None when none is."""
    d = str(digest or "")
    if not _DIGEST.match(d):
        return None
    path = _system_dir() / f"{d}.txt"
    try:
        return path.read_text(encoding="utf-8") if path.exists() else None
    except OSError:
        _LOG.warning("system message not read", exc_info=True)
        return None


def stamp(record_id: str, by: str, path_right: bool, at: Optional[str] = None,
          now: Optional[_dt.datetime] = None,
          may_open: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Optional[Dict[str, Any]]:
    """The door a tester run or a user uses to stamp one saved record verified.

    Stamps the record ``record_id`` (``<day>/<uuid>``) by ``by``
    (``tester:<run>`` or ``user:<id>``) with ``path_right``, and persists the
    stamp in that day's file (the line is rewritten in place under the lock).
    Returns the stamped record, or None when no record of that id is there.
    When ``may_open`` is given and returns False for the found record, nothing
    is stamped and None is returned (the file is unchanged) -- a caller may not
    stamp a chat it could not open. Raises ``ValueError`` for a verifier that
    is not a tester or a user, or a non-bool ``path_right`` -- the model that
    wrote the answer can never stamp it, whether or not the record is found."""
    from app.agents.driver import trace_record

    when = str(at) if at else (now or _dt.datetime.now(_dt.timezone.utc)).astimezone(
        _dt.timezone.utc).isoformat()
    # Validate the stamp first, so a bad verifier is refused even for a record
    # that is not there; the one validator (trace_record) stays the only one.
    trace_record.stamp_verified({}, by, when, path_right)
    rid = str(record_id or "")
    day = rid.partition("/")[0]
    try:
        _dt.date.fromisoformat(day)  # a record_id with no valid <day>/ part names no file
    except ValueError:
        _LOG.info("stamp: record_id %r has no valid <day>/ part; no such record", record_id)
        return None
    with _LOCK:
        path = _day_file(day)
        if not path.exists():
            return None
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        stamped: Optional[Dict[str, Any]] = None
        for i, row in enumerate(rows):
            if isinstance(row, dict) and row.get("record_id") == rid:
                if may_open is not None and not may_open(row):
                    return None  # caller may not open this chat: refused, file unchanged
                stamped = trace_record.stamp_verified(row, by, when, path_right)
                rows[i] = stamped
                break
        if stamped is None:
            return None
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, default=str, sort_keys=True) + "\n")
        os.replace(tmp, path)
    return stamped


def _system_digest_of(row: Dict[str, Any]) -> str:
    return str((row.get("full") or {}).get("system") or "")


def _sort_out(row: Dict[str, Any], project_id: str, gone: set, kept: set) -> bool:
    """Whether ``row`` is the project's. Its system message is noted in
    ``gone``, another project's in ``kept``."""
    mine = row.get("project") == project_id
    (gone if mine else kept).add(_system_digest_of(row))
    return mine


def forget_project(project_id: str) -> int:
    """Drop the project's records from every day's file, its held sheets, and
    the system messages only its records referenced. Returns the records
    dropped."""
    from app.core.jsonl_events import drop_rows

    gone: set = set()
    kept: set = set()

    with _LOCK:
        for key in [k for k in _LAST_SHEET if k[2] == project_id]:
            del _LAST_SHEET[key]
        removed = sum(drop_rows(str(path), lambda row: _sort_out(row, project_id, gone, kept)) for path in sorted(directory().glob("*.jsonl")))
        for digest in gone - kept:
            if _DIGEST.match(digest):
                (_system_dir() / f"{digest}.txt").unlink(missing_ok=True)
    return removed


def export_rows(rows: Iterable[Dict[str, Any]],
                may_open: Optional[Callable[[Dict[str, Any]], bool]] = None) -> Dict[str, Any]:
    """The export: provider-neutral training rows from ``rows``, one per
    exportable record (its messages with the system message put back from the
    store, the tools offered, and the target calls), and a refusal naming the
    gate(s) each other record fails. Nothing exportable is left out; no
    gated-out record (a held-back or unset question, an unverified or
    wrong-path record, a figure with no source) becomes a row.

    When ``may_open`` is given and returns False for a record, ``"access"`` is
    named beside any gate it fails and the record is refused: its text, its
    question and its tool results appear in no row and no refusal -- only its
    id and the reasons. A record the caller may not open never becomes a row."""
    from app.agents.driver import trace_record

    kept: List[Dict[str, Any]] = []
    refused: List[Dict[str, Any]] = []
    for record in rows or []:
        if not isinstance(record, dict):
            continue
        fails: List[str] = []
        if may_open is not None and not may_open(record):
            fails.append("access")
        fails += trace_record.gate_failures(record)
        if fails:
            refused.append({"record_id": record.get("record_id"), "gates": fails})
            continue
        ref = (record.get("full") or {}).get("system") if isinstance(record.get("full"), dict) else None
        try:
            kept.append(trace_record.training_row(record, get_system(ref) or ""))
        except ValueError as why:
            # The record passes the four gates but its system message is not in
            # the store (so it cannot be put back): named, never a broken row.
            refused.append({"record_id": record.get("record_id"), "gates": [str(why)]})
    return {"rows": kept, "refused": refused}


def forget_held() -> None:
    """Drop the in-memory sheets (a restart; used by tests)."""
    with _LOCK:
        _LAST_SHEET.clear()
