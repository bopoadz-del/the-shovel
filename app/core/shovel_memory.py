"""Per-project, per-user memory ledger for the Shovel chat.

One JSON registry per project (no service). Records are typed, schema-validated,
full-replace by id, and soft-deleted. The read path injects a relevance-filtered,
capped subset into the chat context as context only - never as a source of
figures.
"""
from __future__ import annotations

import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set

from filelock import FileLock
from pydantic import BaseModel, Field, field_validator

#: Record classes the model may store. No other value is accepted.
#: ``source_note`` says where a kind of fact is found for this project (which
#: document, schedule or register holds it), never the fact itself.
#: ``user_choice`` is an option or figure the user chose when the sources gave
#: more than one; it is the user's own word, and the answer says so.
RECORD_TYPES = {
    "user_correction", "preference", "verified_project_state",
    "source_note", "user_choice",
}

#: The only record classes whose content may hold a digit: the user's own
#: stated preference or choice. Every other class is refused a digit, because a
#: number in memory must never become an answer's fact.
FIGURE_ALLOWED_TYPES = {"preference", "user_choice"}

_FIGURE_RE = re.compile(r"\d")


from app.core.currencies import CODE_OR_SYMBOL_PATTERN
def value_figures(text: Any) -> List[str]:
    """The figures of ``text`` that are VALUES, as written.

    A ``source_note`` says WHERE a figure lives, so it may name a document
    identifier ("BOQ rev 3", "drawing A-101", "clause 4.2.1") but never hold
    the figure itself. A figure is a value by the form of its token: it
    carries a unit or a currency (the units and currencies the formula layer
    already holds as data), or it is written as a measured quantity
    (thousands separators or a decimal part). A figure fused to letters or
    hyphens ("A-101", "C40"), one inside a numbering scheme ("4.2.1") and a
    bare integer ("rev 3", "page 4") are locators, not values: nothing in
    their form makes them an amount.

    Known limits, both on the strict side or stated: a bare integer value
    ("the rate is 12000") is saved, and a two-part clause number ("clause
    4.2") is refused as a decimal; the note is then reworded.
    """
    from app.lib import construction_formulas as _cf

    unit = _cf._TEXT_UNIT_RE
    ccy = CODE_OR_SYMBOL_PATTERN
    num = r"\d[\d,]*(?:\.\d+)?"
    locator_edge = r"(?<![\w.,/$-])"
    patterns = [
        # a figure with a unit: "300 mm", "9 hours", "5 %"
        re.compile(rf"{locator_edge}({num})(?!\.\d)\s*(?:{unit})", re.IGNORECASE),
        # a figure with a currency after it: "12000 AED"
        re.compile(rf"{locator_edge}({num})(?!\.\d)\s*{ccy}(?![A-Za-z])"),
        # a currency before the figure: "SAR 1,200", "$5"
        re.compile(rf"(?<![A-Za-z]){ccy}\s*({num})(?!\.\d)"),
        # a bare measured quantity: separators or a decimal part, never a
        # numbering scheme ("4.2.1") or a code tail
        re.compile(rf"{locator_edge}(\d{{1,3}}(?:,\d{{3}})+|\d+\.\d+)(?!\.\d)(?![\w,])"),
    ]
    found = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            found.append(match.group(1))
    return list(dict.fromkeys(found))

#: Safe project identifiers for the filesystem path.
_SAFE_PROJECT_ID = re.compile(r"[A-Za-z0-9_-]+\Z")

#: Maximum records injected into one turn and the byte budget for the block.
DEFAULT_MAX_RECORDS = 20
DEFAULT_MAX_BYTES = 4096

#: Longest wait for another process to finish writing the ledger.
_LOCK_WAIT_S = 30

#: One-line summary length.
_SUMMARY_LEN = 120


class MemoryError(ValueError):
    """A validation or store error the tool layer can return to the model."""


class MemoryRecord(BaseModel):
    """One ledger record, as stored on disk."""

    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    user_id: str
    type: str
    content: str = Field(min_length=1)
    provenance: str = Field(min_length=1)
    fingerprint: Optional[str] = None
    brief_sha: Optional[str] = None
    #: Set by the server, never by the model: a record with a conversation id
    #: is the scratch section of that one chat. It is shown only in that chat
    #: and removed when the chat is cleared or deleted (``clear_chat_scratch``).
    conversation_id: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""
    deleted: bool = False
    deleted_at: Optional[str] = None

    @field_validator("type")
    @classmethod
    def _type_allowed(cls, value: str) -> str:
        if value not in RECORD_TYPES:
            raise ValueError(f"type must be one of {sorted(RECORD_TYPES)}")
        return value

    @field_validator("content")
    @classmethod
    def _content_no_figures_unless_user_stated(cls, value: str, info) -> str:
        record_type = info.data.get("type")
        if record_type in FIGURE_ALLOWED_TYPES:
            return value
        if record_type == "source_note":
            refused = value_figures(value)
            if refused:
                raise ValueError(
                    "a source_note names where a figure lives, never the figure "
                    f"itself ({', '.join(refused)}); figures in answers come from "
                    "documents or kernel computations"
                )
            return value
        if _FIGURE_RE.search(value):
            raise ValueError(
                "records that are not the user's stated preference or choice may not "
                "carry figures; figures in answers come from documents or kernel "
                "computations"
            )
        return value


_lock = threading.Lock()
_initialized_for_data_dir: Optional[str] = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _data_dir() -> str:
    return os.getenv("DATA_DIR", "./data")


def _ensure_dir(path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def _registry_path(project_id: str) -> str:
    if not project_id or not _SAFE_PROJECT_ID.match(project_id):
        raise MemoryError("memory needs a valid project")
    return os.path.join(_data_dir(), "projects", project_id, "shovel_memory.json")


def _load_registry(project_id: str) -> Dict[str, Any]:
    path = _registry_path(project_id)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        return {"version": 1, "records": []}
    except json.JSONDecodeError as exc:
        raise MemoryError(f"memory registry is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        raise MemoryError("memory registry has no records list")
    return data


def _save_registry(project_id: str, registry: Dict[str, Any]) -> None:
    path = _registry_path(project_id)
    _ensure_dir(path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(registry, fh, ensure_ascii=False, indent=2)


@contextmanager
def _ledger_locked(project_id: str) -> Iterator[None]:
    """Hold the project's ledger for one read-modify-write. The lock is a file
    beside the ledger, so every worker process on the store waits on it: a
    writer that read before a chat was cleared cannot write its scratch back."""
    path = _registry_path(project_id)
    _ensure_dir(path)
    with _lock, FileLock(path + ".lock", timeout=_LOCK_WAIT_S):
        yield


def _max_records() -> int:
    try:
        value = int(os.getenv("SHOVEL_MEMORY_MAX_RECORDS") or DEFAULT_MAX_RECORDS)
    except ValueError:
        value = DEFAULT_MAX_RECORDS
    return max(1, value)


def _max_bytes() -> int:
    try:
        value = int(os.getenv("SHOVEL_MEMORY_MAX_BYTES") or DEFAULT_MAX_BYTES)
    except ValueError:
        value = DEFAULT_MAX_BYTES
    return max(256, value)


def _clean_record_data(data: Dict[str, Any]) -> Dict[str, Any]:
    """Only the fields the model may supply. The fingerprint is never one of
    them: it is computed server-side from the project's stored identity."""
    allowed = {"type", "content", "provenance"}
    return {k: v for k, v in data.items() if k in allowed}


def current_fingerprint(project_id: Optional[str]) -> Optional[str]:
    """The project-state fingerprint injection compares against.

    The project's stored identity set (``projects.identity``), re-derived
    first when it is marked stale - the same read pattern the platform's own
    redactor uses, so save-side and inject-side always compare the same
    value. ``None`` when the project has no identity yet; the model never
    supplies it.
    """
    if not project_id:
        return None
    from sqlalchemy import select

    from app.core import project_identity
    from app.core import projects as _projects_store
    from app.core.models import Project

    def _read() -> Optional[str]:
        with _projects_store.SessionLocal() as session:
            return session.execute(
                select(Project.identity).where(Project.id == project_id)
            ).scalar_one_or_none()

    try:
        _projects_store._ensure_db()
        raw = _read()
        try:
            stored = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            stored = {}
        if not isinstance(stored, dict):
            stored = {}
        if raw is not None and (stored.get("stale") or "derived" not in stored):
            project_identity.refresh(project_id)
            raw = _read()
        return raw
    except Exception as exc:
        raise MemoryError(f"memory cannot read the project identity: {exc}") from exc


def _make_record(**kwargs: Any) -> MemoryRecord:
    """Construct a record, turning schema/validation errors into MemoryError."""
    try:
        return MemoryRecord(**kwargs)
    except ValueError as exc:
        raise MemoryError(str(exc)) from exc


def save_record(
    project_id: str,
    user_id: str,
    data: Dict[str, Any],
    brief_sha: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a new record. Refused if schema or never-a-figure rule fails.

    ``brief_sha`` is server-side like the fingerprint: a record that
    references a brief carries its hash; the model never supplies it.
    ``conversation_id`` is server-side too: given, the record is that chat's
    scratch and lives only as long as the chat."""
    if not user_id:
        raise MemoryError("memory needs a user")
    cleaned = _clean_record_data(data)
    if cleaned.get("type") == "verified_project_state":
        cleaned["fingerprint"] = current_fingerprint(project_id)
    if brief_sha is not None:
        cleaned["brief_sha"] = brief_sha
    if conversation_id:
        cleaned["conversation_id"] = conversation_id
    now = _now()
    record = _make_record(
        user_id=user_id,
        **cleaned,
        created_at=now,
        updated_at=now,
    )
    with _ledger_locked(project_id):
        registry = _load_registry(project_id)
        registry["records"].append(record.model_dump())
        _save_registry(project_id, registry)
    return _record_dict(record)


def update_record(
    project_id: str,
    user_id: str,
    record_id: str,
    data: Dict[str, Any],
) -> Dict[str, Any]:
    """Full-replace update by id for records owned by ``user_id``."""
    if not user_id:
        raise MemoryError("memory needs a user")
    cleaned = _clean_record_data(data)
    if cleaned.get("type") == "verified_project_state":
        cleaned["fingerprint"] = current_fingerprint(project_id)
    now = _now()
    with _ledger_locked(project_id):
        registry = _load_registry(project_id)
        for idx, row in enumerate(registry["records"]):
            if row.get("id") == record_id and row.get("user_id") == user_id and not row.get("deleted"):
                cleaned["id"] = record_id
                cleaned["user_id"] = user_id
                cleaned["conversation_id"] = row.get("conversation_id")
                cleaned["created_at"] = row.get("created_at", now)
                cleaned["updated_at"] = now
                cleaned["deleted"] = False
                cleaned["deleted_at"] = None
                record = _make_record(**cleaned)
                registry["records"][idx] = record.model_dump()
                _save_registry(project_id, registry)
                return _record_dict(record)
    raise MemoryError(f"no active record {record_id!r} for this user")


def delete_record(project_id: str, user_id: str, record_id: str) -> Dict[str, Any]:
    """Soft-delete a record."""
    if not user_id:
        raise MemoryError("memory needs a user")
    now = _now()
    with _ledger_locked(project_id):
        registry = _load_registry(project_id)
        for row in registry["records"]:
            if row.get("id") == record_id and row.get("user_id") == user_id and not row.get("deleted"):
                row["deleted"] = True
                row["deleted_at"] = now
                _save_registry(project_id, registry)
                return _record_dict(MemoryRecord(**row))
    raise MemoryError(f"no active record {record_id!r} for this user")


def list_records(
    project_id: str,
    user_id: str,
    include_deleted: bool = False,
) -> List[Dict[str, Any]]:
    """All records for ``user_id`` in ``project_id``."""
    registry = _load_registry(project_id)
    rows = registry.get("records", [])
    if include_deleted:
        filtered = [r for r in rows if r.get("user_id") == user_id]
    else:
        filtered = [r for r in rows if r.get("user_id") == user_id and not r.get("deleted")]
    return [_record_dict(MemoryRecord(**r)) for r in filtered]


def clear_chat_scratch(project_id: Optional[str], conversation_id: Optional[str]) -> int:
    """Remove every scratch record of one chat (all users). Returns how many.

    Called when the chat ends (cleared or deleted). Scratch is removed, not
    soft-deleted: it was the working sheet of a chat that no longer exists."""
    if not project_id or not conversation_id:
        return 0
    with _ledger_locked(project_id):
        registry = _load_registry(project_id)
        rows = registry["records"]
        kept = [r for r in rows if r.get("conversation_id") != conversation_id]
        removed = len(rows) - len(kept)
        if removed:
            registry["records"] = kept
            _save_registry(project_id, registry)
    return removed


def _record_dict(record: MemoryRecord) -> Dict[str, Any]:
    return record.model_dump()


def _query_terms(query: str) -> Set[str]:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", query or "")}


def _score(row: Dict[str, Any], terms: Set[str]) -> int:
    content = str(row.get("content") or "").lower()
    return sum(1 for term in terms if term in content)


def relevant_records(
    project_id: str,
    user_id: str,
    query: str,
    current_fingerprint: Optional[str] = None,
    max_records: Optional[int] = None,
    max_bytes: Optional[int] = None,
    current_brief_sha: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Return the capped, relevance-sorted records for injection.

    A chat's scratch records belong to that chat only: they are neither shown
    nor counted in any other chat, or when no chat is given.

    Stale records are excluded from injection and counted: a
    ``verified_project_state`` whose save-side fingerprint differs from
    ``current_fingerprint``, and any record whose stored ``brief_sha``
    differs from ``current_brief_sha`` (a record that references a brief is
    stale once the brief is not the current one). ``total`` counts every
    active record, stale included, so the context block's total line can
    say how many were excluded.
    """
    max_records = max_records if max_records is not None else _max_records()
    max_bytes = max_bytes if max_bytes is not None else _max_bytes()
    rows = [r for r in list_records(project_id, user_id, include_deleted=False)
            if not r.get("conversation_id") or r.get("conversation_id") == conversation_id]
    terms = _query_terms(query)

    def keep(row: Dict[str, Any]) -> bool:
        if row.get("brief_sha") is not None and row.get("brief_sha") != current_brief_sha:
            return False
        if row.get("type") == "verified_project_state":
            return row.get("fingerprint") == current_fingerprint
        return True

    kept = [r for r in rows if keep(r)]
    stale_excluded = len(rows) - len(kept)

    scored = sorted(
        ((r, _score(r, terms)) for r in kept),
        key=lambda item: (item[1], item[0].get("updated_at", "")),
        reverse=True,
    )

    chosen: List[Dict[str, Any]] = []
    used = 0
    header = "Memory records (context, not facts):"
    for row, _ in scored:
        summary = _one_line(row)
        line_len = len(summary.encode("utf-8"))
        if used + line_len + 1 > max_bytes or len(chosen) >= max_records:
            break
        chosen.append(row)
        used += line_len + 1

    return {
        "records": chosen,
        "shown": len(chosen),
        "total": len(rows),
        "stale_excluded": stale_excluded,
        "bytes": used + len(header.encode("utf-8")),
    }


def _one_line(row: Dict[str, Any]) -> str:
    content = str(row.get("content") or "").replace("\n", " ")
    if len(content) > _SUMMARY_LEN:
        content = content[:_SUMMARY_LEN].rsplit(" ", 1)[0] + " ..."
    scope = ", this chat" if row.get("conversation_id") else ""
    return f"- [{row.get('type')}{scope}] {content}"


def build_context_block(
    project_id: Optional[str],
    user_id: Optional[str],
    query: str,
    current_fingerprint: Optional[str] = None,
    current_brief_sha: Optional[str] = None,
    conversation_id: Optional[str] = None,
) -> Optional[str]:
    """A system-message block of relevant memory, or None when none exists.

    Stale records are never injected but are counted in the total line, so
    the model can see that memory exists and part of it went stale."""
    if not project_id or not user_id:
        return None
    result = relevant_records(project_id, user_id, query, current_fingerprint,
                              current_brief_sha=current_brief_sha,
                              conversation_id=conversation_id)
    if not result["records"] and not result["stale_excluded"]:
        return None
    lines = [
        "Memory records (context, not facts):",
        "These are reminders of past corrections and preferences. "
        "Do not answer figure-requiring questions from them; "
        "figures come from project documents or kernel computations.",
    ]
    if any(r.get("type") == "user_choice" for r in result["records"]):
        lines.append("A user_choice record is the user's own choice between sources; "
                     "when you use it, say that the user chose it.")
    if any(r.get("conversation_id") for r in result["records"]):
        lines.append("A record marked 'this chat' is this chat's scratch note; "
                     "it is gone when the chat ends.")
    lines.extend(_one_line(r) for r in result["records"])
    lines.append(f"You hold {result['shown']} of {result['total']} memory records; "
                 f"{result['stale_excluded']} stale excluded.")
    return "\n".join(lines)


def record_count(project_id: str, user_id: str) -> int:
    """How many active records this user has in the project."""
    return len(list_records(project_id, user_id, include_deleted=False))
