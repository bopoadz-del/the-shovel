"""Append-only JSONL event sinks under DATA_DIR: the operator queue and gate
telemetry.

Each sink is one JSONL file; every line is one schema-validated record
(pydantic). Appends are serialized under a module lock and flushed before
return. Telemetry is never on the answer's critical path: a sink failure is
logged and reported as ``False``, never raised into the turn.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from pydantic import BaseModel, Field, ValidationError

log = logging.getLogger(__name__)

_lock = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def data_dir() -> str:
    return os.getenv("DATA_DIR", "./data")


def question_hash(question: Optional[str]) -> str:
    """A stable hash of the question text; the text itself is never stored."""
    return hashlib.sha256((question or "").encode("utf-8")).hexdigest()


class UnsupportedFormulaRecord(BaseModel):
    """One operator-queue entry: a formula/kernel the registry did not hold."""

    schema_: str = Field(alias="schema")
    kind: str
    question_hash: str = Field(min_length=1)
    project_id: Optional[str] = None
    user_id: Optional[str] = None
    missing_id: str = Field(min_length=1)
    model_version: Optional[str] = None
    brief_sha: Optional[str] = None
    created_at: str = Field(min_length=1)


class GateEvent(BaseModel):
    """One gate decision. The schema is gate-neutral so later gates reuse it."""

    schema_: str = Field(alias="schema")
    gate_id: str = Field(min_length=1)
    role: str = Field(min_length=1)
    decision: str = Field(min_length=1)
    reason_code: str = Field(min_length=1)
    model_version: Optional[str] = None
    brief_sha: Optional[str] = None
    turn_id: Optional[str] = None
    created_at: str = Field(min_length=1)


def _append_jsonl(path: str, record: BaseModel) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    line = json.dumps(record.model_dump(by_alias=True), ensure_ascii=False)
    with _lock:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def drop_rows(path: str, belongs: Callable[[Dict[str, Any]], bool]) -> int:
    """Rewrite the JSONL file at ``path`` without the rows ``belongs`` accepts.
    Returns how many went. A line that is not a JSON object is kept.

    Rows another worker appends while the copy is made land in the old file:
    they are read from it after the swap and carried over.
    """
    if not os.path.exists(path):
        return 0
    removed = 0

    def kept(line: bytes) -> bool:
        nonlocal removed
        try:
            row = json.loads(line)
        except ValueError:
            return True
        if not isinstance(row, dict) or not belongs(row):
            return True
        removed += 1
        return False

    tmp = f"{path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(path, "rb") as src:
            with open(tmp, "wb") as out:
                out.writelines(line for line in src if kept(line))
            if removed:
                shutil.copymode(path, tmp)
                os.replace(tmp, path)
                late = [line for line in src if kept(line)]
                if late:
                    with open(path, "ab") as out:
                        out.writelines(late)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return removed


def _emit(path: str, model_cls: type, fields: Dict[str, Any]) -> bool:
    try:
        record = model_cls(**fields)
        _append_jsonl(path, record)
        return True
    except (ValidationError, OSError, ValueError) as exc:
        log.warning("event sink %s unavailable: %s", path, exc)
        return False


def operator_queue_path() -> str:
    return os.path.join(data_dir(), "operator_queue", "unsupported_formula.jsonl")


def forget_project(project_id: str) -> int:
    """Drop the project's entries from the operator queue. Gate events name
    no project."""
    with _lock:
        return drop_rows(operator_queue_path(), lambda row: row.get("project_id") == project_id)


def gate_events_path() -> str:
    return os.path.join(data_dir(), "gate_events.jsonl")


def record_unsupported_formula(
    *,
    question: Optional[str],
    project_id: Optional[str],
    user_id: Optional[str],
    missing_id: str,
    model_version: Optional[str] = None,
    brief_sha: Optional[str] = None,
) -> bool:
    """Queue one UNSUPPORTED formula/kernel for the operator. Never raises."""
    return _emit(operator_queue_path(), UnsupportedFormulaRecord, {
        "schema": "operator_queue/unsupported_formula/v1",
        "kind": "unsupported_formula",
        "question_hash": question_hash(question),
        "project_id": project_id,
        "user_id": user_id,
        "missing_id": missing_id,
        "model_version": model_version,
        "brief_sha": brief_sha,
        "created_at": _now(),
    })


def emit_gate_event(
    *,
    gate_id: str,
    role: str,
    decision: str,
    reason_code: str,
    model_version: Optional[str] = None,
    brief_sha: Optional[str] = None,
    turn_id: Optional[str] = None,
) -> bool:
    """Record one gate decision. Never raises; telemetry never blocks a turn."""
    return _emit(gate_events_path(), GateEvent, {
        "schema": "gate_event/v1",
        "gate_id": gate_id,
        "role": role,
        "decision": decision,
        "reason_code": reason_code,
        "model_version": model_version,
        "brief_sha": brief_sha,
        "turn_id": turn_id,
        "created_at": _now(),
    })
