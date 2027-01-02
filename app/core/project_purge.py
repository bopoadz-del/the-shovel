"""What a permanent delete removes besides the ``documents`` / ``projects`` rows.

A document leaves its stored original, its preview copy, its page reads and
its derivation folder on disk. A project leaves those of every document, plus
its memory ledger, its answer dataset, its training files, the schedules its
chats staged, and its lines in the shared logs. Each function removes one kind
and reports what it could not remove.

Three rules hold for every file: it is inside the document store or
``DATA_DIR``, no document that stays points to it, and a failure to remove it
is in the report. The audit log is never touched: it is the record of the
purge itself. A project's rows are found by their ``project_id`` column in the
database that is there, so a table added later is covered.
"""
from __future__ import annotations

import logging
import os
import shutil
from typing import Any, Callable, Dict, Iterable, List, Optional

from sqlalchemy import column, delete, inspect, or_, table, update

from app.core import byte_store, jsonl_events, projects
from app.core.models import AuditEvent, Conversation, WhatsAppInbound, WhatsAppLink

logger = logging.getLogger(__name__)

OUTSIDE_STORAGE = "outside the storage folder"
NOT_A_FILE = "not a file"


def new_report() -> Dict[str, Any]:
    return {"files_removed": 0, "files_kept_in_use": 0, "files_not_removed": []}


def _shown(path: str) -> str:
    """``path`` relative to the storage folder it is in, else as recorded."""
    real = os.path.realpath(path)
    for folder in (byte_store.store_root(), str(jsonl_events.data_dir())):
        root = os.path.realpath(folder)
        if real.startswith(root + os.sep):
            return os.path.relpath(real, root)
    return path


def _not_removed(report: Dict[str, Any], path: str, reason: str) -> None:
    logger.warning("purge left %s in place: %s", path, reason)
    report["files_not_removed"].append({"file": _shown(path), "reason": reason})


def _is_there(path: str, report: Dict[str, Any]) -> bool:
    """False for a path that names nothing. A path the disk will not answer
    for (no permission, a dead mount) is reported, not taken as absent."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError, ValueError):
        logger.debug("purge: nothing stored at %r", path)
        return False
    except OSError as exc:
        _not_removed(report, path, exc.strerror or str(exc))
        return False
    return True


def remove_files(paths: Iterable[Optional[str]], report: Dict[str, Any],
                 leaving: Iterable[str] = ()) -> Dict[str, Any]:
    """Remove each file of ``paths`` and count it in ``report``. ``leaving``
    are the documents being deleted; a file any other document points to is
    kept and counted as in use."""
    going = set(leaving)
    for path in dict.fromkeys(p for p in paths if p):
        if not _is_there(path, report):
            continue
        real = os.path.realpath(path)
        if not projects.in_stored_data(real):
            _not_removed(report, path, OUTSIDE_STORAGE)
        elif not os.path.isfile(real):
            _not_removed(report, path, NOT_A_FILE)
        elif any(d["id"] not in going for d in projects.documents_of_stored_file(real)):
            report["files_kept_in_use"] += 1
        else:
            try:
                os.remove(real)
                report["files_removed"] += 1
            except OSError as exc:
                _not_removed(report, path, exc.strerror or str(exc))
    return report


def _file_count(folder: str) -> int:
    return sum(len(names) for _root, _dirs, names in os.walk(folder))


def remove_folder(parent: str, name: str, report: Dict[str, Any]) -> Dict[str, Any]:
    """Remove the folder ``name`` directly under ``parent``. A ``name`` that
    is not one plain folder name, or a link, is never followed."""
    folder = os.path.join(parent, name)
    if name in ("", ".", "..") or os.path.basename(name) != name or not _is_there(folder, report):
        return report
    if os.path.islink(folder) or not projects.in_stored_data(folder):
        _not_removed(report, folder, OUTSIDE_STORAGE)
        return report
    before = _file_count(folder)
    shutil.rmtree(folder, onerror=lambda _fn, path, err: _not_removed(
        report, path, getattr(err[1], "strerror", None) or str(err[1])))
    report["files_removed"] += before - _file_count(folder)
    return report


def original_files(doc: Dict[str, Any]) -> List[str]:
    """Every path the document's own bytes may be at."""
    stored_as = os.path.basename(doc.get("stored_as") or "")
    return [p for p in (doc.get("file_path"),
                        stored_as and os.path.join(byte_store.store_root(), stored_as)) if p]


def document_files(doc: Dict[str, Any]) -> List[Optional[str]]:
    """Every path a document row's bytes and derived copies may be at."""
    raw_reads = (doc.get("metadata") or {}).get("raw_reads")
    return [
        *original_files(doc),
        projects._preview_cache_path(doc),
        raw_reads.get("file_path") if isinstance(raw_reads, dict) else None,
    ]


def remove_document_files(docs: List[Dict[str, Any]], report: Dict[str, Any]) -> Dict[str, Any]:
    """Remove what ``docs`` stored: originals, previews, page reads, and the
    folder a bill derivation worked in."""
    leaving = [d["id"] for d in docs]
    for doc in docs:
        remove_files(document_files(doc), report, leaving)
        remove_folder(os.path.join(jsonl_events.data_dir(), "bill_plan"), str(doc["id"]), report)
    return report


def training_files(project_id: str) -> List[str]:
    """The scenario files generated from this project
    (``training_scenarios_<project>_<time>.jsonl``)."""
    folder = os.path.join(jsonl_events.data_dir(), "learning")
    prefix, suffix = f"training_scenarios_{project_id}_", ".jsonl"
    names = os.listdir(folder) if os.path.isdir(folder) else []
    return [os.path.join(folder, n) for n in names
            if n.startswith(prefix) and n.endswith(suffix) and n[len(prefix):-len(suffix)].isdigit()]


def remove_project_files(project_id: str, docs: List[Dict[str, Any]],
                         conversation_ids: List[str], report: Dict[str, Any]) -> Dict[str, Any]:
    """Remove every file the app stored for the project."""
    from app.core import conversation_wbs, doc_index
    from app.lib import new_domain_candidates

    remove_document_files(docs, report)
    remove_files(
        [str(conversation_wbs.staged_wbs_path(c)) for c in conversation_ids]
        + training_files(project_id)
        + [doc_index.legacy_index_file(project_id),
           str(new_domain_candidates._log_path(project_id))],
        report, [d["id"] for d in docs])
    for kind in ("projects", "dataset"):  # memory ledger, answer dataset
        remove_folder(os.path.join(jsonl_events.data_dir(), kind), project_id, report)
    return report


def _forgetters() -> List[Callable[[str], int]]:
    from app.agents.driver import trace_store
    from app.blocks.learning_engine import LearningEngineBlock
    from app.core.construction_learning import ConstructionLearningEngine
    from app.core.rag import audit as rag_audit

    return [trace_store.forget_project, rag_audit.forget_project, jsonl_events.forget_project,
            ConstructionLearningEngine.forget_project,
            LearningEngineBlock.shared_instance().forget_project]


def forget_in_shared_files(project_id: str, report: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the project's entries from the files many projects share."""
    report["log_rows_removed"] = 0
    for forget in _forgetters():
        try:
            report["log_rows_removed"] += forget(project_id)
        except OSError as exc:
            _not_removed(report, exc.filename or forget.__module__, exc.strerror or str(exc))
    return report


def delete_project_rows(session: Any, project_id: str, conversation_ids: List[str]) -> int:
    """Delete every row that carries the project's id, and the project's chats
    with their messages. Returns the count. The audit events stay; so does the
    ``projects`` row, which the caller deletes last."""
    removed = int(session.execute(
        delete(Conversation).where(Conversation.id.in_(conversation_ids))).rowcount or 0)
    for (_schema, name), columns in inspect(session.connection()).get_multi_columns().items():
        if name in (WhatsAppLink.__tablename__, WhatsAppInbound.__tablename__):
            continue
        if name == AuditEvent.__tablename__ or not any(c["name"] == "project_id" for c in columns):
            continue
        rows = table(name, column("project_id"), column("conversation_id"))
        removed += int(session.execute(
            delete(rows).where(rows.c.project_id == project_id)).rowcount or 0)
    # A person's phone only asks in this project, so it stays. It is moved first: a message that is being
    # stored holds it, and is seen by the next statement. No word of the project's chats is left.
    session.execute(update(WhatsAppLink).where(WhatsAppLink.project_id == project_id).values(
        project_id=None, conversation_id=None))
    session.execute(update(WhatsAppInbound).where(or_(
        WhatsAppInbound.project_id == project_id, WhatsAppInbound.conversation_id.in_(conversation_ids))).values(
            body_enc=None, state="done", project_id=None, conversation_id=None))
    return removed
