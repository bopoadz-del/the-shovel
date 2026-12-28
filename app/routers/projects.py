"""Project API — create projects, attach documents, gated progress tracking.

Roadmap V2 · Part 0:
  0.1  Project entity
  0.2  Readiness gate — progress tracking refuses to run on an unready project
  0.3  Execution-intent model — attaching a document stores it and runs NOTHING;
       analysis happens only when explicitly requested.
"""

import io
import math
import os
import sys
import uuid
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict

from app.core import audit, byte_store, doc_index, file_crypto, projects as store
from app.core.project_calendar import WorkingWeekError, calendar_settings
from app.blocks import BLOCK_REGISTRY, get_block
from app.dependencies import (
    require_user,
    block_instances,
    _create_block_instance,
)
import logging

logger = logging.getLogger(__name__)

router = APIRouter()

# Cap + accepted formats come from app.core.upload_limits so this route and
# /upload can never drift apart again (they had different caps AND different
# extension sets). Read through the function so a deployment-time env change
# takes effect — the old module-level int bound the limit at import.
from app.core import upload_limits


def _max_doc_upload_size() -> int:
    return upload_limits.max_document_bytes()
# Pilot guardrail: approved Drive projects with this many or fewer indexed
# documents are treated as incomplete shells and suppressed from non-admin
# project lists so pilot users land on the master corpus instead.
PILOT_INCOMPLETE_SHELL_DOC_THRESHOLD = int(
    os.getenv("PILOT_INCOMPLETE_SHELL_DOC_THRESHOLD", "1")
)
# Project-detail returns only the first page of documents (newest first); the
# rest load on demand via GET .../documents. Keeps a 2700-doc corpus from
# serializing every row on every workspace open.
_DOC_FIRST_PAGE = int(os.getenv("PROJECT_DETAIL_DOC_PAGE", "100"))

# A project document is persisted and indexed: the RAG takes text formats
# only (ingest_status.TEXT_BEARING_EXTS, docs/INGEST_EXCLUSION_RULE.md).
from app.core.ingest_status import TEXT_BEARING_EXTS as ALLOWED_DOC_EXTENSIONS  # noqa: E402


def _owned_or_404(
    project_id: str,
    user_id: str,
    *,
    read_only: bool = False,
    role: str = "user",
    doc_limit: Optional[int] = None,
    doc_offset: int = 0,
):
    """Load a project the caller can access, or 404 (never leak existence).

    PR D — when ``read_only=True``, non-owners are also allowed to load
    admin-approved platform projects (origin='admin_drive_approved' +
    is_approved=True). Used by the read-only GET handler so users can
    open shared platform projects without owning them. Mutating
    handlers must use the default (owner-only).

    2026-07-24 — read-only access also honors ``role="admin"``: the list
    endpoint shows admins EVERY project, so the detail page must open them
    too (the operator hit "Project not found" clicking an eval-fixture
    project owned by the seeding account). Mutating handlers are
    unaffected — they never pass ``role``.

    Opening a project is not changing it: adding a document to its library or
    replacing one also asks ``store.may_change_documents``
    (:func:`_may_change_documents_or_404`). Destructive mutations
    (delete/clear/archive) stay owner-only.

    ``doc_limit``/``doc_offset`` paginate the returned documents (default None
    = all, for mutating callers that need the full set).
    """
    proj = store.get_project(
        project_id, user_id=user_id, include_admin_approved=read_only,
        doc_limit=doc_limit, doc_offset=doc_offset,
    )
    if proj is None and read_only and (role or "").lower() == "admin":
        proj = store.get_project(
            project_id, doc_limit=doc_limit, doc_offset=doc_offset,
        )
    if not proj:
        raise HTTPException(404, f"Project '{project_id}' not found")
    return proj


def _may_change_documents_or_404(project_id: str, auth: Dict[str, Any],
                                 uploader_id: Optional[str] = None) -> None:
    """404 unless the caller may add to (or, for ``uploader_id``'s document,
    replace in) the project's library: ``store.may_change_documents``."""
    if not store.may_change_documents(project_id, auth["user_id"], auth.get("role"), uploader_id):
        raise HTTPException(404, f"Project '{project_id}' not found")


# ── request models ──────────────────────────────────────────────────────────

class CreateProjectRequest(BaseModel):
    name: str
    client: Optional[str] = None
    location: Optional[str] = None


class UpdateProjectRequest(BaseModel):
    location: Optional[str] = None


class ProjectCalendarRequest(BaseModel):
    """The whole calendar, every field stated: ``null`` or ``[]`` means not
    set. The shape is checked by ``project_calendar.calendar_settings``."""
    model_config = ConfigDict(extra="forbid")

    work_weekdays: Any
    holidays: Any
    week_starts_on: Any


class RenameConversationRequest(BaseModel):
    title: str


class CreateProjectFromDriveRequest(BaseModel):
    """PR C — user-facing variant of approve-from-drive.

    Lets any authenticated user create a personal project from a Drive
    folder they own (not just admins from a scanned cascade). The
    created row is owned by the calling user and stamped
    origin='user_drive_import' so admins can distinguish it from their
    own 'admin_drive_approved' rows and from blank 'user_create' rows.
    """
    folder_id: str
    name: str
    client: Optional[str] = None
    max_files: int = 500
    max_depth: int = 6
    role: str = "other"


class ProgressRequest(BaseModel):
    planned_percent: float = 0
    actual_percent: float = 0
    contract_value: float = 0
    reporting_period: Optional[str] = None
    activities: List[Dict[str, Any]] = []
    photos: List[str] = []


class UpdateDocumentRequest(BaseModel):
    """Seed a Drive file id on an existing document without re-uploading.

    Master Corpus rag_backfill stubs have ``drive_file_id: null``. The
    service-account name-search cannot see anyone-with-link files, so an
    owner/admin PATCH is how we attach the live id (e.g. <doc-id> →
    ``1ExampleDriveFileId001xxxxxxxxxxx``). Preview then hydrates via
    ``files.get`` / public download.
    """
    drive_file_id: str


# ── projects ────────────────────────────────────────────────────────────────

@router.post("/v1/projects", status_code=201)
async def create_project(req: CreateProjectRequest, auth: dict = Depends(require_user)):
    """Create a project. Documents and analytics hang off this entity."""
    name = (req.name or "").strip()
    if not name:
        raise HTTPException(400, "Project name is required")
    proj = store.create_project(
        name, (req.client or "").strip() or None, user_id=auth["user_id"],
        location=(req.location or "").strip() or None,
    )
    await audit.arecord("project.created", project_id=proj["id"], name=name, user_id=auth["user_id"])
    return proj


@router.patch("/v1/projects/{project_id}")
async def update_project(project_id: str, req: UpdateProjectRequest,
                         auth: dict = Depends(require_user)):
    """Update a project's confirmed metadata (currently: site location).

    The location set here is what ``daily_site_report`` reads for weather — it is
    NEVER inferred from a chat message. Setting to empty clears it.
    """
    _owned_or_404(project_id, auth["user_id"])
    updated = store.set_project_location(
        project_id, (req.location or "").strip() or None)
    if updated is None:
        raise HTTPException(404, "Project not found")
    await audit.arecord("project.updated", project_id=project_id, user_id=auth["user_id"])
    return updated


@router.put("/v1/projects/{project_id}/calendar")
async def set_calendar(project_id: str, req: ProjectCalendarRequest,
                       auth: dict = Depends(require_user)):
    """Save a project's working week, holidays and first day of the week.

    Owner or admin only. ``GET /v1/projects/{id}`` returns them in ``profile``.
    """
    user_id, role = auth["user_id"], auth.get("role")
    _owned_or_404(project_id, user_id, read_only=True, role=role, doc_limit=0)
    if not store.may_change_calendar(project_id, user_id, role):
        raise HTTPException(
            403, "Only the project's owner or an admin changes its calendar. "
                 "Nothing was changed.")
    try:
        settings = calendar_settings(
            req.work_weekdays, req.holidays, req.week_starts_on)
    except WorkingWeekError as exc:
        raise HTTPException(422, str(exc)) from exc
    updated = store.set_project_calendar(project_id, settings)
    if updated is None:
        raise HTTPException(404, f"Project '{project_id}' not found")
    await audit.arecord("project.calendar_changed", project_id=project_id,
                        user_id=user_id, **settings)
    return {"project_id": project_id, "profile": updated.get("profile")}


@router.post("/v1/projects/from-drive", status_code=201)
async def create_project_from_drive(
    req: CreateProjectFromDriveRequest,
    background_tasks: BackgroundTasks,
    auth: dict = Depends(require_user),
):
    """Create a user-owned project seeded from a Drive folder.

    Mirrors /v1/admin/projects/approve-from-drive but:
      * Open to any authenticated user (no admin gate).
      * Project row is owned by the caller, not the admin.
      * origin='user_drive_import' (not 'admin_drive_approved').

    Validates Drive auth eagerly (fails fast 409 if not connected),
    slugs the project name with a uniqueness suffix, persists the row,
    and queues the recursive Drive folder walk as a background task —
    the import progresses asynchronously; the response returns once
    the row is on disk so the UI can navigate into the new project
    immediately.
    """
    import re
    from app.core import drive_auth
    from app.routers.admin import _run_drive_folder_import

    folder_id = (req.folder_id or "").strip()
    name = (req.name or "").strip()
    if not folder_id:
        raise HTTPException(400, "folder_id is required")
    if not name:
        raise HTTPException(400, "name is required")

    try:
        await drive_auth.get_access_token(auth["user_id"])
    except drive_auth.DriveNotConnected:
        raise HTTPException(409, "Google Drive is not connected for your account.")
    except drive_auth.DriveAuthError as e:
        raise HTTPException(409, f"{e} Reconnect Google Drive.")

    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:48] or "project"
    if store.get_project(slug) is not None:
        suffix = 2
        while store.get_project(f"{slug}_{suffix}") is not None:
            suffix += 1
        slug = f"{slug}_{suffix}"

    proj = store.create_project(
        name=name,
        client=(req.client or "").strip() or None,
        user_id=auth["user_id"],
        is_approved=True,
        project_id=slug,
        origin="user_drive_import",
    )
    await audit.arecord(
        "project.created_from_drive",
        project_id=proj["id"], name=name, user_id=auth["user_id"],
        folder_id=folder_id,
    )

    background_tasks.add_task(
        _run_drive_folder_import,
        project_id=slug, user_id=auth["user_id"],
        folder_id=folder_id, max_files=req.max_files,
        max_depth=req.max_depth, role=req.role,
    )

    return {
        "status": "queued",
        "project": proj,
        "import": {
            "folder_id": folder_id,
            "max_files": req.max_files,
            "max_depth": req.max_depth,
            "role": req.role,
        },
    }


def _system_project_ids() -> frozenset[str]:
    """Ids of the general-knowledge layers: not user projects.

    The retriever's configured general-knowledge ids (searched on every turn
    through ``search_general_knowledge``). The master corpus is NOT one: it is
    the client's project and stays a project card. Configuration decides
    membership; no id is named here.
    """
    from app.core.rag.retriever import _general_knowledge_project_ids

    return frozenset(i for i in _general_knowledge_project_ids() if i)


def _is_system_project(project_id: str) -> bool:
    """True when ``project_id`` is a general-knowledge layer (listing partition)."""
    return project_id in _system_project_ids()


def _is_undeletable_project(project_id: str) -> bool:
    """True for ids no caller may delete: the general-knowledge layers and
    the master-corpus alias with its backing source."""
    if _is_system_project(project_id):
        return True
    master = {store.MASTER_CORPUS_PROJECT_ID, store.MASTER_CORPUS_SOURCE_PROJECT_ID}
    return project_id in master or (store._master_corpus_source(project_id) or project_id) in master


def _layer_chunk_count(project_id: str) -> Optional[int]:
    """Indexed chunk count of a knowledge layer; None when the store is down."""
    try:
        from app.core.rag.embeddings import get_embedder
        from app.core.rag.vector_store import get_store
        chunk_store = get_store(dim=get_embedder().dim)
        return int(chunk_store.count(store._master_corpus_source(project_id) or project_id))
    except Exception:  # noqa: BLE001 -- a listing must load without the store
        logging.getLogger(__name__).warning(
            "knowledge-layer chunk count unavailable for %s", project_id, exc_info=True,
        )
        return None


def _mark_system_layers(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flag each listed row ``is_system``; a system layer also gets its chunk count."""
    for row in rows:
        row["is_system"] = _is_system_project(str(row.get("id") or ""))
        if row["is_system"]:
            row["chunk_count"] = _layer_chunk_count(str(row["id"]))
    return rows


@router.get("/v1/projects")
async def list_projects(auth: dict = Depends(require_user)):
    """List projects visible to the caller.

    PR D visibility model:
      * Admins see every project — they need the full picture to
        approve, re-index, and delete.
      * Non-admins see their own projects PLUS the admin-curated
        platform projects (origin='admin_drive_approved' AND
        is_approved=True). Other users' personal projects stay hidden.
      * ``is_approved=False`` rows never appear for non-owners — the
        column is reserved for future "detected but pending" candidates.
    """
    role = (auth.get("role") or "user").lower()
    if role == "admin":
        rows = store.list_projects()  # full set
    else:
        rows = store.list_projects(
            user_id=auth["user_id"], include_admin_approved=True,
        )
        # Pilot: hide incomplete approved shells from non-admins so they
        # gravitate to the Master Corpus.
        rows = [
            r for r in rows
            if not (
                r.get("origin") == "admin_drive_approved"
                and not r.get("is_master_corpus")
                and r.get("document_count", 0) <= PILOT_INCOMPLETE_SHELL_DOC_THRESHOLD
            )
        ]
    return {"projects": _mark_system_layers(rows)}


@router.get("/v1/projects/{project_id}")
async def get_project(project_id: str, auth: dict = Depends(require_user)):
    """Project detail — documents + the computed readiness gate.

    Documents are enriched with the live ``chunk_count`` and ``panel_status``.
    The badge states the reason stored on the row. A count of zero is not
    treated as an extraction failure.
    """
    proj = _owned_or_404(
        project_id, auth["user_id"], read_only=True,
        role=auth.get("role") or "user", doc_limit=_DOC_FIRST_PAGE,
    )
    # `documents` is now the first page only; `document_count` is the true total
    # (a cheap COUNT). Gate enrichment on the TOTAL, not the page length.
    doc_count = proj.get("document_count") or 0
    proj["documents_truncated"] = len(proj.get("documents") or []) < doc_count
    # The chat pane states these two totals, never the length of one page:
    # the documents the project holds, and how many of them search reaches.
    proj["held_document_count"] = store.count_documents(project_id, visible_only=True)
    proj["searchable_document_count"] = None
    # Whether this caller's "Add to project" is taken (the route's own rule).
    proj["may_add_documents"] = store.may_change_documents(project_id, auth["user_id"], auth.get("role"))

    # Live chunk counts come from the vector store, not the legacy doc_index
    # JSON blob. Bulk-inserted chunks (the master-corpus migration) never touch
    # doc_index, so counting from the ``chunks`` table is the only accurate
    # source. Both the project total and the per-document counts are cheap
    # indexed queries (COUNT / GROUP BY), so they run for every project size.
    resolved_id = store._master_corpus_source(project_id) or project_id
    chunk_store = None
    try:
        from app.core.rag.embeddings import get_embedder
        from app.core.rag.vector_store import get_store
        embedder = get_embedder()
        chunk_store = get_store(dim=embedder.dim)
        indexed_chunks = chunk_store.count(resolved_id)
        proj["chunk_count"] = indexed_chunks
        proj["indexed_chunks"] = indexed_chunks
        proj["has_indexed_chunks"] = indexed_chunks > 0
    except Exception:
        # Vector store may not be configured in all test environments.
        proj["chunk_count"] = None
        proj["indexed_chunks"] = None
        proj["has_indexed_chunks"] = None

    # Per-document chunk_count for the first page. A lost file is not
    # searchable even when the chunk table still holds its text. When the
    # chunk store itself is down, that flag is still applied and the page
    # loads. Counting chunks is not wrapped: a store that exists and then
    # fails is a real error, not a missing file.
    documents = proj.get("documents") or []
    if chunk_store is None:
        for doc in documents:
            if doc.get("bytes_state") == byte_store.MISSING:
                doc["searchable"] = False
    else:
        chunk_counts = chunk_store.count_by_doc(resolved_id)
        # One row per document that holds chunks (a GROUP BY never yields 0).
        proj["searchable_document_count"] = len(chunk_counts)
        for doc in documents:
            doc["chunk_count"] = chunk_counts.get(doc.get("id"), 0)
            if doc.get("bytes_state") == byte_store.MISSING:
                doc["searchable"] = False
            else:
                doc["searchable"] = bool(doc["chunk_count"])
            _idx_meta = (doc.get("metadata") or {}).get("indexing")
            if _idx_meta:
                doc["indexing_status"] = _idx_meta
            store.attach_panel_status(doc)

    return proj


@router.get("/v1/projects/{project_id}/documents")
async def list_project_documents(
    project_id: str,
    offset: int = 0,
    limit: int = 100,
    auth: dict = Depends(require_user),
):
    """A page of a project's documents (newest first).

    The workspace gets page 1 with the project detail and loads further pages
    here on demand, so a large corpus never serializes every row at once.
    """
    # Access check (read-only: platform projects are visible to all; admins
    # paginate any project they can open — the detail endpoint already honors
    # role, so pagination must too or the workspace breaks after page 1).
    # doc_limit=0 makes the check itself cheap — no document rows loaded.
    proj = _owned_or_404(
        project_id, auth["user_id"], read_only=True,
        role=auth.get("role", "user"), doc_limit=0,
    )
    limit = max(1, min(limit, 200))
    offset = max(0, offset)
    return {
        "documents": store.list_documents(
            project_id, limit=limit, offset=offset, newest_first=True,
        ),
        "total": proj.get("document_count") or store.count_documents(project_id),
        "offset": offset,
        "limit": limit,
    }


# ── inline document preview ─────────────────────────────────────────────────
# Render generated / uploaded artifacts (schedules, BOQs, procurement lists,
# reports) in the right-panel WITHOUT forcing a download. Read-only; shared and
# master-corpus projects are previewable like the read GET.

# Per-sheet caps so a huge workbook can't serialize megabytes of cells into the
# preview payload. The frontend notes truncation to the user.
PREVIEW_MAX_ROWS = 200
PREVIEW_MAX_COLS = 40
# First N chars of extracted text (docx/txt/md) — enough to preview, bounded.
PREVIEW_TEXT_CHARS = 20_000

_TABLE_EXTS = {".xlsx", ".xls", ".csv"}
_TEXT_EXTS = {".docx", ".doc", ".txt", ".md"}


def _cell_str(value: Any) -> str:
    """Stringify a cell for the JSON payload. None and pandas NaN → ""."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _preview_citeable_owner_ids(workspace_project_id: str) -> set[str]:
    """Project ids whose documents chat may cite — and therefore preview.

    Opening a Sources cite always hits
    ``/v1/projects/{workspace}/documents/{cited_doc}/preview``. The cited
    file is often Master Corpus or general-knowledge, not a row owned by
    the workspace. Restricting preview to the URL project's own rows 404s
    that fetch even though RAG already exposed the document.
    """
    owners: set[str] = set()
    if workspace_project_id:
        owners.add(workspace_project_id)
        alias_src = store._master_corpus_source(workspace_project_id)
        if alias_src:
            owners.add(alias_src)
    mc_alias = getattr(store, "MASTER_CORPUS_PROJECT_ID", None)
    if mc_alias:
        owners.add(mc_alias)
    mc_src = (getattr(store, "MASTER_CORPUS_SOURCE_PROJECT_ID", None) or "").strip()
    if mc_src:
        owners.add(mc_src)
    try:
        from app.core.rag.retriever import _general_knowledge_project_ids
        owners.update(_general_knowledge_project_ids())
    except Exception:
        logger.debug(
            "preview citeable-owner lookup skipped GK ids", exc_info=True,
        )
    return {pid for pid in owners if pid}


def _chat_scope(session_id: Optional[str], user_id: str) -> Tuple[str, ...]:
    """The (session, user) a by-id request is made from: the caller's open
    chat. Empty when the request names no chat -- then no session's file is
    reachable (``store.document_in_scope``)."""
    sid = (session_id or "").strip()
    return (sid, str(user_id)) if sid and user_id else ()


def _resolve_document_file(
    project_id: str, document_id: str, user_id: str, *, role: str = "user",
    session_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, Optional[str], Optional[HTTPException]]:
    """Access-check and resolve a document and its stored file.

    Returns ``(doc, ext, file_path, missing)``. When no original is stored,
    ``file_path`` is None and ``missing`` is the clear 404 that explains why
    (empty blob, missing, Drive not configured, Drive fetch failed...); the
    caller raises it or falls back to the indexed text.

    Read-only access — non-owners may preview shared / master-corpus
    documents like the read GET does. ``doc_limit=0`` keeps the project
    access check cheap (no document rows serialized — critical for the
    ~2,700-doc master corpus). The master-corpus alias resolves to its
    backing source id before the ownership match, because ``get_document``
    returns the SOURCE project_id, not the alias.

    A document cited from Master Corpus / GK is previewable from the
    workspace that cited it. A private project the caller does not have
    open stays 404.

    File bytes: P1B / Master Corpus rows often have a stale ``file_path``
    (the platform keeps no copy of an original) and ``size=0``. After the
    ownership check, hydrate from the row's Google Drive file id rather
    than 404-ing on disk.
    """
    _owned_or_404(
        project_id, user_id, read_only=True, role=role, doc_limit=0,
    )
    doc = store.get_document(document_id)
    owner = (doc or {}).get("project_id")
    allowed = _preview_citeable_owner_ids(project_id)
    # A file attached to a chat is reachable by id only from that chat, by
    # the user who attached it; from anywhere else it is not found.
    if not doc or owner not in allowed or not store.document_in_scope(
            doc.get("metadata"), _chat_scope(session_id, user_id)):
        raise HTTPException(
            404, f"Document '{document_id}' not found in project '{project_id}'"
        )
    _, ext = os.path.splitext((doc.get("original_name") or "").lower())
    fp, blob_state = store.materialize_document_file(doc)
    if not fp:
        if blob_state == "empty":
            missing = HTTPException(
                404,
                "Document file is empty (0 bytes) and cannot be previewed",
            )
        elif blob_state == "missing":
            missing = HTTPException(404, "Document file is not available for preview")
        else:
            missing = HTTPException(
                404,
                f"Document file is not available for preview ({blob_state})",
            )
        return doc, ext, None, missing
    refreshed = store.get_document(document_id) or doc
    return refreshed, ext, fp, None


def _resolve_preview_document(
    project_id: str, document_id: str, user_id: str, *, role: str = "user",
    session_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, str]:
    """``_resolve_document_file`` for callers that need the original: a
    document with no stored file is its clear 404, never a 500."""
    doc, ext, fp, missing = _resolve_document_file(
        project_id, document_id, user_id, role=role, session_id=session_id,
    )
    if missing is not None:
        raise missing
    return doc, ext, fp


def _table_preview(file_path: str, ext: str) -> Dict[str, Any]:
    """Build a ``{"kind":"table", "sheets":[...]}`` payload from a spreadsheet.

    Caps each sheet at PREVIEW_MAX_ROWS x PREVIEW_MAX_COLS and flags truncation.
    Legacy ``.xls`` needs xlrd (not installed) — pandas raises and the caller
    converts that to a 422.
    """
    sheets: List[Dict[str, Any]] = []
    truncated = False

    if ext == ".csv":
        import csv as _csv

        raw = file_crypto.read_document(file_path)
        text = raw.decode("utf-8", errors="replace")
        rows: List[List[str]] = []
        for i, row in enumerate(_csv.reader(io.StringIO(text))):
            if i >= PREVIEW_MAX_ROWS:
                truncated = True
                break
            if len(row) > PREVIEW_MAX_COLS:
                truncated = True
            rows.append([_cell_str(c) for c in row[:PREVIEW_MAX_COLS]])
        sheets.append({"name": "Sheet1", "rows": rows})

    elif ext == ".xlsx":
        import openpyxl

        with file_crypto.open_plaintext(file_path) as readable_path:
            wb = openpyxl.load_workbook(
                readable_path, data_only=True, read_only=True
            )
            try:
                for name in wb.sheetnames:
                    ws = wb[name]
                    rows = []
                    for r, row in enumerate(ws.iter_rows(values_only=True)):
                        if r >= PREVIEW_MAX_ROWS:
                            truncated = True
                            break
                        if len(row) > PREVIEW_MAX_COLS:
                            truncated = True
                        rows.append([_cell_str(c) for c in row[:PREVIEW_MAX_COLS]])
                    sheets.append({"name": name, "rows": rows})
            finally:
                wb.close()

    else:  # .xls — best effort via pandas; raises without xlrd → 422 upstream.
        import pandas as pd

        with file_crypto.open_plaintext(file_path) as readable_path:
            frames = pd.read_excel(readable_path, sheet_name=None, header=None)
        for name, df in frames.items():
            if df.shape[0] > PREVIEW_MAX_ROWS or df.shape[1] > PREVIEW_MAX_COLS:
                truncated = True
            clipped = df.iloc[:PREVIEW_MAX_ROWS, :PREVIEW_MAX_COLS]
            rows = [[_cell_str(c) for c in record] for record in clipped.values.tolist()]
            sheets.append({"name": str(name), "rows": rows})

    return {"kind": "table", "sheets": sheets, "truncated": truncated}


def _text_preview(file_path: str, ext: str) -> Dict[str, Any]:
    """Build a ``{"kind":"text", "text":...}`` payload (first PREVIEW_TEXT_CHARS).

    Legacy binary ``.doc`` is not readable by python-docx and raises → 422.
    """
    if ext in {".txt", ".md"}:
        raw = file_crypto.read_document(file_path)
        text = raw.decode("utf-8", errors="replace")
    else:  # .docx / .doc
        import docx

        with file_crypto.open_plaintext(file_path) as readable_path:
            document = docx.Document(readable_path)
            text = "\n".join(p.text for p in document.paragraphs)
    truncated = len(text) > PREVIEW_TEXT_CHARS
    return {"kind": "text", "text": text[:PREVIEW_TEXT_CHARS], "truncated": truncated}


_INDEXED_ONLY_NOTE = (
    "The original file is not stored on the platform. This is the text the "
    "platform indexed from it, which is what answers were drawn from."
)


def _indexed_text(owner_project_id: str, document_id: str) -> str:
    """The text the platform indexed for a document, chunks in order.

    Read under the document's OWNING project: a Master Corpus / general
    knowledge document's chunks are not stored under the workspace that cited
    it. Empty when nothing was indexed or the chunk store is unavailable."""
    try:
        from app.core.rag import vector_store as _vs

        chunks = _vs.get_store().doc_chunk_texts(owner_project_id, [document_id])
    except Exception:  # noqa: BLE001 — no chunk store is "nothing indexed"
        logger.debug("indexed text lookup failed", exc_info=True)
        return ""
    return "\n\n".join(t for t in chunks.get(document_id, []) or [] if t)


def _display_filename(project_id: str, doc: Dict[str, Any]) -> str:
    """The name a user sees for a document: its stored name. Another
    project's documents are never served, and shared ones are cleaned at
    source, so the stored name is the one to show."""
    name = str(doc.get("original_name") or doc.get("id") or "document")
    return os.path.basename(name.replace("\\", "/")) or "document"


def _content_disposition(filename: str) -> str:
    """RFC 6266 attachment header that survives non-ASCII filenames."""
    from urllib.parse import quote

    ascii_name = filename.encode("ascii", "replace").decode("ascii").replace('"', "'")
    return f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{quote(filename)}'


@router.get("/v1/projects/{project_id}/documents/{document_id}/preview")
async def preview_document(
    project_id: str, document_id: str, session_id: Optional[str] = None,
    auth: dict = Depends(require_user),
):
    """Render-friendly JSON preview of a stored document, by extension.

    * .xlsx/.xls/.csv → {"kind":"table", "sheets":[...]}
    * .pdf            → {"kind":"pdf"} (raw bytes at the sibling /preview/raw)
    * .docx/.doc/.txt/.md → {"kind":"text", "text": ...}
    * anything else   → {"kind":"unsupported", "ext": ext}

    A malformed / unreadable file returns 422 (never 500).
    """
    doc, ext, fp, missing = _resolve_document_file(
        project_id, document_id, auth["user_id"],
        role=auth.get("role") or "user", session_id=session_id,
    )
    if fp is None:
        text = _indexed_text(str(doc.get("project_id") or project_id), document_id)
        if not text.strip():
            raise missing
        return {
            "kind": "text",
            "text": text[:PREVIEW_TEXT_CHARS],
            "truncated": len(text) > PREVIEW_TEXT_CHARS,
            "indexed_only": True,
            "note": _INDEXED_ONLY_NOTE,
            "size": int(doc.get("size") or 0),
            "has_file": False,
        }
    try:
        if ext in _TABLE_EXTS:
            payload: Dict[str, Any] = _table_preview(fp, ext)
        elif ext == ".pdf":
            payload = {"kind": "pdf"}
        elif ext in _TEXT_EXTS:
            payload = _text_preview(fp, ext)
        else:
            payload = {"kind": "unsupported", "ext": ext}
        payload["size"] = int(doc.get("size") or 0)
        payload["has_file"] = True
        return payload
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001 — bad file must 422, never 500.
        raise HTTPException(
            422, f"Could not render a preview for this document: {exc}"
        )


@router.get("/v1/projects/{project_id}/documents/{document_id}/preview/raw")
async def preview_document_raw(
    project_id: str, document_id: str, session_id: Optional[str] = None,
    auth: dict = Depends(require_user),
):
    """Raw decrypted PDF bytes so the frontend can embed the document.

    Returns the bytes in-memory (NOT a FileResponse over an open_plaintext temp
    path — that temp file is deleted when the context manager exits, before
    Starlette can stream it, which fails whenever encryption-at-rest is on). The
    upload size cap keeps buffering the whole file in memory safe for v1.
    """
    _doc, ext, fp = _resolve_preview_document(
        project_id, document_id, auth["user_id"],
        role=auth.get("role") or "user", session_id=session_id,
    )
    if ext != ".pdf":
        raise HTTPException(400, "Raw preview is available only for PDF documents")
    try:
        raw = file_crypto.read_document(fp)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the document: {exc}")
    return Response(content=raw, media_type="application/pdf")


@router.get("/v1/projects/{project_id}/documents/{document_id}/download")
async def download_document(
    project_id: str, document_id: str, session_id: Optional[str] = None,
    auth: dict = Depends(require_user),
):
    """The document as a file: its original bytes, or -- when no original is
    stored -- the text the platform indexed, as ``<name> (indexed text).txt``.

    Same access rule as the preview: the workspace's own documents and the
    ones it may cite. A cited document from another layer keeps its filename
    scrubbed, exactly as the Sources panel shows it."""
    doc, _ext, fp, missing = _resolve_document_file(
        project_id, document_id, auth["user_id"],
        role=auth.get("role") or "user", session_id=session_id,
    )
    filename = _display_filename(project_id, doc)
    if fp is None:
        text = _indexed_text(str(doc.get("project_id") or project_id), document_id)
        if not text.strip():
            raise missing
        return Response(
            content=text.encode("utf-8"),
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": _content_disposition(f"{filename} (indexed text).txt")},
        )
    try:
        raw = file_crypto.read_document(fp)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the document: {exc}")
    import mimetypes

    media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return Response(
        content=raw,
        media_type=media_type,
        headers={"Content-Disposition": _content_disposition(filename)},
    )


@router.delete("/v1/projects/{project_id}")
async def delete_project(project_id: str, auth: dict = Depends(require_user)):
    """Archive a project: it leaves every list, chat and search. Its records
    and its files stay until an admin purges it
    (``POST /v1/admin/projects/{id}/purge``).

    A general-knowledge layer and the master corpus (alias and backing
    source) are refused for every caller, admin included
    (``_is_undeletable_project``).
    """
    if _is_undeletable_project(project_id):
        raise HTTPException(403, "System knowledge layers cannot be deleted")
    resolved_id = store._master_corpus_source(project_id) or project_id
    # Admins see every project in the list, so they must be able to load (and
    # then delete) any of them — look up unscoped for admins. Without this an
    # admin gets a 404 for a project they don't own, BEFORE the admin-bypass
    # below ever runs (the "frozen projects / not found" bug). Non-admins keep
    # the per-user scoped lookup.
    is_admin = auth.get("role") == "admin"
    proj = store.get_project(
        project_id,
        user_id=None if is_admin else auth["user_id"],
        include_admin_approved=True,
    )
    if not proj:
        raise HTTPException(404, f"Project '{project_id}' not found")
    if proj.get("user_id") != auth["user_id"] and not is_admin:
        raise HTTPException(403, "Admin or project owner required")
    # SOFT delete: archive the project — hide it from listings, detail,
    # ownership gates and retrieval — WITHOUT removing the row. `chunks` is
    # ON DELETE CASCADE on project_id, so a hard delete would destroy the
    # project's RAG chunks. The operator principle is "delete the UI, never
    # the RAG; build on it only", so documents, files on disk, and chunks all
    # stay and the project is restorable (set status back to 'active').
    store.archive_project(resolved_id)
    await audit.arecord("project.archived", project_id=resolved_id,
                 user_id=auth["user_id"])
    return {
        "status": "archived",
        "project_id": resolved_id,
    }


@router.post("/v1/projects/{project_id}/conversations/{conversation_id}/clear")
async def clear_project_conversation(
    project_id: str,
    conversation_id: str,
    auth: dict = Depends(require_user),
):
    """Wipe one conversation's messages + facts without deleting the
    conversation row. Lets the operator escape a thread poisoned by
    prior hallucinated tool-skip / fabricated-table turns without
    creating a new project.

    Owner-only. Cross-project conversation IDs are rejected with 404 to
    avoid info-leak via timing.
    """
    # Resolve pilot master-corpus alias so the shared corpus can be cleared
    # from the workspace UI.
    resolved_id = store._master_corpus_source(project_id) or project_id
    proj = store.get_project(
        project_id, user_id=auth["user_id"], include_admin_approved=True
    )
    if not proj:
        raise HTTPException(404, f"Project '{project_id}' not found")
    if proj.get("user_id") != auth["user_id"] and auth.get("role") != "admin":
        raise HTTPException(403, "Admin or project owner required")
    from app.core import agent_memory

    # Workspace conversation IDs are deterministic: ws-{project_id} for the
    # original single thread, ws-{project_id}-{suffix} for the multi-session
    # chat history (Quarry parity). Accept both the alias and the backing
    # project id for the master corpus; reject any other workspace prefix
    # before we let the call near agent_memory.
    allowed_prefixes = tuple(
        p for pid in {project_id, resolved_id} for p in (f"ws-{pid}", f"ws-{pid}-")
    )
    if conversation_id.startswith("ws-") and not (
        conversation_id in {f"ws-{project_id}", f"ws-{resolved_id}"}
        or conversation_id.startswith(tuple(p for p in allowed_prefixes if p.endswith("-")))
    ):
        raise HTTPException(404, "Conversation not found")

    # For non-workspace conversation IDs, confirm the stored row (if any)
    # belongs to this project (alias or source id).
    conv = agent_memory.get_conversation(conversation_id)
    if conv is not None and conv.get("project_id") not in (None, "", project_id, resolved_id):
        raise HTTPException(404, "Conversation not found")

    cleared = agent_memory.clear_conversation(conversation_id)
    await audit.arecord(
        "conversation.cleared",
        project_id=project_id,
        conversation_id=conversation_id,
        user_id=auth["user_id"],
        messages=cleared["messages"],
        facts=cleared["facts"],
    )
    return {
        "status": "cleared",
        "conversation_id": conversation_id,
        **cleared,
    }


def _session_scope(project_id: str, user_id: str) -> tuple[set[str], Optional[str]]:
    """Project ids a session may be bound to, and the project row owner.

    Uses the row-only access check. Loading the project's documents here
    made every history refresh walk the corpus.
    """
    if not store.can_access_project(
        project_id, user_id=user_id, include_admin_approved=True
    ):
        raise HTTPException(404, f"Project '{project_id}' not found")
    storage_id = store.storage_project_id(project_id)
    return {project_id, storage_id}, store.project_owner(storage_id)


def _public_session(conv: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": conv["id"],
        "title": conv.get("title"),
        "created_at": conv.get("created_at"),
        "updated_at": conv.get("updated_at"),
    }


def _session_for_caller(
    project_id: str,
    conversation_id: str,
    user_id: str,
) -> Dict[str, Any]:
    """The session when it belongs to this project and this caller, else 404."""
    from app.core import agent_memory

    project_ids, owner_id = _session_scope(project_id, user_id)
    conv = agent_memory.get_conversation(conversation_id)
    if conv is None:
        raise HTTPException(404, "Conversation not found")
    on_project = conv.get("project_id") in project_ids or any(
        agent_memory.workspace_id_binds(conversation_id, pid) for pid in project_ids
    )
    if not on_project or not agent_memory.session_visible_to(conv, user_id, owner_id):
        raise HTTPException(404, "Conversation not found")
    return conv


@router.get("/v1/projects/{project_id}/conversations")
async def list_project_conversations(
    project_id: str,
    auth: dict = Depends(require_user),
):
    """Chat sessions on this project that belong to the caller, newest first.

    Anyone who can open the project can list. They see sessions they wrote.
    A session stored before owner tracking (NULL owner) is listed only for
    the project row owner. Another user's sessions are omitted.
    """
    from app.core import agent_memory

    project_ids, owner_id = _session_scope(project_id, auth["user_id"])
    rows = agent_memory.list_visible_sessions(
        project_ids, auth["user_id"], owner_id, limit=50,
    )
    return {"conversations": [_public_session(conv) for conv in rows]}


@router.patch("/v1/projects/{project_id}/conversations/{conversation_id}")
async def rename_project_conversation(
    project_id: str,
    conversation_id: str,
    body: RenameConversationRequest,
    auth: dict = Depends(require_user),
):
    """Rename a session the caller owns. The stored name is collapsed
    whitespace, at most 80 characters, and cannot contain HTML.
    """
    from app.core import agent_memory

    _session_for_caller(project_id, conversation_id, auth["user_id"])
    try:
        updated = agent_memory.rename_conversation(conversation_id, body.title)
    except agent_memory.SessionTitleError as exc:
        if exc.code == "HTML":
            detail = "Title cannot contain HTML"
        elif exc.code == "long":
            detail = "Title is too long"
        else:
            detail = "Title cannot be empty"
        raise HTTPException(400, detail) from exc
    if updated is None:
        raise HTTPException(404, "Conversation not found")
    await audit.arecord(
        "conversation.renamed",
        project_id=project_id,
        conversation_id=conversation_id,
        user_id=auth["user_id"],
    )
    return _public_session(updated)


@router.delete("/v1/projects/{project_id}/conversations/{conversation_id}")
async def delete_project_conversation(
    project_id: str,
    conversation_id: str,
    auth: dict = Depends(require_user),
):
    """Delete a session the caller owns: its messages, its remembered facts
    and the session row. Someone else's session, or one on another project,
    answers 404 exactly like a missing one.
    """
    from app.core import agent_memory

    _session_for_caller(project_id, conversation_id, auth["user_id"])
    cleared = agent_memory.clear_conversation(conversation_id)
    if not agent_memory.delete_conversation(conversation_id):
        raise HTTPException(404, "Conversation not found")
    await audit.arecord(
        "conversation.deleted",
        project_id=project_id,
        conversation_id=conversation_id,
        user_id=auth["user_id"],
        messages=cleared["messages"],
    )
    return {"status": "deleted", "conversation_id": conversation_id}


# ── documents — store only, no analysis (Roadmap V2 · 0.3) ──────────────────

SESSION_ONLY_DETAIL = (
    "Attached to this chat session: it is read for this session's questions "
    "and is not added to the project's search."
)


def _session_id_for_upload(project_id: str, session_id: str, user_id: str) -> str:
    """The session id when it names a session of this project the caller may
    use, else 400. A session need not have a stored message yet: a file is
    often attached before the first question."""
    from app.core import agent_memory

    session_id = (session_id or "").strip()
    project_ids, owner_id = _session_scope(project_id, user_id)
    if not any(agent_memory.workspace_id_binds(session_id, pid) for pid in project_ids):
        raise HTTPException(400, "session_id does not name a chat session of this project")
    conv = agent_memory.get_conversation(session_id)
    if conv is not None and not agent_memory.session_visible_to(conv, user_id, owner_id):
        raise HTTPException(400, "session_id does not name a chat session of this project")
    return session_id


@router.get("/v1/projects/{project_id}/conversations/{conversation_id}/documents")
async def list_conversation_documents(
    project_id: str,
    conversation_id: str,
    auth: dict = Depends(require_user),
):
    """The files of one chat session: uploaded or produced in it, each tagged.

    Only the caller's own session files are listed. A session id that names
    another project is a 404 like any session the caller cannot open.
    """
    from app.core import agent_memory

    project_ids, owner_id = _session_scope(project_id, auth["user_id"])
    if not any(agent_memory.workspace_id_binds(conversation_id, pid) for pid in project_ids):
        raise HTTPException(404, "Conversation not found")
    conv = agent_memory.get_conversation(conversation_id)
    if conv is not None and not agent_memory.session_visible_to(conv, auth["user_id"], owner_id):
        raise HTTPException(404, "Conversation not found")
    docs = store.list_session_documents(project_id, conversation_id, auth["user_id"])
    for doc in docs:
        store.attach_panel_status(doc)
    return {"conversation_id": conversation_id, "documents": docs}


@router.post("/v1/projects/{project_id}/documents", status_code=201)
async def add_document(
    project_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    role: Optional[str] = Form(None),
    display_name: Optional[str] = Form(None),
    session_id: Optional[str] = Form(None),
    auth: dict = Depends(require_user),
):
    """Attach a document to a project.

    ``session_id`` (W2) attaches the file to one chat session of this
    project: it is listed under that session, pinned to its questions, and
    kept out of the project's search. Only its uploader sees it, so anyone who
    can open the project may attach one.

    Without ``session_id`` the file joins the project's library: the project's
    owner or an admin; a project shared with every account, an admin only.

    This STORES and CLASSIFIES the file — it runs no pipeline, no blocks, no
    analysis. Attaching a file is not the same as asking for analysis; run a
    block explicitly (via /v1/execute) when you actually want results.

    ``display_name`` is the user's own file name when the client sent an
    ASCII-safe stand-in as the multipart filename; the type is proven from
    the content when the name has no extension or a contradicting one.
    """
    proj = _owned_or_404(
        project_id, auth["user_id"], read_only=True,
        role=auth.get("role", "user"), doc_limit=0,
    )
    # W2: a file attached inside a chat session belongs to that session. The
    # id is checked before any byte is stored.
    if session_id is not None:
        session_id = _session_id_for_upload(project_id, session_id, auth["user_id"])
    else:
        _may_change_documents_or_404(project_id, auth)

    original_name = upload_limits.upload_display_name(display_name, file.filename)
    if not original_name or original_name in (".", ".."):
        raise HTTPException(400, "Invalid filename")
    original_name = upload_limits.typed_upload_name(original_name, file.file)
    _, ext = os.path.splitext(original_name.lower())
    from app.core import compressed

    if compressed.is_compressed(original_name, compressed.head_of(file.file)):
        raise HTTPException(415, compressed.COMPRESSED_UPLOAD_DETAIL)
    if ext not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(
            upload_limits.UNSUPPORTED_TYPE_STATUS,
            f"File type '{upload_limits.describe_ext(ext)}' is not ingestible: "
            f"the knowledge base takes text "
            f"formats only (docs/INGEST_EXCLUSION_RULE.md). Drawings, photos, "
            f"video and CAD can still be attached to a chat for the session.",
        )

    max_size = _max_doc_upload_size()
    # Reject oversize uploads BEFORE materialising the file — this used to read
    # the whole document into memory (and copy it again to encrypt), so a large
    # BIM model OOM'd the shared worker and dropped every concurrent user, not
    # just the uploader. write_document_stream copies in 1 MB blocks and aborts
    # the moment the cap is exceeded, removing the partial file.
    file.file.seek(0, 2)
    declared_size = file.file.tell()
    file.file.seek(0)
    if declared_size > max_size:
        raise HTTPException(
            413,
            f"File too large ({declared_size} bytes). Max is {max_size} bytes.",
        )

    try:
        stored_as, filepath, size = _persist_upload(original_name, file, max_size)
    except file_crypto.UploadTooLarge as exc:
        # Reachable when the declared size understated the stream (chunked
        # transfer encoding sends no length).
        raise HTTPException(
            413, f"File too large. Max is {exc.limit} bytes.",
        ) from exc
    except byte_store.StoreUnavailable as exc:
        logger.error("document store refused an upload: %s", exc)
        raise HTTPException(503, "Document storage is unavailable") from exc

    if role is not None and role not in store.VALID_ROLES:
        raise HTTPException(
            400, f"Invalid role '{role}'. Allowed: {sorted(store.VALID_ROLES)}"
        )

    # Layered RAG (Stage 4): stamp provenance so indexing routes this file to
    # the uploader's user_session layer, not the authoritative Main corpus. Only
    # this interactive upload endpoint sets it; seeds/Drive imports do not, so
    # they keep classifying as shared_domain / project_record. Inert until
    # RAG_LAYERED is on (classify reads it only then).
    upload_meta: Dict[str, Any] = {"provenance": "user_upload", "uploader_id": auth["user_id"]}
    if session_id is not None:
        upload_meta.update({"session_id": session_id, "origin": "uploaded"})
    doc = store.add_document(
        project_id, original_name, stored_as, filepath, size, role=role,
        metadata=upload_meta,
    )
    await audit.arecord("document.added", project_id=project_id,
                 document_id=doc["id"], name=original_name, size=size, user_id=auth["user_id"],
                 chat_file=session_id is not None)
    # Only the admin path adds to the project's knowledge base (owner ruling,
    # app/core/privileges.py). A user's upload is stored, not indexed.
    from app.core import privileges

    if session_id is not None:
        doc = _mark_session_only(doc)
    elif privileges.caller_may_add_to_project_rag(auth.get("role")):
        # Index under the id the document was actually STORED under. For the
        # master-corpus alias that is the backing corpus, not the virtual id —
        # indexing under the alias would put the chunks in a different project
        # from the document row they describe.
        background_tasks.add_task(
            doc_index.maybe_eager_index, store.storage_project_id(project_id), doc["id"],
        )
    else:
        # Record the policy outcome on the ledger too, so the row does not
        # sit at UNVERIFIED (open work) forever and read as a lost job. The
        # extractor stamp is left alone: nothing was extracted.
        from app.core import ingest_status as ist

        store.stamp_document_index(
            doc["id"], chunk_count=0,
            ingest_status=ist.NOT_INDEXED_POLICY,
            ingest_status_reason=ist.ADMIN_ONLY_POLICY_REASON,
            stamp_extractor_version=False,
        )
        doc = store.update_document_metadata(doc["id"], {"indexing": {
            "status": "not_indexed",
            "detail": privileges.PROJECT_RAG_ADMIN_ONLY_DETAIL,
        }}) or doc

    # The upload response carries the same panel note the sidebar shows, so
    # the client can tell a non-admin AT upload time that the file was stored
    # but not indexed.
    store.attach_panel_status(doc)

    response: Dict[str, Any] = {
        "status": "stored",
        "message": (
            f"Added '{original_name}' — classified as {doc['doc_type']} "
            f"(role: {doc['doc_role']}). No analysis was run; ask in chat to analyze it."
        ),
        "document": doc,
        "readiness": store.compute_readiness(project_id),
    }
    return response


def _mark_session_only(doc: Dict[str, Any]) -> Dict[str, Any]:
    """W2: a session's file is pinned to that session's questions and is not
    silently searched from any other session, so it never enters the
    project's search, whoever uploads it."""
    from app.core import ingest_status as ist

    store.stamp_document_index(
        doc["id"], chunk_count=0,
        ingest_status=ist.NOT_INDEXED_POLICY,
        ingest_status_reason=ist.SESSION_ONLY_POLICY_REASON,
        stamp_extractor_version=False,
    )
    return store.update_document_metadata(doc["id"], {"indexing": {
        "status": "not_indexed",
        "detail": SESSION_ONLY_DETAIL,
    }}) or doc


async def keep_chat_photo(
    project_id: str, session_id: str, original_name: str,
    file: UploadFile, max_size: int, user_id: str,
) -> Dict[str, Any]:
    """Keep a photo attached in a chat as a file of that chat session, so a
    workflow can be given it by document id. ``session_id`` has passed
    :func:`_session_id_for_upload`. Never indexed (photos are not corpus)."""
    file.file.seek(0)
    try:
        stored_as, filepath, size = _persist_upload(original_name, file, max_size)
    except byte_store.StoreUnavailable as exc:
        logger.error("document store refused a chat photo: %s", exc)
        raise HTTPException(503, "Document storage is unavailable") from exc
    doc = store.add_document(
        project_id, original_name, stored_as, filepath, size,
        metadata={"provenance": "user_upload", "uploader_id": user_id,
                  "session_id": session_id, "origin": "uploaded"},
    )
    await audit.arecord("document.added", project_id=project_id,
                 document_id=doc["id"], name=original_name, size=size, user_id=user_id,
                 chat_file=True)
    doc = _mark_session_only(doc)
    store.attach_panel_status(doc)
    return doc


def _persist_upload(original_name: str, file: UploadFile, max_size: int) -> Tuple[str, str, int]:
    """Stream ``file`` into the document byte store. Returns name, path, plaintext size.

    The on-disk format is still ``file_crypto`` (encrypted iff a key is set),
    written in bounded blocks. A store that cannot be created raises
    ``StoreUnavailable`` — it is never redirected at the temp directory.
    """
    file_id = str(uuid.uuid4())[:8]
    stored_as = f"{file_id}_{original_name}"
    filepath = byte_store.allocate_path(stored_as)
    size = byte_store.write_stream(filepath, file.file, max_bytes=max_size)
    return stored_as, filepath, size


@router.post("/v1/projects/{project_id}/documents/{document_id}/bytes")
async def restore_document_bytes(
    project_id: str,
    document_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    session_id: Optional[str] = None,
    auth: dict = Depends(require_user),
):
    """Replace the stored bytes of an existing document. The row id stays.

    The document's uploader, the project's owner or an admin; in a project
    shared with every account, an admin only. Anyone else: not found (404).
    A file attached to a chat: only from that chat (``session_id``), by the
    user who attached it; from anywhere else it is not found (404), the same
    rule as delete, fetch and ask by id (``store.document_in_scope``).
    Drive-sourced rows are refused — those originals stay in Drive and this
    route does not start archiving them. Chunks already indexed are kept.
    """
    _owned_or_404(
        project_id, auth["user_id"], read_only=True,
        role=auth.get("role", "user"), doc_limit=0,
    )
    doc = store.get_document(document_id)
    owner = (doc or {}).get("project_id")
    resolved = store.storage_project_id(project_id)
    if not doc or owner not in {project_id, resolved} or not store.document_in_scope(
            doc.get("metadata"), _chat_scope(session_id, auth["user_id"])):
        raise HTTPException(404, f"Document '{document_id}' not found")
    meta = store.coerce_document_metadata(doc.get("metadata"))
    if not store.is_session_document(meta):
        _may_change_documents_or_404(project_id, auth, meta.get("uploader_id"))

    inspection = store.document_byte_inspection(doc)
    if inspection.reason == "drive_source":
        raise HTTPException(
            409,
            "This document is kept in Google Drive. The platform does not archive a copy.",
        )

    upload_name = os.path.basename((file.filename or "").replace("\\", "/")).strip()
    if not upload_name or upload_name in {".", ".."}:
        raise HTTPException(400, "Invalid filename")
    from app.core import compressed

    if compressed.is_compressed(upload_name, compressed.head_of(file.file)):
        raise HTTPException(415, compressed.COMPRESSED_UPLOAD_DETAIL)
    old_ext = os.path.splitext((doc.get("original_name") or "").lower())[1]
    new_ext = os.path.splitext(upload_name.lower())[1]
    if new_ext != old_ext:
        raise HTTPException(
            415,
            "Re-upload must be the same file type as the document.",
        )

    max_size = _max_doc_upload_size()
    file.file.seek(0, 2)
    declared_size = file.file.tell()
    file.file.seek(0)
    if declared_size > max_size:
        raise HTTPException(
            413,
            f"File too large ({declared_size} bytes). Max is {max_size} bytes.",
        )

    # Keep the row's name. The new object uses that name so the extension
    # the extractors see stays the one the row already has.
    previous = doc.get("file_path") or ""
    try:
        stored_as, filepath, size = _persist_upload(doc["original_name"], file, max_size)
    except file_crypto.UploadTooLarge as exc:
        raise HTTPException(413, f"File too large. Max is {exc.limit} bytes.") from exc
    except byte_store.StoreUnavailable as exc:
        logger.error("document store refused a re-upload: %s", exc)
        raise HTTPException(503, "Document storage is unavailable") from exc

    updated = store.restore_document_bytes(
        document_id, file_path=filepath, stored_as=stored_as, size=size,
    )
    if updated is None:
        raise HTTPException(404, f"Document '{document_id}' not found")
    # The row points at the new file now, so the old one goes unless another
    # document still points to it.
    from app.core import project_purge

    replaced = project_purge.remove_files([previous], project_purge.new_report())

    await audit.arecord(
        "document.bytes_restored",
        project_id=project_id,
        document_id=document_id,
        name=doc.get("original_name"),
        size=size,
        files_not_removed=replaced["files_not_removed"],
        user_id=auth["user_id"],
    )
    from app.core import privileges

    # A chat session's file never enters the project's search (W2, as the
    # upload route stamps it), whoever replaces its bytes.
    if privileges.caller_may_add_to_project_rag(auth.get("role")) and not store.is_session_document(
            doc.get("metadata")):
        background_tasks.add_task(
            doc_index.maybe_eager_index, store.storage_project_id(project_id), document_id,
        )
    return {
        "status": "stored",
        "message": f"Restored bytes for '{doc.get('original_name')}'.",
        "document": updated,
    }


# ── gated progress tracking (Roadmap V2 · 0.2) ──────────────────────────────

@router.post("/v1/projects/{project_id}/progress")
async def project_progress(
    project_id: str, req: ProgressRequest, auth: dict = Depends(require_user)
):
    """Run the progress tracker for a project — but only if the project is ready.

    Until the project has a baseline schedule, daily and weekly reports, and
    Aconex connected, this returns a structured 'not_ready' response naming
    exactly what is missing — never fabricated all-zero numbers.
    """
    proj = _owned_or_404(project_id, auth["user_id"])

    readiness = proj["readiness"]
    if not readiness["ready"]:
        return {
            "status": "not_ready",
            "project_id": project_id,
            "message": (
                "Project is not ready for progress tracking. "
                "Load the missing items, then try again."
            ),
            "missing": readiness["missing"],
            "readiness": readiness,
        }

    container = block_instances.get("construction")
    if container is None:
        construction_cls = get_block("construction")
        if construction_cls is None:
            raise HTTPException(
                status_code=503,
                detail="construction kit not enabled — set CEREBRUM_DOMAIN_KITS",
            )
        container = _create_block_instance(construction_cls)
        block_instances["construction"] = container

    params = req.model_dump()
    if not params.get("reporting_period"):
        params.pop("reporting_period", None)

    tracker = await container.progress_tracker({}, params)
    return {
        "status": "success",
        "project_id": project_id,
        "readiness": readiness,
        "tracker": tracker,
    }


# ── project memory (Roadmap V2 · Epic 3) ────────────────────────────────────

class FactRequest(BaseModel):
    key: str
    value: str
    source_document: Optional[str] = None
    confidence: Optional[float] = None


@router.get("/v1/projects/{project_id}/memory")
async def get_memory(
    project_id: str, q: Optional[str] = None, auth: dict = Depends(require_user)
):
    """List the durable facts known about a project (optionally keyword-filtered)."""
    _owned_or_404(project_id, auth["user_id"])
    facts = store.search_facts(project_id, q) if q else store.list_facts(project_id)
    return {"project_id": project_id, "facts": facts, "count": len(facts)}


@router.post("/v1/projects/{project_id}/memory", status_code=201)
async def add_memory(
    project_id: str, req: FactRequest, auth: dict = Depends(require_user)
):
    """Add or correct a project fact (manual entry / correction)."""
    _owned_or_404(project_id, auth["user_id"])
    key = (req.key or "").strip()
    if not key:
        raise HTTPException(400, "Fact key is required")
    # The user stated this fact through the memory route, so it carries their
    # mark: it is the only path that saves a fact as confirmed.
    return store.set_fact(
        project_id, key, req.value,
        source_document=req.source_document, confidence=req.confidence,
        verified_by=auth["user_id"],
    )


@router.delete("/v1/projects/{project_id}/memory/{key}")
async def delete_memory(
    project_id: str, key: str, auth: dict = Depends(require_user)
):
    """Forget a single project fact."""
    _owned_or_404(project_id, auth["user_id"])
    if not store.delete_fact(project_id, key):
        raise HTTPException(404, f"Fact '{key}' not found for project '{project_id}'")
    return {"status": "deleted", "project_id": project_id, "key": key}


# ── data governance (Roadmap V2 · Epic 6) ───────────────────────────────────

@router.patch("/v1/projects/{project_id}/documents/{document_id}")
async def update_document(
    project_id: str,
    document_id: str,
    req: UpdateDocumentRequest,
    session_id: Optional[str] = None,
    auth: dict = Depends(require_user),
):
    """Set ``drive_file_id`` on an existing document. A project document:
    owner or admin only, and in a project shared with every account an admin
    only. A file attached to a chat: only from
    that chat (``session_id``), by the user who attached it; from anywhere
    else, and for anyone else, it is not found (404) -- the same rule as
    delete, fetch and ask by id (``store.document_in_scope``).

    Does not re-upload or re-index. Preview hydrate uses the id on the
    next cite-click (SA ``files.get`` + media, then public download).
    """
    from app.core.gdrive_service import is_valid_drive_file_id

    doc = store.get_document(document_id)
    meta = store.coerce_document_metadata((doc or {}).get("metadata"))
    if meta.get("session_id"):
        _session_scope(project_id, auth["user_id"])  # can open the project, else 404
    else:
        is_admin = auth.get("role") == "admin"
        proj = store.get_project(
            project_id,
            user_id=None if is_admin else auth["user_id"],
            include_admin_approved=True,
        )
        if not proj:
            raise HTTPException(404, f"Project '{project_id}' not found")
        if proj.get("user_id") != auth["user_id"] and not is_admin:
            raise HTTPException(403, "Admin or project owner required")
        # The id decides which file the document is fetched from: in a project
        # shared with every account it is an admin's to set, like the file.
        _may_change_documents_or_404(project_id, auth)

    drive_file_id = (req.drive_file_id or "").strip()
    if not is_valid_drive_file_id(drive_file_id):
        raise HTTPException(422, "drive_file_id is not a valid Drive file id")

    resolved_id = store.storage_project_id(project_id)
    if not doc or doc.get("project_id") not in {project_id, resolved_id} or not store.document_in_scope(
            meta, _chat_scope(session_id, auth["user_id"])):
        raise HTTPException(
            404, f"Document '{document_id}' not found in project '{project_id}'"
        )

    updated = store.update_document_metadata(document_id, {
        "drive_file_id": drive_file_id,
        "drive_resolved_from": "patch",
    })
    if updated is None:
        raise HTTPException(
            404, f"Document '{document_id}' not found in project '{project_id}'"
        )
    await audit.arecord(
        "document.drive_file_id_set",
        project_id=resolved_id,
        document_id=document_id,
        user_id=auth["user_id"],
    )
    return updated


@router.delete("/v1/projects/{project_id}/documents/{document_id}")
async def delete_document(
    project_id: str, document_id: str, session_id: Optional[str] = None,
    auth: dict = Depends(require_user),
):
    """Delete a single document — its record, its index entry, its file on
    disk, the copies made from it and the documents the platform made out of
    it. A file that stays is told: ``files_not_removed``, ``files_kept_in_use``.

    A project document: by the project's owner, as before. A file attached to
    a chat: only from that chat (``session_id``), by the user who attached
    it; from anywhere else, and for anyone else, it is not found (404)."""
    doc = store.get_document(document_id)
    meta = store.coerce_document_metadata((doc or {}).get("metadata"))
    if meta.get("session_id"):
        _session_scope(project_id, auth["user_id"])  # can open the project, else 404
    else:
        _owned_or_404(project_id, auth["user_id"])
    if not doc or doc.get("project_id") != project_id or not store.document_in_scope(
            meta, _chat_scope(session_id, auth["user_id"])):
        raise HTTPException(
            404, f"Document '{document_id}' not found in project '{project_id}'"
        )
    # Stored file + row + chunks + index entry, in one place (projects.purge_document).
    try:
        purged = store.purge_document(document_id)
    except byte_store.StoreUnavailable as exc:
        raise HTTPException(503, "Document storage is unavailable") from exc
    except store.PurgeIncomplete as exc:
        done = {k: v for k, v in exc.done.items() if k not in ("deleted", "index_pruned")}
        await audit.arecord("document.delete_failed", project_id=project_id, document_id=document_id,
                            user_id=auth["user_id"], chat_file=bool(meta.get("session_id")),
                            error=str(exc), **done)
        raise HTTPException(500, "The document could not be deleted completely. Delete it again to finish.") from exc
    left = {k: purged[k] for k in store.PURGE_REMARKS if k in purged}
    file_removed = purged["file_removed"]
    index_pruned = purged["index_pruned"]
    await audit.arecord("document.deleted", project_id=project_id,
                 document_id=document_id, file_removed=file_removed,
                 index_pruned=index_pruned, user_id=auth["user_id"],
                 chat_file=bool(meta.get("session_id")), **left)
    return {
        "status": "deleted",
        "document_id": document_id,
        "file_removed": file_removed,
        "index_pruned": index_pruned,
        **left,
    }


@router.get("/v1/projects/{project_id}/audit")
async def project_audit(
    project_id: str, limit: int = 100, auth: dict = Depends(require_user)
):
    """The audit trail for a project — uploads, deletions, purges.

    A file attached to a chat is named only to the user who attached it. Rows
    written before ``chat_file`` was recorded are told by the document."""
    from app.core.offload import off_loop

    _owned_or_404(project_id, auth["user_id"])
    chat_files = await off_loop(store.session_hidden_document_ids, project_id)
    entries = [
        entry for entry in await off_loop(audit.read_audit, sys.maxsize, project_id)
        if entry.get("user_id") == auth["user_id"]
        or not (entry.get("chat_file") or entry.get("document_id") in chat_files)
    ]
    return {"project_id": project_id, "entries": entries[-limit:]}


@router.get("/v1/governance")
async def governance_status(auth: dict = Depends(require_user)):
    """Where client data lives and how long it is kept (Roadmap V2 · Epic 6)."""
    if auth["role"] != "admin":
        raise HTTPException(403, "Admin only")
    retention = int(os.getenv("DATA_RETENTION_DAYS", "0") or "0")
    return {
        "data_directory": os.getenv("DATA_DIR", "./data"),
        "retention_days": retention if retention > 0 else "indefinite",
        "audit_logging": True,
        "delete_on_request": True,
        "policy_document": "docs/DATA_GOVERNANCE.md",
    }


def _purge_expired(days: int, user_id: str) -> Dict[str, Any]:
    """Purge the documents older than ``days``. Each one gets its own audit
    entry (which document, and any file that stayed), then one summary. One
    that could not be deleted is named with the reason, and the rest still go.
    The summary is written, with what was done, also when the document storage
    goes away half way."""
    counts: Dict[str, Any] = {"documents_purged": 0, "files_removed": 0, "files_not_removed": [], "failed": []}
    try:
        for doc in store.purge_documents_older_than(days):
            left = {"files_not_removed": [], **{k: doc[k] for k in store.PURGE_REMARKS if k in doc}}
            if not doc["deleted"]:
                left["error"] = doc["error"]
                counts["failed"].append({"document_id": doc["id"], "error": doc["error"]})
            audit.record(
                "document.deleted" if doc["deleted"] else "document.delete_failed",
                project_id=doc.get("project_id"),
                document_id=doc.get("id"),
                name=doc.get("original_name"),
                reason="governance_purge",
                retention_days=days,
                file_removed=doc["file_removed"],
                user_id=user_id,
                **left,
            )
            counts["documents_purged"] += int(doc["deleted"]) + len(left.get("derived_deleted", ()))
            counts["files_removed"] += int(doc["file_removed"])
            counts["files_not_removed"] += left["files_not_removed"]
    except byte_store.StoreUnavailable as exc:
        raise HTTPException(503, "Document storage is unavailable. Deleted before it went: "
                                 f"{counts['documents_purged']} documents.") from exc
    finally:
        audit.record("governance.purge", user_id=user_id, **counts)
    return counts


@router.post("/v1/governance/purge")
async def governance_purge(auth: dict = Depends(require_user)):
    """Purge documents older than DATA_RETENTION_DAYS (no-op if unset)."""
    if auth["role"] != "admin":
        raise HTTPException(403, "Admin only")
    days = int(os.getenv("DATA_RETENTION_DAYS", "0") or "0")
    if days <= 0:
        return {"status": "skipped",
                "reason": "DATA_RETENTION_DAYS is not set", "purged": 0}
    from app.core.offload import off_loop

    return {"status": "purged", **await off_loop(_purge_expired, days, auth["user_id"])}
