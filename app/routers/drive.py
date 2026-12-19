"""Google Drive connection — /v1/drive/* OAuth flow + file import.

All routes require Authorization: Bearer like other /v1/* routes, EXCEPT
/v1/drive/callback — Google calls that directly and cannot send our header,
so it is protected by the signed OAuth `state` value instead.
"""
import asyncio
import base64
import logging
import os
import time
import uuid
from typing import Any, Dict, Optional, Tuple

import httpx
from fastapi import APIRouter, BackgroundTasks, Body, Depends, HTTPException, Query
from fastapi.responses import RedirectResponse
from pydantic import BaseModel

from app.dependencies import require_user
from app.core import audit, byte_store, cloud_import, doc_index, drive_auth, privileges, projects as store
from app.routers.projects import ALLOWED_DOC_EXTENSIONS

router = APIRouter()

_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
_TOKEN_URL = "https://oauth2.googleapis.com/token"
_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
_DRIVE_API = "https://www.googleapis.com/drive/v3"

# Replay guard for already-consumed states. Best-effort and process-local by
# design: the state itself is stateless (HMAC-signed, survives restarts and
# multiple workers — the fix for users getting dumped on an error page when a
# deploy landed mid-consent). If a restart empties this set, a replayed state
# still can't mint a token because Google auth codes are single-use.
_consumed_states: Dict[str, float] = {}

# In-memory registry for async Drive-folder imports keyed by job_id.
# Process-local; a restart loses pending jobs (acceptable for this path).
_DRIVE_FOLDER_JOBS: Dict[str, Dict[str, Any]] = {}


def _make_state(user_id: str, return_to: str = "") -> str:
    return cloud_import.make_state("drive_oauth", user_id, return_to)


def _verify_state(state: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return (payload, "") if valid, else (None, reason-slug)."""
    return cloud_import.verify_state(state, "drive_oauth", _consumed_states)


_STATE_TTL = cloud_import.STATE_TTL
_safe_return_to = cloud_import.safe_return_to
_frontend_url = cloud_import.frontend_url


def _redirect_uri() -> str:
    return os.getenv("GOOGLE_REDIRECT_URI",
                     "http://localhost:8000/v1/drive/callback")


def _configured() -> bool:
    return bool(os.getenv("GOOGLE_CLIENT_ID") and os.getenv("GOOGLE_CLIENT_SECRET"))


async def _exchange_code(code: str) -> Dict[str, Any]:
    """Exchange an auth code for tokens. Overridable seam for tests."""
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(_TOKEN_URL, data={
            "code": code,
            "client_id": os.getenv("GOOGLE_CLIENT_ID", ""),
            "client_secret": os.getenv("GOOGLE_CLIENT_SECRET", ""),
            "redirect_uri": _redirect_uri(),
            "grant_type": "authorization_code",
        })
    if resp.status_code != 200:
        raise drive_auth.DriveAuthError(
            f"Code exchange failed (HTTP {resp.status_code})")
    return resp.json()


async def _fetch_email(access_token: str) -> str:
    """Read the connected account's email via the Drive `about` endpoint
    (works with the drive.readonly scope). Overridable seam for tests."""
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.get(
            f"{_DRIVE_API}/about", params={"fields": "user"},
            headers={"Authorization": f"Bearer {access_token}"})
    if resp.status_code != 200:
        return ""
    return resp.json().get("user", {}).get("emailAddress", "")


@router.get("/v1/drive/connect")
async def drive_connect(return_to: str = Query("", description="SPA path to land back on"),
                        auth: dict = Depends(require_user)):
    # Returns the Google consent URL as JSON — NOT a redirect. A browser cannot
    # attach the Bearer header to a top-level navigation, so the frontend
    # fetches this (header attaches fine on a same-origin fetch), reads
    # auth_url, and does window.location = auth_url itself. Keeps the route
    # gated like every other /v1/* and puts no key in any URL.
    if not _configured():
        raise HTTPException(503, "Google Drive not configured — set "
                                 "GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET.")
    state = _make_state(auth["user_id"], _safe_return_to(return_to))
    from urllib.parse import urlencode
    url = _AUTH_URL + "?" + urlencode({
        "client_id": os.getenv("GOOGLE_CLIENT_ID", ""),
        "redirect_uri": _redirect_uri(),
        "response_type": "code",
        "scope": _SCOPE,
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
    })
    return {"auth_url": url}


def _back_to_app(return_to: str, outcome: str, reason: str = "") -> RedirectResponse:
    return cloud_import.back_to_app("drive", return_to, outcome, reason)


@router.get("/v1/drive/callback")
async def drive_callback(code: str = Query(""), state: str = Query(""),
                         error: str = Query("")):
    # No Bearer auth here — Google calls this. The signed state is the gate,
    # and it carries the user_id this consent flow belongs to. Every failure
    # path redirects back into the app with a reason slug — never a raw 4xx.
    payload, reason = _verify_state(state)
    if payload is None:
        return _back_to_app("/", "error", reason)
    user_id = str(payload.get("u", ""))
    return_to = str(payload.get("r", "") or "/")
    # User clicked "Deny" (or consent otherwise failed): Google sends `error`
    # and no `code`.
    if error:
        return _back_to_app(return_to, "error", "denied")
    if not code:
        return _back_to_app(return_to, "error", "missing_code")
    try:
        data = await _exchange_code(code)
        access_token = data["access_token"]
        email = await _fetch_email(access_token)
        drive_auth.save_token(user_id, {
            "access_token": access_token,
            "refresh_token": data.get("refresh_token", ""),
            "expiry": time.time() + int(data.get("expires_in", 3600)),
            "email": email,
        })
    except drive_auth.DriveAuthError:
        logging.getLogger(__name__).warning(
            "Drive OAuth code exchange failed for user %s", user_id)
        return _back_to_app(return_to, "error", "exchange_failed")
    except Exception:
        logging.getLogger(__name__).exception(
            "Drive OAuth callback failed for user %s", user_id)
        return _back_to_app(return_to, "error", "exchange_failed")
    return _back_to_app(return_to, "connected")


@router.get("/v1/drive/status")
async def drive_status(auth: dict = Depends(require_user)):
    token = drive_auth.load_token(auth["user_id"])
    return {
        "connected": token is not None,
        "email": (token or {}).get("email") or None,
        "configured": _configured(),
    }


@router.post("/v1/drive/disconnect")
async def drive_disconnect(auth: dict = Depends(require_user)):
    return {"status": "ok", **await drive_auth.revoke_and_clear(auth["user_id"])}


@router.get("/v1/drive/files")
async def drive_files(q: str = Query(""),
                      folder_id: str = Query("", description="Drive folder id; empty = root"),
                      auth: dict = Depends(require_user)):
    """List Drive files/folders.

    When ``folder_id`` is empty, returns items at the root of the user's Drive
    (root-level folders + loose files). When ``folder_id`` is set, returns
    that folder's children — letting the UI drill into subfolders. A free-text
    ``q`` query is a name-contains search that ignores folder_id (search is
    Drive-wide). Response items carry ``mime_type`` so the UI can distinguish
    folders (``application/vnd.google-apps.folder``) from files.
    """
    try:
        access_token = await drive_auth.get_access_token(auth["user_id"])
    except drive_auth.DriveNotConnected:
        raise HTTPException(409, "Google Drive is not connected.")
    except drive_auth.DriveAuthError as e:
        raise HTTPException(409, f"{e} Reconnect Google Drive.")
    from app.blocks.google_drive import GoogleDriveBlock
    result = await GoogleDriveBlock().process(
        q,
        {
            "operation": "list",
            "access_token": access_token,
            "limit": 100,
            "folder_id": folder_id or None,
        },
    )
    if result.get("status") != "success":
        raise HTTPException(502, result.get("error", "Drive list failed."))
    return {"files": result.get("files", []), "folder_id": folder_id or "root"}


# ── per-project Drive import — store a Drive file as a project document ──────

class DriveImportRequest(BaseModel):
    file_id: str
    name: str


class DriveIndexFolderRequest(BaseModel):
    folder_id: str | None = None        # default: My Drive root
    max_files: int = 100                 # hard cap so a Drive of 10k files can't DoS
    max_depth: int = 4                   # how deep to recurse
    role: str = "other"                  # doc_role to tag the imports with
    include_extensions: list[str] | None = None  # narrows ALLOWED_DOC_EXTENSIONS; never widens it


async def _run_index_folder_bg(
    *,
    project_id: str,
    user_id: str,
    folder_id: str | None,
    max_files: int,
    max_depth: int,
    role: str,
    include_extensions: list[str] | None,
    job_id: str,
) -> None:
    """Background worker: walk a Drive folder into ``project_id``, then DRAIN
    the per-file indexing tasks so chunks are written before the worker exits.
    Mirrors ``admin._run_drive_folder_import`` so a folder import never blocks
    the HTTP request — a synchronous walk of a real folder (download + encrypt
    + store + index each file) easily exceeds the Render proxy timeout (502)."""
    log = logging.getLogger(__name__)
    job = _DRIVE_FOLDER_JOBS.get(job_id)
    if job is not None:
        job["status"] = "running"
    try:
        access_token = await drive_auth.get_access_token(user_id)
        _bg = BackgroundTasks()
        walk_result = await _walk_drive_folder_into_project(
            project_id=project_id,
            user_id=user_id,
            access_token=access_token,
            folder_id=folder_id,
            max_files=max_files,
            max_depth=max_depth,
            role=role,
            background_tasks=_bg,
            include_extensions=include_extensions,
        )
        # Drain the queued maybe_eager_index tasks inline so the chunks land
        # before this worker returns (keeps doc/chunk counters consistent).
        zero_chunk_docs: list[Dict[str, Any]] = []
        for task in _bg.tasks:
            if asyncio.iscoroutinefunction(task.func):
                idx_result = await task.func(*task.args, **task.kwargs)
            else:
                idx_result = task.func(*task.args, **task.kwargs)
            if isinstance(idx_result, dict) and idx_result.get("error") == "ZERO_CHUNK":
                zero_chunk_docs.append(idx_result)

        imported_count = walk_result.get("imported_count", 0)
        if zero_chunk_docs:
            banner = (
                f"ERROR: {len(zero_chunk_docs)} imported Drive file(s) produced 0 chunks — "
                "check extractor/OCR logs."
            )
            if job is not None:
                job["status"] = "error"
                job["banner"] = banner
                job["imported_count"] = imported_count
                job["zero_chunk_count"] = len(zero_chunk_docs)
            log.error(banner)
            return

        if job is not None:
            job["status"] = "done"
            job["imported_count"] = imported_count
            job["skipped_count"] = walk_result.get("skipped_count", 0)
    except Exception as exc:  # noqa: BLE001 — background; never raise
        log.exception(
            "index-folder bg import failed project=%s folder=%s: %s",
            project_id, folder_id, exc,
        )
        if job is not None:
            job["status"] = "error"
            job["error"] = f"{type(exc).__name__}: {exc}"


@router.post("/v1/projects/{project_id}/drive/index-folder", status_code=202)
async def drive_index_folder(project_id: str, req: DriveIndexFolderRequest,
                             background_tasks: BackgroundTasks,
                             auth: dict = Depends(require_user)):
    """Queue an async Drive-folder import into the project.

    Validates ownership + the Drive connection up front, then runs the
    recursive walk (download → encrypt-at-rest → RAG index, up to ``max_depth``
    / ``max_files``) in the BACKGROUND and returns immediately. A synchronous
    walk of a real folder exceeds the request timeout (502); the import now
    progresses after the response and the caller polls the project's document
    list for progress.
    """
    proj = store.get_project(project_id, user_id=auth["user_id"])
    if not proj:
        raise HTTPException(404, f"Project '{project_id}' not found")
    privileges.raise_unless_may_add_to_project_rag(auth.get("role"))
    # Validate the connection now so a disconnected Drive fails fast (409)
    # instead of silently no-op'ing in the background.
    try:
        await drive_auth.get_access_token(auth["user_id"])
    except drive_auth.DriveNotConnected:
        raise HTTPException(409, "Google Drive is not connected.")
    except drive_auth.DriveAuthError as e:
        raise HTTPException(409, f"{e} Reconnect Google Drive.")

    job_id = uuid.uuid4().hex[:12]
    _DRIVE_FOLDER_JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "project_id": project_id,
        "folder_id": req.folder_id,
        "created_at": time.time(),
    }
    background_tasks.add_task(
        _run_index_folder_bg,
        project_id=project_id,
        user_id=auth["user_id"],
        folder_id=req.folder_id,
        max_files=req.max_files,
        max_depth=req.max_depth,
        role=req.role,
        include_extensions=req.include_extensions,
        job_id=job_id,
    )
    return {
        "status": "queued",
        "job_id": job_id,
        "status_url": f"/v1/projects/{project_id}/drive/index-folder/job/{job_id}",
        "project_id": project_id,
        "folder_id": req.folder_id,
        "max_files": req.max_files,
        "max_depth": req.max_depth,
    }


@router.get("/v1/projects/{project_id}/drive/index-folder/job/{job_id}")
async def drive_index_folder_status(
    project_id: str,
    job_id: str,
    auth: dict = Depends(require_user),
):
    """Poll the status of an async Drive-folder import job."""
    # Same owner-only grant as POST index-folder. Job lookup alone is not
    # enough: the registry is process-global, so a caller who knows
    # project_id + job_id must still own the project.
    proj = store.get_project(project_id, user_id=auth["user_id"])
    if not proj:
        raise HTTPException(404, "job not found")
    job = _DRIVE_FOLDER_JOBS.get(job_id)
    if not job or job.get("project_id") != project_id:
        raise HTTPException(404, "job not found")
    return job


_FOLDER_MT = "application/vnd.google-apps.folder"


async def _drive_list_folder(client: httpx.AsyncClient, auth_h: Dict[str, str],
                            fid: str) -> list[cloud_import.CloudEntry]:
    q = f"'{fid}' in parents and trashed=false"
    out: list[cloud_import.CloudEntry] = []
    page_token: str | None = None
    seen_tokens: set[str] = set()  # a page token Drive repeats ends the walk, not loops it
    while True:
        params: Dict[str, Any] = {
            "q": q,
            "pageSize": 200,
            "orderBy": "folder,name",
            "fields": "nextPageToken, files(id,name,mimeType,size,parents)",
            "supportsAllDrives": "true",
            "includeItemsFromAllDrives": "true",
        }
        if page_token:
            params["pageToken"] = page_token
        r = await client.get(f"{_DRIVE_API}/files", headers=auth_h, params=params)
        r.raise_for_status()
        payload = r.json()
        for f in payload.get("files", []):
            mime = f.get("mimeType", "")
            out.append(cloud_import.CloudEntry(
                ref=f["id"], source_id=f["id"],
                name=f.get("name") or "unnamed",
                is_folder=mime == _FOLDER_MT,
                # Native Google types are exported to a supported ext.
                converted=mime.startswith("application/vnd.google-apps."),
            ))
        page_token = payload.get("nextPageToken")
        if not page_token or page_token in seen_tokens:
            break
        seen_tokens.add(page_token)
    return out


async def _drive_download(client: httpx.AsyncClient, auth_h: Dict[str, str],
                         entry: cloud_import.CloudEntry):
    """Native Google Docs/Sheets/Slides need /export?mimeType=...; everything
    else uses ?alt=media. Returns (bytes, stored name)."""
    from app.core import drive_mime

    file_id = entry.ref
    meta = await client.get(
        f"{_DRIVE_API}/files/{file_id}", headers=auth_h,
        params={"fields": "mimeType,name,shortcutDetails", "supportsAllDrives": "true"},
    )
    meta.raise_for_status()
    meta_json = meta.json()
    mime = meta_json.get("mimeType", "")

    # Follow Drive shortcuts so approved folders that contain shortcuts to
    # documents still import the target file.
    if mime == "application/vnd.google-apps.shortcut":
        sd = meta_json.get("shortcutDetails") or {}
        target_id = sd.get("targetId")
        if not target_id:
            raise ValueError("shortcut has no target")
        file_id = target_id
        mime = sd.get("targetMimeType") or ""

    target = drive_mime.export_target(mime)
    if target is not None:
        export_mime, ext = target
        r = await client.get(
            f"{_DRIVE_API}/files/{file_id}/export", headers=auth_h,
            params={"mimeType": export_mime, "supportsAllDrives": "true"},
        )
        r.raise_for_status()
        return r.content, f"{os.path.splitext(entry.name)[0]}{ext}"
    r = await client.get(
        f"{_DRIVE_API}/files/{file_id}", headers=auth_h,
        params={"alt": "media", "supportsAllDrives": "true"},
    )
    r.raise_for_status()
    return r.content, entry.name


async def _walk_drive_folder_into_project(
    *,
    project_id: str,
    user_id: str,
    access_token: str,
    folder_id: str | None,
    max_files: int = 100,
    max_depth: int = 4,
    role: str = "other",
    background_tasks: BackgroundTasks | None = None,
    include_extensions: list[str] | None = None,
) -> Dict[str, Any]:
    """Recursively import every supported file under ``folder_id`` into
    ``project_id``.

    This is the shared engine behind both the user-facing
    ``POST /v1/projects/{id}/drive/index-folder`` route and the admin
    ``approve-from-drive`` background worker. It walks the Drive tree using
    OAuth ``access_token``, paginates through large folders, and asks Drive to
    include items from shared drives so approved project folders that live on a
    shared drive still recurse correctly.
    """
    # A caller may narrow the formats, never widen them past the one text-only
    # declaration (docs/INGEST_EXCLUSION_RULE.md).
    allowed = set(ALLOWED_DOC_EXTENSIONS)
    if include_extensions:
        allowed &= {ext.lower() for ext in include_extensions}
    auth_h = {"Authorization": f"Bearer {access_token}"}

    src = cloud_import.CloudSource(
        root=folder_id or "root",
        list_children=lambda client, fid: _drive_list_folder(client, auth_h, fid),
        download=lambda client, entry: _drive_download(client, auth_h, entry),
        open_client=lambda: httpx.AsyncClient(timeout=60),
        id_key="drive_file_id",
        path_key="drive_path",
        source_label="drive_oauth_folder",
        audit_source="drive_walker",
        existing_id=lambda d: store.extract_document_source_pointers(d).get("drive_file_id") or "",
    )
    return await cloud_import.walk_into_project(
        src, project_id=project_id, user_id=user_id, allowed_extensions=allowed,
        max_files=max_files, max_depth=max_depth, background_tasks=background_tasks,
    )


@router.post("/v1/projects/{project_id}/drive/import", status_code=201)
async def drive_import(project_id: str, req: DriveImportRequest,
                       background_tasks: BackgroundTasks,
                       auth: dict = Depends(require_user)):
    """Import a Google Drive file into a project as a document.

    Downloads the file via the Drive block and stores it through the SAME
    path an uploaded file takes (`projects.py add_document`): encrypted at
    rest, registered as a project document, no analysis run. A Drive-imported
    file is therefore indistinguishable from an uploaded one.
    """
    # Ownership check — scoped to the calling user (same 404-not-403 pattern
    # used in projects.py to avoid leaking project existence to other users).
    proj = store.get_project(project_id, user_id=auth["user_id"])
    if not proj:
        raise HTTPException(404, f"Project '{project_id}' not found")
    privileges.raise_unless_may_add_to_project_rag(auth.get("role"))

    # Same 409 handling as the /v1/drive/files route (Task 3).
    try:
        access_token = await drive_auth.get_access_token(auth["user_id"])
    except drive_auth.DriveNotConnected:
        raise HTTPException(409, "Google Drive is not connected.")
    except drive_auth.DriveAuthError as e:
        raise HTTPException(409, f"{e} Reconnect Google Drive.")

    from app.blocks.google_drive import GoogleDriveBlock
    result = await GoogleDriveBlock().process(
        req.file_id, {"operation": "download", "access_token": access_token})

    # Folder detection (PR #86 — revises PR #85). The Drive picker UI
    # lets users click "Add" on folder rows. PR #85 auto-redirected the
    # call to drive_index_folder but big folders blow past Render's
    # ~100s edge timeout, leaving the user with an opaque 502 HTML page.
    # Return a structured 400 instead so the frontend can show
    # "this is a folder" and offer a recursive-import button. The
    # explicit endpoint at /v1/projects/<id>/drive/index-folder still
    # works for callers that want that flow.
    if result.get("status") == "error" and result.get("is_folder"):
        raise HTTPException(
            400,
            {
                "code": "IS_FOLDER",
                "message": result.get("error"),
                "file_id": req.file_id,
                "name": result.get("name", ""),
                "hint": (
                    "Open the folder to browse into it and Add individual "
                    "files. Or POST /v1/projects/<id>/drive/index-folder "
                    "with this folder_id to recursively import (slow for "
                    "large folders)."
                ),
            },
        )

    if result.get("status") != "success":
        raise HTTPException(502, result.get("error", "Drive download failed."))

    raw_bytes = base64.b64decode(result.get("content_base64", ""))
    # The Drive block's download response has no `filename` key — the caller
    # must supply `name` (the frontend always has it from /v1/drive/files).
    original_name = os.path.basename(str(req.name).replace("\\", "/"))
    # Same extension allowlist a direct upload enforces (projects.py
    # add_document) — applied after the name is known, before writing.
    _, ext = os.path.splitext(original_name.lower())
    if ext not in ALLOWED_DOC_EXTENSIONS:
        raise HTTPException(
            415,
            f"File type '{ext}' is not ingestible: the knowledge base takes text "
            f"formats only (docs/INGEST_EXCLUSION_RULE.md). Drawings, photos, "
            f"video and CAD can still be attached to a chat for the session.",
        )

    # Reuse the upload storage scheme: UUID-prefixed stored filename, written
    # through the document byte store (encrypted at rest iff DATA_ENCRYPTION_KEY
    # is set) — the same format as projects.py add_document / upload.py.
    file_id = str(uuid.uuid4())[:8]
    stored_as = f"{file_id}_{original_name}"
    filepath = byte_store.allocate_path(stored_as)
    byte_store.write_bytes(filepath, raw_bytes)
    size = len(raw_bytes)

    # Register the document through the SAME app.core.projects call.
    doc = store.add_document(
        project_id, original_name, stored_as, filepath, size,
        metadata={
            "drive_file_id": req.file_id,
            "source": "drive_oauth_single",
        },
    )
    await audit.arecord("document.added", project_id=project_id,
                 document_id=doc["id"], name=original_name, size=size)
    background_tasks.add_task(doc_index.maybe_eager_index, project_id, doc["id"])
    return {
        "status": "stored",
        "message": (
            f"Added '{original_name}' — classified as {doc['doc_type']} "
            f"(role: {doc['doc_role']}). No analysis was run; ask in chat to "
            f"analyze it."
        ),
        "document": doc,
        "readiness": store.compute_readiness(project_id),
    }
