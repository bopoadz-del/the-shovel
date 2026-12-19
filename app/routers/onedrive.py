"""OneDrive connection — /v1/onedrive/* sign-in, listing, and project import.

The same shape as Google Drive (app/routers/drive.py): a per-user
authorization-code sign-in with refresh, a listing the UI browses, and two
project routes that bring files in through the shared walk in
app/core/cloud_import, so a OneDrive file lands exactly as an upload does.

All routes need Authorization: Bearer, EXCEPT /v1/onedrive/callback —
Microsoft calls that directly; the signed state is its gate.

Settings are read from the environment by name: AZURE_CLIENT_ID,
AZURE_CLIENT_SECRET, AZURE_TENANT_ID ("common" when unset, so personal and
work accounts both sign in), AZURE_REDIRECT_URI.
"""
import logging
import os
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel

from app.core import cloud_import, drive_auth, privileges, projects as store
from app.dependencies import require_user
from app.routers.projects import ALLOWED_DOC_EXTENSIONS

router = APIRouter()
log = logging.getLogger(__name__)

GRAPH = "https://graph.microsoft.com/v1.0"
_LOGIN = "https://login.microsoftonline.com"
_SCOPE = "offline_access User.Read Files.Read.All"
PROVIDER = "onedrive"        # token-store name: DATA_DIR/onedrive_token_<user>.json
_PURPOSE = "onedrive_oauth"  # signed-state purpose; a Drive state cannot complete this flow

_consumed_states: Dict[str, float] = {}
_ONEDRIVE_FOLDER_JOBS: Dict[str, Dict[str, Any]] = {}


class OneDriveNotConnected(Exception):
    """No OneDrive sign-in is stored for this user."""


class OneDriveAuthError(Exception):
    """Code exchange or refresh failed."""


# ── settings ─────────────────────────────────────────────────────────────────

def _tenant() -> str:
    return os.getenv("AZURE_TENANT_ID") or "common"


def _redirect_uri() -> str:
    return os.getenv("AZURE_REDIRECT_URI", "http://localhost:8000/v1/onedrive/callback")


def _configured() -> bool:
    return bool(os.getenv("AZURE_CLIENT_ID") and os.getenv("AZURE_CLIENT_SECRET"))


_NOT_CONFIGURED = "OneDrive not configured — set AZURE_CLIENT_ID / AZURE_CLIENT_SECRET."


# ── token exchange, refresh, stored sign-in ──────────────────────────────────

async def _token_request(form: Dict[str, str]) -> Dict[str, Any]:
    """POST to the tenant's token endpoint (code or refresh grant)."""
    body = {
        "client_id": os.getenv("AZURE_CLIENT_ID", ""),
        "client_secret": os.getenv("AZURE_CLIENT_SECRET", ""),
        "redirect_uri": _redirect_uri(),
        "scope": _SCOPE,
        **form,
    }
    async with httpx.AsyncClient(timeout=20) as client:
        resp = await client.post(f"{_LOGIN}/{_tenant()}/oauth2/v2.0/token", data=body)
    if resp.status_code != 200:
        reason = ""
        try:
            j = resp.json()
            reason = j.get("error_description") or j.get("error") or ""
        except ValueError:
            reason = (resp.text or "")[:200]
        raise OneDriveAuthError(
            f"Token request failed (HTTP {resp.status_code}{': ' + reason[:200] if reason else ''})")
    return resp.json()


def _save(user_id: str, data: Dict[str, Any], email: str,
          previous_refresh: str = "") -> Dict[str, Any]:
    token = {
        "access_token": data["access_token"],
        # Microsoft rotates the refresh token; keep the old one if none came.
        "refresh_token": data.get("refresh_token") or previous_refresh,
        "expiry": time.time() + int(data.get("expires_in", 3600)),
        "email": email,
    }
    drive_auth.save_token(user_id, token, provider=PROVIDER)
    return token


async def get_access_token(user_id: str) -> str:
    """A valid Graph access token for ``user_id``, refreshed when expired."""
    token = drive_auth.load_token(user_id, provider=PROVIDER)
    if not token:
        raise OneDriveNotConnected("OneDrive is not connected.")
    if token.get("expiry", 0) > time.time() + 60:
        return token["access_token"]
    refresh = token.get("refresh_token")
    if not refresh:
        raise OneDriveAuthError("No refresh token stored — reconnect OneDrive.")
    data = await _token_request({"grant_type": "refresh_token", "refresh_token": refresh})
    return _save(user_id, data, token.get("email", ""), refresh)["access_token"]


async def _token_or_409(user_id: str) -> str:
    try:
        return await get_access_token(user_id)
    except OneDriveNotConnected:
        raise HTTPException(409, "OneDrive is not connected.")
    except OneDriveAuthError as e:
        raise HTTPException(409, f"{e} Reconnect OneDrive.")


async def _graph_get(client: httpx.AsyncClient, token: str, url: str,
                     params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    r = await client.get(url, headers={"Authorization": f"Bearer {token}"}, params=params)
    r.raise_for_status()
    return r.json()


# ── sign-in routes ───────────────────────────────────────────────────────────

@router.get("/v1/onedrive/connect")
async def onedrive_connect(return_to: str = Query("", description="SPA path to land back on"),
                           auth: dict = Depends(require_user)):
    """Return the Microsoft sign-in URL as JSON (the SPA navigates to it)."""
    if not _configured():
        raise HTTPException(503, _NOT_CONFIGURED)
    state = cloud_import.make_state(_PURPOSE, auth["user_id"],
                                    cloud_import.safe_return_to(return_to))
    url = f"{_LOGIN}/{_tenant()}/oauth2/v2.0/authorize?" + urlencode({
        "client_id": os.getenv("AZURE_CLIENT_ID", ""),
        "response_type": "code",
        "redirect_uri": _redirect_uri(),
        "response_mode": "query",
        "scope": _SCOPE,
        "prompt": "select_account",
        "state": state,
    })
    return {"auth_url": url}


@router.get("/v1/onedrive/callback")
async def onedrive_callback(code: str = Query(""), state: str = Query(""),
                            error: str = Query("")):
    payload, reason = cloud_import.verify_state(state, _PURPOSE, _consumed_states)
    if payload is None:
        return cloud_import.back_to_app("onedrive", "/", "error", reason)
    user_id = str(payload.get("u", ""))
    return_to = str(payload.get("r", "") or "/")
    if error:
        return cloud_import.back_to_app("onedrive", return_to, "error", "denied")
    if not code:
        return cloud_import.back_to_app("onedrive", return_to, "error", "missing_code")
    try:
        data = await _token_request({"grant_type": "authorization_code", "code": code})
        email = ""
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                me = await _graph_get(client, data["access_token"], f"{GRAPH}/me",
                                      {"$select": "mail,userPrincipalName"})
            email = me.get("mail") or me.get("userPrincipalName") or ""
        except httpx.HTTPError:
            log.warning("OneDrive /me lookup failed for user %s", user_id)
        _save(user_id, data, email)
    except (OneDriveAuthError, KeyError, httpx.HTTPError):
        log.warning("OneDrive code exchange failed for user %s", user_id)
        return cloud_import.back_to_app("onedrive", return_to, "error", "exchange_failed")
    return cloud_import.back_to_app("onedrive", return_to, "connected")


@router.get("/v1/onedrive/status")
async def onedrive_status(auth: dict = Depends(require_user)):
    token = drive_auth.load_token(auth["user_id"], provider=PROVIDER)
    configured = _configured()
    return {
        "connected": token is not None,
        "email": (token or {}).get("email") or None,
        "configured": configured,
        "reason": None if configured else _NOT_CONFIGURED,
    }


@router.post("/v1/onedrive/disconnect")
async def onedrive_disconnect(auth: dict = Depends(require_user)):
    # Microsoft's v2 endpoint has no single-token revoke; our stored copy is
    # removed and the response says the grant itself was not revoked (the
    # user ends it under their Microsoft account's app permissions).
    was = drive_auth.clear_token(auth["user_id"], provider=PROVIDER)
    return {"status": "ok", "was_connected": was, "revoked": False}


# ── listing ──────────────────────────────────────────────────────────────────

def _item_out(i: Dict[str, Any]) -> Dict[str, Any]:
    """One Graph driveItem as the UI and the walk see it. A shared-with-me
    entry carries its real location in ``remoteItem``."""
    remote = i.get("remoteItem") or {}
    real = remote or i
    parent = real.get("parentReference") or i.get("parentReference") or {}
    kind = "folder" if "folder" in real else ("file" if "file" in real else
                                               ("package" if "package" in real else "other"))
    return {
        "id": real.get("id") or i.get("id"),
        "drive_id": parent.get("driveId", ""),
        "name": i.get("name") or real.get("name") or "unnamed",
        "kind": kind,
        "mime_type": (real.get("file") or {}).get("mimeType", ""),
        "size_bytes": real.get("size", i.get("size", 0)),
        "modified": (i.get("lastModifiedDateTime") or "")[:10],
        "package_type": (real.get("package") or {}).get("type", ""),
    }


def _item_path(drive_id: str, item_id: str) -> str:
    did, iid = quote(drive_id or "", safe=""), quote(item_id or "", safe="")
    return f"{GRAPH}/drives/{did}/items/{iid}" if did else f"{GRAPH}/me/drive/items/{iid}"


def search_url(q: str) -> str:
    """Graph search address for free text ``q``: the OData string literal
    doubles a single quote, then the whole literal is percent-encoded."""
    return f"{GRAPH}/me/drive/root/search(q='{quote(q.replace(chr(39), chr(39) * 2), safe='')}')"


@router.get("/v1/onedrive/files")
async def onedrive_files(q: str = Query(""),
                         folder_id: str = Query("", description="item id; empty = root"),
                         drive_id: str = Query("", description="drive of folder_id (shared items)"),
                         shared: bool = Query(False, description="list items shared with me"),
                         next: str = Query("", description="Graph's @odata.nextLink from a previous page"),
                         auth: dict = Depends(require_user)):
    token = await _token_or_409(auth["user_id"])
    params: Optional[Dict[str, Any]] = {"$top": 100}
    if next:
        if not next.startswith(GRAPH + "/"):
            raise HTTPException(400, "next must be a Microsoft Graph link from a previous page.")
        url, params = next, None
    elif q:
        url = search_url(q)
    elif shared:
        url = f"{GRAPH}/me/drive/sharedWithMe"
    elif folder_id:
        url = _item_path(drive_id, folder_id) + "/children"
    else:
        url = f"{GRAPH}/me/drive/root/children"
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            data = await _graph_get(client, token, url, params)
    except httpx.HTTPError as e:
        raise HTTPException(502, f"OneDrive list failed: {str(e)[:120]}")
    return {"files": [_item_out(i) for i in data.get("value", [])],
            "next": data.get("@odata.nextLink") or None,
            "folder_id": folder_id or "root"}


# ── import into a project ────────────────────────────────────────────────────

def _undownloadable_reason(item: Dict[str, Any]) -> str:
    if item["kind"] == "package":
        return (f"{item['package_type'] or 'package'} item: Microsoft Graph offers no "
                "file download for it")
    if item["kind"] != "file":
        return "not a file Microsoft Graph can download"
    return ""


async def _download(client: httpx.AsyncClient, token: str, drive_id: str, item_id: str) -> bytes:
    r = await client.get(_item_path(drive_id, item_id) + "/content",
                         headers={"Authorization": f"Bearer {token}"})
    r.raise_for_status()
    return r.content


def _source(token: str, root: Tuple[str, str]) -> cloud_import.CloudSource:
    async def list_children(client: httpx.AsyncClient, ref: Tuple[str, str]):
        drive_id, item_id = ref
        url: Optional[str] = (_item_path(drive_id, item_id) + "/children" if item_id
                              else f"{GRAPH}/me/drive/root/children")
        params: Optional[Dict[str, Any]] = {"$top": 200}
        out: List[cloud_import.CloudEntry] = []
        while url:
            data = await _graph_get(client, token, url, params)
            for raw in data.get("value", []):
                it = _item_out(raw)
                out.append(cloud_import.CloudEntry(
                    ref=(it["drive_id"], it["id"]),
                    source_id=f"{it['drive_id']}!{it['id']}" if it["drive_id"] else it["id"],
                    name=it["name"], is_folder=it["kind"] == "folder",
                    not_downloadable="" if it["kind"] == "folder" else _undownloadable_reason(it)))
            url, params = data.get("@odata.nextLink"), None
        return out

    async def download(client: httpx.AsyncClient, entry: cloud_import.CloudEntry):
        return await _download(client, token, *entry.ref), entry.name

    return cloud_import.CloudSource(
        root=root, list_children=list_children, download=download,
        open_client=lambda: httpx.AsyncClient(timeout=60, follow_redirects=True),
        id_key="onedrive_item_id", path_key="onedrive_path",
        source_label="onedrive_oauth_folder", audit_source="onedrive_walker",
        existing_id=lambda d: str(store.coerce_document_metadata(d.get("metadata"))
                                  .get("onedrive_item_id") or ""),
    )


def _single_item_source(token: str, entry: cloud_import.CloudEntry) -> cloud_import.CloudSource:
    """A source whose only listing is ``entry``: one chosen file goes through
    the same walk (limits, store, dedupe, index) as a folder."""
    src = _source(token, ("", ""))

    async def list_children(_client: httpx.AsyncClient, _ref: Tuple[str, str]):
        return [entry]
    src.list_children = list_children
    src.source_label = "onedrive_oauth_single"
    return src


class OneDriveImportRequest(BaseModel):
    file_id: str
    name: str
    drive_id: str = ""


class OneDriveIndexFolderRequest(BaseModel):
    folder_id: str | None = None        # default: the user's OneDrive root
    drive_id: str = ""
    max_files: int = 100
    max_depth: int = 4
    include_extensions: list[str] | None = None  # narrows the allowlist; never widens it


def _owned_project(project_id: str, auth: dict) -> None:
    if not store.get_project(project_id, user_id=auth["user_id"]):
        raise HTTPException(404, f"Project '{project_id}' not found")
    privileges.raise_unless_may_add_to_project_rag(auth.get("role"))


@router.post("/v1/projects/{project_id}/onedrive/import", status_code=201)
async def onedrive_import(project_id: str, req: OneDriveImportRequest,
                          background_tasks: BackgroundTasks,
                          auth: dict = Depends(require_user)):
    """Import chosen OneDrive files — one item, or a folder's files — as
    project documents, through the same walk as a folder index."""
    _owned_project(project_id, auth)
    token = await _token_or_409(auth["user_id"])
    single = cloud_import.CloudEntry(
        ref=(req.drive_id, req.file_id),
        source_id=f"{req.drive_id}!{req.file_id}" if req.drive_id else req.file_id,
        name=os.path.basename(req.name.replace("\\", "/")) or "unnamed")
    src = _single_item_source(token, single)
    result = await cloud_import.walk_into_project(
        src, project_id=project_id, user_id=auth["user_id"],
        allowed_extensions=set(ALLOWED_DOC_EXTENSIONS), max_files=1, max_depth=0,
        background_tasks=background_tasks)
    skipped = result["skipped"]
    if not result["imported_count"] and skipped and not skipped[0]["reason"].startswith("unchanged"):
        reason = skipped[0]["reason"]
        raise HTTPException(415 if " ext" in f" {reason}" else 502,
                            {"code": "NOT_IMPORTED", "reason": reason, "name": single.name})
    return result


async def _run_index_folder_bg(*, project_id: str, user_id: str,
                               req: OneDriveIndexFolderRequest, job_id: str) -> None:
    job = _ONEDRIVE_FOLDER_JOBS[job_id]
    job["status"] = "running"
    try:
        token = await get_access_token(user_id)
        allowed = set(ALLOWED_DOC_EXTENSIONS)
        if req.include_extensions:
            allowed &= {e.lower() for e in req.include_extensions}
        bg = BackgroundTasks()
        walk = await cloud_import.walk_into_project(
            _source(token, (req.drive_id, req.folder_id or "")),
            project_id=project_id, user_id=user_id, allowed_extensions=allowed,
            max_files=req.max_files, max_depth=req.max_depth, background_tasks=bg)
        zero = await cloud_import.drain_index_tasks(bg)
        job.update({"imported_count": walk["imported_count"],
                    "skipped_count": walk["skipped_count"],
                    "skipped": walk["skipped"],
                    "status": "error" if zero else "done"})
        if zero:
            job["banner"] = (f"ERROR: {len(zero)} imported OneDrive file(s) produced 0 chunks — "
                             "check extractor/OCR logs.")
    except Exception as exc:  # noqa: BLE001 — background; the job records it
        log.exception("OneDrive index-folder failed project=%s", project_id)
        job.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})


@router.post("/v1/projects/{project_id}/onedrive/index-folder", status_code=202)
async def onedrive_index_folder(project_id: str, req: OneDriveIndexFolderRequest,
                                background_tasks: BackgroundTasks,
                                auth: dict = Depends(require_user)):
    _owned_project(project_id, auth)
    await _token_or_409(auth["user_id"])
    job_id = uuid.uuid4().hex[:12]
    _ONEDRIVE_FOLDER_JOBS[job_id] = {"job_id": job_id, "status": "queued",
                                     "project_id": project_id,
                                     "folder_id": req.folder_id, "created_at": time.time()}
    background_tasks.add_task(_run_index_folder_bg, project_id=project_id,
                              user_id=auth["user_id"], req=req, job_id=job_id)
    return {"status": "queued", "job_id": job_id,
            "status_url": f"/v1/projects/{project_id}/onedrive/index-folder/job/{job_id}"}


@router.get("/v1/projects/{project_id}/onedrive/index-folder/job/{job_id}")
async def onedrive_index_folder_status(project_id: str, job_id: str,
                                       auth: dict = Depends(require_user)):
    if not store.get_project(project_id, user_id=auth["user_id"]):
        raise HTTPException(404, "job not found")
    job = _ONEDRIVE_FOLDER_JOBS.get(job_id)
    if not job or job.get("project_id") != project_id:
        raise HTTPException(404, "job not found")
    return job
