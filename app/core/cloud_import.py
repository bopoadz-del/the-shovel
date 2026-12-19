"""Provider-neutral pieces of a cloud-storage connector (Google Drive, OneDrive).

Two things every connector needs and that must behave the same whatever the
provider:

* the signed OAuth ``state`` (stateless, HMAC-signed with the app secret,
  survives restarts and multiple workers, single-use within a process) and
  the redirect back into the SPA;
* the walk that brings a provider's files into a project the way an upload
  lands: the same byte store (encrypted at rest when the data key is set),
  the same document record, the same extension allowlist, the same
  "unchanged bytes already here" skip, the same supersede of an older
  version of the same source file, the same indexing.

A provider supplies only its own listing and download through
:class:`CloudSource`; everything a user can observe about the result is
decided here, once.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from fastapi import BackgroundTasks
from fastapi.responses import RedirectResponse

from app.core import audit, byte_store, doc_index, jwt_auth, projects as store

STATE_TTL = 600  # seconds — OAuth states expire after 10 minutes.


# ── signed OAuth state ────────────────────────────────────────────────────────

def sign_state(raw: str) -> str:
    return hmac.new(jwt_auth.signing_secret().encode("utf-8"),
                    raw.encode("utf-8"), hashlib.sha256).hexdigest()[:32]


def make_state(purpose: str, user_id: str, return_to: str = "") -> str:
    """Self-contained signed state: base64(payload).sig — no server storage.

    ``purpose`` names the flow, so a state minted for one provider can never
    complete another provider's callback."""
    payload = {
        "p": purpose,
        "u": user_id,
        "t": int(time.time()),
        "n": secrets.token_urlsafe(8),
        "r": return_to,
    }
    raw = base64.urlsafe_b64encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).rstrip(b"=").decode("ascii")
    return f"{raw}.{sign_state(raw)}"


def verify_state(state: str, purpose: str,
                 consumed: Dict[str, float]) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return (payload, "") if valid, else (None, reason-slug).

    ``consumed`` is the caller's process-local replay guard; a state is
    accepted once."""
    if not state or "." not in state:
        return None, "invalid_state"
    raw, sig = state.rsplit(".", 1)
    if not hmac.compare_digest(sign_state(raw), sig):
        return None, "invalid_state"
    try:
        pad = "=" * (-len(raw) % 4)
        payload = json.loads(base64.urlsafe_b64decode(raw + pad))
    except (ValueError, TypeError):
        return None, "invalid_state"
    if payload.get("p") != purpose:
        return None, "invalid_state"
    if time.time() - float(payload.get("t", 0)) > STATE_TTL:
        return None, "expired_state"
    now = time.time()
    for s, seen in list(consumed.items()):
        if now - seen > STATE_TTL:
            del consumed[s]
    if state in consumed:
        return None, "invalid_state"
    consumed[state] = now
    return payload, ""


def safe_return_to(value: str) -> str:
    """Only same-app absolute paths — no scheme, no host, no protocol-relative."""
    if value and value.startswith("/") and not value.startswith("//"):
        return value
    return "/"


def frontend_url() -> str:
    # If FRONTEND_URL is a different origin, it must be in the CORS
    # allow_origins list in app/main.py.
    return os.getenv("FRONTEND_URL", "http://localhost:5173").rstrip("/")


def back_to_app(query_key: str, return_to: str, outcome: str,
                reason: str = "") -> RedirectResponse:
    """302 back INTO the SPA with ``?<query_key>=<outcome>[&reason=...]``.

    A callback never strands the user on a bare JSON error page outside the
    app; the app session (localStorage JWT) is untouched by the flow."""
    from urllib.parse import urlencode
    q = {query_key: outcome}
    if reason:
        q["reason"] = reason
    return RedirectResponse(
        f"{frontend_url()}{safe_return_to(return_to)}?{urlencode(q)}",
        status_code=302)


# ── storing one file exactly as an upload lands ───────────────────────────────

def store_project_file(project_id: str, name: str, raw_bytes: bytes, *,
                       metadata: Dict[str, Any],
                       content_sha256: Optional[str] = None,
                       reingest_of: Optional[str] = None) -> Dict[str, Any]:
    """Write ``raw_bytes`` through the document byte store under a
    UUID-prefixed name and register the project document — the same scheme
    as a direct upload."""
    stored_as = f"{str(uuid.uuid4())[:8]}_{name}"
    filepath = byte_store.allocate_path(stored_as)
    byte_store.write_bytes(filepath, raw_bytes)
    kwargs: Dict[str, Any] = {"metadata": metadata}
    if content_sha256:
        kwargs["content_sha256"] = content_sha256
    if reingest_of:
        kwargs["reingest_of"] = reingest_of
    return store.add_document(project_id, name, stored_as, filepath,
                              len(raw_bytes), **kwargs)


# ── the folder walk ───────────────────────────────────────────────────────────

@dataclass
class CloudEntry:
    """One child of a folder, as the provider describes it."""
    ref: Any                     # what the provider needs to list/download it
    source_id: str               # stable id of the source file (dedupe key)
    name: str
    is_folder: bool = False
    converted: bool = False      # provider converts on download; ext known after
    not_downloadable: str = ""   # non-empty: the reason it cannot be fetched


@dataclass
class CloudSource:
    """A provider's listing and download, handed to :func:`walk_into_project`."""
    root: Any
    list_children: Callable[[Any, Any], Awaitable[List[CloudEntry]]]
    # -> (bytes, stored file name); the name carries the real extension.
    download: Callable[[Any, CloudEntry], Awaitable[Tuple[bytes, str]]]
    open_client: Callable[[], Any]
    id_key: str                  # metadata key holding CloudEntry.source_id
    path_key: str                # metadata key holding the folder path
    source_label: str            # metadata "source"
    audit_source: str
    existing_id: Callable[[Dict[str, Any]], str]  # source id of a stored doc


async def walk_into_project(
    src: CloudSource,
    *,
    project_id: str,
    user_id: str,
    allowed_extensions: set,
    max_files: int = 100,
    max_depth: int = 4,
    background_tasks: BackgroundTasks | None = None,
) -> Dict[str, Any]:
    """Breadth-first walk of ``src`` from its root into ``project_id``.

    Every file that is not imported is listed in ``skipped`` with its
    reason — a file the provider cannot download is reported, never dropped
    in silence."""
    imported: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    def _schedule_index(doc_id: str) -> None:
        if background_tasks is not None:
            background_tasks.add_task(doc_index.maybe_eager_index, project_id, doc_id)
        else:
            doc_index.maybe_eager_index(project_id, doc_id)

    # source id -> the visible document imported from it, read ONCE.
    imported_from: Dict[str, str] = {}
    for d in store.list_documents(project_id):
        if d.get("retrieval_visible", True):
            sid = src.existing_id(d)
            if sid:
                imported_from[sid] = d["id"]

    async with src.open_client() as client:
        stack: List[Tuple[Any, int, str]] = [(src.root, 0, "")]
        while stack and len(imported) < max_files:
            ref, depth, path_prefix = stack.pop(0)
            try:
                children = await src.list_children(client, ref)
            except Exception as e:
                skipped.append({"folder_id": str(ref), "reason": f"list failed: {str(e)[:80]}"})
                continue
            for child in children:
                if len(imported) >= max_files:
                    skipped.append({"name": child.name, "reason": "max_files cap"})
                    continue
                child_path = f"{path_prefix}/{child.name}".lstrip("/")
                if child.is_folder:
                    if depth + 1 <= max_depth:
                        stack.append((child.ref, depth + 1, child_path))
                    else:
                        skipped.append({"name": child.name, "reason": "max_depth cap"})
                    continue
                if child.not_downloadable:
                    skipped.append({"name": child.name, "reason": child.not_downloadable})
                    continue
                pre_ext = os.path.splitext(child.name.lower())[1]
                if not child.converted and pre_ext not in allowed_extensions:
                    skipped.append({"name": child.name,
                                    "reason": f"extension {pre_ext} not in allowlist"})
                    continue
                try:
                    raw_bytes, stored_name = await src.download(client, child)
                except Exception as e:
                    skipped.append({"name": child.name, "reason": f"download failed: {str(e)[:80]}"})
                    continue
                # A 0-byte file would be a document that can never answer.
                if not raw_bytes:
                    skipped.append({"name": child.name, "reason": "empty file (0 bytes)"})
                    continue
                stored_name = os.path.basename((stored_name or child.name).replace("\\", "/"))
                post_ext = os.path.splitext(stored_name.lower())[1]
                if post_ext not in allowed_extensions:
                    skipped.append({"name": child.name,
                                    "reason": f"exported ext {post_ext} not allowed"})
                    continue
                content_sha = hashlib.sha256(raw_bytes).hexdigest()
                if store.find_document_by_sha(project_id, content_sha):
                    skipped.append({"name": stored_name,
                                    "reason": f"unchanged (sha {content_sha[:12]}...)"})
                    continue
                # The same source file with new bytes supersedes what was
                # imported from it (never deleted; see store.add_document).
                doc = store_project_file(
                    project_id, stored_name, raw_bytes,
                    content_sha256=content_sha,
                    reingest_of=imported_from.get(child.source_id),
                    metadata={src.id_key: child.source_id,
                              src.path_key: child_path,
                              "source": src.source_label},
                )
                await audit.arecord("document.added", project_id=project_id,
                                    document_id=doc["id"], name=stored_name,
                                    size=len(raw_bytes), user_id=user_id,
                                    source=src.audit_source)
                imported_from[child.source_id] = doc["id"]
                _schedule_index(doc["id"])
                imported.append({
                    "drive_id": child.source_id,
                    "name": stored_name,
                    "doc_id": doc["id"],
                    "size": len(raw_bytes),
                    "doc_type": doc.get("doc_type"),
                })

    return {
        "status": "ok",
        "imported_count": len(imported),
        "skipped_count": len(skipped),
        "imported": imported,
        "skipped": skipped[:50],
        "readiness": store.compute_readiness(project_id),
    }


async def drain_index_tasks(bg: BackgroundTasks) -> List[Dict[str, Any]]:
    """Run queued indexing tasks inline; return the zero-chunk results."""
    import asyncio
    zero: List[Dict[str, Any]] = []
    for task in bg.tasks:
        if asyncio.iscoroutinefunction(task.func):
            r = await task.func(*task.args, **task.kwargs)
        else:
            r = task.func(*task.args, **task.kwargs)
        if isinstance(r, dict) and r.get("error") == "ZERO_CHUNK":
            zero.append(r)
    return zero
