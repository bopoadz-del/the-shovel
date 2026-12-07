"""One name for a document: the document tools take its key (the document id)
or its exact stored name, and both are resolved here. Nothing is matched by
similar wording, and nothing is chosen by a document's kind or content."""
from __future__ import annotations

from typing import Any

NO_DOCUMENT = "no_such_document_in_project"
NOT_FOUND = "no such document in this project"
#: How many names and keys a miss lists back; the total is always stated.
LISTED = 40


def _visible(doc: dict[str, Any]) -> bool:
    return doc.get("retrieval_visible") is not False


def resolve(docs: list[dict[str, Any]], value: Any) -> dict[str, Any] | None:
    """The document of ``docs`` (oldest first) that ``value`` is the key of,
    or else the exact stored name of; ``None`` when it is neither. Two
    documents under one name: a visible one before a hidden one, then the
    latest upload."""
    wanted = str(value or "").strip()
    if not wanted:
        return None
    for doc in docs:
        if doc.get("id") == wanted:
            return doc
    named = [d for d in docs if str(d.get("original_name") or "").strip() == wanted]
    return ([d for d in named if _visible(d)] or named or [None])[-1]


def find(project_id: str, value: Any) -> dict[str, Any] | None:
    """:func:`resolve` over the project's own documents."""
    from app.core import projects

    return resolve(projects.list_documents(project_id), value)


def no_such_document(project_id: str) -> dict[str, Any]:
    """The reply to a value that names no document: the project's names and
    keys, newest first, at most :data:`LISTED` of them."""
    from app.core import projects

    docs = [d for d in projects.list_documents(project_id) if _visible(d)]
    return {"status": "error", "reason": NO_DOCUMENT, "error": NOT_FOUND,
            "documents_total": len(docs),
            "documents": [{"document_id": d.get("id"), "filename": d.get("original_name")}
                          for d in docs[::-1][:LISTED]]}
