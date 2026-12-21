"""One name for a document: its key (the document id) or its exact stored name,
never similar wording, nor a choice made by a document's kind or content."""
from __future__ import annotations

import json
from typing import Any

NO_DOCUMENT = "no_such_document_in_project"
#: The layer a document opened for a project is read from: the project's own
#: documents, or its company's Master Corpus (the retriever's layer names).
OWN = "own"
MASTER_CORPUS = "master_corpus"
#: With no project open: a file attached to the turn, or a shared
#: general-knowledge library (the retriever's layer name).
ATTACHED = "attached"
GENERAL_KNOWLEDGE = "general_knowledge"
NOT_FOUND = "no such document in this project"
#: How many name matches a miss lists back, and how long the whole reply may
#: be as the model is sent it, whatever the project holds.
LISTED = 20
MISS_CHARS = 1900


def _visible(doc: dict[str, Any]) -> bool:
    return doc.get("retrieval_visible") is not False


def resolve(docs: list[dict[str, Any]], value: Any) -> dict[str, Any] | None:
    """The document of ``docs`` (oldest first) keyed ``value``, or else stored
    under that exact name (visible before hidden, then latest), or ``None``."""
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


def places(project_id: str) -> list[tuple[str, str]]:
    """Where a document named in ``project_id`` is looked for, in order, as
    ``(owning project id, layer)``: the project's own documents, then its
    company's Master Corpus (:func:`app.core.projects.company_corpus_id`)
    when there is one. No other project is ever searched."""
    from app.core import projects

    out = [(project_id, OWN)]
    corpus = projects.company_corpus_id(project_id)
    if corpus:
        out.append((corpus, MASTER_CORPUS))
    return out


def without_project(attached: Any = ()) -> list[tuple[str, str, list[dict[str, Any]]]]:
    """Where a document is looked for when no project is open, in order, as
    ``(owning project id, layer, documents)``: the files attached to the turn
    (``attached``: their ids, which the chat route has already checked the
    caller may read; the owner is each file's own project), then each shared
    general-knowledge library, then the company's Master Corpus. No
    project's own documents are listed."""
    from app.core import projects

    files = [d for d in (projects.get_document(str(i)) for i in attached or ()) if d]
    out = [("", ATTACHED, files)]
    corpus = projects.company_corpus_id(None)
    for owner in sorted(projects.general_knowledge_project_ids()):
        if owner and owner != corpus:
            out.append((owner, GENERAL_KNOWLEDGE, projects.list_documents(owner)))
    if corpus:
        out.append((corpus, MASTER_CORPUS, projects.list_documents(corpus)))
    return out


def locate(project_id: str | None, value: Any,
           attached: Any = ()) -> tuple[dict[str, Any] | None, str, str]:
    """``(document, owning project id, layer)``: :func:`resolve` over each of
    :func:`places` in turn, the first that holds ``value`` giving it; a
    document of the project's own is found before a Master Corpus one of the
    same name. With no project open, over :func:`without_project` instead.
    ``(None, project_id, OWN)`` when no place holds it."""
    from app.core import projects

    if not project_id:
        for owner, layer, docs in without_project(attached):
            doc = resolve(docs, value)
            if doc is not None:
                return doc, owner or str(doc.get("project_id") or ""), layer
        return None, "", OWN
    for owner, layer in places(project_id):
        doc = resolve(projects.list_documents(owner), value)
        if doc is not None:
            return doc, owner, layer
    return None, project_id, OWN


def size(reply: dict[str, Any]) -> int:
    """The length of ``reply`` as the driver serialises a tool result."""
    return len(json.dumps(reply, default=str))


def no_such_document(project_id: str | None, value: Any,
                     searched: list[tuple[str, str]] | None = None,
                     attached: Any = ()) -> dict[str, Any]:
    """The reply to a value that names no document: the reason, the layers
    searched (``searched``, as :func:`places` gives them; the project's own
    documents when not given; with no project open, :func:`without_project`
    of ``attached``), the document count over them, the newest names
    containing the value (case ignored), each with its layer, within
    :data:`LISTED` and :data:`MISS_CHARS`, and how to page the list."""
    from app.core import projects

    if project_id:
        layers = [(layer, projects.list_documents(owner))
                  for owner, layer in searched or [(project_id, OWN)]]
    else:
        layers = [(layer, docs) for _owner, layer, docs in without_project(attached)]
    text = str(value or "").strip().casefold()
    total = 0
    found: list[tuple[dict[str, Any], str]] = []
    for layer, listed in layers:
        docs = [d for d in listed if _visible(d)]
        total += len(docs)
        found += [(d, layer) for d in docs[::-1]
                  if text and text in str(d.get("original_name") or "").casefold()]
    reply = {"status": "error", "reason": NO_DOCUMENT, "error": NOT_FOUND,
             "searched": [layer for layer, _docs in layers],
             "documents_total": total, "name_matches": len(found),
             "documents": [{"document_id": d.get("id"), "filename": d.get("original_name"),
                            "layer": layer} for d, layer in found[:LISTED]],
             "all_documents": "list_project_documents, then its offset argument"}
    while reply["documents"] and size(reply) > MISS_CHARS:
        reply["documents"].pop()
    return reply
