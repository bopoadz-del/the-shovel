"""One page of a project document shown to the answering model as an image.

The tool names one document the caller may open (the same documents
``fetch_document`` opens: the project's own, then the corpora a search merges
in) and one of its pages. Code renders that page, or a zone of it, with the
renderer the drawing sheet read already uses, and hands the picture to the
driver loop under ``shown``. The loop puts it in front of the model as an
image for the rounds of that turn; the tool's own text reply holds the
document, the page and the page count, never the bytes, and the picture is
not kept in the conversation. Nothing on the page is read, judged or worked
out here: the model reads it.
"""
from __future__ import annotations

from typing import Any

from app.agents.base.project_files import _DOCUMENT, _error, _file_of, _page_number, _zone
from app.agents.core.tool_registry import ToolCall, tool
from app.lib.formula_registry import Param

LOOK = "look_at_page"
#: The key of a tool reply that carries a picture for the model, taken off
#: the reply by the driver loop before anything is written down.
SHOWN = "shown"

SCHEMA = {
    "type": "function",
    "function": {
        "name": LOOK,
        "description": "Look at one page of a project document as an image: a drawing, a "
                       "scanned page, a table the text does not carry. You read it yourself. "
                       "The reply names the document, the page and how many pages it has; the "
                       "page itself follows as an image.",
        "parameters": {"type": "object", "properties": {
            "document_id": _DOCUMENT,
            "page": {"type": "integer", "description": "Which page of the document, from 1."},
            "zone": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                     "description": "[x0, y0, x1, y1] in page points (1/72 inch): the part of "
                                    "the page to look at, larger. The whole page when not given."},
        }, "required": ["document_id"]},
    },
}


def _document(project_id: str, wanted: str) -> dict | None:
    """The document named ``wanted``, looked for where ``fetch_document`` looks:
    the project's own documents, then each corpus a search merges in. No other
    project is looked in."""
    from app.agents.runtime import _fetch_corpora
    from app.core import document_ref, projects

    for owner, _layer in [(project_id, document_ref.OWN), *_fetch_corpora(project_id)]:
        found = document_ref.resolve(projects.list_documents(owner) or [], wanted)
        if found is not None:
            return found
    return None


def caption(held: dict[str, Any]) -> str:
    """The words sent with the picture: which document and page it is."""
    zone = f", the zone {held['zone']}" if held.get("zone") else ""
    return f"{held.get('filename')}, page {held.get('page')}{zone}, as an image."


@tool(LOOK, stores=False, owner="base", display_name="Page view", schema=SCHEMA, kind="search",
      params={
          "document_id": Param(label="document id", kind="text", required=True),
          "page": Param(label="page of the document", kind="text", required=False),
      },
      when_to_use="When the answer needs what a page shows and its text does not carry: a "
                  "drawing, a scanned page, a table or a figure.",
      when_not="For a document's text: the document reader. For a drawing page's texts with "
               "their positions and its checked scale: the drawing sheet read.")
async def handle_look_at_page(call: ToolCall) -> dict:
    """``{document_id, filename, page, pages}`` for one page of a document the
    caller may open, with the page's picture under ``shown`` for the driver loop."""
    from app.agents import driver
    from app.core import bill_derived, document_ref, drawing_vision
    from app.core.offload import off_loop

    if not driver.enabled():
        return _error(LOOK, "a page is shown as an image only on the driver path")
    if not call.project_id:
        return _error(LOOK, "no project in scope")
    wanted = str(call.args.get("document_id") or "").strip()
    if not wanted:
        return _error(LOOK, "provide document_id")
    page = _page_number(call.args.get("page"))
    if page is None:
        return _error(LOOK, "page is a whole number from 1")
    zone = _zone(call.args.get("zone"))
    if isinstance(zone, str):
        return _error(LOOK, zone)
    doc = await off_loop(_document, call.project_id, wanted)
    if doc is None:
        # The document reader's own refusal, with the same places searched.
        from app.agents.runtime import _fetch_corpora

        searched = [(call.project_id, document_ref.OWN), *(await off_loop(_fetch_corpora, call.project_id))]
        return {"name": LOOK, "ok": False, "result": await off_loop(
            document_ref.no_such_document, call.project_id, wanted, searched)}
    filename = str(doc.get("original_name") or "")
    path = await off_loop(_file_of, doc)
    if not path:
        return _error(LOOK, f"the file of {filename} is not held on this platform, only its "
                            "indexed text; it cannot be shown as an image. It can be once the "
                            "file is uploaded")
    try:
        pages = await off_loop(bill_derived._page_count, path)
        if page > pages:
            return _error(LOOK, f"{filename} has {pages} pages; there is no page {page}")
        png = await off_loop(drawing_vision.render_zone_png, path, page, zone)
    except Exception as exc:  # noqa: BLE001 -- reported to the model, never raised into the turn
        return _error(LOOK, f"{filename} could not be shown as an image "
                            f"({type(exc).__name__}); nothing is known about what the page shows")
    held = {"document_id": doc.get("id"), "filename": filename, "page": page, "pages": pages,
            **({"zone": zone} if zone else {})}
    return {"name": LOOK, "ok": True, "result": held, SHOWN: {"png": png}}
