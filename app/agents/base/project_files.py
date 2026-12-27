"""Two of a project's own files read as facts, each as a tool the model calls:
a Primavera programme (.xer) and a drawing (.dxf, .pdf). A .dwg is not read:
the reply is the drawing block's own reason and what to export instead.

Both tools name one document of the caller's project (by the id a search or
the document list returned, or its exact stored name), open that document's
own file and give back what the file holds: the programme's activities with
their logic, dates and float; the drawing's lines and closed shapes with
their lengths and areas by layer. Nothing is judged and nothing is filled
in. A long list comes a page at a time, with the page count stated.

The reading itself is the existing blocks' (``primavera_parser``,
``drawing_qto``), unchanged. One thing those blocks add is left out here: a
volume the drawing reader makes from an area and a height it assumes. A
volume needs a height the drawing or the user gives, and a calculator makes
it from that.
"""
from __future__ import annotations

from typing import Any

from app.agents.core.tool_registry import ToolCall, tool
from app.core import drawing_sheet
from app.core.cad_formats import dwg_not_supported, is_dwg
from app.core.drawing_sheet import MM_PER_UNIT
from app.lib.formula_registry import Param

PROGRAMME = "programme_file_read"
DRAWING = "drawing_measures_read"
SHEET = "drawing_sheet_read"
#: Rows of a list returned in one reply; the reply says how many pages there are.
PAGE_ROWS = 40

_DOCUMENT = {"type": "string",
             "description": "The document: one the project holds or one the user attached to "
                            "this message, by the id given for it (a search, the document list or "
                            "the attached-documents note) or its file name."}
_PAGE = {"type": "integer",
         "description": "Which page of the list, from 1. The reply states how many pages there are."}

PROGRAMME_SCHEMA = {
    "type": "function",
    "function": {
        "name": PROGRAMME,
        "description": "Reads a Primavera programme file (.xer) of this project: the project's "
                       "dates, the count of activities, milestones and work-breakdown nodes, and "
                       "each activity with its code, name, dates, durations, float, calendar "
                       "and the activities it follows (with the link's type and lag), a page at "
                       "a time. Days are counted on each activity's own calendar. A date or a "
                       "float the file does not state is empty: not known, never zero. The first "
                       "page also gives the critical path worked from the file's links.",
        "parameters": {"type": "object",
                       "properties": {"document_id": _DOCUMENT, "page": _PAGE},
                       "required": ["document_id"]},
    },
}

DRAWING_SCHEMA = {
    "type": "function",
    "function": {
        "name": DRAWING,
        "description": "Reads the geometry of a drawing file of this project, a .dxf or a "
                       ".pdf. From a .dxf: the unit the drawing declares, its layers, and each "
                       "line and closed shape with its layer, length in metres and area in "
                       "square metres, with the totals by layer. From a .pdf: the vector shapes "
                       "on each page, sized in page points (1/72 inch), not metres; the "
                       "drawing's scale is not applied, so a .pdf size is not a site measure. "
                       "A page at a time. A .dwg is not read: the reply says so and to export "
                       "a .dxf or a .pdf. It gives lengths and areas only; a volume needs a "
                       "thickness or height from the drawing's notes or the user, through a "
                       "calculator.",
        "parameters": {"type": "object",
                       "properties": {"document_id": _DOCUMENT, "page": _PAGE},
                       "required": ["document_id"]},
    },
}


def _error(name: str, message: str) -> dict:
    return {"name": name, "ok": False, "result": {"status": "error", "error": message}}


def _page_number(value: Any) -> int | None:
    """The page asked for: 1 when none is given, ``None`` when the value is
    not a whole number from 1."""
    if value in (None, ""):
        return 1
    text = str(value).strip()
    if not text.isdigit():
        return None
    number = int(text)
    return number if number >= 1 else None


def _paged(rows: list, page: int) -> tuple[list, int]:
    pages = max(1, -(-len(rows) // PAGE_ROWS))
    return rows[(page - 1) * PAGE_ROWS: page * PAGE_ROWS], pages


def _find(project_id: str, wanted: str) -> dict | None:
    """The document named ``wanted``: among the caller's project's own
    documents first, then among the shared general documents every project
    reads (the same projects a search merges in). Another user's project is
    never looked in."""
    from app.core import document_ref
    from app.core.rag import retriever

    found = document_ref.find(project_id, wanted)
    if found is not None:
        return found
    for shared in sorted(retriever._general_knowledge_project_ids()):
        if shared != project_id:
            found = document_ref.find(shared, wanted)
            if found is not None:
                return found
    return None


def _file_of(doc: dict) -> str:
    """A readable path on this disk for the document's own file
    (``projects.local_document_path``): its stored file, the copy kept from
    an earlier fetch, then the same file uploaded under another document of
    the project. A document ingested from its source keeps no stored file, so
    its ``file_path`` alone names nothing on this disk; the source itself is
    not asked. A stored file that is there but empty is still given, so its
    reader says what is wrong with it. Empty when this disk does not hold
    the file."""
    import os

    from app.core import projects

    found = projects.local_document_path(doc)
    if found:
        return found
    stored = str(doc.get("file_path") or "")
    return stored if stored and os.path.exists(stored) else ""


async def _read(call: ToolCall, name: str, block: str, kinds: tuple[str, ...],
                params: dict | None = None) -> dict:
    """The named document's file through ``block`` (with ``params``):
    ``{"doc", "page", "out"}`` on a read, or the tool's error reply under ``"reply"``."""
    from app.core import document_ref
    from app.core.offload import off_loop

    if not call.project_id:
        return {"reply": _error(name, "no project in scope")}
    wanted = str(call.args.get("document_id") or "").strip()
    if not wanted:
        return {"reply": _error(name, "provide document_id")}
    page = _page_number(call.args.get("page"))
    if page is None:
        return {"reply": _error(name, "page is a whole number from 1")}
    doc = await off_loop(_find, call.project_id, wanted)
    if doc is None:
        return {"reply": {"name": name, "ok": False, "result": await off_loop(
            document_ref.no_such_document, call.project_id, wanted)}}
    filename = str(doc.get("original_name") or "")
    if is_dwg(filename):
        # The drawing block's own refusal, word for word: what the platform
        # does not read and what the user can export instead.
        refusal = {key: value for key, value in dwg_not_supported().items()
                   if key != "client_error_status"}
        return {"reply": {"name": name, "ok": False,
                          "result": {**refusal, "error": f"{filename}: {refusal['error']}"}}}
    if not filename.lower().endswith(kinds):
        return {"reply": _error(
            name, f"{filename or wanted} is not a {' / '.join(kinds)} file; this tool reads only "
                  "those. The document list shows each document's name.")}
    path = await off_loop(_file_of, doc)
    if not path:
        return {"reply": _error(name, f"the file of {filename} is not held on this platform, "
                                      "only its indexed text; it cannot be read as a file. "
                                      "It can be once the file is uploaded")}
    try:
        from app.dependencies import get_block_instance

        out = await get_block_instance(block).process({"file_path": path}, dict(params or {}))
    except Exception as exc:  # noqa: BLE001 -- reported to the model, never raised into the turn
        return {"reply": _error(name, f"the file reader failed on {filename} "
                                      f"({type(exc).__name__}); nothing is known about its content")}
    if not isinstance(out, dict) or out.get("status") != "success":
        reason = (out or {}).get("error") if isinstance(out, dict) else None
        return {"reply": _error(name, f"{filename} could not be read: {reason or 'no reason given'}")}
    return {"doc": {"document_id": doc.get("id"), "filename": filename}, "page": page, "out": out,
            "path": path}


@tool(PROGRAMME, stores=False, owner="base", display_name="Programme file read",
      schema=PROGRAMME_SCHEMA, kind="search", params={
          "document_id": Param(label="document id", kind="text", required=True),
          "page": Param(label="page of the list", kind="text", required=False),
      }, when_to_use="When the answer needs what a Primavera programme file holds: its "
                     "activities, dates, durations, float or logic.",
      when_not="To list the work of the coming weeks or to spread labour over time: those are "
               "the look-ahead and the resource histogram.")
async def handle_programme_file_read(call: ToolCall) -> dict:
    """``{document_id, filename, project, counts, activities, page, pages}``
    for one .xer document of the caller's project."""
    got = await _read(call, PROGRAMME, "primavera_parser", (".xer",))
    if "reply" in got:
        return got["reply"]
    out, page = got["out"], got["page"]
    data = out.get("schedule_data") if isinstance(out.get("schedule_data"), dict) else {}
    activities = [a for a in out.get("activities") or [] if isinstance(a, dict)]
    rows, pages = _paged(activities, page)
    if page > pages:
        return _error(PROGRAMME, f"page {page} is past the last page ({pages})")
    result = {
        **got["doc"],
        "project": data.get("project") or {},
        "counts": {key: data.get(key) for key in (
            "activity_count", "wbs_count", "milestone_count", "resource_definition_count")
            if data.get(key) is not None},
        "project_start": data.get("project_start"),
        "project_finish": data.get("project_finish"),
        "milestones": out.get("milestones") or [],
        "activities": rows, "page": page, "pages": pages,
    }
    if any(a.get("hours_per_day") is None for a in activities):
        result["working_day"] = ("some activities are on a calendar that states no hours a day; "
                                 "their days are counted at 8 hours, which the file does not say")
    network = out.get("cpm") if isinstance(out.get("cpm"), dict) else {}
    if page == 1 and network.get("critical_path_activity_ids") and any(a.get("predecessors") for a in activities):
        result["worked_from_the_links"] = {
            "critical_path": network["critical_path_activity_ids"],
            "duration_days": network.get("total_duration_days")}
    return {"name": PROGRAMME, "ok": True, "result": result}


def _by_layer(lines: list, shapes: list) -> list:
    """The drawing's own totals per layer: how many lines and their length,
    how many closed shapes and their area. Sums of the entities read, in the
    order the layers first appear."""
    layers: dict[str, dict] = {}

    def row(entity: dict) -> dict:
        return layers.setdefault(str(entity.get("layer") or ""), {
            "layer": str(entity.get("layer") or ""), "lines": 0, "length_m": 0.0,
            "closed_shapes": 0, "area_m2": 0.0})

    for line in lines:
        if isinstance(line.get("length_m"), (int, float)):
            entry = row(line)
            entry["lines"] += 1
            entry["length_m"] += line["length_m"]
    for shape in shapes:
        if isinstance(shape.get("area_m2"), (int, float)):
            entry = row(shape)
            entry["closed_shapes"] += 1
            entry["area_m2"] += shape["area_m2"]
    return [{**entry, "length_m": round(entry["length_m"], 3), "area_m2": round(entry["area_m2"], 3)}
            for entry in layers.values()]


#: What the drawing reader says about its own reading, passed on as it is.
_READING_FACTS = ("source_format", "drawing_units", "to_metres_factor", "entity_count",
                  "total_length_m", "total_area_m2", "entities_skipped", "hatches_skipped",
                  "pages_inspected", "pages_not_read", "pages_geometry_skipped", "rooms_count", "net_room_area_m2",
                  "measurements_count", "areas_count")


@tool(DRAWING, stores=False, owner="base", display_name="Drawing measures read",
      schema=DRAWING_SCHEMA, kind="search", params={
          "document_id": Param(label="document id", kind="text", required=True),
          "page": Param(label="page of the list", kind="text", required=False),
      }, when_to_use="When the answer needs a length or an area measured from a .dxf drawing "
                     "file itself, by layer, or the shapes a .pdf drawing holds in page points.",
      when_not="For what a drawing's notes, title block or schedule say in words: search or "
               "fetch the document. For a volume: a calculator, with the thickness given.")
async def handle_drawing_measures_read(call: ToolCall) -> dict:
    """``{document_id, filename, reading, layers, lines, closed_shapes, rooms,
    page, pages}`` for one drawing document of the caller's project."""
    got = await _read(call, DRAWING, "drawing_qto", (".dxf", ".pdf"))
    if "reply" in got:
        return got["reply"]
    out, page = got["out"], got["page"]
    lines = [m for m in out.get("measurements") or [] if isinstance(m, dict)]
    shapes = [a for a in out.get("areas") or [] if isinstance(a, dict)]
    rooms = [r for r in out.get("rooms") or [] if isinstance(r, dict)]
    line_rows, line_pages = _paged(lines, page)
    shape_rows, shape_pages = _paged(shapes, page)
    room_rows, room_pages = _paged(rooms, page)
    pages = max(line_pages, shape_pages, room_pages)
    if page > pages:
        return _error(DRAWING, f"page {page} is past the last page ({pages})")
    result = {
        **got["doc"],
        "reading": {key: out[key] for key in _READING_FACTS if out.get(key) is not None},
        "layers": _by_layer(lines, shapes),
        "lines": line_rows, "closed_shapes": shape_rows,
        **({"rooms": room_rows} if rooms else {}),
        "page": page, "pages": pages,
    }
    return {"name": DRAWING, "ok": True, "result": result}


SHEET_SCHEMA = {
    "type": "function",
    "function": {
        "name": SHEET,
        "description": "Reads one page of a .pdf drawing of this project as facts: every text "
                       "on the page with where it sits (page points, 1/72 inch), the closed "
                       "shapes with their position and size in points, whether the page has a "
                       "text layer at all (a scanned sheet has none), and the scale the sheet "
                       "prints checked against its own dimension strings: confirmed when every "
                       "dimension agrees with the edge it sits on within the stated tolerance, "
                       "else unconfirmed, with the figures. The unit of the dimension strings "
                       "is an input; without it the scale is not checked and the reply says "
                       "so. A zone of the page (or the whole page) is also read as an image by the "
                       "platform's own model, and every number that read "
                       "returns is marked confirmed (the page's text layer holds it), "
                       "unconfirmed, or unread. No area or figure is worked out here.",
        "parameters": {"type": "object", "properties": {
            "document_id": _DOCUMENT,
            "sheet_page": {"type": "integer", "description": "Which page of the PDF, from 1."},
            "dimension_unit": {"type": "string", "enum": sorted(MM_PER_UNIT),
                               "description": "The unit the sheet's dimension strings are "
                                              "written in, as the sheet's notes state it."},
            "zone": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                     "description": "[x0, y0, x1, y1] in page points: the part of the page to "
                                    "read as an image. The whole page when not given."},
            "vision": {"type": "boolean", "description": "false: the text layer and the shapes "
                                                         "only, no image read."},
            "page": _PAGE},
            "required": ["document_id"]},
    },
}


def _zone(value: Any) -> list[float] | None | str:
    """The zone asked for: ``None`` when none is given, the four numbers, or
    the reason it cannot be used."""
    if value in (None, "", []):
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return "zone is four numbers [x0, y0, x1, y1] in page points"
    try:
        x0, y0, x1, y1 = (float(v) for v in value)
    except (TypeError, ValueError):
        return "zone is four numbers [x0, y0, x1, y1] in page points"
    if x1 <= x0 or y1 <= y0:
        return "zone's x1 and y1 are greater than its x0 and y0"
    return [x0, y0, x1, y1]


# Offered to the model on the owner's word, 26 Dec 2026; its teaching line is in the base pack.
@tool(SHEET, stores=False, owner="base", display_name="Drawing sheet read",
      schema=SHEET_SCHEMA, kind="search", params={
          "document_id": Param(label="document id", kind="text", required=True),
          "sheet_page": Param(label="page of the PDF", kind="text", required=False),
          "dimension_unit": Param(label="unit of the dimension strings", kind="text",
                                  required=False),
      }, when_to_use="When the answer needs what one page of a .pdf drawing shows: its texts, "
                     "dimensions and labels with where they sit, whether its stated scale agrees "
                     "with its dimensions, its closed shapes' areas in square metres once that "
                     "scale is confirmed, or what a scanned sheet shows when read as an image.",
      when_not="For lengths and areas by layer from a .dxf: the drawing measures read. For a "
               "volume: a calculator, with the area and the thickness given.")
async def handle_drawing_sheet_read(call: ToolCall) -> dict:
    """``{document_id, filename, sheet_page, page_size_pt, has_text_layer,
    texts, closed_shapes, scale, areas_m2, vision, page, pages}`` for one page of a .pdf
    drawing of the caller's project."""
    from app.core import drawing_vision
    from app.core.offload import off_loop

    zone = _zone(call.args.get("zone"))
    if isinstance(zone, str):
        return _error(SHEET, zone)
    sheet_page = _page_number(call.args.get("sheet_page"))
    if sheet_page is None:
        return _error(SHEET, "sheet_page is a whole number from 1")
    got = await _read(call, SHEET, "drawing_qto", (".pdf",), {"shape_positions": True})
    if "reply" in got:
        return got["reply"]
    out, page = got["out"], got["page"]
    if sheet_page > int(out.get("pages_inspected") or 0):
        return _error(SHEET, f"sheet_page {sheet_page} is past the last page read "
                             f"({out.get('pages_inspected')})")
    layer = await off_loop(drawing_sheet.text_layer, got["path"], sheet_page)
    texts = layer["texts"]
    shapes = [a for a in out.get("areas") or [] if isinstance(a, dict) and a.get("page") == sheet_page]
    if call.args.get("vision", True) is False:
        vision = {"read": False, "reason": "not asked for"}
    else:
        png = await off_loop(drawing_vision.render_zone_png, got["path"], sheet_page, zone)
        vision = await off_loop(drawing_vision.read_zone, png, drawing_sheet.in_zone(texts, zone),
                                drawing_vision.provider_ask(drawing_vision.vision_model()))
    scale = drawing_sheet.scale_check(shapes, texts, call.args.get("dimension_unit"))
    text_rows, text_pages = _paged(texts, page)
    shape_rows, shape_pages = _paged(shapes, page)
    pages = max(text_pages, shape_pages)
    if page > pages:
        return _error(SHEET, f"page {page} is past the last page ({pages})")
    result = {
        **got["doc"], "sheet_page": sheet_page, "page_size_pt": layer["page_size_pt"],
        "has_text_layer": bool(texts), "texts": text_rows, "closed_shapes": shape_rows,
        "scale": scale, "areas_m2": drawing_sheet.areas_m2(shapes, scale),
        "vision": {**vision, **({"zone": zone} if zone else {})},
        "page": page, "pages": pages,
    }
    return {"name": SHEET, "ok": True, "result": result}
