"""A priced bill's rows as two tools: the model reads, the model names, code
checks and sums.

``bill_rows_read`` gives a derived bill's sections (one line each), then one
section's rows, each with an id, paged. ``bill_rows_aggregate`` counts and
sums the rows the model names by id. No word the model or the user wrote
selects a row: code checks that every id exists, refuses the ones that do not
(or that come from a copy derived again since), sums the rest and states what
each section it touched holds that was not named (``app.core.bill_aggregate``).
Base package: every hat has both.
"""
from __future__ import annotations

import re

from app.agents.base.tools import bill_rows_statement
from app.agents.core.tool_registry import ToolCall, tool
from app.core.bill_aggregate import REASON_CODES as BILL_REASON_CODES
from app.core.row_ids import echoed
from app.lib.formula_registry import Param

READ = "bill_rows_read"
AGGREGATE = "bill_rows_aggregate"

AGGREGATE_SCHEMA = {
    "type": "function",
    "function": {
        "name": AGGREGATE,
        "description": (
            "Count, and total the quantity and amount of, the bill rows you name by id. "
            "Read the bill first with bill_rows_read and pass the ids of the rows the "
            "question means. It checks every id, sums the rows named and says, for each "
            "section a named row lies in, how many items it holds that you did not name. "
            "Report its count, sums and rows as given; do not add figures yourself."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "row_ids": {"type": "array", "items": {"type": "string"},
                            "description": "Ids of the rows, as bill_rows_read printed them."},
                "measure": {"type": "string", "enum": ["quantity", "amount"],
                            "description": "What to sum first (default quantity); the other "
                                           "measure is totalled too."},
                "document_id": {"type": "string",
                                "description": "The bill document. Optional: each id names its bill."},
                "label": {"type": "string",
                          "description": "Optional: your words for what these rows are, shown "
                                         "beside the figure as you write them; they choose no row."},
            },
            "required": ["row_ids"],
        },
    },
}

READ_SCHEMA = {
    "type": "function",
    "function": {
        "name": READ,
        "description": (
            "Read a priced bill's rows as the derived copy holds them. With text: "
            "every row one of whose own cells contains the text (plain containment, "
            "case-insensitive), over the whole bill or one section, with the same "
            "ids the section read prints; no match is an answer, not an error. "
            "The headings that print the text are named beside the rows with their "
            "section numbers: read such a section to get its rows. "
            "Without text or section: the bill's sections, one line each (number, "
            "pages, items, the kind of its last line -- a collection or repeat line "
            "carries the section's figure on -- and its heading). With section: that "
            "section's heading once, then every row with its id, reference, page, "
            "description, unit, quantity, rate, amount and kind. Paged. Pass the ids "
            "to bill_rows_aggregate to count or total them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "document_id": {"type": "string",
                                "description": "The bill document. Optional when the project has one bill. "
                                               "A bill of the company's Master Corpus is read when named "
                                               "by id or exact file name (layer master_corpus)."},
                "text": {"type": "string",
                         "description": "Words the bill itself prints (a description, a reference), "
                                        "to find the rows that contain them."},
                "section": {"type": "integer", "description": "A section number from the index."},
                "page": {"type": "integer", "description": "The page of the listing, from 1."},
            },
            "required": [],
        },
    },
}

_ID_SPLIT_RE = re.compile(r"[\s,;]+")
_ROW_PAGE_RE = re.compile(r"\| p\.(\d+)")


def _error(name: str, message: str) -> dict:
    return {"name": name, "ok": False, "result": {"status": "error", "error": message}}


def row_ids(value) -> list[str]:
    """The ids the model passed: a list, or one string of ids separated by
    commas, semicolons or spaces (a model may send either)."""
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [t for t in _ID_SPLIT_RE.split(str(value or "")) if t]


def whole(value) -> int | None:
    """A whole number the model passed (an int, or a string of digits);
    ``None`` for anything else -- never a guess."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    text = str(value or "").strip()
    return int(text) if text.isdecimal() and len(text) <= 18 else None


def unused_page(value, given: int | None = None) -> list[str]:
    """What to say when the page passed is not the one the reply gives:
    not a number, or (``given``, the reply's page) outside its pages."""
    if value in (None, ""):
        return []
    page = whole(value)
    if page is None:
        return [f"page must be a whole number, not {str(value)[:40]!r}; page 1 is given"]
    if given is None or page == given:
        return []
    return [f"there is no page {str(page)[:40]}; page {given} is given"]


def read_hits(result: dict) -> list[dict]:
    """The read as passages in the shape every search tool returns
    (``results: [{document_id, filename, section, page, text}]``), so a
    figure the answer quotes from a row is backed like a searched passage."""
    doc = result.get("document_id")
    name = result.get("filename")
    # The layer the bill was opened from labels the passage as its source.
    layer = result.get("layer")
    if result.get("rows") is not None:
        heading = " > ".join(result.get("heading") or [])
        pages = [int(m.group(1)) for r in result["rows"] for m in [_ROW_PAGE_RE.search(r)] if m]
        text = "\n".join([heading, str(result.get("columns") or ""), *result["rows"]])
        return [{"document_id": doc, "filename": name, "layer": layer, "section": heading,
                 "page": pages[0] if pages else None, "text": text}]
    lines = []
    for sec in result.get("sections") or []:
        lead = "  " * int(sec.get("depth") or 0)
        lines.append(f"{lead}section {sec['section']} | {sec['pages']} | {sec['items']} items"
                     f" | {sec['total_lines']} total lines | last line: {sec['last_line']}"
                     f" | {' > '.join(sec.get('heading') or [])}")
    return [{"document_id": doc, "filename": name, "layer": layer, "section": "sections",
             "text": "\n".join(lines)}]


@tool(READ, stores=False, owner="base", display_name="Bill rows read", kind="search", schema=READ_SCHEMA,
      reason_codes=BILL_REASON_CODES, params={
    "document_id": Param(label="document id", kind="text", required=False),
    "text": Param(label="words the bill prints", kind="text", required=False, for_reader=True),
    "section": Param(label="section number", kind="text", required=False),
    "page": Param(label="page of the listing", kind="text", required=False),
}, when_to_use="To find a bill's rows by words it prints, and to see a bill's sections "
               "and a section's rows with their ids, before counting or totalling rows.",
   when_not="To count or total rows: name their ids to the bill row count and total.")
async def handle_bill_rows_read(call: ToolCall) -> dict:
    """A bill's sections, or one section's rows with ids, paged
    (``app.core.bill_aggregate.read_project_bill``)."""
    from app.core import bill_aggregate
    from app.core.offload import off_loop

    if not call.project_id:
        return _error(READ, "no project in scope")
    raw_section = call.args.get("section")
    section = whole(raw_section)
    if raw_section not in (None, "") and section is None:
        return _error(READ, f"section must be a section number from the index, not {echoed(raw_section)!r}")
    text = str(call.args.get("text") or "").strip() or None
    result = await off_loop(
        bill_aggregate.read_project_bill,
        call.project_id,
        document_id=(str(call.args.get("document_id") or "").strip() or None),
        section=section,
        page=whole(call.args.get("page")) or 1,
        text=text,
    )
    unused = unused_page(call.args.get("page"), result.get("page"))
    if unused:
        result = {**result, "not_used": [*result.get("not_used", []), *unused]}
    if result.get("status") == "success":
        result = {**result, "results": read_hits(result)}
    return {"name": READ, "ok": result.get("status") == "success", "result": result}


@tool(AGGREGATE, stores=False, owner="base", display_name="Bill row count and total", kind="computed",
      statement=bill_rows_statement, reason_codes=BILL_REASON_CODES, schema=AGGREGATE_SCHEMA,
      params={
    "row_ids": Param(label="row ids", kind="text", required=True),
    "measure": Param(label="quantity or amount", kind="text", required=False, for_reader=True),
    "document_id": Param(label="document id", kind="text", required=False),
    "label": Param(label="your name for these rows", kind="text", required=False, for_reader=True),
})
async def handle_bill_rows_aggregate(call: ToolCall) -> dict:
    """A deterministic count and sum over the bill rows the model names by
    id (``app.core.bill_aggregate.aggregate_project_bills``)."""
    from app.core import bill_aggregate
    from app.core.offload import off_loop

    if not call.project_id:
        return _error(AGGREGATE, "no project in scope")
    measure = (str(call.args.get("measure") or "") or bill_aggregate.MEASURE_QUANTITY).strip().lower()
    try:
        result = await off_loop(
            bill_aggregate.aggregate_project_bills,
            call.project_id,
            row_ids=row_ids(call.args.get("row_ids")),
            measure=measure,
            document_id=(str(call.args.get("document_id") or "").strip() or None),
        )
    except ValueError as exc:
        return _error(AGGREGATE, str(exc))
    # The model's words for the rows ride beside the result, unread: no row
    # was chosen by them and no check looks at them.
    label = str(call.args.get("label") or "").strip()
    if label:
        result = {**result, "label": label}
    return {"name": AGGREGATE, "ok": result.get("status") == "success", "result": result}
