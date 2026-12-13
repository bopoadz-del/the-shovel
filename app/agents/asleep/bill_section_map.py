"""A priced bill's section index as a tool: the model asks which sections a
bill has and decides itself which one ``bill_rows_read`` reads next.

The index is the one ``bill_rows_read`` uses: ``bill_aggregate.sections``
over the rows of the bill's derived copy
(``bill_aggregate.project_bill_sections``), so a section number here is the
``section`` that tool takes. Per section it returns the number, the heading
path and the row count, and no row text. A bill with no derived copy, or one
that cannot be read, says so by its reason code; the indexed chunks are never
read instead. Base package: every hat has it.
"""
from __future__ import annotations

from app.agents.core.tool_registry import ToolCall, tool
from app.lib.formula_registry import Param

NAME = "bill_section_map"

SCHEMA = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": "The sections of a priced bill as its derived copy holds them, the same "
                       "index bill_rows_read uses: per section its number, its heading path and "
                       "its row count, in the bill's order. No row text: read a section's rows "
                       "with bill_rows_read and that section number. A bill with no derived "
                       "copy returns a reason, not an empty list.",
        "parameters": {
            "type": "object",
            "properties": {
                "document_id": {"type": "string",
                                "description": "The document, by the id a search or the "
                                               "document list returned."},
            },
            "required": ["document_id"],
        },
    },
}


def _error(message: str) -> dict:
    return {"name": NAME, "ok": False, "result": {"status": "error", "error": message}}


@tool(NAME, owner="base", display_name="Bill section map", schema=SCHEMA, kind="search", params={
    "document_id": Param(label="document id", kind="text", required=True),
}, when_to_use="Before reading a multi-section bill, to see which sections it has and how "
               "many rows each holds.",
   when_not="To count or total rows: that is the bill row count and total.")
async def handle_bill_section_map(call: ToolCall) -> dict:
    """``{status, bills: [{document_id, filename, derived_from, sections:
    [{section, path, rows}], sections_total}]}`` for the bill named, read
    only inside the caller's project; else ``{status: error, reason}``."""
    from app.core.bill_aggregate import project_bill_sections
    from app.core.offload import off_loop

    if not call.project_id:
        return _error("no project in scope")
    doc_id = str(call.args.get("document_id") or "").strip()
    if not doc_id:
        return _error("provide document_id")
    result = await off_loop(project_bill_sections, call.project_id, doc_id)
    return {"name": NAME, "ok": result.get("status") == "ok", "result": result}
