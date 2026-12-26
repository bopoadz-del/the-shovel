"""Any stored workbook's rows as two tools: the model reads and names the
rows, code checks the ids and sums (``app.core.table_rows``). A column is
named by the letter the read printed, a row by its id; no word the model or
the user wrote selects either. Base package: every hat has both.
"""
from __future__ import annotations

from app.agents.base.bill_rows import row_ids, unused_page, whole
from app.agents.core.tool_registry import Statement, ToolCall, tool
from app.core import table_rows
from app.core.row_ids import echoed
from app.lib.formula_registry import Param

READ = table_rows.READ_TOOL
AGGREGATE = "table_rows_aggregate"
_DOC = {"type": "string", "description": (
    "The workbook's document id or exact file name: the project's own documents are "
    "looked in first, then the company's Master Corpus; the result's layer says which.")}

READ_SCHEMA = {"type": "function", "function": {"name": READ, "description": (
    "Read a workbook (.xlsx, .xls, .csv) of the project row by row. Without sheet: its "
    "sheets, one line each (number, name, rows, columns, header rows). With sheet: that "
    "sheet's header rows once, then every row with its id and its cells by column letter, "
    "as stored. Paged. With sheet and match: only the rows whose cells hold that text "
    "(case-insensitive; any column, or only match_column's), with the total number of "
    "matches and the cap on how many are shown, so a partial answer is never mistaken "
    "for the whole; no match is a stated zero, not an error. Pass the ids to "
    "table_rows_aggregate to count or total them."),
    "parameters": {"type": "object", "properties": {
        "document_id": _DOC,
        "sheet": {"type": "integer", "description": "A sheet number from the index."},
        "page": {"type": "integer", "description": "The page of the listing, from 1."},
        "match": {"type": "string", "description": "Optional, with sheet: a text or value "
                  "the rows must hold; returns the matching rows instead of a page."},
        "match_column": {"type": "string", "description": "Optional, with match: a column "
                         "letter as printed, to match only that column's cells."},
        "view": {"type": "boolean", "description": "Optional, with sheet: list every data "
                 "row once, compact (its id and first few non-empty cells), paged, so a row "
                 "deep in the sheet is seen without paging to it."},
        "ids": {"type": "array", "items": {"type": "string"}, "description": "Optional, with "
                "sheet: the ids (as this read prints them) of the rows to read whole."}},
        "required": ["document_id"]}}}

AGGREGATE_SCHEMA = {"type": "function", "function": {"name": AGGREGATE, "description": (
    "Count the workbook rows you name by id and total one column over them, or the "
    "product of two columns row by row (a quantity times its percent complete). Read the "
    "sheet first with table_rows_read. A row whose cell is not a number is listed as not "
    "summed. Report its count, sum and rows as given; do not add figures yourself."),
    "parameters": {"type": "object", "properties": {
        "document_id": _DOC,
        "row_ids": {"type": "array", "items": {"type": "string"},
                    "description": "Ids of the rows, as table_rows_read printed them."},
        "column": {"type": "string", "description": "The column letter to total, as printed."},
        "times_column": {"type": "string",
                         "description": "Optional: a second column letter to multiply by."},
        "label": {"type": "string", "description": "Optional: your words for these rows, "
                  "shown beside the figure as written; they choose no row."}},
        "required": ["document_id", "row_ids", "column"]}}}


def _result(name: str, result: dict) -> dict:
    return {"name": name, "ok": result.get("status") == "ok", "result": result}


def table_rows_statement(result: dict) -> list[Statement]:
    """What a ``table_rows_aggregate`` result states: the count of rows
    named, the sum over those summed (each row with its figure), and per
    sheet touched how many data rows were not named. A failed call is
    stated as not returned, with its reason."""
    body = result.get("result", result) if isinstance(result, dict) else {}
    source = str(body.get("filename") or body.get("document_id") or "")
    if body.get("status") != "ok":
        return [Statement(figure=None, what="", source=source, basis="count",
                          failure=str(body.get("reason") or body.get("error") or ""))]
    label = str(body.get("label") or "")
    what = " x ".join(f"column {c}" for c in (body.get("column"), body.get("times_column")) if c)
    rows = body.get("rows") or []
    out = [Statement(figure=float(body["count"]), what=what, source=source, count=body["count"],
                     basis="count", label=label)]
    if rows:
        out.append(Statement(figure=float(body["sum"]), what=what, source=source, basis="sum",
                             rows=tuple(r["id"] for r in rows), label=label,
                             row_figures=tuple(float(r["value"]) for r in rows)))
    out += [Statement(figure=float(s["not_named"]), count=s["not_named"], source=source,
                      what=f"data rows of sheet {s['sheet']} not named (of {s['data_rows']})")
            for s in body.get("sheets") or [] if s.get("not_named")]
    return out


_PARAMS = {"document_id": Param(label="document id", kind="text", required=True)}


@tool(READ, stores=False, owner="base", display_name="Table rows read", kind="search", schema=READ_SCHEMA,
      reason_codes=table_rows.REASON_CODES, params={
    **_PARAMS, "sheet": Param(label="sheet number", kind="text", required=False),
    "page": Param(label="page of the listing", kind="text", required=False),
    "match": Param(label="text the rows must hold", kind="text", required=False, for_reader=True),
    "match_column": Param(label="column letter to match in", kind="text", required=False),
    "view": Param(label="list the rows in view", kind="boolean", required=False),
    "ids": Param(label="row ids to read whole", kind="list", required=False),
}, when_to_use="To see a workbook's sheets, and a sheet's rows with their ids, before "
               "counting or totalling rows. To reach the rows that hold a given text or "
               "value on a large sheet, pass it as match instead of paging.",
   when_not="To count or total rows: name their ids to the table row count and total.")
async def handle_table_rows_read(call: ToolCall) -> dict:
    """A workbook's sheets, or one sheet's rows with ids, paged."""
    from app.core.offload import off_loop

    raw = call.args.get("sheet")
    sheet = whole(raw)
    if not call.project_id or (raw not in (None, "") and sheet is None):
        return _result(READ, {"status": "error", "error": "no project in scope"
                              if not call.project_id else f"sheet must be a number, not {echoed(raw)!r}"})
    match = call.args.get("match")
    if match is not None and sheet is None:
        return _result(READ, {"status": "error", "reason": table_rows.NO_SUCH_SHEET,
                              "error": "match needs a sheet number from the index"})
    if match is not None:
        result = await off_loop(table_rows.locate_project_table, call.project_id,
                                str(call.args.get("document_id") or "").strip(), sheet,
                                match, call.args.get("match_column"),
                                whole(call.args.get("page")) or 1)
    else:
        view = str(call.args.get("view") or "").strip().lower() in ("true", "1", "yes", "on")
        ids = call.args.get("ids")
        if isinstance(ids, str):
            ids = [t.strip() for t in ids.split(",") if t.strip()] if "," in ids else [ids.strip()]
        result = await off_loop(table_rows.read_project_table, call.project_id,
                                str(call.args.get("document_id") or "").strip(), sheet,
                                whole(call.args.get("page")) or 1, view, ids)
    unused = unused_page(call.args.get("page"), result.get("page"))
    if match is None and call.args.get("match_column") not in (None, ""):
        unused.append("match_column is read only together with match")
    if unused:
        result = {**result, "not_used": unused}
    if result.get("status") == "ok":
        # The read as a passage in the shape every search tool returns, so a
        # figure quoted from a row is backed like a searched one.
        lines = [*(result.get("header_rows") or []), *(result.get("rows") or []),
                 *(result.get("rows_in_view") or [])]
        lines = lines or [f"sheet {s['sheet']} | {s['name']} | {s['rows']} rows | "
                          f"{s['columns']} columns | header rows: {s['header_rows'] or 'none found'}"
                          for s in result.get("sheets") or []]
        result = {**result, "results": [{
            "document_id": result.get("document_id"), "filename": result.get("filename"),
            "layer": result.get("layer"),
            "section": result.get("name") or "sheets", "text": "\n".join(lines)}]}
    return _result(READ, result)


@tool(AGGREGATE, stores=False, owner="base", display_name="Table row count and total", kind="computed",
      statement=table_rows_statement, reason_codes=table_rows.REASON_CODES,
      schema=AGGREGATE_SCHEMA, params={
    **_PARAMS, "row_ids": Param(label="row ids", kind="text", required=True),
    "column": Param(label="column letter", kind="text", required=True),
    "times_column": Param(label="second column letter", kind="text", required=False),
    "label": Param(label="your name for these rows", kind="text", required=False, for_reader=True),
})
async def handle_table_rows_aggregate(call: ToolCall) -> dict:
    """A deterministic count and sum over the workbook rows named by id."""
    from app.core.offload import off_loop

    if not call.project_id:
        return _result(AGGREGATE, {"status": "error", "error": "no project in scope"})
    result = await off_loop(table_rows.aggregate_project_table, call.project_id,
                            str(call.args.get("document_id") or "").strip(),
                            row_ids(call.args.get("row_ids")), call.args.get("column"),
                            call.args.get("times_column"))
    # The model's words ride beside the result, unread: they chose no row.
    label = str(call.args.get("label") or "").strip()
    return _result(AGGREGATE, {**result, "label": label} if label else result)
