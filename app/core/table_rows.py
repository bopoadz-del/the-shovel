"""Any stored workbook read row by row, so the model can name the rows a
question means and code can total exactly those.

The source is the document's own stored bytes, read by the index's sheet
reader (cells as the sheet states them). Nothing here is keyed on a file,
sheet or column name: a sheet is named by its number, a column by its own
letter, a row by an id from :mod:`app.core.row_ids`.

Header rows are found by structure only: they are the rows above the first
row holding a number. A sheet whose first row holds one, or with no number
at all, has no header boundary and every row is printed as data.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any

from app.core import row_ids

_LOG = logging.getLogger(__name__)

READ_TOOL = "table_rows_read"

NO_DOCUMENT = "no_such_document_in_project"
NOT_A_TABLE = "document_is_not_a_workbook"
NO_READABLE_BYTES = "document_has_no_readable_bytes"
UNREADABLE = "workbook_is_not_readable"
NO_SUCH_SHEET = "no_such_sheet"
REASON_CODES = (NO_DOCUMENT, NOT_A_TABLE, NO_READABLE_BYTES, UNREADABLE, NO_SUCH_SHEET)


def is_number(cell: str) -> bool:
    """A cell is a number when its whole text parses as a finite one."""
    try:
        value = float(cell)
    except (TypeError, ValueError):
        value = math.nan
    return math.isfinite(value)


def column_letter(index: int) -> str:
    """The sheet's own letter for column ``index`` (from 0): A, B, .. Z, AA."""
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(65 + rest) + letters
    return letters


def numbered_rows(rows: list[list[str]]) -> list[tuple[int, list[str]]]:
    """``(sheet row number from 1, cells)`` of every row with a cell filled."""
    return [(n, row) for n, row in enumerate(rows, 1) if any(c for c in row)]


def header_count(rows: list[tuple[int, list[str]]]) -> int | None:
    """How many of ``rows`` come before the first row holding a number;
    ``None`` when that is the first row or no row holds one (no boundary)."""
    first = next((i for i, (_n, cells) in enumerate(rows) if any(map(is_number, cells))), 0)
    return first or None


def _line(label: str, cells: list[str]) -> str:
    filled = [f"{column_letter(c)}: {cell}" for c, cell in enumerate(cells) if cell]
    return " | ".join([label, *filled])


def sheet_index(sheets: list[tuple[str, list[list[str]]]]) -> list[dict[str, Any]]:
    """One entry per sheet: number, the sheet's own name, rows, columns and
    header rows (``None`` when no boundary was found)."""
    out = []
    for number, (name, rows) in enumerate(sheets, 1):
        kept = numbered_rows(rows)
        width = max((max((c + 1 for c, v in enumerate(r) if v), default=0) for _n, r in kept),
                    default=0)
        out.append({"sheet": number, "name": name, "rows": len(kept), "columns": width,
                    "header_rows": header_count(kept)})
    return out


def read_table(sheets: list[tuple[str, list[list[str]]]], sheet: int | None = None,
               page: int = 1) -> dict[str, Any]:
    """Without ``sheet``: the sheet index. With it: that sheet's header rows
    once, then a page of its rows as ``id | A: cell | ...`` (blank cells
    left out), with what to call for the next page."""
    if sheet is None:
        return {"status": "ok", "sheets": sheet_index(sheets),
                "next": f"call {READ_TOOL} with sheet=<number> to read a sheet's rows"}
    if not isinstance(sheet, int) or isinstance(sheet, bool) or not 1 <= sheet <= len(sheets):
        return {"status": "error", "reason": NO_SUCH_SHEET, "sheet_count": len(sheets)}
    fp = row_ids.fingerprint([rows for _name, rows in sheets])
    name, rows = sheets[sheet - 1]
    kept = numbered_rows(rows)
    heads = header_count(kept) or 0
    data = [_line(f"{fp}-{sheet}.{n}", cells) for n, cells in kept[heads:]]
    lines, page, count = row_ids.page_of(data, page)
    return {"status": "ok", "sheet": sheet, "name": name,
            "header_rows": [_line(f"row {n}", cells) for n, cells in kept[:heads]],
            "header_found": heads > 0, "rows": lines, "page": page, "pages": count,
            "next": row_ids.next_page(READ_TOOL, page, count, "sheet", sheet)}


def read_project_table(project_id: str, document_id: str, sheet: int | None = None,
                       page: int = 1) -> dict[str, Any]:
    """:func:`read_table` over one visible document of the project, read
    from its stored bytes; each reason it cannot be read is stated."""
    from app.core import bill_aggregate, doc_index, projects

    doc = next((d for d in projects.list_documents(project_id)
                if d.get("id") == document_id and d.get("retrieval_visible") is not False), None)
    if doc is None:
        return {"status": "error", "reason": NO_DOCUMENT}
    head = {"document_id": document_id, "filename": doc.get("original_name")}
    ext = os.path.splitext(str(doc.get("original_name") or ""))[1].lower()
    if ext not in doc_index._SPREADSHEET_EXTS:
        return {**head, "status": "error", "reason": NOT_A_TABLE}
    path = projects.materialize_document_path(doc)
    if not path:
        return {**head, "status": "error", "reason": NO_READABLE_BYTES}
    import xlrd

    try:
        sheets = doc_index._spreadsheet_sheets(path, ext)
    except (*bill_aggregate._unreadable_sheet_errors(), xlrd.XLRDError) as exc:
        _LOG.warning("workbook %s is not readable: %s", document_id, type(exc).__name__)
        return {**head, "status": "error", "reason": UNREADABLE}
    return {**head, **read_table(sheets, sheet, page)}
