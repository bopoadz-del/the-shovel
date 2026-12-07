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
from collections.abc import Callable
from typing import Any

from app.core import row_ids
from app.core.document_ref import NO_DOCUMENT

_LOG = logging.getLogger(__name__)

READ_TOOL = "table_rows_read"

NOT_A_TABLE = "document_is_not_a_workbook"
NO_READABLE_BYTES = "document_has_no_readable_bytes"
UNREADABLE = "workbook_is_not_readable"
NO_SUCH_SHEET = "no_such_sheet"
NOT_A_COLUMN = "not_a_column_letter"
NO_ROW_NAMED = "no_id_names_a_row"
SUM_OUT_OF_RANGE = "sum_is_not_a_finite_number"
EMPTY_MATCH = "nothing_to_match"
AGGREGATE_REASON_CODES = (NO_DOCUMENT, NOT_A_TABLE, NO_READABLE_BYTES, UNREADABLE, NO_SUCH_SHEET,
                          NOT_A_COLUMN, EMPTY_MATCH)
REASON_CODES = (*AGGREGATE_REASON_CODES, row_ids.ROW_TOO_LARGE, row_ids.PAGE_TOO_LARGE)
NOT_THIS_COPY = ("this id is not from this workbook as it is stored now (another document, "
                 f"or read before the workbook changed); read the sheet again with {READ_TOOL}")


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


def _footer(kind: str, returned: int, total: int, next_call: str) -> str:
    footer = f"{returned} {kind} returned of {total} {kind} total"
    return footer + (f"; {next_call}" if next_call else "")


def _page_refusal(head: dict[str, Any], exc: row_ids.PageRefusal) -> dict[str, Any]:
    subject = f"row {exc.row}" if exc.row is not None else "page envelope"
    return {**head, "status": "error", "reason": exc.reason,
            "error": f"{subject} cannot fit in one serialized page; no partial row returned"}


def _shorten_line(line: str, length: int, marker: str) -> str:
    return line[:length] + marker


def _shorten_sheet(entry: dict[str, Any], length: int, marker: str) -> dict[str, Any]:
    return {**entry, "name": str(entry["name"])[:length] + marker}


def read_table(sheets: list[tuple[str, list[list[str]]]], sheet: int | None = None,
               page: int = 1, *, head: dict[str, Any] | None = None,
               envelope: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """Without ``sheet``: a size-bounded page of the sheet index. With it:
    that sheet's headers and a size-bounded page of display rows. Oversized
    display text is shortened with an explicit marker, never dropped."""
    head = head or {}
    if sheet is None:
        entries = sheet_index(sheets)

        def index_result(shown: list[dict[str, Any]], number: int, count: int) -> dict[str, Any]:
            next_call = row_ids.next_page(READ_TOOL, number, count, "sheet", None)
            return {**head, "status": "ok", "sheets": shown, "sheets_total": len(entries),
                    "page": number, "pages": count, "next": next_call,
                    "read": f"call {READ_TOOL} with sheet=<number> to read a sheet's rows",
                    "footer": _footer("sheets", len(shown), len(entries), next_call)}

        try:
            shown, page, count = row_ids.page_of(
                entries, page, limit=row_ids.WIRE_PAGE_CHARS,
                envelope=lambda rows, number, total: (envelope or (lambda result: result))(
                    index_result(rows, number, total)),
                truncate=_shorten_sheet, text_length=lambda entry: len(str(entry["name"])))
        except row_ids.PageRefusal as exc:
            return _page_refusal(head, exc)
        return index_result(shown, page, count)
    if not isinstance(sheet, int) or isinstance(sheet, bool) or not 1 <= sheet <= len(sheets):
        return {**head, "status": "error", "reason": NO_SUCH_SHEET, "sheet_count": len(sheets)}
    fp = row_ids.fingerprint([rows for _name, rows in sheets])
    name, rows = sheets[sheet - 1]
    kept = numbered_rows(rows)
    heads = header_count(kept) or 0
    data = [_line(f"{fp}-{sheet}.{n}", cells) for n, cells in kept[heads:]]

    def rows_result(shown: list[str], number: int, count: int) -> dict[str, Any]:
        next_call = row_ids.next_page(READ_TOOL, number, count, "sheet", sheet)
        return {**head, "status": "ok", "sheet": sheet, "name": name,
                "header_rows": [_line(f"row {n}", cells) for n, cells in kept[:heads]],
                "header_found": heads > 0, "rows": shown, "rows_total": len(data),
                "page": number, "pages": count, "next": next_call,
                "footer": _footer("rows", len(shown), len(data), next_call)}

    try:
        lines, page, count = row_ids.page_of(
            data, page, limit=row_ids.WIRE_PAGE_CHARS,
            envelope=lambda shown, number, total: (envelope or (lambda result: result))(
                rows_result(shown, number, total)),
            truncate=_shorten_line)
    except row_ids.PageRefusal as exc:
        return _page_refusal(head, exc)
    return rows_result(lines, page, count)


def locate_rows(sheets: list[tuple[str, list[list[str]]]], sheet: int,
                match: Any, column: Any = None, page: int = 1, *,
                head: dict[str, Any] | None = None,
                envelope: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """The matching display rows, size-bounded and paged like a full sheet.

    The next instruction retains the match and optional column. No match is
    an ok result with a total of zero, never an error."""
    head = head or {}
    if not isinstance(sheet, int) or isinstance(sheet, bool) or not 1 <= sheet <= len(sheets):
        return {**head, "status": "error", "reason": NO_SUCH_SHEET, "sheet_count": len(sheets)}
    needle = str(match if match is not None else "").strip().lower()
    if not needle:
        return {**head, "status": "error", "reason": EMPTY_MATCH,
                "error": "name the text or value the rows must hold"}
    col = column_index(column)
    if column not in (None, "") and col is None:
        return {**head, "status": "error", "reason": NOT_A_COLUMN, "error": "columns are letters "
                "as the read printed them, such as A or AB"}
    fp = row_ids.fingerprint([rows for _name, rows in sheets])
    name, rows = sheets[sheet - 1]
    kept = numbered_rows(rows)
    heads = header_count(kept) or 0

    def holds(cells: list[str]) -> bool:
        if col is not None:
            return col < len(cells) and needle in cells[col].lower()
        return any(needle in cell.lower() for cell in cells)

    hits = [(n, cells) for n, cells in kept[heads:] if holds(cells)]
    lines = [_line(f"{fp}-{sheet}.{n}", cells) for n, cells in hits]
    cap = row_ids.READ_PAGE_LINES

    def match_result(shown: list[str], number: int, count: int) -> dict[str, Any]:
        extra = f"match={needle!r}"
        if col is not None:
            extra += f", match_column={column_letter(col)!r}"
        next_call = row_ids.next_page(READ_TOOL, number, count, "sheet", sheet, extra)
        message = f"{len(lines)} rows match {needle!r}"
        if len(lines) > len(shown):
            message += f"; {len(shown)} shown on page {number} of {count}"
        return {**head, "status": "ok", "sheet": sheet, "name": name, "match": needle,
                "column": None if col is None else column_letter(col),
                "header_rows": [_line(f"row {n}", cells) for n, cells in kept[:heads]],
                "header_found": heads > 0, "rows": shown, "matches_total": len(lines),
                "cap": cap, "truncated": len(lines) > len(shown), "message": message,
                "page": number, "pages": count, "next": next_call,
                "footer": _footer("rows", len(shown), len(lines), next_call)}

    try:
        shown, page, count = row_ids.page_of(
            lines, page, limit=row_ids.WIRE_PAGE_CHARS,
            envelope=lambda rows, number, total: (envelope or (lambda result: result))(
                match_result(rows, number, total)),
            truncate=_shorten_line)
    except row_ids.PageRefusal as exc:
        return _page_refusal(head, exc)
    return match_result(shown, page, count)


def _project_sheets(project_id: str, document_id: str) -> tuple[dict[str, Any], Any]:
    """``(head, sheets)`` of one visible workbook of the project, read from
    its stored bytes; ``sheets`` is ``None`` and ``head`` states the reason
    when it cannot be read."""
    from app.core import bill_aggregate, doc_index, document_ref, projects

    doc = document_ref.find(project_id, document_id)
    if doc is None or doc.get("retrieval_visible") is False:
        return document_ref.no_such_document(project_id, document_id), None
    document_id = doc.get("id")
    head = {"document_id": document_id, "filename": doc.get("original_name")}
    ext = os.path.splitext(str(doc.get("original_name") or ""))[1].lower()
    if ext not in doc_index._SPREADSHEET_EXTS:
        return {**head, "status": "error", "reason": NOT_A_TABLE}, None
    path = projects.materialize_document_path(doc)
    if not path:
        return {**head, "status": "error", "reason": NO_READABLE_BYTES}, None
    import xlrd

    try:
        return head, doc_index._spreadsheet_sheets(path, ext)
    except (*bill_aggregate._unreadable_sheet_errors(), xlrd.XLRDError) as exc:
        _LOG.warning("workbook %s is not readable: %s", document_id, type(exc).__name__)
        return {**head, "status": "error", "reason": UNREADABLE}, None


def read_project_table(project_id: str, document_id: str, sheet: int | None = None,
                       page: int = 1, *,
                       envelope: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """:func:`read_table` over one visible document of the project, read
    from its stored bytes; each reason it cannot be read is stated."""
    head, sheets = _project_sheets(project_id, document_id)
    return head if sheets is None else read_table(sheets, sheet, page, head=head, envelope=envelope)


def locate_project_table(project_id: str, document_id: str, sheet: int,
                         match: Any, column: Any = None, page: int = 1, *,
                         envelope: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
    """:func:`locate_rows` over one visible workbook of the project."""
    head, sheets = _project_sheets(project_id, document_id)
    return head if sheets is None else locate_rows(
        sheets, sheet, match, column, page, head=head, envelope=envelope)


def column_index(letter: Any) -> int | None:
    """Column ``letter`` as the read prints it (A, B, .. AA) from 0;
    ``None`` for anything that is not a column letter."""
    text = str(letter or "").strip()
    if not text.isascii() or not text.isalpha() or not text.isupper():
        return None
    index = 0
    for ch in text:
        index = index * 26 + ord(ch) - 64
    return index - 1


def aggregate_table(sheets: list[tuple[str, list[list[str]]]], ids: list[str], column: Any,
                    times_column: Any = None) -> dict[str, Any]:
    """Count the data rows named by id and sum ``column`` over them, or
    ``column`` x ``times_column`` row by row. A named row whose cell is not
    a number, or whose product is not a finite one, is listed as not
    summed, never taken as zero; a total past the float range is refused.
    An id that is no data row of this copy is refused with its reason. Per
    sheet touched: its data rows and how many of them were not named."""
    col = column_index(column)
    times = column_index(times_column)
    if col is None or (times_column not in (None, "") and times is None):
        return {"status": "error", "reason": NOT_A_COLUMN, "error": "columns are letters "
                "as the read printed them, such as A or AB"}
    words = row_ids.refusals("workbook", "sheet", READ_TOOL)
    if not ids:
        return {"status": "error", "reason": "no_ids", "error": words["no_ids"]}
    fp = row_ids.fingerprint([rows for _name, rows in sheets])
    data = {}
    for number, (_name, rows) in enumerate(sheets, 1):
        kept = numbered_rows(rows)
        data[number] = dict(kept[header_count(kept) or 0:])
    named: dict[str, list[str]] = {}
    refused = []
    for rid in ids:
        m = row_ids.ROW_ID_RE.fullmatch(rid)
        reason = ("not_an_id" if not m else "not_this_copy" if m.group(1) != fp
                  else "unknown" if int(m.group(3)) not in data.get(int(m.group(2)), {}) else "")
        if reason:
            refused.append({"id": rid, "reason": reason, "error": words.get(reason, NOT_THIS_COPY)})
        else:
            named[rid] = data[int(m.group(2))][int(m.group(3))]
    summed, not_summed = [], []
    for rid, cells in named.items():
        pair = [cells[c] if c < len(cells) else "" for c in (col, times) if c is not None]
        value = math.prod(float(v) for v in pair) if all(map(is_number, pair)) else math.nan
        if math.isfinite(value):
            summed.append({"id": rid, "value": value, "cells": pair})
        else:
            not_summed.append({"id": rid, "cells": pair})
    try:
        total = math.fsum(r["value"] for r in summed)
    except OverflowError:
        total = math.inf
    if not math.isfinite(total):
        return {"status": "error", "reason": SUM_OUT_OF_RANGE, "count": len(named)}
    touched = sorted({int(row_ids.ROW_ID_RE.fullmatch(r).group(2)) for r in named})
    return {"status": "ok" if named else "error", **({} if named else {"reason": NO_ROW_NAMED}),
            "column": column_letter(col),
            "times_column": None if times is None else column_letter(times),
            "count": len(named), "sum": total, "rows": summed,
            "not_summed": not_summed, "refused": refused,
            "sheets": [{"sheet": s, "data_rows": len(data[s]),
                        "not_named": sum(1 for r in data[s] if f"{fp}-{s}.{r}" not in named)}
                       for s in touched]}


def aggregate_project_table(project_id: str, document_id: str, ids: list[str], column: Any,
                            times_column: Any = None) -> dict[str, Any]:
    """:func:`aggregate_table` over one visible workbook of the project."""
    head, sheets = _project_sheets(project_id, document_id)
    return head if sheets is None else {**head, **aggregate_table(sheets, ids, column, times_column)}
