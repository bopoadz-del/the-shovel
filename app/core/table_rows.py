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
from app.core.document_ref import NO_DOCUMENT

_LOG = logging.getLogger(__name__)

READ_TOOL = "table_rows_read"

NOT_A_TABLE = "document_is_not_a_workbook"
NO_READABLE_BYTES = "document_has_no_readable_bytes"
#: Said with ``NO_READABLE_BYTES``: where the document's content still is.
#: Its text is in the index whether or not its file is on this disk.
NOT_ON_THIS_DISK = ("The file of this document is not on this platform's disk, so its sheets "
                    "cannot be read here as a table. Its text is in the index: read it with "
                    "fetch_document and this document_id, or with a search.")
UNREADABLE = "workbook_is_not_readable"
NO_SUCH_SHEET = "no_such_sheet"
NOT_A_COLUMN = "not_a_column_letter"
NO_ROW_NAMED = "no_id_names_a_row"
SUM_OUT_OF_RANGE = "sum_is_not_a_finite_number"
EMPTY_MATCH = "nothing_to_match"
REASON_CODES = (NO_DOCUMENT, NOT_A_TABLE, NO_READABLE_BYTES, UNREADABLE, NO_SUCH_SHEET,
                NOT_A_COLUMN, EMPTY_MATCH)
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


#: How many of a row's filled cells the rows-in-view shows: enough to tell one
#: row from the next, few enough that every row fits on one line.
_VIEW_CELLS = 3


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
               page: int = 1, head: Any = None, view: bool = False,
               ids: Any = None) -> dict[str, Any]:
    """Without ``sheet``: a page of the sheet index. With it: that sheet's
    header rows, then a page of its rows as ``id | A: cell | ...`` (blank
    cells left out), with what to call for the next page. A header block too
    big to repeat on every page is paged once, ahead of the rows.

    ``view`` (with a sheet): every data row once, compact (``id | first
    cells``), paged, so a row deep in the sheet is seen without paging to it.
    ``ids`` (with a sheet): the full lines of those rows only — a chosen row
    read whole. The ids are the ones this read prints."""
    if sheet is None:
        shown, page, count = row_ids.page_of(sheet_index(sheets), page, head=head)
        more = row_ids.next_page(READ_TOOL, page, count, "sheet", None)
        return {"status": "ok", "sheets": shown, "sheet_count": len(sheets),
                "page": page, "pages": count,
                "next": "; ".join(t for t in (
                    f"call {READ_TOOL} with sheet=<number> to read a sheet's rows", more) if t)}
    if not isinstance(sheet, int) or isinstance(sheet, bool) or not 1 <= sheet <= len(sheets):
        return {"status": "error", "reason": NO_SUCH_SHEET, "sheet_count": len(sheets)}
    fp = row_ids.fingerprint([rows for _name, rows in sheets])
    name, rows = sheets[sheet - 1]
    kept = numbered_rows(rows)
    heads = header_count(kept) or 0
    if ids not in (None, "", []):
        # A chosen row read whole by the id this read prints. An id that is no
        # data row of this sheet copy is listed refused, never taken for another.
        by_num = dict(kept[heads:])
        want = ids if isinstance(ids, list) else [ids]
        picked, refused = [], []
        for rid in want:
            m = row_ids.ROW_ID_RE.fullmatch(str(rid))
            bad = ("not_an_id" if not m else "not_this_copy" if m.group(1) != fp
                   else "wrong_sheet" if int(m.group(2)) != sheet
                   else "unknown" if int(m.group(3)) not in by_num else "")
            if bad:
                refused.append({"id": rid, "reason": bad})
            else:
                picked.append(_line(str(rid), by_num[int(m.group(3))]))
        lines, page, count = row_ids.page_of(picked, page, head=head)
        return {"status": "ok", "sheet": sheet, "name": name, "rows": lines,
                "rows_total": len(picked), "refused": refused, "page": page, "pages": count,
                "next": row_ids.next_page(READ_TOOL, page, count, "sheet", sheet) if count > 1 else ""}
    if view:
        # Every data row once, compact (``id | first few filled cells``), the
        # same way for every row, paged; a row deep in the sheet is seen without
        # paging to it.
        viewed = [" | ".join([f"{fp}-{sheet}.{n}", *[f"{column_letter(c)}: {cell}"
                             for c, cell in enumerate(cells) if cell][:_VIEW_CELLS]])
                  for n, cells in kept[heads:]]
        lines, page, count = row_ids.page_of(viewed, page, head=head)
        more = (f"call {READ_TOOL} again with sheet={sheet}, view=true and page={page + 1} "
                "for more rows") if page < count else ""
        chosen = (f"to read chosen rows whole, call {READ_TOOL} with sheet={sheet} and "
                  "ids=[their ids]; to count or total them, pass those ids to table_rows_aggregate as row_ids")
        return {"status": "ok", "sheet": sheet, "name": name, "rows_in_view": lines,
                "rows_total": len(viewed), "page": page, "pages": count,
                "next": "; ".join(t for t in (chosen, more) if t)}
    data = [_line(f"{fp}-{sheet}.{n}", cells) for n, cells in kept[heads:]]
    header = [_line(f"row {n}", cells) for n, cells in kept[:heads]]
    if _repeats(header):
        lines, page, count = row_ids.page_of(data, page, header, head)
    else:
        lines, page, count = row_ids.page_of(header + data, page, head=head)
        header = [line for line in lines if line.startswith("row ")]
        lines = lines[len(header):]
    return {"status": "ok", "sheet": sheet, "name": name,
            "header_rows": header, "header_found": heads > 0, "rows": lines,
            "rows_total": len(data), "page": page, "pages": count,
            "next": row_ids.next_page(READ_TOOL, page, count, "sheet", sheet)}


def _repeats(header: list[str]) -> bool:
    """Whether a header block leaves at least half a page for the rows."""
    return row_ids.room_beside(header) >= row_ids.room_beside() // 2


def locate_rows(sheets: list[tuple[str, list[list[str]]]], sheet: int,
                match: Any, column: Any = None, page: int = 1,
                head: Any = None) -> dict[str, Any]:
    """The data rows of ``sheet`` whose cells hold ``match`` (case-insensitive
    contains), or only column ``column``'s cell when a letter is given: their
    lines as the read prints them, paged, the header rows (left out when too
    big to repeat), the total number of matches and which of them this page
    shows, so a partial answer is never mistaken for the whole. No match is
    an ok result with a total of zero, never an error."""
    if not isinstance(sheet, int) or isinstance(sheet, bool) or not 1 <= sheet <= len(sheets):
        return {"status": "error", "reason": NO_SUCH_SHEET, "sheet_count": len(sheets)}
    needle = str(match if match is not None else "").strip().lower()
    if not needle:
        return {"status": "error", "reason": EMPTY_MATCH,
                "error": "name the text or value the rows must hold"}
    col = column_index(column)
    if column not in (None, "") and col is None:
        return {"status": "error", "reason": NOT_A_COLUMN, "error": "columns are letters "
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
    total = len(hits)
    header = [_line(f"row {n}", cells) for n, cells in kept[:heads]]
    if not _repeats(header):
        header = []
    found = [_line(f"{fp}-{sheet}.{n}", cells) for n, cells in hits]
    lines, page, count = row_ids.page_of(found, page, header, head)
    message = f"{total} rows match {row_ids.echoed(needle)!r}"
    if count > 1:
        # Where this page starts, by the id its first line opens with.
        ids = [line.split(" | ")[0] for line in found]
        first = ids.index(lines[0].split(" | ")[0]) + 1
        message += f"; matches {first} to {first + len(lines) - 1} are shown"
    kept = "the same match" if col is None else f"the same match, match_column={column_letter(col)}"
    more = (f"call {READ_TOOL} again with sheet={sheet}, {kept} and "
            f"page={page + 1} for the next page") if page < count else ""
    return {"status": "ok", "sheet": sheet, "name": name, "match": row_ids.echoed(needle),
            "column": None if col is None else column_letter(col),
            "header_rows": header, "header_found": heads > 0, "rows": lines,
            "matches_total": total, "cap": row_ids.READ_PAGE_LINES,
            "truncated": len(lines) < total, "page": page, "pages": count,
            "next": more, "message": message}


def _project_sheets(project_id: str, document_id: str) -> tuple[dict[str, Any], Any]:
    """``(head, sheets)`` of one visible workbook named in the project, read
    from its stored bytes; ``sheets`` is ``None`` and ``head`` states the
    reason when it cannot be read. The workbook is looked for in the
    project's own documents, then in its company's Master Corpus
    (:func:`app.core.document_ref.locate`); ``head`` names the layer it
    was read from."""
    from app.core import bill_aggregate, doc_index, document_ref, projects

    doc, _owner, layer = document_ref.locate(project_id, document_id)
    if doc is None or doc.get("retrieval_visible") is False:
        return document_ref.no_such_document(
            project_id, document_id, document_ref.places(project_id)), None
    document_id = doc.get("id")
    head = {"document_id": document_id, "filename": doc.get("original_name"), "layer": layer}
    ext = os.path.splitext(str(doc.get("original_name") or ""))[1].lower()
    if ext not in doc_index._SPREADSHEET_EXTS:
        return {**head, "status": "error", "reason": NOT_A_TABLE}, None
    path = projects.materialize_document_path(doc)
    if not path:
        return {**head, "status": "error", "reason": NO_READABLE_BYTES,
                "message": NOT_ON_THIS_DISK}, None
    import xlrd

    try:
        return head, doc_index._spreadsheet_sheets(path, ext)
    except (*bill_aggregate._unreadable_sheet_errors(), xlrd.XLRDError) as exc:
        _LOG.warning("workbook %s is not readable: %s", document_id, type(exc).__name__)
        return {**head, "status": "error", "reason": UNREADABLE}, None


def read_project_table(project_id: str, document_id: str, sheet: int | None = None,
                       page: int = 1, view: bool = False, ids: Any = None) -> dict[str, Any]:
    """:func:`read_table` over one visible document of the project, read
    from its stored bytes; each reason it cannot be read is stated."""
    head, sheets = _project_sheets(project_id, document_id)
    return head if sheets is None else {**head, **read_table(sheets, sheet, page, head, view, ids)}


def locate_project_table(project_id: str, document_id: str, sheet: int,
                         match: Any, column: Any = None, page: int = 1) -> dict[str, Any]:
    """:func:`locate_rows` over one visible workbook of the project."""
    head, sheets = _project_sheets(project_id, document_id)
    return head if sheets is None else {**head, **locate_rows(sheets, sheet, match, column, page, head)}


def column_index(letter: Any) -> int | None:
    """Column ``letter`` as the read prints it (A, B, .. AA) from 0;
    ``None`` for anything that is not a column letter."""
    text = str(letter or "").strip()
    # Three letters (ZZZ) pass the widest sheet a workbook can hold.
    if len(text) > 3 or not text.isascii() or not text.isalpha() or not text.isupper():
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
