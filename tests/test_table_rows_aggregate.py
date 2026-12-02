"""table_rows aggregate: ids from the read, checked and summed, on workbooks
built here (two sheets, a two-row header, a blank cell, a text cell, a
percent cell), with two inputs per decision."""

from __future__ import annotations

import openpyxl
import pytest

from app.core import projects, row_ids, table_rows

TRACKER = [
    ("Progress", [["Works tracker", "", "", ""], ["Activity", "Qty", "Done", "Note"],
                  ["Footings", "120", "0.45", ""], ["Columns", "80", "", "held"],
                  ["Slab", "TBC", "1", "poured"]]),
    ("Plant", [["Item", "Hours"], ["Crane", "12.5"], ["Pump", "3"]]),
]
LOG = [
    ("Log", [["Site diary", "", ""], ["Date", "Gang", "Men"], ["Mon", "A", "6"],
             ["Tue", "B", "7"], ["Wed", "A", "5"]]),
    ("Done", [["Qty", "Pct"], ["10", "0.5"], ["4", "0.25"], ["8", "x"]]),
]


def _ids(sheets, sheet):
    """The ids the read prints for ``sheet``, in order."""
    return [line.split(" | ")[0] for line in table_rows.read_table(sheets, sheet)["rows"]]


@pytest.mark.parametrize("book,sheet,pick,column,count,total", [
    (TRACKER, 1, [0, 1], "B", 2, 200.0),
    (LOG, 1, [0, 2], "C", 2, 11.0),
    (TRACKER, 2, [0, 1], "B", 2, 15.5),
])
def test_sums_named_rows_of_column(book, sheet, pick, column, count, total):
    ids = _ids(book, sheet)
    out = table_rows.aggregate_table(book, [ids[i] for i in pick], column)
    assert out["status"] == "ok" and out["count"] == count and out["sum"] == total
    assert [r["id"] for r in out["rows"]] == [ids[i] for i in pick]
    assert out["not_summed"] == [] and out["refused"] == []


@pytest.mark.parametrize("book,sheet,column,times,total,summed,skipped", [
    (TRACKER, 1, "B", "C", 54.0, [0], [1, 2]),
    (LOG, 2, "A", "B", 6.0, [0, 1], [2]),
])
def test_times_column_row_by_row_and_non_numbers_not_summed(book, sheet, column, times, total,
                                                            summed, skipped):
    ids = _ids(book, sheet)
    out = table_rows.aggregate_table(book, ids, column, times)
    assert out["sum"] == pytest.approx(total) and out["times_column"] == times
    assert out["count"] == len(ids)
    assert [r["id"] for r in out["rows"]] == [ids[i] for i in summed]
    assert [r["id"] for r in out["not_summed"]] == [ids[i] for i in skipped]
    without = table_rows.aggregate_table(book, ids, column)
    assert without["times_column"] is None and without["sum"] != out["sum"]


@pytest.mark.parametrize("book,sheet,row,cells", [
    (TRACKER, 1, 2, ["TBC"]),
    (LOG, 2, 2, ["8", "x"]),
])
def test_text_cell_listed_never_zero(book, sheet, row, cells):
    rid = _ids(book, sheet)[row]
    out = table_rows.aggregate_table(book, [rid], "B" if book is TRACKER else "A",
                                     None if book is TRACKER else "B")
    assert out["status"] == "ok" and out["count"] == 1 and out["sum"] == 0
    assert out["rows"] == [] and out["not_summed"] == [{"id": rid, "cells": cells}]


@pytest.mark.parametrize("column", ["Z", "AA"])
def test_column_past_the_row_is_not_summed(column):
    rid = _ids(LOG, 1)[0]
    out = table_rows.aggregate_table(LOG, [rid], column)
    assert out["not_summed"] == [{"id": rid, "cells": [""]}] and out["rows"] == []


def _refused(out):
    return [(r["id"], r["reason"]) for r in out["refused"]]


@pytest.mark.parametrize("book,other", [(TRACKER, LOG), (LOG, TRACKER)])
def test_each_bad_id_refused_with_its_reason(book, other):
    good = _ids(book, 1)[0]
    fp = good.split("-")[0]
    foreign = _ids(other, 1)[0]
    header = f"{fp}-1.2"
    gone = f"{fp}-9.3"
    out = table_rows.aggregate_table(book, [good, "abc", foreign, header, gone, good], "C")
    assert out["count"] == 1
    assert _refused(out) == [("abc", "not_an_id"), (foreign, "not_this_copy"),
                             (header, "unknown"), (gone, "unknown")]
    assert out["refused"][1]["error"] == table_rows.NOT_THIS_COPY


@pytest.mark.parametrize("book", [TRACKER, LOG])
def test_no_row_named(book):
    out = table_rows.aggregate_table(book, [], "B")
    assert out["status"] == "error" and out["reason"] == "no_ids"
    out = table_rows.aggregate_table(book, ["abc", "def"], "B")
    assert out["status"] == "error" and out["reason"] == table_rows.NO_ROW_NAMED
    assert out["count"] == 0 and len(out["refused"]) == 2


@pytest.mark.parametrize("column,times", [("b", None), ("1", None), ("", None), (None, None),
                                          ("A1", None), ("B", "c"), ("B", 3), ("É", None)])
def test_not_a_column_letter(column, times):
    out = table_rows.aggregate_table(TRACKER, _ids(TRACKER, 1), column, times)
    assert out["status"] == "error" and out["reason"] == table_rows.NOT_A_COLUMN


@pytest.mark.parametrize("times", ["", None])
def test_blank_times_column_is_no_times_column(times):
    out = table_rows.aggregate_table(LOG, _ids(LOG, 2)[:2], "A", times)
    assert out["sum"] == 14.0 and out["times_column"] is None


@pytest.mark.parametrize("letter,index", [("A", 0), ("Z", 25), ("AA", 26), ("AB", 27), ("BA", 52)])
def test_column_index_inverts_column_letter(letter, index):
    assert table_rows.column_index(letter) == index
    assert table_rows.column_letter(index) == letter


@pytest.mark.parametrize("book,picks,expect", [
    (TRACKER, [(1, 0), (2, 1)], [(1, 3, 2), (2, 2, 1)]),
    (LOG, [(1, 0), (1, 1), (1, 2)], [(1, 3, 0)]),
])
def test_sheets_touched_say_rows_not_named(book, picks, expect):
    ids = [_ids(book, s)[r] for s, r in picks]
    out = table_rows.aggregate_table(book, ids, "B")
    assert [(s["sheet"], s["data_rows"], s["not_named"]) for s in out["sheets"]] == expect


@pytest.mark.parametrize("book", [TRACKER, LOG])
def test_sheet_without_header_boundary_rows_are_all_data(book):
    sheets = [*book, ("Words", [["only"], ["words"]])]
    ids = _ids(sheets, 3)
    out = table_rows.aggregate_table(sheets, ids, "A")
    assert out["count"] == 2 and out["rows"] == [] and len(out["not_summed"]) == 2


def _xlsx(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append([float(c) if table_rows.is_number(c) else (c or None) for c in row])
    wb.save(path)
    return str(path)


@pytest.fixture
def project(monkeypatch, tmp_path):
    docs = [
        {"id": "d-track", "original_name": "t.xlsx", "path": _xlsx(tmp_path / "t.xlsx", TRACKER)},
        {"id": "d-log", "original_name": "l.xlsx", "path": _xlsx(tmp_path / "l.xlsx", LOG)},
        {"id": "d-pdf", "original_name": "s.pdf", "path": str(tmp_path / "t.xlsx")},
    ]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    return "p1"


@pytest.mark.parametrize("doc,sheet,column,times,total", [
    ("d-track", 1, "B", "C", 54.0),
    ("d-log", 2, "A", None, 22.0),
])
def test_project_read_then_aggregate_from_stored_bytes(project, doc, sheet, column, times, total):
    read = table_rows.read_project_table(project, doc, sheet)
    ids = [line.split(" | ")[0] for line in read["rows"]]
    out = table_rows.aggregate_project_table(project, doc, ids, column, times)
    assert out["status"] == "ok" and out["document_id"] == doc
    assert out["sum"] == pytest.approx(total) and out["count"] == len(ids)
    assert row_ids.ROW_ID_RE.fullmatch(ids[0])


@pytest.mark.parametrize("doc,reason", [("d-pdf", table_rows.NOT_A_TABLE),
                                        ("d-none", table_rows.NO_DOCUMENT)])
def test_project_aggregate_states_why_not_read(project, doc, reason):
    out = table_rows.aggregate_project_table(project, doc, ["abc123-1.3"], "B")
    assert out["status"] == "error" and out["reason"] == reason and "sum" not in out


def _one_sheet(rows):
    return [("S", [["Item", "Qty", "Pct"], *rows])]


@pytest.mark.parametrize("rows,column,times,summed,skipped", [
    ([["a", "1e300", "1e300"], ["b", "2", "3"]], "B", "C", [1], [0]),
    ([["a", "-1e200", "1e200"], ["b", "4", "0.5"], ["c", "inf", "1"]], "B", "C", [1], [0, 2]),
])
def test_product_past_float_range_is_not_summed(rows, column, times, summed, skipped):
    sheets = _one_sheet(rows)
    ids = _ids(sheets, 1)
    out = table_rows.aggregate_table(sheets, ids, column, times)
    assert [r["id"] for r in out["rows"]] == [ids[i] for i in summed]
    assert [r["id"] for r in out["not_summed"]] == [ids[i] for i in skipped]


@pytest.mark.parametrize("rows", [
    [["a", "1e308", ""], ["b", "1e308", ""]],
    [["a", "-1.7e308", ""], ["b", "-1e308", ""], ["c", "5", ""]],
])
def test_total_past_float_range_is_refused(rows):
    sheets = _one_sheet(rows)
    out = table_rows.aggregate_table(sheets, _ids(sheets, 1), "B")
    assert out == {"status": "error", "reason": table_rows.SUM_OUT_OF_RANGE, "count": len(rows)}


@pytest.mark.parametrize("cells,total", [(["0.1"] * 10, 1.0), (["0.7", "0.1", "0.2"], 1.0)])
def test_total_is_exactly_rounded(cells, total):
    sheets = _one_sheet([[f"r{i}", c, ""] for i, c in enumerate(cells)])
    assert table_rows.aggregate_table(sheets, _ids(sheets, 1), "B")["sum"] == total
