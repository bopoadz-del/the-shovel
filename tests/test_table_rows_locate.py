"""table_rows locate: rows found by content, on workbooks built here (two
books, two sheets each, a two-row header, a repeated word in two columns),
through locate_rows, locate_project_table and the tool handler, with two
inputs per decision and a negative for every rule."""

from __future__ import annotations

import asyncio

import openpyxl
import pytest

from app.agents.base import table_rows as tool
from app.agents.core.tool_registry import ToolCall
from app.core import projects, row_ids, table_rows

TRACKER = [
    ("Progress", [["Works tracker", "", "", ""], ["Activity", "Qty", "Done", "Note"],
                  ["Footings", "120", "0.45", ""], ["Columns", "80", "", "held"],
                  ["Slab", "TBC", "1", "held over"]]),
    ("Plant", [["Item", "Hours"], ["Crane", "12.5"], ["Pump", "3"]]),
]
LOG = [
    ("Log", [["Site diary", "", ""], ["Date", "Gang", "Men"], ["Mon", "A", "6"],
             ["Tue", "B", "7"], ["Wed", "A", "5"]]),
    ("Done", [["Qty", "Pct"], ["10", "0.5"], ["4", "0.25"], ["8", "x"]]),
]


def _cells(book):
    return [(n, [list(r) for r in rows]) for n, rows in book]


@pytest.mark.parametrize("book,sheet,match,rows,total", [
    (TRACKER, 1, "held", ["A: Columns | B: 80 | D: held", "A: Slab | B: TBC | C: 1 | D: held over"], 2),
    (TRACKER, 1, "HELD", ["A: Columns | B: 80 | D: held", "A: Slab | B: TBC | C: 1 | D: held over"], 2),
    (TRACKER, 2, "pump", ["A: Pump | B: 3"], 1),
    (LOG, 1, "a", ["A: Mon | B: A | C: 6", "A: Wed | B: A | C: 5"], 2),
    (LOG, 2, "0.5", ["A: 10 | B: 0.5"], 1),
])
def test_locate_hits_case_insensitive(book, sheet, match, rows, total):
    out = table_rows.locate_rows(_cells(book), sheet, match)
    assert out["status"] == "ok" and out["matches_total"] == total
    assert [line.split(" | ", 1)[1] for line in out["rows"]] == rows
    assert all(row_ids.ROW_ID_RE.fullmatch(line.split(" | ")[0]) for line in out["rows"])
    assert out["truncated"] is False and out["cap"] == row_ids.READ_PAGE_LINES
    assert out["message"] == f"{total} rows match {match.lower()!r}"
    assert out["header_rows"] and out["header_found"]


@pytest.mark.parametrize("book,sheet,match,column,rows,total", [
    (TRACKER, 1, "held", "A", [], 0),
    (TRACKER, 1, "held", "D", ["A: Columns | B: 80 | D: held", "A: Slab | B: TBC | C: 1 | D: held over"], 2),
    (LOG, 1, "a", "B", ["A: Mon | B: A | C: 6", "A: Wed | B: A | C: 5"], 2),
    (LOG, 1, "a", "C", [], 0),
    (TRACKER, 2, "3", "B", ["A: Pump | B: 3"], 1),
])
def test_match_scoped_to_one_column(book, sheet, match, column, rows, total):
    out = table_rows.locate_rows(_cells(book), sheet, match, column)
    assert out["status"] == "ok" and out["matches_total"] == total
    assert out["column"] == column
    assert [line.split(" | ", 1)[1] for line in out["rows"]] == rows


@pytest.mark.parametrize("book,sheet,match,kwargs", [
    (TRACKER, 1, "granite", {}),
    (LOG, 2, "0.99", {}),
    (TRACKER, 2, "12.5", {"column": "A"}),
])
def test_no_match_is_an_ok_zero_never_an_error(book, sheet, match, kwargs):
    out = table_rows.locate_rows(_cells(book), sheet, match, **kwargs)
    assert out["status"] == "ok" and out["matches_total"] == 0
    assert out["rows"] == [] and out["truncated"] is False
    assert out["message"] == f"0 rows match {match.lower()!r}"


@pytest.mark.parametrize("extra,total", [(1, row_ids.READ_PAGE_LINES + 1), (7, row_ids.READ_PAGE_LINES + 7)])
def test_cap_and_total_stated_when_matches_overflow(extra, total):
    sheets = [("S", [["Item", "Qty"]] + [[f"bolt {i}", str(i)] for i in range(total)])]
    out = table_rows.locate_rows(sheets, 1, "bolt")
    assert out["matches_total"] == total and out["truncated"] is True
    assert out["cap"] == row_ids.READ_PAGE_LINES
    assert len(out["rows"]) == row_ids.READ_PAGE_LINES
    assert str(row_ids.READ_PAGE_LINES) in out["message"] and str(total) in out["message"]


@pytest.mark.parametrize("match", ["", "   ", None])
def test_empty_match_is_a_named_refusal(match):
    out = table_rows.locate_rows(_cells(TRACKER), 1, match)
    assert out["status"] == "error" and out["reason"] == table_rows.EMPTY_MATCH
    assert "rows" not in out


@pytest.mark.parametrize("sheet", [0, 3, "1", None, True])
def test_locate_refuses_a_sheet_that_is_not_one(sheet):
    out = table_rows.locate_rows(_cells(TRACKER), sheet, "held")
    assert out["status"] == "error" and out["reason"] == table_rows.NO_SUCH_SHEET


@pytest.mark.parametrize("column", ["1", "a", "A1", "*"])
def test_locate_refuses_a_column_that_is_not_a_letter(column):
    out = table_rows.locate_rows(_cells(TRACKER), 1, "held", column)
    assert out["status"] == "error" and out["reason"] == table_rows.NOT_A_COLUMN


def _book(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)


@pytest.fixture
def project(monkeypatch, tmp_path):
    _book(tmp_path / "t.xlsx", TRACKER)
    _book(tmp_path / "l.xlsx", LOG)
    docs = [
        {"id": "d-track", "original_name": "tracker.xlsx", "path": str(tmp_path / "t.xlsx")},
        {"id": "d-log", "original_name": "log.xlsx", "path": str(tmp_path / "l.xlsx")},
        {"id": "d-hidden", "original_name": "h.xlsx", "path": str(tmp_path / "t.xlsx"),
         "retrieval_visible": False},
    ]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    return "p1"


@pytest.mark.parametrize("doc,sheet,match,total", [
    ("d-track", 1, "held", 2),
    ("d-log", 1, "tue", 1),
])
def test_locate_project_table_reads_stored_bytes(project, doc, sheet, match, total):
    out = table_rows.locate_project_table(project, doc, sheet, match)
    assert out["status"] == "ok" and out["matches_total"] == total
    assert out["filename"] and out["document_id"] == doc


@pytest.mark.parametrize("doc,reason", [("missing", table_rows.NO_DOCUMENT),
                                        ("d-hidden", table_rows.NO_DOCUMENT)])
def test_locate_project_table_states_why_it_cannot_read(project, doc, reason):
    out = table_rows.locate_project_table(project, doc, 1, "held")
    assert out["status"] == "error" and out["reason"] == reason


def _call(project_id, **args):
    return ToolCall(agent=None, name=tool.READ, args=args, project_id=project_id)


@pytest.mark.parametrize("doc,sheet,match,total", [
    ("d-track", 1, "held", 2),
    ("d-log", 2, "0.25", 1),
])
def test_handler_routes_match_to_locate(project, doc, sheet, match, total):
    out = asyncio.run(tool.handle_table_rows_read(_call(project, document_id=doc,
                                                        sheet=sheet, match=match)))
    body = out["result"]
    assert out["ok"] and body["matches_total"] == total and body["cap"] == row_ids.READ_PAGE_LINES
    assert body["results"][0]["text"].count("\n") >= total  # headers + matched rows as a passage


@pytest.mark.parametrize("doc,sheet,pages,rows", [("d-track", 1, 1, 3), ("d-log", 1, 1, 3)])
def test_handler_without_match_still_pages(project, doc, sheet, pages, rows):
    out = asyncio.run(tool.handle_table_rows_read(_call(project, document_id=doc, sheet=sheet)))
    body = out["result"]
    assert out["ok"] and body["pages"] == pages and len(body["rows"]) == rows
    assert "matches_total" not in body


@pytest.mark.parametrize("args", [{"match": "held"}, {"match": "held", "sheet": None}])
def test_handler_match_without_a_sheet_is_refused(project, args):
    out = asyncio.run(tool.handle_table_rows_read(_call(project, document_id="d-track", **args)))
    assert out["ok"] is False and out["result"]["reason"] == table_rows.NO_SUCH_SHEET
    assert "match needs a sheet number" in out["result"]["error"]


# --- a match that found no row: the rows each of its words is on -------------

@pytest.mark.parametrize("book,sheet,match,column,words", [
    (TRACKER, 1, "columns held over", None, {"columns": 1, "held": 2, "over": 1}),
    (LOG, 1, "tue gang a", None, {"tue": 1, "gang": 0}),
    (TRACKER, 1, "columns held", "D", {"columns": 0, "held": 2}),     # only the named column is read
])
def test_no_match_of_several_words_states_the_rows_each_word_is_on(book, sheet, match, column, words):
    out = table_rows.locate_rows(_cells(book), sheet, match, column)
    assert out["status"] == "ok" and out["matches_total"] == 0 and out["rows"] == []
    assert out["rows_holding_each_word"] == words
    assert out["message"].startswith(f"0 rows match {match!r}; rows holding each word alone: ")
    assert all(f"{w} {n}" in out["message"] for w, n in words.items())


@pytest.mark.parametrize("book,sheet,match", [(TRACKER, 1, "granite"), (TRACKER, 1, "held over")])
def test_one_word_or_a_match_carries_no_lead(book, sheet, match):
    assert "rows_holding_each_word" not in table_rows.locate_rows(_cells(book), sheet, match)
