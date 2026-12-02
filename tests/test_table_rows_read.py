"""table_rows read: run on workbooks built here (two sheets, a two-row
header, a blank cell, a text cell, a percent cell) through the stored-bytes
path, and on its parts with two inputs per decision."""

from __future__ import annotations

import openpyxl
import pytest

from app.core import projects, row_ids, table_rows


def _book(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return str(path)


TRACKER = [
    ("Progress", [
        ["Works tracker", None, None, None],
        ["Activity", "Qty", "Done", "Note"],
        ["Footings", 120, 0.45, None],
        ["Columns", 80, None, "held"],
        ["Slab", "TBC", 1, "poured"],
    ]),
    ("Plant", [
        ["Item", "Hours"],
        ["Crane", 12.5],
        ["Pump", 3],
    ]),
]
LOG = [
    ("Log", [
        ["Site diary"],
        ["Date", "Gang", "Men"],
        ["Mon", "A", 6],
        ["Tue", "B", 7],
        ["Wed", "A", 5],
    ]),
    ("Notes", [["only words"], ["more words"]]),
]


@pytest.fixture
def project(monkeypatch, tmp_path):
    docs = [
        {"id": "d-track", "original_name": "tracker.xlsx", "path": _book(tmp_path / "t.xlsx", TRACKER)},
        {"id": "d-log", "original_name": "log.xlsx", "path": _book(tmp_path / "l.xlsx", LOG)},
        {"id": "d-pdf", "original_name": "spec.pdf", "path": str(tmp_path / "t.xlsx")},
        {"id": "d-gone", "original_name": "x.xlsx", "path": None},
        {"id": "d-bad", "original_name": "bad.xlsx", "path": str(tmp_path / "bad.xlsx")},
        {"id": "d-hidden", "original_name": "h.xlsx", "path": str(tmp_path / "t.xlsx"),
         "retrieval_visible": False},
    ]
    (tmp_path / "bad.xlsx").write_bytes(b"not a zip")
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    return "p1"


@pytest.mark.parametrize("doc,expect", [
    ("d-track", [("Progress", 5, 4, 2), ("Plant", 3, 2, 1)]),
    ("d-log", [("Log", 5, 3, 2), ("Notes", 2, 1, None)]),
])
def test_index_lists_sheets_with_header_boundary(project, doc, expect):
    out = table_rows.read_project_table(project, doc)
    assert out["status"] == "ok"
    got = [(s["name"], s["rows"], s["columns"], s["header_rows"]) for s in out["sheets"]]
    assert got == expect
    assert [s["sheet"] for s in out["sheets"]] == [1, 2]


def test_tracker_sheet_rows_verbatim_with_letters(project):
    out = table_rows.read_project_table(project, "d-track", sheet=1)
    assert out["header_rows"] == ["row 1 | A: Works tracker", "row 2 | A: Activity | B: Qty | C: Done | D: Note"]
    assert out["header_found"] is True
    rows = [line.split(" | ", 1) for line in out["rows"]]
    assert [r[1] for r in rows] == ["A: Footings | B: 120 | C: 0.45",
                                    "A: Columns | B: 80 | D: held",
                                    "A: Slab | B: TBC | C: 1 | D: poured"]
    ids = [r[0] for r in rows]
    assert [i.split("-")[1] for i in ids] == ["1.3", "1.4", "1.5"]
    assert all(row_ids.ROW_ID_RE.fullmatch(i) for i in ids)
    assert out["pages"] == 1 and out["next"] == ""


def test_log_sheet_and_sheet_without_boundary(project):
    log = table_rows.read_project_table(project, "d-log", sheet=1)
    assert [line.split(" | ", 1)[1] for line in log["rows"]] == [
        "A: Mon | B: A | C: 6", "A: Tue | B: B | C: 7", "A: Wed | B: A | C: 5"]
    notes = table_rows.read_project_table(project, "d-log", sheet=2)
    assert notes["header_found"] is False and notes["header_rows"] == []
    assert [line.split(" | ", 1)[1] for line in notes["rows"]] == ["A: only words", "A: more words"]


def test_ids_change_when_any_cell_changes(project, tmp_path):
    first = table_rows.read_project_table(project, "d-track", sheet=2)["rows"][0].split(" | ")[0]
    again = table_rows.read_project_table(project, "d-track", sheet=2)["rows"][0].split(" | ")[0]
    other = table_rows.read_project_table(project, "d-log", sheet=1)["rows"][0].split(" | ")[0]
    assert first == again
    assert first.split("-")[0] != other.split("-")[0]

    def cells(book):
        return [(n, [["" if c is None else str(c) for c in r] for r in rows]) for n, rows in book]

    changed = [TRACKER[0], ("Plant", [["Item", "Hours"], ["Crane", 12.5], ["Pump", 4]])]
    before = table_rows.read_table(cells(TRACKER), 2)["rows"][0].split("-")[0]
    assert before == table_rows.read_table(cells(TRACKER), 2)["rows"][0].split("-")[0]
    assert table_rows.read_table(cells(changed), 2)["rows"][0].split("-")[0] != before


@pytest.mark.parametrize("doc,kwargs,reason", [
    ("missing", {}, table_rows.NO_DOCUMENT),
    ("d-hidden", {}, table_rows.NO_DOCUMENT),
    ("d-pdf", {}, table_rows.NOT_A_TABLE),
    ("d-gone", {}, table_rows.NO_READABLE_BYTES),
    ("d-bad", {}, table_rows.UNREADABLE),
    ("d-track", {"sheet": 3}, table_rows.NO_SUCH_SHEET),
    ("d-log", {"sheet": 0}, table_rows.NO_SUCH_SHEET),
])
def test_each_reason_it_cannot_read(project, doc, kwargs, reason):
    out = table_rows.read_project_table(project, doc, **kwargs)
    assert out["status"] == "error" and out["reason"] == reason
    assert "rows" not in out


@pytest.mark.parametrize("rows,heads", [
    ([["a", "b"], ["x", "1"]], 1),
    ([["t"], ["a", "b"], ["x", "1"]], 2),
    ([["1", "a"], ["2", "b"]], None),
    ([["a"], ["b"]], None),
    ([], None),
    ([["a", "2026"], ["x", "1"]], None),
    ([["a", "b"], ["", "TBC"], ["", "2026"], ["x", "1", "5"]], 2),
])
def test_header_boundary_by_structure(rows, heads):
    assert table_rows.header_count(table_rows.numbered_rows(rows)) == heads


@pytest.mark.parametrize("cell,num", [
    ("12", True), ("0.45", True), ("-3e2", True), ("", False), ("TBC", False),
    ("1,200", False), ("nan", False), ("inf", False), ("2026-01-01", False),
])
def test_is_number(cell, num):
    assert table_rows.is_number(cell) is num


@pytest.mark.parametrize("index,letter", [(0, "A"), (1, "B"), (25, "Z"), (26, "AA"), (27, "AB"), (701, "ZZ"), (702, "AAA")])
def test_column_letter(index, letter):
    assert table_rows.column_letter(index) == letter


@pytest.mark.parametrize("n,pages", [(row_ids.READ_PAGE_LINES, 1), (row_ids.READ_PAGE_LINES + 1, 2)])
def test_paging_and_next(n, pages):
    sheets = [("S", [["Item", "Qty"]] + [[f"r{i}", str(i)] for i in range(n)])]
    first = table_rows.read_table(sheets, 1)
    assert first["pages"] == pages and len(first["rows"]) == min(n, row_ids.READ_PAGE_LINES)
    if pages == 1:
        assert first["next"] == ""
    else:
        assert first["next"] == "call table_rows_read again with sheet=1, page=2 for the next page"
        last = table_rows.read_table(sheets, 1, page=2)
        assert last["rows"][0].split(" | ", 1)[1] == f"A: r{n - 1} | B: {n - 1}"
        assert last["header_rows"] == first["header_rows"] == ["row 1 | A: Item | B: Qty"]


def test_csv_reads_as_one_sheet(monkeypatch, tmp_path):
    path = tmp_path / "c.csv"
    path.write_text("Gang,Men\nA,6\nB,7\n", encoding="utf-8")
    docs = [{"id": "c1", "original_name": "crew.CSV", "path": str(path)}]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    index = table_rows.read_project_table("p", "c1")
    assert [(s["rows"], s["header_rows"]) for s in index["sheets"]] == [(3, 1)]
    out = table_rows.read_project_table("p", "c1", sheet=1)
    assert [line.split(" | ", 1)[1] for line in out["rows"]] == ["A: A | B: 6", "A: B | B: 7"]
