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


@pytest.mark.parametrize("doc,sheet,header,rows,places", [
    ("d-track", 1, ["row 1 | A: Works tracker", "row 2 | A: Activity | B: Qty | C: Done | D: Note"],
     ["A: Footings | B: 120 | C: 0.45", "A: Columns | B: 80 | D: held", "A: Slab | B: TBC | C: 1 | D: poured"],
     ["1.3", "1.4", "1.5"]),
    ("d-log", 1, ["row 1 | A: Site diary", "row 2 | A: Date | B: Gang | C: Men"],
     ["A: Mon | B: A | C: 6", "A: Tue | B: B | C: 7", "A: Wed | B: A | C: 5"], ["1.3", "1.4", "1.5"]),
    ("d-track", 2, ["row 1 | A: Item | B: Hours"], ["A: Crane | B: 12.5", "A: Pump | B: 3"], ["2.2", "2.3"]),
    ("d-log", 2, [], ["A: only words", "A: more words"], ["2.1", "2.2"]),
])
def test_sheet_rows_verbatim_with_letters(project, doc, sheet, header, rows, places):
    out = table_rows.read_project_table(project, doc, sheet=sheet)
    assert out["header_rows"] == header
    assert out["header_found"] is bool(header)
    split = [line.split(" | ", 1) for line in out["rows"]]
    assert [r[1] for r in split] == rows
    assert [r[0].split("-")[1] for r in split] == places
    assert all(row_ids.ROW_ID_RE.fullmatch(r[0]) for r in split)
    assert out["pages"] == 1 and out["next"] == ""


def _cells(book):
    return [(n, [["" if c is None else str(c) for c in r] for r in rows]) for n, rows in book]


@pytest.mark.parametrize("book,sheet,changed_sheet,row,col,new", [
    (TRACKER, 2, 2, 2, 1, 4),
    (LOG, 1, 1, 4, 2, 8),
    (TRACKER, 2, 1, 2, 1, 99),
    (LOG, 1, 2, 0, 0, "x"),
])
def test_ids_change_when_any_cell_changes(book, sheet, changed_sheet, row, col, new):
    changed = [(n, [list(r) for r in rows]) for n, rows in book]
    changed[changed_sheet - 1][1][row][col] = new
    first = table_rows.read_table(_cells(book), sheet)["rows"][0].split("-")[0]
    assert first == table_rows.read_table(_cells(book), sheet)["rows"][0].split("-")[0]
    assert table_rows.read_table(_cells(changed), sheet)["rows"][0].split("-")[0] != first


@pytest.mark.parametrize("sheet", [1, 2])
def test_two_documents_give_two_fingerprints(project, sheet):
    fps = {table_rows.read_project_table(project, d, sheet=sheet)["rows"][0].split("-")[0]
           for d in ("d-track", "d-log")}
    assert len(fps) == 2


@pytest.mark.parametrize("doc,kwargs,reason", [
    ("missing", {}, table_rows.NO_DOCUMENT),
    ("d-hidden", {}, table_rows.NO_DOCUMENT),
    ("d-pdf", {}, table_rows.NOT_A_TABLE),
    ("d-gone", {}, table_rows.NO_READABLE_BYTES),
    ("d-bad", {}, table_rows.UNREADABLE),
    ("d-track", {"sheet": 3}, table_rows.NO_SUCH_SHEET),
    ("d-log", {"sheet": 0}, table_rows.NO_SUCH_SHEET),
    ("d-log", {"sheet": "1"}, table_rows.NO_SUCH_SHEET),
    ("d-track", {"sheet": 1.0}, table_rows.NO_SUCH_SHEET),
    ("d-track", {"sheet": True}, table_rows.NO_SUCH_SHEET),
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


@pytest.mark.parametrize("name,text,count,heads,rows", [
    ("crew.CSV", "Gang,Men\nA,6\nB,7\n", 3, 1, ["A: A | B: 6", "A: B | B: 7"]),
    ("m.csv", "Week\nNo,Qty\n1,4.5\n", 3, 2, ["A: 1 | B: 4.5"]),
])
def test_csv_reads_as_one_sheet(monkeypatch, tmp_path, name, text, count, heads, rows):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    docs = [{"id": "c1", "original_name": name, "path": str(path)}]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    index = table_rows.read_project_table("p", "c1")
    assert [(s["rows"], s["header_rows"]) for s in index["sheets"]] == [(count, heads)]
    out = table_rows.read_project_table("p", "c1", sheet=1)
    assert [line.split(" | ", 1)[1] for line in out["rows"]] == rows


@pytest.mark.parametrize("rows,width", [
    ([["a", "b", "c"], ["x", "1"]], 3),
    ([["a"], ["x", "1", "", "z"]], 4),
    ([["a", "", ""], ["", ""], ["b"]], 1),
    ([], 0),
])
def test_sheet_index_columns_is_widest_filled_cell(rows, width):
    (entry,) = table_rows.sheet_index([("S", rows)])
    assert entry["columns"] == width
    assert entry["rows"] == sum(1 for r in rows if any(r))


# -- rows in view, then chosen rows read whole by id (covers read_table view/ids) ---
@pytest.mark.parametrize("book,sheet,n_data", [
    (TRACKER, 1, 3),   # Footings, Columns, Slab under a two-row header
    (LOG, 1, 3),       # Mon, Tue, Wed under a two-row header
])
def test_rows_in_view_lists_every_row_then_an_id_reads_one_whole(book, sheet, n_data):
    cells = _cells(book)
    view = table_rows.read_table(cells, sheet, view=True)
    assert view["status"] == "ok"
    lines = view["rows_in_view"]
    assert view["rows_total"] == n_data and len(lines) == n_data
    vids = [ln.split(" | ", 1)[0] for ln in lines]
    assert all(row_ids.ROW_ID_RE.fullmatch(v) for v in vids)
    # A row deep in the sheet (the last one) is seen without paging to it, and
    # its id reads the whole row back; a made-up id is refused, not mismatched.
    chosen = vids[-1]
    whole = table_rows.read_table(cells, sheet, ids=[chosen, "zzzzzz-9.9"])
    assert whole["status"] == "ok"
    assert [ln.split(" | ", 1)[0] for ln in whole["rows"]] == [chosen]
    assert [r["id"] for r in whole["refused"]] == ["zzzzzz-9.9"]
