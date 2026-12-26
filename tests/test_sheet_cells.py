"""What of an answer's workbook becomes a number in the Google Sheet."""
from __future__ import annotations

import pytest
from openpyxl import Workbook

from app.lib import sheet_cells

# (as printed, the number, the format that prints it the same)
NUMBERS = [
    ("1,234.50", 1234.5, "#,##0.00"), ("250", 250, "0"), ("7.20", 7.2, "0.00"), ("1,310", 1310, "#,##0"),
    ("-45.5", -45.5, "0.0;\"-\"0.0"), ("−1,200", -1200, "#,##0;\"−\"#,##0"),
    ("12.5%", 0.125, "0.0%"), ("5 %", 0.05, "0%"),
    ("AED 1,200.50", 1200.5, "\"AED \"#,##0.00"), ("85.75 SAR", 85.75, "0.00\" SAR\""),
    ("$99.95", 99.95, "\"$\"0.00"), ("SR 9,000", 9000, "\"SR \"#,##0"),
    ("42.5 m", 42.5, "0.0\" m\""), ("1,310 m³", 1310, "#,##0\" m³\""), ("64 m2", 64, "0\" m2\""),
    ("٤٢٫٥", 42.5, "0.0"), ("١٬٢٠٠", 1200, "#,##0"),
]
TEXT = ["0012", "4.2.1", "10-12", "10 - 12 m", "3 x 4", "C40/50", "2026-10-02", "1:50", "5 M", "~40", "40 approx",
        "1,23", "12,34.5", "1.2.3", "SAR 5 m", "ريال 9,000", "--5", "", "n/a", "12345678901234567890", "=1+1", "T16@200", "A1"]


@pytest.mark.parametrize("printed,number,shape", NUMBERS)
def test_a_figure_becomes_the_number_it_prints(printed, number, shape):
    value, given = sheet_cells.read_cell(printed)
    assert value == pytest.approx(number) and given == shape


@pytest.mark.parametrize("printed", TEXT)
def test_what_is_not_surely_a_figure_stays_text(printed):
    assert sheet_cells.read_cell(printed) is None


@pytest.mark.parametrize("not_text", [None, 5, 2.5, True])
def test_a_cell_that_is_no_text_is_left_alone(not_text):
    assert sheet_cells.read_cell(not_text) is None


def _sheet(*rows):
    ws = Workbook().active
    for row in rows:
        ws.append(row)
    return ws


@pytest.mark.parametrize("rows,column,stayed", [
    ([["Item", "Qty"], ["4.2", "10"], ["4.2.1", "20"]], ["4.2", "4.2.1"], 2),
    ([["Code", "Qty"], ["12", "10"], ["0012", "20"]], ["12", "0012"], 2),
    ([["Length", "Qty"], ["4.2", "10"], ["4.25", "20"]], [4.2, 4.25], 0)])
def test_a_column_that_holds_a_reference_holds_references(rows, column, stayed):
    ws = _sheet(*rows)
    assert sheet_cells.set_numbers(ws) == stayed
    assert [c.value for c in ws["A"][1:]] == column and [c.value for c in ws["B"][1:]] == [10, 20]


@pytest.mark.parametrize("head", ["2026", "10"])
def test_the_heading_row_is_never_a_number(head):
    ws = _sheet([head], ["5"])
    assert sheet_cells.set_numbers(ws) == 0 and (ws["A1"].value, ws["A2"].value) == (head, 5)


@pytest.mark.parametrize("words,right", [
    ("طول الخندق m", True), ("אורך התעלה", True), ("Trench length طول", False), ("Length", False), ("42.5", False)])
def test_a_tab_opens_the_way_its_letters_run(words, right):
    ws = _sheet([words])
    sheet_cells.set_direction(ws)
    assert bool(ws.sheet_view.rightToLeft) is right


@pytest.mark.parametrize("figures,places,want", [
    # one figure printed twice and stored twice: each its own cell, in order
    (["5 m", "5 m"], [("Table 1", "A2", ["5 m"]), ("Table 1", "B3", ["5 m"])], [("Table 1", "A2"), ("Table 1", "B3")]),
    # stored more often than printed, all of one source: the last cell is named again
    (["7 m", "7 m"], [("Message", "A4", ["7 m"])], [("Message", "A4"), ("Message", "A4")]),
    # stored and not printed in the text: no cell is made up
    (["9 m", "7 m"], [("Message", "A4", ["7 m"])], [("", ""), ("Message", "A4")])])
def test_each_stored_figure_names_the_cell_it_is_in(figures, places, want):
    wb = Workbook()
    sheet_cells.add_sources(wb, [([{"figure": f} for f in figures], places)], lambda e: ("s " + e["figure"], ""), [])
    ws = wb[sheet_cells.SOURCES_TAB]
    rows = [tuple(v or "" for v in r) for r in ws.iter_rows(min_row=2, max_col=4, values_only=True)]
    assert rows == [(*w, f, "s " + f) for w, f in zip(want, figures)]


@pytest.mark.parametrize("said,cells,want", [
    # stored three times and printed twice, by two sources: which is which is not known
    ("ABB", ["A4", "A5"], ["", "", ""]), ("AB", ["A4"], ["", ""]),
    # printed more often than stored
    ("AB", ["A4", "A5", "A6"], ["", ""]),
    # as often as printed, or all of one source: known
    ("AB", ["A4", "A5"], ["A4", "A5"]), ("AAA", ["A4", "A5"], ["A4", "A5", "A5"]), ("A", ["A4", "A5"], ["A4"])])
def test_a_cell_is_left_empty_when_its_source_is_not_surely_known(said, cells, want):
    wb = Workbook()
    figures = [{"figure": "3 m", "by": s} for s in said]
    sheet_cells.add_sources(wb, [(figures, [("Message", c, ["3 m"]) for c in cells])], lambda e: (e["by"], ""), [])
    rows = list(wb[sheet_cells.SOURCES_TAB].iter_rows(min_row=2, max_col=4, values_only=True))
    assert [(r[1] or "", r[3]) for r in rows] == list(zip(want, said))


def test_two_answers_in_one_workbook_do_not_take_each_others_cells():
    wb = Workbook()
    parts = [([], [("Message", "A5", ["3 m"])]), ([{"figure": "3 m"}], [("Message", "A7", ["3 m"])])]
    for order in (parts, parts[::-1]):
        sheet_cells.add_sources(wb, order, lambda _e: ("s", ""), [])
        ws = wb[sheet_cells.SOURCES_TAB]
        assert [c.value for c in ws[2]][:3] == ["Message", "A7", "3 m"] and ws.max_row == 2
        wb.remove(ws)


@pytest.mark.parametrize("cited", [["=HYPERLINK(1)", "Notes.pdf"], ["+1"]])
def test_a_document_name_is_never_a_formula(cited):
    wb = Workbook()
    sheet_cells.add_sources(wb, [([{"figure": "=2"}], [])], lambda _e: ("=3", "=4"), cited)
    ws = wb[sheet_cells.SOURCES_TAB]
    assert all(c.data_type != "f" for r in ws.iter_rows() for c in r)
    assert [c.value for c in ws["A"][-len(cited):]] == cited
