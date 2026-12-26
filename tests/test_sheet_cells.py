"""What of an answer's workbook becomes a number in the Google Sheet."""
from __future__ import annotations

import pytest
from openpyxl import Workbook

from app.lib import boq_units, sheet_cells

# (as printed, the number, the format that prints it the same)
NUMBERS = [
    ("1,234.50", 1234.5, "#,##0.00"), ("250", 250, "0"), ("7.20", 7.2, "0.00"), ("1,310", 1310, "#,##0"),
    ("-45.5", -45.5, "0.0;\"-\"0.0"), ("−1,200", -1200, "#,##0;\"−\"#,##0"),
    ("12.5%", 0.125, "0.0%"), ("5 %", 0.05, "0%"),
    ("AED 1,200.50", 1200.5, "\"AED \"#,##0.00"), ("85.75 SAR", 85.75, "0.00\" SAR\""),
    ("$99.95", 99.95, "\"$\"0.00"), ("SR 9,000", 9000, "\"SR \"#,##0"),
    ("42.5 m", 42.5, "0.0\" m\""), ("1,310 m³", 1310, "#,##0\" m³\""), ("64 m2", 64, "0\" m2\""),
    ("1,200 TRY", 1200, "#,##0\" TRY\""), ("75.50 MAD", 75.5, "0.00\" MAD\""),
    ("٤٢٫٥", 42.5, "0.0"), ("١٬٢٠٠", 1200, "#,##0"),
]
TEXT = ["0012", "4.2.1", "10-12", "10 - 12 m", "3 x 4", "C40/50", "2026-10-02", "1:50", "5 M", "~40", "40 approx",
        "1,23", "12,34.5", "1.2.3", "SAR 5 m", "ريال 9,000", "--5", "", "n/a", "12345678901234567890", "=1+1", "T16@200", "A1"]


@pytest.mark.parametrize("printed,number,shape", NUMBERS)
def test_a_figure_becomes_the_number_it_prints(printed, number, shape):
    value, given = sheet_cells.read_cell(printed)
    assert value == pytest.approx(number) and given == shape


@pytest.mark.parametrize("row,column,name", [(1, 1, "A1"), (12, 28, "AB12")])
def test_a_cell_is_named_as_the_sheet_names_it(row, column, name):
    assert sheet_cells.cell_name(row, column) == name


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


def _lay_out(answers):
    """A plain layout: each line a cell, an answer to a tab, bold marks and any
    line that begins with "Source:" taken out."""
    return [(f"T{n}", f"A{r}", line.replace("*", "")) for n, a in enumerate(answers)
            for r, line in enumerate((x for x in a.split("\n") if not x.startswith("Source:")), start=1)]


def _placed(answers, records, lay_out=_lay_out):
    got = sheet_cells.place(answers, [[{"figure": f} for f in r] for r in records], lay_out)
    assert [e["figure"] for e, *_ in got] == [f for r in records for f in r]
    return [f"{tab}{cell}" for _e, tab, cell in got]


@pytest.mark.parametrize("answer,record,want", [
    # each its own cell, also twice in one line
    ("5 m deep\n5 m wide", ["5 m", "5 m"], ["T0A1", "T0A2"]), ("5 m by 5 m", ["5 m", "5 m"], ["T0A1", "T0A1"]),
    # written apart, so not recorded: its cell is nobody's, and the other keeps its own
    ("**5** m high\n5 m wide", ["5 m"], ["T0A2"]), ("عرض 5 m\nارتفاع **5** m", ["5 m"], ["T0A1"]),
    # a line that is not laid out takes its figure with it and no one else's
    ("Source: the 5 m wall.pdf\n5 m wide\n5 m deep", ["5 m", "5 m", "5 m"], ["", "T0A1", "T0A2"]),
    # words added since: only a figure they repeat is not known
    ("5 m\n7 m\n5 m added", ["5 m", "7 m"], ["", "T0A2"]), ("5 m\n9 m added", ["5 m"], ["T0A1"]),
    # a record that is not of this text
    ("5 m\n7 m", ["7 m", "5 m"], ["", ""]), ("5 m", ["5 m", "7 m"], ["", ""]), ("no figure", ["5 m"], [""])])
def test_each_stored_figure_names_the_cell_it_is_in(answer, record, want):
    assert _placed([answer], [record]) == want


@pytest.mark.parametrize("records,want", [
    ([[], ["3 m"]], ["T1A1"]), ([["3 m"], []], ["T0A1"]), ([["3 m"], ["3 m"]], ["T0A1", "T1A1"])])
def test_two_answers_in_one_workbook_do_not_take_each_others_cells(records, want):
    assert _placed(["3 m", "3 m"], records) == want


@pytest.mark.parametrize("word", ["7 m", "3 m"])
def test_a_tag_that_would_change_the_layout_is_left_out(word):
    """A step that reads the words: a line that ends in ``word`` is dropped."""
    def lay_out(answers):
        return [c for c in _lay_out(answers) if not c[2].endswith(word)]

    answer = "3 m\n7 m\n5 m\n9 m"
    want = {f: f"T0A{n}" for n, f in enumerate(["3 m", "7 m", "5 m", "9 m"], start=1)} | {word: ""}
    assert _placed([answer], [list(want)], lay_out) == list(want.values())


@pytest.mark.parametrize("bad,lines", [(300, 300), (40, 2000)])
def test_a_search_for_tags_that_change_the_layout_ends(monkeypatch, bad, lines):
    """Lines that name a source by words with a figure in them are not laid out."""
    asked = []

    def lay_out(answers):
        asked.append(sum(map(len, answers)))
        return [c for c in _lay_out(answers) if not c[2].endswith("Wall 3 m high")]

    said = ["5 m wide" if n % (lines // bad) else "see Wall 3 m high" for n in range(lines)]
    record = ["3 m" if line.startswith("see") else "5 m" for line in said]
    monkeypatch.setattr(sheet_cells, "_MOST_LAID_OUT", 200_000)
    placed = _placed(["\n".join(said)], [record], lay_out)
    assert sum(asked) < 200_000 + 5 * asked[0]
    # What is named is right: the n-th line that is laid out is the n-th cell.
    shown = iter(range(1, lines + 1))
    right = ["" if line.startswith("see") else f"T0A{next(shown)}" for line in said]
    assert all(got in ("", want) for got, want in zip(placed, right))


@pytest.mark.parametrize("answer", ["5 m " + chr(0xF0000), chr(0xF0001) + " 5 m"])
def test_a_text_that_holds_a_tag_character_of_its_own_names_no_cell(answer):
    assert _placed([answer], [["5 m"]]) == [""]


@pytest.mark.parametrize("cited", [["=HYPERLINK(1)", "Notes.pdf"], ["+1"]])
def test_a_document_name_is_never_a_formula(cited):
    wb = Workbook()
    sheet_cells.add_sources(wb, [({"figure": "=2"}, "", "")], lambda _e: ("=3", "=4"), cited)
    ws = wb[sheet_cells.SOURCES_TAB]
    assert all(c.data_type != "f" for r in ws.iter_rows() for c in r)
    assert [c.value for c in ws["A"][-len(cited):]] == cited


@pytest.mark.parametrize("token,unit", [("m3", True), ("Sqm", True), ("TRY", False), ("", False), ("approx", False)])
def test_what_counts_as_a_unit_is_what_bills_are_measured_in(token, unit):
    assert boq_units.is_unit(token) is unit
