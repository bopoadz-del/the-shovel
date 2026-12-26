"""Words from a document, a user or an answer are written into a workbook as
words. A description or an activity name that starts with "=" is not a formula:
the spreadsheet that opens the file runs nothing, and a reader that asks for
values still finds the words. The formulas the platform builds stay live.
Synthetic names.
"""
from __future__ import annotations

import io

import openpyxl
import pytest

from app.core import bill_table_geometry as geometry
from app.lib import boq_excel, pm_excel
from app.lib.excel_templates import header_row, write_histogram_block
from app.lib.pm_computations import compute_cpm, write_schedule_excel
from app.lib.xlsx_cell_text import append_text, as_text, write_formula
from app.routers import exports
from app.schemas.cpm import Activity, CPMInput, Dependency

# Text a bill, a programme or an answer can carry, that a spreadsheet would run.
RISKY = ["=SUM(E6:E7)", "=HYPERLINK(\"http://example.invalid\",\"open\")", "=1+1", "#REF!"]


def _saved(wb):
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf


def _cells(source, data_only=False):
    """{(sheet, coordinate): (value, data type)} of a saved workbook."""
    if isinstance(source, io.BytesIO):
        source.seek(0)
    wb = openpyxl.load_workbook(source, data_only=data_only)
    return {(ws.title, c.coordinate): (c.value, c.data_type)
            for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value is not None}


def _where(cells, text):
    return [key for key, (value, _kind) in cells.items() if value == text]


def _is_words_everywhere(source, text):
    """``text`` is in the file, as text in every cell that holds it, and a
    reader that asks for values finds it in the same cells."""
    asked_formulas, asked_values = _cells(source), _cells(source, data_only=True)
    held = _where(asked_formulas, text)
    assert held, f"{text!r} is not in the workbook"
    assert {asked_formulas[key][1] for key in held} == {"s"}
    assert _where(asked_values, text) == held
    return held


# --- the two helpers ---------------------------------------------------------

@pytest.mark.parametrize("text", RISKY)
def test_one_cell_of_text_is_text_and_a_number_is_a_number(text):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert as_text(ws["A1"], text) is ws["A1"]
    as_text(ws["A2"], 12.5)
    as_text(ws["A3"], None)
    write_formula(ws["A4"], "=A2*2")  # the platform's own formula
    cells = _cells(_saved(wb))
    assert cells[("Sheet", "A1")] == (text, "s")
    assert cells[("Sheet", "A2")] == (12.5, "n")
    assert ("Sheet", "A3") not in cells
    assert cells[("Sheet", "A4")] == ("=A2*2", "f")


@pytest.mark.parametrize("text", RISKY)
@pytest.mark.parametrize("before", [[], ["=A1"], [None, None]])
def test_a_row_of_text_is_text_and_the_row_above_is_left_alone(text, before):
    wb = openpyxl.Workbook()
    ws = wb.active
    if before:
        ws.append(before)
        if before == ["=A1"]:
            write_formula(ws["A1"], "=A1")
    append_text(ws, [])            # a row that holds nothing
    append_text(ws, (v for v in [text, 7, None, "plain"]))
    at = ws.max_row
    assert [(c.value, c.data_type) for c in ws[at]] == [(text, "s"), (7, "n"), (None, "n"), ("plain", "s")]
    if before == ["=A1"]:
        assert (ws["A1"].value, ws["A1"].data_type) == ("=A1", "f")


# --- a priced bill -----------------------------------------------------------

def _bill(text):
    meta = {"title": text, "project": text, "location": text, "currency": "USD", "date": text}
    categories = [
        {"name": text, "items": [
            {"item_no": text, "description": text, "unit": text, "qty": 4, "rate": 25,
             "rate_source": text, "n": 3},
            {"item_no": "A2", "description": "Blinding concrete", "unit": "m3", "qty": 10, "rate": 30}]},
        {"name": "Drainage", "items": [
            {"item_no": "B1", "description": "Pipe bedding", "unit": "m", "qty": 2, "rate": 50}]},
    ]
    return boq_excel.generate_cost_boq(meta, categories)


@pytest.mark.parametrize("text", RISKY)
def test_a_bills_words_are_text_and_its_total_still_adds_up(text):
    saved = _saved(_bill(text))
    held = _is_words_everywhere(saved, text)
    # The item number, description, unit and rate basis of the row, its
    # category heading, the summary and chart labels, and the cover.
    assert {sheet for sheet, _ in held} == {"Cover", "BOQ_Detail", "BOQ_Summary", "Cost_Charts"}
    assert len([k for k in held if k[0] == "BOQ_Detail"]) == 5
    cells = _cells(saved)
    assert cells[("BOQ_Detail", "G7")] == ("=E7*F7", "f")           # the amount stays live
    assert cells[("BOQ_Detail", "B9")] == (f"Subtotal - {text}", "s")
    saved.seek(0)
    assert boq_excel.evaluate_workbook_total(saved) == 4 * 25 + 10 * 30 + 2 * 50


# --- every schedule writer ---------------------------------------------------

def _network(text):
    return [
        {"id": "A", "wbs": text, "name": text, "duration": 5, "predecessors": [], "manpower": 4,
         "manhours": 160, "cost": 1000, "order_basis": text},
        {"id": "B", "wbs": "2", "name": "Excavate", "duration": 3, "predecessors": ["A"], "manpower": 2,
         "manhours": 48, "cost": 500},
    ]


@pytest.mark.parametrize("text", RISKY)
def test_a_cost_loaded_programmes_words_are_text_and_its_sums_stay_live(text):
    meta = {"project": "Synthetic Quay", "currency": "USD",
            "target_milestones": [{"name": text, "target_date": text}]}
    saved = _saved(pm_excel.generate_cost_loaded_schedule(meta, _network(text)))
    held = _is_words_everywhere(saved, text)
    assert {"L2 Schedule", "Cost Loading", "Manpower Histogram", "Milestones", "Summary"} == {s for s, _ in held}
    cells = _cells(saved)
    assert cells[("L2 Schedule", "L6")] == ("=SUM(L4:L5)", "f")
    assert cells[("Manpower Histogram", "E4")] == ("=C4*D4", "f")


@pytest.mark.parametrize("text", RISKY)
def test_an_earned_value_workbooks_period_is_text_and_its_indices_stay_live(text):
    wb = pm_excel.generate_evm_workbook(
        {"project": "Synthetic Quay", "bac": 9000, "currency": "USD"},
        [{"period": text, "pv": 100, "ev": 90, "ac": 95}, {"period": "P2", "pv": 200, "ev": 210, "ac": 190}])
    saved = _saved(wb)
    assert _is_words_everywhere(saved, text) == [("EVM", "A5")]
    cells = _cells(saved)
    assert cells[("EVM", "B2")] == (9000, "n")
    assert cells[("EVM", "E5")] == ("=C5-D5", "f")


@pytest.mark.parametrize("text", RISKY)
def test_a_cpm_workbooks_activity_is_text(tmp_path, text):
    out = compute_cpm(CPMInput(activities=[
        Activity(id=text, name=text, duration=3),
        Activity(id="B", name="Excavate", duration=5, predecessors=[Dependency(predecessor_id=text)]),
    ]))
    path = str(tmp_path / "cpm.xlsx")
    write_schedule_excel(out, path)
    assert _is_words_everywhere(path, text) == [("Schedule", "A2"), ("Schedule", "B2")]
    assert _cells(path)[("Schedule", "C2")] == (3, "n")


@pytest.mark.parametrize("text", RISKY)
def test_a_header_and_a_histogram_label_are_text(text):
    wb = openpyxl.Workbook()
    ws = wb.active
    header_row(ws, 1, [text, "Manpower"])
    assert write_histogram_block(ws, 3, [{"label": text, "total": 6}, {"label": "W2", "total": 8}]) == 6
    saved = _saved(wb)
    assert _is_words_everywhere(saved, text) == [("Sheet", "A1"), ("Sheet", "A4")]
    assert _cells(saved)[("Sheet", "B4")] == (6, "n")


@pytest.mark.parametrize("text", RISKY)
def test_a_schedule_exports_words_are_text(text):
    activities = [
        {"id": text, "wbs_phase": text, "name": text, "duration_days": 4, "early_start_day": 0,
         "early_finish_day": 4, "total_float_days": 0, "critical": True,
         "predecessors": [], "resources": [text]},
        {"id": "B", "phase": "Works", "name": "Excavate", "duration_days": 2, "predecessors": ["A"]},
    ]
    path = exports._render_xlsx(activities, text, "2031-03-02", text)
    held = _is_words_everywhere(path, text)
    assert held == [("Schedule", "A1"), ("Schedule", "A5"), ("Schedule", "B5"), ("Schedule", "C5"),
                    ("Schedule", "J5"), ("Schedule", "A10")]
    assert _cells(path)[("Schedule", "D5")] == (4, "n")


# --- a bill read from a PDF --------------------------------------------------

@pytest.mark.parametrize("text", RISKY)
def test_a_bill_read_from_a_page_keeps_a_description_a_spreadsheet_would_run(tmp_path, text):
    rows = [
        geometry.BillRow(section="Drains", source_page=2, path=(text, "Drains"),
                         fields={"description": text, "unit": "m3", "quantity": "10", "total": "50"},
                         extra={text: text}),
        geometry.BillRow(section="Drains", source_page=3, path=(text, "Drains"),
                         fields={"description": "Pipe bedding", "unit": "m", "quantity": "2", "total": "20"}),
    ]
    path = str(tmp_path / "bill.xlsx")
    assert geometry.write_bill_workbook(rows, path) == {"Drains": 2}
    held = _is_words_everywhere(path, text)
    # The description, and the unmapped column's heading and value. The
    # banner row holds the heading path, which only starts with the text.
    assert len(held) == 3
    cells = _cells(path, data_only=True)
    assert cells[("Drains", "A1")] == (f"{text}{geometry._PATH_SEP}Drains", "s")
    assert sorted(v for (_s, _c), (v, _k) in cells.items() if v in (2, 3)) == [2, 3]  # source pages stay numbers


# --- an answer's table -------------------------------------------------------

@pytest.mark.parametrize("text", RISKY)
def test_an_answers_table_prose_title_and_sources_are_text(text):
    answer = f"{text}\n\n| Item | Amount |\n| --- | --- |\n| {text} | 120 |\n| Kerb | 80 |\n"
    path = exports._render_message_xlsx("Synthetic Quay", answer, "conv-0001", title=text, citations=[text])
    held = _is_words_everywhere(path, text)
    assert held == [("Message", "A1"), ("Message", "A4"), ("Table 1", "A2"), ("Sources", "A2")]
