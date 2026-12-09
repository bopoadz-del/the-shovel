"""app.lib.xlsx_cell_text: a control character in a cell's text is dropped, the
workbook is still written.

Stock openpyxl raises IllegalCharacterError from Cell.check_string for
U+0000-U+0008, U+000B, U+000C and U+000E-U+001F, so one such character in any
document-derived string aborted the whole export. The check is replaced once,
when the ``app`` package is imported, so every platform writer is covered.
"""
from __future__ import annotations

import io

import openpyxl
import pytest

from app.lib import xlsx_cell_text
from app.lib.xlsx_cell_text import cell_text


# ── cell_text, directly ────────────────────────────────────────────────────

@pytest.mark.parametrize("raw, expected", [
    ("Install\x07 panels", "Install panels"),
    ("\x00Lead\x0bline\x0c\x1fend\x08", "Leadlineend"),
    ("a\x0eb\x1ac", "abc"),
])
def test_cell_text_drops_illegal_control_characters(raw, expected):
    assert cell_text(raw) == expected


@pytest.mark.parametrize("raw", [
    "Plain activity name",
    "Line one\nline two\r\n\tindented",   # tab, LF and CR are legal: kept
    "",
    "=SUM(A1:A3)",
])
def test_cell_text_leaves_legal_text_unchanged(raw):
    assert cell_text(raw) == raw


@pytest.mark.parametrize("value, encoding, expected", [
    (None, "utf-8", None),
    (b"ab\x07c", "utf-8", "abc"),
    ("x\x07y".encode("utf-16"), "utf-16", "xy"),
    (12, "utf-8", "12"),
])
def test_cell_text_none_bytes_and_numbers(value, encoding, expected):
    assert cell_text(value, encoding) == expected


@pytest.mark.parametrize("raw, expected", [
    ("a" * 40000, "a" * 32767),
    ("c" * 32767, "c" * 32767),
    # cut first, then cleaned (stock order): the cut is at 32,767 raw chars
    ("\x07" + "b" * 40000, "b" * 32766),
], ids=["over_limit", "at_limit", "control_char_then_cut"])
def test_cell_text_keeps_the_cell_length_limit(raw, expected):
    assert cell_text(raw) == expected


def test_install_is_idempotent_and_installed_by_app_import():
    import app  # noqa: F401  (the package import installs the check)
    from openpyxl.cell import cell as _cell
    assert _cell.Cell.check_string is xlsx_cell_text._check_string
    xlsx_cell_text.install()
    xlsx_cell_text.install()
    assert _cell.Cell.check_string is xlsx_cell_text._check_string


# ── every way a cell is written ─────────────────────────────────────────────

def _roundtrip(wb):
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return openpyxl.load_workbook(buf)


@pytest.mark.parametrize("bad, clean", [
    ("Wear\x07 eye protection", "Wear eye protection"),
    ("Pour\x0bslab\x1f", "Pourslab"),
])
def test_every_cell_write_path_survives(bad, clean):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = bad
    ws.cell(2, 1, bad)
    ws.append([bad, "ok"])
    ws.cell(4, 1).value = bad
    back = _roundtrip(wb).active
    assert [back.cell(r, 1).value for r in range(1, 5)] == [clean] * 4
    assert back.cell(3, 2).value == "ok"


@pytest.mark.parametrize("row, expected", [
    (["a\x07b", "c\x1fd"], ["ab", "cd"]),
    (["plain", "\x0bx"], ["plain", "x"]),
])
def test_write_only_workbook_survives(row, expected):
    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet()
    ws.append(row)
    back = _roundtrip(wb).worksheets[0]
    assert [c.value for c in back[1]] == expected


# ── the platform's own writers, through their public entry ────────────────

_ACTS = [
    {"id": "1", "wbs": "1.1", "name": "Mobilisation\x07", "duration": 3,
     "predecessors": [], "cost": 0, "manpower": 4},
    {"id": "2", "wbs": "1.2", "name": "Site\x0b clearance\x1f", "duration": 5,
     "predecessors": ["1"], "cost": 0, "manpower": 6},
    {"id": "3", "wbs": "1.3", "name": "Setting out", "duration": 2,
     "predecessors": ["2"], "cost": 0, "manpower": 2},
]


@pytest.mark.parametrize("names, project, expected, title_end", [
    (["Mobilisation\x07", "Site\x0b clearance\x1f", "Setting out"], "Proj\x07",
     ["Mobilisation", "Site clearance", "Setting out"], "Proj"),
    (["\x00Survey", "Fence", "Gate\x08s"], "Q\x1f",
     ["Survey", "Fence", "Gates"], "Q"),
])
def test_cost_loaded_schedule_exports_with_control_characters(
        names, project, expected, title_end):
    from app.lib.pm_excel import generate_cost_loaded_schedule
    acts = [dict(a, name=n) for a, n in zip(_ACTS, names)]
    wb = generate_cost_loaded_schedule({"project": project}, acts)
    back = _roundtrip(wb)["L2 Schedule"]
    assert [back.cell(r, 3).value for r in range(4, 7)] == expected
    assert back["A1"].value.endswith(title_end)


def test_cost_boq_exports_with_control_characters():
    from app.lib.boq_excel import generate_cost_boq
    cats = [{"name": "Earth\x07works", "items": [
        {"item_no": "1", "description": "Excavate\x1f trench", "unit": "m3",
         "qty": 2, "rate": 3},
        {"item_no": "2", "description": "Backfill", "unit": "m3",
         "qty": 1, "rate": 1},
    ]}]
    wb = generate_cost_boq({"project": "P", "currency": "X"}, cats)
    back = _roundtrip(wb)
    texts = {c.value for ws in back.worksheets for row in ws.iter_rows()
             for c in row if isinstance(c.value, str)}
    assert "Excavate trench" in texts and "Backfill" in texts
    assert not any(xlsx_cell_text.ILLEGAL_CHARACTERS_RE.search(t) for t in texts)
