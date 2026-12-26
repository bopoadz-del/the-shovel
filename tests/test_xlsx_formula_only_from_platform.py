"""A cell is a formula only when the platform wrote it with ``write_formula``.

Every other way a string gets into a workbook writes text, with the words
exactly as they were, and nothing in ``app/`` writes a spreadsheet by a way
that goes round that rule. Invented names.
"""
from __future__ import annotations

import ast
import asyncio
import datetime
import importlib
import io
import re
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from app.blocks.schedule_excel_writer import ScheduleExcelWriterBlock
from app.lib import boq_excel, pm_excel, xlsx_cell_text
from app.lib.xlsx_cell_text import append_text, as_text, write_formula
from app.routers import exports

ROOT = Path(__file__).resolve().parent.parent
LINK = '=HYPERLINK("http://127.0.0.1/x","click")'
WORDS = ["=1+1 Tower", LINK, "+1", "-1+2", "@SUM(A1)", "#REF!", "="]


def _reopened(wb):
    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return openpyxl.load_workbook(buf)


def _kinds(source):
    """{(sheet, coordinate): (value, data type)} of a workbook read back."""
    wb = openpyxl.load_workbook(source) if isinstance(source, str) else _reopened(source)
    return {(ws.title, c.coordinate): (c.value, c.data_type)
            for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value is not None}


# --- every way a cell is written ---------------------------------------------

@pytest.mark.parametrize("words", WORDS)
def test_every_plain_write_of_words_is_text(words):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = words
    ws.cell(2, 1, words)
    ws.cell(row=3, column=1).value = words
    ws.append([words])
    ws.append({"A": words})
    as_text(ws["A6"], words)
    append_text(ws, iter([words]))
    ws["A8"] = words.encode()
    assert [(c.value, c.data_type) for c in _reopened(wb).active["A"]] == [(words, "s")] * 8


@pytest.mark.parametrize("words", WORDS)
def test_words_are_text_in_a_write_only_workbook_and_from_a_data_frame(words):
    wb = openpyxl.Workbook(write_only=True)
    wb.create_sheet("W").append([words, 3])
    assert _kinds(wb) == {("W", "A1"): (words, "s"), ("W", "B1"): (3, "n")}
    buf = io.BytesIO()
    pd.DataFrame({words: [words]}).to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    assert [(c.value, c.data_type) for c in openpyxl.load_workbook(buf).active["A"]] == [(words, "s")] * 2


@pytest.mark.parametrize("value, kind", [
    (-5, "n"), (-1.25, "n"), (True, "b"), (datetime.date(2031, 3, 2), "d"),
])
def test_a_value_that_is_not_words_keeps_its_kind(value, kind):
    """A date is read back as that day at midnight."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws["A1"] = value
    append_text(ws, [value])
    back = {at: (v.date() if kind == "d" else v, k) for at, (v, k) in _kinds(wb).items()}
    assert back == {("Sheet", "A1"): (value, kind), ("Sheet", "A2"): (value, kind)}


@pytest.mark.parametrize("formula", ["=A1*2", "=SUM(A1:A9)", "='L2 Schedule'!D4"])
def test_a_platform_formula_is_live_and_words_put_over_it_are_text(formula):
    wb = openpyxl.Workbook()
    ws = wb.active
    assert write_formula(ws["B1"], formula) is ws["B1"]
    write_formula(ws["B2"], formula)
    ws["B2"] = formula
    assert _kinds(wb) == {("Sheet", "B1"): (formula, "f"), ("Sheet", "B2"): (formula, "s")}


@pytest.mark.parametrize("not_a_formula", ["A1*2", "=", "", None, 7])
def test_what_is_not_a_formula_is_refused_and_the_cell_is_left_alone(not_a_formula):
    ws = openpyxl.Workbook().active
    ws["A1"] = "kept"
    with pytest.raises(ValueError):
        write_formula(ws["A1"], not_a_formula)
    assert (ws["A1"].value, ws["A1"].data_type) == ("kept", "s")


@pytest.mark.parametrize("formula", ["=A1+1", "=SUM(A1:A2)"])
def test_a_formula_in_a_workbook_that_is_read_stays_a_formula(formula):
    wb = openpyxl.Workbook()
    write_formula(wb.active["B1"], formula)
    again = _reopened(_reopened(wb))        # read, saved, read
    assert (again.active["B1"].value, again.active["B1"].data_type) == (formula, "f")


@pytest.mark.parametrize("words", ["=1+1", "@SUM(A1)"])
def test_the_rule_holds_after_the_module_is_loaded_and_installed_again(words):
    importlib.reload(xlsx_cell_text).install()
    wb = openpyxl.Workbook()
    wb.active["A1"] = words
    assert _kinds(wb) == {("Sheet", "A1"): (words, "s")}


# --- the platform's writers --------------------------------------------------

def _network(words):
    return [{"id": "A", "wbs": words, "name": words, "duration": 2, "predecessors": [], "manpower": 3,
             "manhours": 48, "cost": 5, "shift_hours": 8},
            {"id": "B", "wbs": "2", "name": "Excavate", "duration": 3, "predecessors": ["A"], "manpower": 2,
             "manhours": 48, "cost": 7, "shift_hours": 8}]


def _workbooks(words):
    """Every generator that writes formulas, with ``words`` in each place a
    caller can put words."""
    meta = {"project": words, "currency": words, "cost_basis": words, "title": words, "location": words,
            "date": words, "assumptions": [words], "bac": 900,
            "target_milestones": [{"name": words, "date": words}]}
    return {
        "programme": pm_excel.generate_cost_loaded_schedule(meta, _network(words)),
        "earned value": pm_excel.generate_evm_workbook(
            meta, [{"period": words, "pv": 100, "ev": 90, "ac": 95}]),
        "bill": boq_excel.generate_cost_boq(meta, [{"name": words, "items": [
            {"item_no": words, "description": words, "unit": words, "qty": 4, "rate": 25, "rate_source": words}]}]),
    }


@pytest.mark.parametrize("words", WORDS)
def test_the_live_cells_are_the_same_whatever_the_words_say(words):
    """The formulas of a workbook do not depend on what a caller wrote."""
    plain, risky = _workbooks("Plain words"), _workbooks(words)
    for name, wb in risky.items():
        live = {k: v for k, (v, kind) in _kinds(wb).items() if kind == "f"}
        assert live == {k: v for k, (v, kind) in _kinds(plain[name]).items() if kind == "f"}, name
        assert live, name


@pytest.mark.parametrize("project", ["Synthetic Quay", "Invented Tower"])
def test_no_platform_formula_is_left_as_text(project):
    for name, wb in _workbooks(project).items():
        dead = {k: v for k, (v, kind) in _kinds(wb).items()
                if kind != "f" and isinstance(v, str) and v.startswith("=")}
        assert dead == {}, name


@pytest.mark.parametrize("words", ["=1+1", LINK])
def test_the_schedule_block_writes_a_callers_cost_label_as_text(words):
    result = asyncio.run(ScheduleExcelWriterBlock().process(
        {"activities": _network("Mobilise"), "meta": {"project": "P", "currency": "USD", "cost_basis": words}}))
    headed = [v for v in _kinds(result["file_path"]).values() if v[0] == f"{words} (USD)"]
    assert headed == [(f"{words} (USD)", "s")]


@pytest.mark.parametrize("words", WORDS)
def test_an_answer_and_a_schedule_export_keep_the_words_exactly(words):
    path = exports._render_message_xlsx(
        words, f"{words}\n\n| {words} | V |\n|---|---|\n| {words} | {words} |\n", "conv-1")
    cells = _kinds(path)
    assert cells[("Message", "A4")] == (words, "s")
    assert [cells[("Table 1", at)] for at in ("A1", "A2", "B2")] == [(words, "s")] * 3
    assert cells[("Message", "A1")] == (f"{words} - Conversation Excerpt", "s")
    cells = _kinds(exports._render_xlsx(
        [{"id": "A", "name": words, "duration_days": 2, "resources": [words]}], words, None, words))
    assert [cells[("Schedule", at)] for at in ("A1", "C5", "J5", "A9")] == [(words, "s")] * 4


def _bill(tmp_path, quantity):
    path = str(tmp_path / "bill.xlsx")
    boq_excel.generate_cost_boq({}, [{"name": "Works", "items": [
        {"description": "Kerb", "qty": quantity, "rate": 25},
        {"description": "Pipe", "qty": 2, "rate": 30}]}]).save(path)
    return path


@pytest.mark.parametrize("quantity, total", [(4, 160), (-1, 35), (None, 60), ("", 60)])
def test_a_bills_total_is_worked_from_the_platforms_formulas(tmp_path, quantity, total):
    assert boq_excel.evaluate_workbook_total(_bill(tmp_path, quantity)) == total


@pytest.mark.parametrize("quantity", ["=E8", "=E8*F8", "four"])
def test_a_quantity_in_words_is_an_error_and_never_a_formula(tmp_path, quantity):
    """The spreadsheet shows #VALUE! on such a line; no total is made up."""
    with pytest.raises(ValueError, match="#VALUE!"):
        boq_excel.evaluate_workbook_total(_bill(tmp_path, quantity))


# --- no writer goes round the rule -------------------------------------------

#: What would put words in a spreadsheet without passing the rule: another
#: workbook library, a formula object, a cell's inner fields, and a CSV file,
#: whose cells carry no kind at all.
_OTHER_LIBRARIES = {"xlsxwriter", "xlwt", "pyexcelerate", "pyexcel", "odf"}
_FORMULA_OBJECTS = {"ArrayFormula", "DataTableFormula"}
_CELL_FIELDS = {"data_type", "_value", "_bind_value", "check_string"}


_CSV_WRITERS = {"writer", "DictWriter"}


def _written_here(node, scope) -> bool:
    """A formula spelled out in the code: a literal, an f-string that starts
    with "=", a choice between such, or a name given nothing else in ``scope``."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str)
    if isinstance(node, ast.JoinedStr):
        first = node.values[0] if node.values else None
        return isinstance(first, ast.Constant) and str(first.value).startswith("=")
    if isinstance(node, ast.IfExp):
        return _written_here(node.body, scope) and _written_here(node.orelse, scope)
    if isinstance(node, ast.Name) and scope is not None:
        args = [a.arg for f in ast.walk(scope) if isinstance(f, ast.arguments)
                for a in (*f.posonlyargs, *f.args, *f.kwonlyargs, f.vararg, f.kwarg) if a]
        stores = [n for n in ast.walk(scope) if isinstance(n, ast.Name) and n.id == node.id
                  and isinstance(n.ctx, ast.Store)]
        given = [a.value for a in ast.walk(scope) if isinstance(a, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == node.id for t in a.targets)]
        return (node.id not in args and bool(given) and len(given) == len(stores)
                and all(_written_here(v, None) for v in given))
    return False


def _formulas_not_written_here(tree):
    scopes = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))] or [tree]
    checked = set()
    for scope in [*reversed(scopes), tree]:         # the innermost function first
        for call in ast.walk(scope):
            named = isinstance(call, ast.Call) and getattr(call.func, "attr", getattr(call.func, "id", ""))
            if named != "write_formula" or id(call) in checked:
                continue
            checked.add(id(call))
            text = call.args[1] if len(call.args) > 1 else next(
                (k.value for k in call.keywords if k.arg == "formula"), None)
            if not _written_here(text, scope):
                yield "write_formula"


def _ways_round(source: str) -> list[str]:
    tree = ast.parse(source)
    found = list(_formulas_not_written_here(tree))
    csv_names = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names if a.name == "csv"}
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [f"{node.module}.{a.name}" for a in node.names]
        for name in names:
            parts = set(name.split("."))
            if parts & (_OTHER_LIBRARIES | _FORMULA_OBJECTS | {"ExcelWriter"}) or (
                    name in {f"csv.{w}" for w in (*_CSV_WRITERS, "*")}):
                found.append(name)
        if isinstance(node, ast.Call):
            called = getattr(node.func, "attr", getattr(node.func, "id", ""))
            openpyxl_named = any(k.arg == "engine" and isinstance(k.value, ast.Constant)
                                 and k.value.value == "openpyxl" for k in node.keywords)
            if called == "to_csv" or (called in ("to_excel", "ExcelWriter") and not openpyxl_named):
                found.append(called)
            if called == "setattr" and isinstance(node.args[1], ast.Constant) and node.args[1].value in _CELL_FIELDS:
                found.append(node.args[1].value)
            for given in (*node.args, *(k.value for k in node.keywords if k.arg in ("media_type", "content_type"))):
                if isinstance(given, ast.Constant) and str(given.value).startswith("text/csv"):
                    found.append("text/csv")
        if isinstance(node, ast.Attribute):
            if node.attr in _CSV_WRITERS and isinstance(node.value, ast.Name) and node.value.id in csv_names:
                found.append(f"csv.{node.attr}")
            if node.attr in _FORMULA_OBJECTS:
                found.append(node.attr)
            if isinstance(node.ctx, ast.Store) and node.attr in _CELL_FIELDS:
                found.append(node.attr)
    return found


@pytest.mark.parametrize("source, found", [
    ("import xlsxwriter", ["xlsxwriter"]),
    ("from openpyxl.worksheet.formula import ArrayFormula", ["openpyxl.worksheet.formula.ArrayFormula"]),
    ("import openpyxl\nws['A1'] = openpyxl.worksheet.formula.ArrayFormula('A1', t)", ["ArrayFormula"]),
    ("cell.data_type = 'f'", ["data_type"]),
    ("cell._value = text", ["_value"]),
    ("import csv as _csv\n_csv.writer(f).writerow(row)", ["csv.writer"]),
    ("from csv import DictWriter", ["csv.DictWriter"]),
    ("frame.to_csv(path)", ["to_csv"]),
    ("frame.to_excel(path)", ["to_excel"]),
    ("frame.to_excel(path, engine='openpyxl')", []),
    ("import csv\nrows = csv.reader(f)", []),
    ("import csv as c\nc.DictWriter(f, names)", ["csv.DictWriter"]),
    ("from csv import *", ["csv.*"]),
    ("from pandas import ExcelWriter", ["pandas.ExcelWriter"]),
    ("import pyexcel", ["pyexcel"]),
    ("setattr(cell, 'data_type', 'f')", ["data_type"]),
    ("Response(text, media_type='text/csv; charset=utf-8')", ["text/csv"]),
    ("if kind == 'text/csv':\n    read(f)", []),
    ("def f(t):\n    write_formula(ws['A1'], t)", ["write_formula"]),
    ("def f(t):\n    x = '=A1'\n    x = t\n    write_formula(ws['A1'], x)", ["write_formula"]),
    ("def f(t):\n    write_formula(ws['A1'], formula=f'{t}')", ["write_formula"]),
    ("def f(r):\n    x = f'=C{r}' if r else f'=D{r}'\n    write_formula(ws['A1'], x)", []),
    ("if cell.data_type == 'f':\n    ws.cell(1, 1, text)", []),
])
def test_the_walk_sees_each_way_round(source, found):
    assert _ways_round(source) == found


@pytest.mark.parametrize("folder", sorted(p.name for p in (ROOT / "app").iterdir()
                                          if p.is_dir() and any(p.rglob("*.py"))) + ["."])
def test_no_writer_in_the_app_goes_round_the_rule(folder):
    base = ROOT / "app" / folder
    files = base.glob("*.py") if folder == "." else base.rglob("*.py")
    rule = Path(xlsx_cell_text.__file__).resolve()
    broken = {str(p.relative_to(ROOT)): ways for p in files if p.resolve() != rule
              and (ways := _ways_round(p.read_text(encoding="utf-8")))}
    assert broken == {}, (
        "write workbooks with openpyxl, formulas with write_formula; a CSV writer "
        "needs its own treatment in app/lib/xlsx_cell_text.py first")


@pytest.mark.parametrize("pattern", [r"text/csv", r"from ['\"](?:xlsx|exceljs|papaparse)"])
def test_the_browser_builds_no_spreadsheet_itself(pattern):
    src = ROOT / "frontend" / "src"
    makers = [str(p.relative_to(ROOT)) for p in src.rglob("*.ts*") if re.search(pattern, p.read_text(encoding="utf-8"))]
    assert makers == []
