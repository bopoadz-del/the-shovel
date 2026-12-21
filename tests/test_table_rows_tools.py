"""table_rows tools: the two handlers and the statement, run on workbooks
built here through the stored-bytes path, with two inputs per decision."""

from __future__ import annotations

import json

import openpyxl
import pytest

from app.agents.base.table_rows import (
    handle_table_rows_aggregate,
    handle_table_rows_read,
    table_rows_statement,
)
from app.agents.core import tool_registry
from app.agents.core.tool_registry import ToolCall
from app.agents.driver.sources import RETRIEVAL_TOOLS
from app.core import projects, table_rows

TRACKER = [("Progress", [["Works tracker", None, None], ["Activity", "Qty", "Done"],
                         ["Footings", 120, 0.45], ["Columns", 80, None], ["Slab", "TBC", 1]])]
LOG = [("Log", [["Date", "Men"], ["Mon", 6], ["Tue", 7]]), ("Notes", [["words"]])]


def _xlsx(path, sheets):
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets:
        ws = wb.create_sheet(name)
        for row in rows:
            ws.append(row)
    wb.save(path)
    return str(path)


@pytest.fixture
def project(monkeypatch, tmp_path):
    docs = [{"id": "d-track", "original_name": "t.xlsx", "path": _xlsx(tmp_path / "t.xlsx", TRACKER)},
            {"id": "d-log", "original_name": "l.xlsx", "path": _xlsx(tmp_path / "l.xlsx", LOG)},
            {"id": "d-pdf", "original_name": "s.pdf", "path": str(tmp_path / "t.xlsx")}]
    # the project's own documents; no other place (a shared library) holds them
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs if pid == "p1" else [])
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    return "p1"


def _call(name, args, project_id="p1"):
    return ToolCall(agent=None, name=name, args=args, project_id=project_id)


async def _ids(doc, sheet):
    out = await handle_table_rows_read(_call("table_rows_read", {"document_id": doc, "sheet": sheet}))
    return [line.split(" | ")[0] for line in out["result"]["rows"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("doc,sheet,head,first", [
    ("d-track", "1", ["row 1 | A: Works tracker", "row 2 | A: Activity | B: Qty | C: Done"],
     "| A: Footings | B: 120 | C: 0.45"),
    ("d-log", 1, ["row 1 | A: Date | B: Men"], "| A: Mon | B: 6"),
])
async def test_read_handler_gives_rows_and_a_passage(project, doc, sheet, head, first):
    out = await handle_table_rows_read(_call("table_rows_read", {"document_id": doc, "sheet": sheet}))
    result = out["result"]
    assert out["ok"] is True and result["header_rows"] == head
    assert result["rows"][0].endswith(first)
    [hit] = result["results"]
    assert hit["document_id"] == doc and hit["section"] == result["name"]
    assert hit["text"].splitlines() == [*head, *result["rows"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("doc,lines", [
    ("d-track", ["sheet 1 | Progress | 5 rows | 3 columns | header rows: 2"]),
    ("d-log", ["sheet 1 | Log | 3 rows | 2 columns | header rows: 1",
               "sheet 2 | Notes | 1 rows | 1 columns | header rows: none found"]),
])
async def test_read_handler_index_passage_lists_sheets(project, doc, lines):
    out = await handle_table_rows_read(_call("table_rows_read", {"document_id": doc}))
    assert out["ok"] and out["result"]["results"][0]["text"].splitlines() == lines


@pytest.mark.asyncio
@pytest.mark.parametrize("args,project_id,error", [
    ({"document_id": "d-track", "sheet": "two"}, "p1", "sheet must be a number, not 'two'"),
    ({"document_id": "d-track", "sheet": "1.5"}, "p1", "sheet must be a number, not '1.5'"),
    ({"document_id": "d-track"}, None, "no such document in this project"),
])
async def test_read_handler_refusals(project, args, project_id, error):
    out = await handle_table_rows_read(_call("table_rows_read", args, project_id))
    if project_id is None:
        # no project open: a project's workbook not attached to the turn is not reached
        assert out["ok"] is False and out["result"]["error"] == error
        assert out["result"]["searched"][0] == "attached"
        return
    assert out == {"name": "table_rows_read", "ok": False,
                   "result": {"status": "error", "error": error}}


@pytest.mark.asyncio
@pytest.mark.parametrize("doc,reason", [("d-pdf", table_rows.NOT_A_TABLE),
                                        ("", table_rows.NO_DOCUMENT)])
async def test_read_handler_states_why_not_read(project, doc, reason):
    out = await handle_table_rows_read(_call("table_rows_read", {"document_id": doc}))
    assert out["ok"] is False and out["result"]["reason"] == reason and "results" not in out["result"]


@pytest.mark.asyncio
@pytest.mark.parametrize("doc,sheet,column,times,total,label", [
    ("d-track", 1, "B", "C", 54.0, "footings done"),
    ("d-log", 1, "B", None, 13.0, ""),
])
async def test_aggregate_handler_sums_ids_as_list_or_string(project, doc, sheet, column, times,
                                                           total, label):
    ids = await _ids(doc, sheet)
    for given in (ids, ", ".join(ids)):
        out = await handle_table_rows_aggregate(_call("table_rows_aggregate", {
            "document_id": doc, "row_ids": given, "column": column, "times_column": times,
            "label": label}))
        assert out["ok"] is True and out["result"]["sum"] == pytest.approx(total)
        assert out["result"].get("label", "") == label


@pytest.mark.asyncio
@pytest.mark.parametrize("args,project_id,reason", [
    ({"document_id": "d-track", "row_ids": ["abc"], "column": "B"}, "p1", table_rows.NO_ROW_NAMED),
    ({"document_id": "d-track", "row_ids": [], "column": "b"}, "p1", table_rows.NOT_A_COLUMN),
    ({"document_id": "d-pdf", "row_ids": ["abc"], "column": "B"}, "p1", table_rows.NOT_A_TABLE),
    ({"document_id": "d-track", "row_ids": ["abc"], "column": "B"}, None, table_rows.NO_DOCUMENT),
])
async def test_aggregate_handler_refusals(project, args, project_id, reason):
    out = await handle_table_rows_aggregate(_call("table_rows_aggregate", args, project_id))
    assert out["ok"] is False and out["name"] == "table_rows_aggregate"
    assert out["result"].get("reason") == reason
    if project_id is None:
        assert out["result"]["error"] == "no such document in this project"


def _ok(count, total, rows, sheets, times=None, label=""):
    return {"status": "ok", "filename": "t.xlsx", "column": "B", "times_column": times,
            "count": count, "sum": total, "rows": rows, "sheets": sheets, "label": label}


@pytest.mark.parametrize("result,expect", [
    (_ok(2, 54.0, [{"id": "a-1.3", "value": 54.0}], [{"sheet": 1, "data_rows": 3, "not_named": 1}],
         times="C", label="done"),
     [(2.0, "count", "column B x column C", (), "done"), (54.0, "sum", "column B x column C",
                                                         ("a-1.3",), "done"),
      (1.0, "", "data rows of sheet 1 not named (of 3)", (), "")]),
    (_ok(1, 0.0, [], [{"sheet": 2, "data_rows": 1, "not_named": 0}]),
     [(1.0, "count", "column B", (), "")]),
])
def test_statement_states_count_sum_and_rows_not_named(result, expect):
    got = table_rows_statement({"name": "table_rows_aggregate", "result": result})
    assert [(s.figure, s.basis, s.what, s.rows, s.label) for s in got] == expect
    assert all(s.source == "t.xlsx" for s in got)


@pytest.mark.parametrize("result,failure", [
    ({"status": "error", "reason": table_rows.SUM_OUT_OF_RANGE, "count": 2},
     table_rows.SUM_OUT_OF_RANGE),
    ({"status": "error", "error": "no project in scope"}, "no project in scope"),
])
def test_statement_of_a_failed_call_is_not_returned(result, failure):
    [s] = table_rows_statement(result)
    assert s.figure is None and s.failure == failure


@pytest.mark.parametrize("name,kind,retrieval", [("table_rows_read", "search", True),
                                                 ("table_rows_aggregate", "computed", False)])
def test_registered_offered_and_listed(name, kind, retrieval):
    spec = tool_registry.get(name)
    assert spec.kind == kind and spec.schema["function"]["name"] == name
    assert (name in RETRIEVAL_TOOLS) is retrieval
    with open("app/agents/manifests/fork.base.json", encoding="utf-8") as fh:
        assert name in json.load(fh)["available_tools"]
