"""Row reads stay within the driver's serialized reply limit, footer included."""

from __future__ import annotations

import openpyxl
import pytest

from app.agents.base import bill_rows as bill_tool
from app.agents.base import table_rows as table_tool
from app.agents.core.tool_registry import ToolCall
from app.core import bill_aggregate as agg
from app.core import projects, row_ids, table_rows


def _install_workbook(monkeypatch, tmp_path, sheets):
    path = tmp_path / "large.xlsx"
    workbook = openpyxl.Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets:
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    workbook.save(path)
    documents = [{"id": "workbook", "original_name": "large.xlsx", "path": str(path)}]
    monkeypatch.setattr(projects, "list_documents", lambda _pid, **_kw: documents)
    monkeypatch.setattr(projects, "materialize_document_path", lambda doc: doc["path"])


def _call(**args):
    return ToolCall(agent=None, name=table_rows.READ_TOOL, args=args, project_id="project")


def _assert_wire_page(reply, page, total, key="rows"):
    from app.agents.driver.loop import _shown_to_model

    wire = row_ids.serialized(reply)
    assert len(wire) <= row_ids.WIRE_PAGE_CHARS
    assert _shown_to_model(wire) == wire
    body = reply["result"]
    assert body["status"] == "ok"
    assert body["page"] == page and body["pages"] >= page
    assert body[key], "a non-empty source must never produce an empty page"
    assert body["footer"].startswith(f"{len(body[key])} {key} returned of {total} {key} total")


@pytest.mark.asyncio
async def test_every_wire_page_fits_and_concatenates_without_loss(monkeypatch, tmp_path):
    rows = [["item", "quantity"]] + [
        [f"row-{index}", "x" * (index % 180), str(index)] for index in range(220)
    ]
    _install_workbook(monkeypatch, tmp_path, [("Data", rows)])
    seen = []
    page = 1
    while True:
        reply = await table_tool.handle_table_rows_read(
            _call(document_id="workbook", sheet=1, page=page))
        body = reply["result"]
        _assert_wire_page(reply, page, 220)
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        page += 1
        assert page <= 220
    fingerprint = seen[0].split("-", 1)[0]
    assert seen == [f"{fingerprint}-1.{index}" for index in range(2, 222)]
    assert len(seen) == len(set(seen)) == 220
    last = body
    beyond = await table_tool.handle_table_rows_read(
        _call(document_id="workbook", sheet=1, page=last["pages"] + 50))
    assert beyond["result"]["rows"] == last["rows"]
    assert beyond["result"]["next"] == ""


@pytest.mark.asyncio
async def test_match_pages_keep_the_filter_and_cover_every_match(monkeypatch, tmp_path):
    rows = [["item", "note"]] + [
        [f"row-{index}", "matching " + "x" * (index % 150)] for index in range(180)
    ]
    _install_workbook(monkeypatch, tmp_path, [("Data", rows)])
    seen = []
    page = 1
    while True:
        reply = await table_tool.handle_table_rows_read(_call(
            document_id="workbook", sheet=1, match="matching", match_column="B", page=page))
        body = reply["result"]
        _assert_wire_page(reply, page, 180)
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        assert "match=" in body["next"] and "match_column=" in body["next"]
        page += 1
    assert len(seen) == len(set(seen)) == 180


@pytest.mark.asyncio
async def test_821_sheet_workbook_index_is_fully_paged(monkeypatch, tmp_path):
    _install_workbook(monkeypatch, tmp_path, [(f"Sheet {index}", [[index]]) for index in range(821)])
    seen = []
    page = 1
    while True:
        reply = await table_tool.handle_table_rows_read(_call(document_id="workbook", page=page))
        body = reply["result"]
        _assert_wire_page(reply, page, 821, "sheets")
        seen.extend(entry["sheet"] for entry in body["sheets"])
        if not body["next"]:
            break
        page += 1
        assert page <= 821
    assert page > 1
    assert seen == list(range(1, 822))


@pytest.mark.asyncio
async def test_oversized_display_row_is_one_announced_truncated_row(monkeypatch, tmp_path):
    _install_workbook(monkeypatch, tmp_path, [("Data", [["item", "quantity"], ["x" * 50000, 1]])])
    reply = await table_tool.handle_table_rows_read(_call(document_id="workbook", sheet=1))
    body = reply["result"]
    assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS
    assert body["status"] == "ok" and len(body["rows"]) == 1
    assert row_ids.TRUNCATED_ROW in body["rows"][0]
    assert body["footer"].startswith("1 rows returned of 1 rows total")
    assert body["next"] == "" and body["pages"] == 1


def _figure_rows(count, description_length=0):
    return [agg.SheetRow(
        path=("Section",), ref=f"R{index}", description="x" * description_length or f"row {index}",
        unit="m", quantity=str(index + 1), rate="2", amount=str(2 * (index + 1)),
        pages=[index + 1], sheet=0,
    ) for index in range(count)]


def test_figure_pages_fit_the_complete_handler_envelope_without_loss():
    items = _figure_rows(160, 80)
    seen = []
    page = 1
    while True:
        body = agg.read_bill(items, section=1, page=page, envelope=bill_tool._read_wire)
        reply = bill_tool._read_wire(body)
        assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS
        assert body["status"] == "success" and body["page"] == page
        assert body["rows"], "a non-empty source must never produce an empty page"
        assert body["footer"].startswith(f"{len(body['rows'])} rows returned of 160 rows total")
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        page += 1
        assert page <= 160
    fingerprint = seen[0].split("-", 1)[0]
    assert seen == [f"{fingerprint}-1.{index}" for index in range(1, 161)]


def test_oversized_figure_row_is_a_typed_refusal_without_partial_figure():
    body = agg.read_bill(_figure_rows(1, 50000), section=1, envelope=bill_tool._read_wire)
    reply = bill_tool._read_wire(body)
    assert body["status"] == "error" and body["reason"] == row_ids.ROW_TOO_LARGE
    assert body["row"] == 1 and "rows" not in body and "results" not in body
    assert "next" not in body and "x" * 100 not in row_ids.serialized(reply)
    assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS


def test_empty_page_with_an_oversized_envelope_is_refused_not_returned():
    with pytest.raises(row_ids.PageRefusal) as refusal:
        row_ids.page_of([], 1, limit=100, envelope=lambda _rows, _page, _count: "x" * 100)
    assert refusal.value.reason == row_ids.PAGE_TOO_LARGE
    result = table_rows._page_refusal({}, refusal.value)
    assert result["status"] == "error" and result["error"].startswith("page envelope ")
