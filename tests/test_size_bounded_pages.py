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


@pytest.mark.parametrize("row_count,width_mod", [(220, 180), (95, 130)])
@pytest.mark.asyncio
async def test_every_wire_page_fits_and_concatenates_without_loss(monkeypatch, tmp_path, row_count, width_mod):
    """Covers read_table -> rows_result and _footer (nested builder + helper)."""
    rows = [["item", "quantity"]] + [
        [f"row-{index}", "x" * (index % width_mod), str(index)] for index in range(row_count)
    ]
    _install_workbook(monkeypatch, tmp_path, [("Data", rows)])
    seen = []
    page = 1
    while True:
        reply = await table_tool.handle_table_rows_read(
            _call(document_id="workbook", sheet=1, page=page))
        body = reply["result"]
        _assert_wire_page(reply, page, row_count)
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        page += 1
        assert page <= row_count
    fingerprint = seen[0].split("-", 1)[0]
    assert seen == [f"{fingerprint}-1.{index}" for index in range(2, row_count + 2)]
    assert len(seen) == len(set(seen)) == row_count
    last = body
    beyond = await table_tool.handle_table_rows_read(
        _call(document_id="workbook", sheet=1, page=last["pages"] + 50))
    assert beyond["result"]["rows"] == last["rows"]
    assert beyond["result"]["next"] == ""


@pytest.mark.parametrize("row_count,needle", [(180, "matching"), (120, "hit")])
@pytest.mark.asyncio
async def test_match_pages_keep_the_filter_and_cover_every_match(monkeypatch, tmp_path, row_count, needle):
    """Covers read_table -> match_result (nested builder)."""
    rows = [["item", "note"]] + [
        [f"row-{index}", needle + " " + "x" * (index % 150)] for index in range(row_count)
    ]
    _install_workbook(monkeypatch, tmp_path, [("Data", rows)])
    seen = []
    page = 1
    while True:
        reply = await table_tool.handle_table_rows_read(_call(
            document_id="workbook", sheet=1, match=needle, match_column="B", page=page))
        body = reply["result"]
        _assert_wire_page(reply, page, row_count)
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        assert "match=" in body["next"] and "match_column=" in body["next"]
        page += 1
    assert len(seen) == len(set(seen)) == row_count


@pytest.mark.parametrize("sheet_count", [821, 1300])
@pytest.mark.asyncio
async def test_821_sheet_workbook_index_is_fully_paged(monkeypatch, tmp_path, sheet_count):
    """Covers read_table -> index_result and _shorten_sheet (nested builder + helper)."""
    _install_workbook(monkeypatch, tmp_path, [(("Long " + "x" * 50000) if index == 0 else f"Sheet {index}", [[index]]) for index in range(sheet_count)])
    seen = []
    page = 1
    while True:
        reply = await table_tool.handle_table_rows_read(_call(document_id="workbook", page=page))
        body = reply["result"]
        _assert_wire_page(reply, page, sheet_count, "sheets")
        seen.extend(entry["sheet"] for entry in body["sheets"])
        if not body["next"]:
            break
        page += 1
        assert page <= sheet_count
    assert page > 1
    assert seen == list(range(1, sheet_count + 1))


@pytest.mark.asyncio
async def test_oversized_display_row_is_one_announced_truncated_row(monkeypatch, tmp_path):
    """Covers _shorten_line: an oversized display row is cut with an announced marker."""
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


@pytest.mark.parametrize("count,description_length", [(160, 80), (90, 200)])
def test_figure_pages_fit_the_complete_handler_envelope_without_loss(count, description_length):
    """Covers read_bill -> read_section -> section_result (nested builder)."""
    items = _figure_rows(count, description_length)
    seen = []
    page = 1
    while True:
        body = agg.read_bill(items, section=1, page=page, envelope=bill_tool._read_wire)
        reply = bill_tool._read_wire(body)
        assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS
        assert body["status"] == "success" and body["page"] == page
        assert body["rows"], "a non-empty source must never produce an empty page"
        assert body["footer"].startswith(f"{len(body['rows'])} rows returned of {count} rows total")
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        page += 1
        assert page <= count
    fingerprint = seen[0].split("-", 1)[0]
    assert seen == [f"{fingerprint}-1.{index}" for index in range(1, count + 1)]


def test_oversized_figure_row_is_a_typed_refusal_without_partial_figure():
    body = agg.read_bill(_figure_rows(1, 50000), section=1, envelope=bill_tool._read_wire)
    reply = bill_tool._read_wire(body)
    assert body["status"] == "error" and body["reason"] == row_ids.ROW_TOO_LARGE
    assert body["row"] == 1 and "rows" not in body and "results" not in body
    assert "next" not in body and "x" * 100 not in row_ids.serialized(reply)
    assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS


@pytest.mark.parametrize("limit,envelope_len", [(100, 100), (50, 200)])
def test_empty_page_with_an_oversized_envelope_is_refused_not_returned(limit, envelope_len):
    """Covers page_of's refusal raise and PageRefusal.__init__."""
    with pytest.raises(row_ids.PageRefusal) as refusal:
        row_ids.page_of([], 1, limit=limit, envelope=lambda _rows, _page, _count: "x" * envelope_len)
    assert refusal.value.reason == row_ids.PAGE_TOO_LARGE
    result = table_rows._page_refusal({}, refusal.value)
    assert result["status"] == "error" and result["error"].startswith("page envelope ")


def _sectioned_rows(count, n_sections):
    block = -(-count // n_sections)
    return [agg.SheetRow(
        path=("Bill", f"Section {min(index // block, n_sections - 1)}"), ref=f"R{index}",
        description=f"row {index} " + "x" * 200, unit="m", quantity=str(index + 1),
        rate="2", amount=str(2 * (index + 1)), pages=[index + 1],
        sheet=min(index // block, n_sections - 1),
    ) for index in range(count)]


@pytest.mark.parametrize("limit", [100, 200])
def test_a_size_bound_without_an_envelope_is_an_error_not_silently_ignored(limit):
    """Covers page_of's guard raise: a size bound needs its envelope."""
    with pytest.raises(ValueError):
        row_ids.page_of(["row one", "row two"], 1, limit=limit)


@pytest.mark.parametrize("count,n_sections", [(160, 8), (90, 4)])
def test_index_pages_fit_the_envelope_and_cover_every_section(count, n_sections):
    """Covers read_bill -> read_index -> index_result (nested builder)."""
    items = _sectioned_rows(count, n_sections)
    seen_sections = []
    page = 1
    while True:
        body = agg.read_bill(items, page=page, envelope=bill_tool._read_wire)
        reply = bill_tool._read_wire(body)
        assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS
        assert body["status"] == "success"
        assert body["sections_total"] == n_sections and body["sections"]
        if page == 1:
            assert "bill_checks" in body
        seen_sections.extend(s["section"] for s in body["sections"])
        if not body["next"]:
            break
        page += 1
        assert page <= n_sections
    assert len(seen_sections) == len(set(seen_sections)) == n_sections


@pytest.mark.parametrize("count,needle", [(160, "row 1"), (90, "row")])
def test_find_pages_fit_the_envelope_and_cover_every_match(count, needle):
    """Covers read_bill -> find_rows -> find_result (nested builder)."""
    items = _sectioned_rows(count, 4)
    expected = [i for i, r in enumerate(items) if needle in str(r.description)]
    assert expected
    seen = []
    page = 1
    while True:
        body = agg.read_bill(items, text=needle, page=page, envelope=bill_tool._read_wire)
        reply = bill_tool._read_wire(body)
        assert len(row_ids.serialized(reply)) <= row_ids.WIRE_PAGE_CHARS
        assert body["status"] == "success"
        assert body["matches_total"] == len(expected) and body["rows"]
        assert body["footer"].startswith(
            f"{len(body['rows'])} rows returned of {len(expected)} rows total")
        seen.extend(line.split(" | ", 1)[0] for line in body["rows"])
        if not body["next"]:
            break
        page += 1
        assert page <= len(expected)
    fingerprint = seen[0].split("-", 1)[0]
    block = -(-count // 4)
    assert seen == [f"{fingerprint}-{min(i // block, 3) + 1}.{i % block + 1}" for i in expected]
