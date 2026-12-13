"""One source of bill sections: ``bill_aggregate.sections`` over the derived
copy, the index ``bill_rows_read`` uses, is what the ``bill_section_map``
tool returns; the indexed chunks are never read for it, and a bill with no
derived copy says so by its reason code. Neutral workbooks only."""
from __future__ import annotations

import pytest

from app.agents.asleep import bill_section_map as tool
from app.agents.core.tool_registry import ToolCall
from app.core import bill_aggregate as agg
from app.core import bill_table_geometry as g


def _row(path, page, ref, desc, unit="", qty="", rate="", amount=""):
    fields = {"description": desc}
    for k, v in (("unit", unit), ("quantity", qty), ("rate", rate), ("total", amount)):
        if v:
            fields[k] = v
    return g.BillRow(section=path[-1], source_page=page, fields=fields,
                     extra={"Item": ref} if ref else {}, path=tuple(path))


def _bill(paths_and_sizes):
    rows = []
    for n, (path, size) in enumerate(paths_and_sizes):
        for i in range(size):
            rows.append(_row(path, n + 1, chr(65 + i), f"item {n}-{i}", "nr", "2", "10", "20.00"))
    return rows


#: Two bills of different shape: section counts, path depths and row counts differ.
SMALL = _bill([(("Part 1", "Group a"), 2), (("Part 1", "Group b"), 3)])
LARGE = _bill([(("Part 1",), 1), (("Part 2", "Group c", "Sub x"), 4),
               (("Part 3", "Group d"), 2), (("Part 3", "Group e"), 1)])


@pytest.fixture
def project(tmp_path, monkeypatch):
    from app.core import bill_derived, projects
    from app.core.rag import vector_store

    paths = {}
    for name, rows in (("small", SMALL), ("large", LARGE)):
        paths[name] = str(tmp_path / f"{name}.xlsx")
        g.write_bill_workbook(rows, paths[name])
    broken = tmp_path / "broken.xlsx"
    broken.write_bytes(b"not a workbook")
    derived = {"derivation": bill_derived.DERIVATION}
    docs = [
        {"id": "d1", "original_name": "small.bill.xlsx", "path": paths["small"],
         "metadata": {**derived, "derived_from": "s1"}},
        {"id": "d2", "original_name": "large.bill.xlsx", "path": paths["large"],
         "metadata": {**derived, "derived_from": "s2"}},
        {"id": "d3", "original_name": "gone.bill.xlsx", "path": "",
         "metadata": {**derived, "derived_from": "s3"}},
        {"id": "d4", "original_name": "broken.bill.xlsx", "path": str(broken),
         "metadata": {**derived, "derived_from": "s4"}},
        {"id": "s5", "original_name": "plain.pdf", "path": "", "metadata": {}},
    ]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])

    def no_chunks(*_a, **_kw):
        raise AssertionError("the chunk store is never a source of sections")

    monkeypatch.setattr(vector_store, "get_store", no_chunks)
    return paths


def _call(args, project_id="p"):
    from app.agents.runtime import Agent
    agent = Agent(name="t", description="t", system_prompt="t", allowed_blocks=[])
    return ToolCall(agent=agent, name=tool.NAME, args=args, project_id=project_id)


def _expected(path):
    found = agg.sections(agg.join_page_continuations(agg.read_sheet_rows(path)))
    return [{"section": s.number, "path": list(s.path), "rows": len(s.rows)} for s in found]


@pytest.mark.asyncio
@pytest.mark.parametrize("document_id, name", [("d1", "small"), ("s2", "large")],
                         ids=["by-own-id", "by-source-id"])
async def test_the_tool_returns_the_derived_copys_section_index(project, document_id, name):
    out = await tool.handle_bill_section_map(_call({"document_id": document_id}))
    assert out["ok"] is True
    (bill,) = out["result"]["bills"]
    assert bill["sections"] == _expected(project[name])
    assert bill["sections_total"] == len(bill["sections"])
    # No row text leaves the tool: number, path and count only.
    assert all(set(s) == {"section", "path", "rows"} for s in bill["sections"])


@pytest.mark.asyncio
async def test_two_bills_give_different_indexes(project):
    small = (await tool.handle_bill_section_map(_call({"document_id": "d1"})))["result"]
    large = (await tool.handle_bill_section_map(_call({"document_id": "d2"})))["result"]
    a, b = small["bills"][0]["sections"], large["bills"][0]["sections"]
    assert len(a) != len(b)
    assert {len(s["path"]) for s in a} != {len(s["path"]) for s in b}


@pytest.mark.asyncio
@pytest.mark.parametrize("document_id", ["d1", "d2"])
async def test_each_section_number_is_the_one_bill_rows_read_takes(project, document_id):
    out = await tool.handle_bill_section_map(_call({"document_id": document_id}))
    for s in out["result"]["bills"][0]["sections"]:
        read = agg.read_project_bill("p", document_id=document_id, section=s["section"])
        assert read["status"] == "success"
        assert len(read["rows"]) == s["rows"]
        assert read["heading"][-len(s["path"]):] == s["path"]


@pytest.mark.asyncio
async def test_control_the_index_is_read_through_bill_aggregate_sections(project, monkeypatch):
    """Control: with ``bill_aggregate.sections`` replaced, the tool's index
    changes with it, so the tool holds no copy of its own."""
    monkeypatch.setattr(agg, "sections", lambda items: [])
    out = await tool.handle_bill_section_map(_call({"document_id": "d2"}))
    assert out["result"]["bills"][0]["sections"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("document_id, reason", [
    ("d3", agg.NO_READABLE_BYTES),
    ("d4", agg.UNREADABLE_SHEET),
], ids=["no-bytes", "not-a-workbook"])
async def test_an_unreadable_copy_is_told_by_its_reason(project, document_id, reason):
    out = await tool.handle_bill_section_map(_call({"document_id": document_id}))
    (bill,) = out["result"]["bills"]
    assert bill["status"] == "error" and bill["reason"] == reason
    assert "sections" not in bill


@pytest.mark.asyncio
async def test_no_derived_copy_is_a_plain_reason_not_an_empty_list(project):
    out = await tool.handle_bill_section_map(_call({"document_id": "s5"}))
    assert out["ok"] is False
    assert out["result"] == {"status": "error", "reason": agg.NO_DERIVED_SHEET}


@pytest.mark.asyncio
@pytest.mark.parametrize("project_id, args", [("", {"document_id": "d1"}), ("p", {})])
async def test_missing_project_or_document_is_refused(project, project_id, args):
    out = await tool.handle_bill_section_map(_call(args, project_id))
    assert out["ok"] is False and out["result"]["status"] == "error"


def test_the_evidence_loop_reads_no_section_index():
    """The bill-rows action no longer imports the heading-regex reader."""
    from app.core.rag import evidence_actions

    for name in ("section_map", "named_sections", "in_named_span", "section_label",
                 "bill_section_maps", "_named_by_doc", "_scope_to_named_sections",
                 "_tag_sections"):
        assert not hasattr(evidence_actions, name), name
