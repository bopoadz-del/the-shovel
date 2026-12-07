"""One name for a document (``app.core.document_ref``): its key or its exact
stored name, for every document tool; anything else is "no such document"
with the project's names and keys. Every document here is made up in the test."""
from __future__ import annotations

import uuid

import numpy as np
import openpyxl
import pytest

from app.agents.core import tool_registry
from app.core import bill_derived, document_ref, projects
from app.core.rag.vector_store import get_store
from tests.test_bill_rows_by_id import _long_section, g


def _doc(key, name, **more):
    return {"id": key, "original_name": name, **more}


PAIR = [_doc("k-1", "kiln log.xlsx"), _doc("k-2", "Orchard notes.txt")]


@pytest.mark.parametrize("value, key", [
    ("k-1", "k-1"), ("kiln log.xlsx", "k-1"), ("Orchard notes.txt", "k-2"), (" k-2 ", "k-2"),
])
def test_resolve_takes_a_key_or_the_exact_stored_name(value, key):
    assert document_ref.resolve(PAIR, value)["id"] == key


@pytest.mark.parametrize("value", ["kiln log", "orchard notes.txt", "k", "", "  ", None, 7])
def test_resolve_matches_nothing_similar(value):
    assert document_ref.resolve(PAIR, value) is None


@pytest.mark.parametrize("blank", ["", "  ", None])
def test_resolve_never_takes_a_blank_for_an_unnamed_document(blank):
    assert document_ref.resolve([_doc("u", ""), _doc("v", None)], blank) is None


@pytest.mark.parametrize("value, key", [("k-2", "k-2"), ("kiln log.xlsx", "k-1"), ("kiln", None)])
def test_find_asks_the_projects_own_documents(monkeypatch, value, key):
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: PAIR if pid == "p" else [])
    assert (document_ref.find("p", value) or {}).get("id") == key
    assert document_ref.find("other", value) is None


@pytest.mark.parametrize("docs, key", [
    ([_doc("a", "twin"), _doc("b", "twin")], "b"),
    ([_doc("a", "twin"), _doc("b", "twin", retrieval_visible=False)], "a"),
    ([_doc("a", "twin", retrieval_visible=False)], "a"),
    # A key is asked before any name, even a name spelled like the key.
    ([_doc("twin", "first"), _doc("b", "twin")], "twin"),
])
def test_resolve_under_one_name(docs, key):
    assert document_ref.resolve(docs, "twin")["id"] == key


@pytest.mark.parametrize("held, listed", [(0, 0), (3, 3), (40, 40), (47, 40)])
def test_no_such_document_lists_a_bounded_newest_first_register(monkeypatch, held, listed):
    docs = [_doc(f"k{i}", f"n{i}") for i in range(held)]
    docs.append(_doc("gone", "hidden", retrieval_visible=False))
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    out = document_ref.no_such_document("p")
    assert (out["status"], out["reason"]) == ("error", "no_such_document_in_project")
    assert out["error"] == "no such document in this project"
    assert out["documents_total"] == held
    assert out["documents"] == [{"document_id": f"k{i}", "filename": f"n{i}"}
                                for i in range(held - 1, held - 1 - listed, -1)]


@pytest.fixture
def shelf(monkeypatch, tmp_path):
    """A project holding a workbook, a text file, and a bill with its derived
    copy; every one is reachable by key and by name."""
    book = openpyxl.Workbook()
    book.active.title = "Kiln"
    for row in (["Batch", "Trays"], ["first", 4], ["second", 9]):
        book.active.append(row)
    book.save(tmp_path / "kiln.xlsx")
    g.write_bill_workbook(_long_section(3), str(tmp_path / "lane.xlsx"))
    (tmp_path / "orchard.txt").write_text("Pear rows are pruned in winter.", encoding="utf-8")
    tag = uuid.uuid4().hex[:8]
    docs = [
        _doc(f"w-{tag}", "kiln log.xlsx", path=str(tmp_path / "kiln.xlsx"),
             file_path=str(tmp_path / "kiln.xlsx")),
        _doc(f"t-{tag}", "orchard.txt", file_path=str(tmp_path / "orchard.txt"), path=None),
        _doc(f"s-{tag}", "lane works.pdf", path=None),
        _doc(f"d-{tag}", "lane works.bill.xlsx", path=str(tmp_path / "lane.xlsx"),
             metadata={"derivation": bill_derived.DERIVATION, "derived_from": f"s-{tag}"}),
    ]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    monkeypatch.setattr(projects, "count_documents", lambda pid, **_kw: len(docs))
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    return f"p-{tag}", {d["original_name"]: d["id"] for d in docs}


async def _call(project_id, tool_name, args):
    tool_registry.load()
    return await tool_registry.get(tool_name).handler(
        tool_registry.ToolCall(agent=None, name=tool_name, args=args, project_id=project_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("args, returned", [({}, 4), ({"limit": 200}, 4)])
async def test_the_list_gives_each_key_beside_its_name(shelf, args, returned):
    project_id, keys = shelf
    out = await _call(project_id, "list_project_documents", args)
    assert out["result"]["returned"] == returned
    assert {d["filename"]: d["document_id"] for d in out["result"]["documents"]} == keys


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name, name, args", [
    ("fetch_document", "orchard.txt", {}),
    ("fetch_document", "kiln log.xlsx", {}),
    ("table_rows_read", "kiln log.xlsx", {}),
    ("table_rows_read", "kiln log.xlsx", {"sheet": 1}),
    ("table_rows_read", "kiln log.xlsx", {"sheet": 1, "match": "second"}),
    ("bill_rows_read", "lane works.pdf", {}),
    ("bill_rows_read", "lane works.bill.xlsx", {"section": 1}),
])
async def test_a_read_by_name_is_the_read_by_key(shelf, tool_name, name, args):
    project_id, keys = shelf
    by_key = await _call(project_id, tool_name, {"document_id": keys[name], **args})
    by_name = await _call(project_id, tool_name, {"document_id": name, **args})
    assert by_key["ok"] is True
    assert by_name == by_key


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["orchard.txt", "kiln log.xlsx"])
async def test_fetch_takes_either_through_its_filename_argument(shelf, name):
    project_id, keys = shelf
    for value in (name, keys[name]):
        out = await _call(project_id, "fetch_document", {"filename": value})
        assert out["result"]["document_id"] == keys[name]


@pytest.mark.asyncio
@pytest.mark.parametrize("measure", ["quantity", "amount"])
async def test_both_totals_take_the_name(shelf, measure):
    project_id, keys = shelf
    read = await _call(project_id, "bill_rows_read", {"section": 1})
    ids = [line.split(" | ", 1)[0] for line in read["result"]["rows"]]
    bill = [await _call(project_id, "bill_rows_aggregate",
                        {"row_ids": ids, "measure": measure, "document_id": v})
            for v in (keys["lane works.pdf"], "lane works.pdf")]
    assert bill[1] == bill[0] and bill[0]["ok"] is True
    rows = await _call(project_id, "table_rows_read", {"document_id": keys["kiln log.xlsx"], "sheet": 1})
    ids = [line.split(" | ", 1)[0] for line in rows["result"]["rows"]]
    table = [await _call(project_id, "table_rows_aggregate",
                         {"row_ids": ids, "column": "B", "document_id": v})
             for v in (keys["kiln log.xlsx"], "kiln log.xlsx")]
    assert table[1] == table[0]
    assert (table[0]["result"]["count"], table[0]["result"]["sum"]) == (2, 13.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name, args", [
    ("fetch_document", {}),
    ("table_rows_read", {}),
    ("table_rows_aggregate", {"row_ids": ["x-1.2"], "column": "B"}),
    ("bill_rows_read", {}),
    ("bill_rows_aggregate", {"row_ids": ["x-1.2"]}),
    ("bill_section_map", {}),
])
@pytest.mark.parametrize("value", ["kiln log", "no-such-key"])
async def test_a_value_that_names_nothing_is_no_such_document(shelf, tool_name, args, value):
    project_id, keys = shelf
    out = await _call(project_id, tool_name, {"document_id": value, **args})
    assert out["ok"] is False
    result = out["result"]
    assert result["reason"] == "no_such_document_in_project"
    assert {d["filename"]: d["document_id"] for d in result["documents"]} == keys
    assert "bill" not in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["bill_rows_read", "bill_rows_aggregate"])
@pytest.mark.parametrize("name", ["kiln log.xlsx", "orchard.txt"])
async def test_a_real_document_with_no_bill_still_says_so(shelf, tool_name, name):
    project_id, _keys = shelf
    out = await _call(project_id, tool_name, {"document_id": name, "row_ids": ["x-1.2"]})
    assert out["result"]["reason"] == "no_derived_bill_sheet"


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [
    ["Bill No. 1 Drains\nA1 Pipe m 8"],
    ["Bill No. 2 Kerbs\nB1 Kerb m 3", "Bill No. 3 Signs\nC1 Post nr 2"],
])
async def test_the_section_map_takes_the_name(shelf, chunks):
    project_id, keys = shelf
    key = keys["lane works.pdf"]
    store = get_store()
    store.upsert_chunks(project_id, key, chunks, np.zeros((len(chunks), store.dim), dtype="float32"))
    by_key = await _call(project_id, "bill_section_map", {"document_id": key})
    by_name = await _call(project_id, "bill_section_map", {"document_id": "lane works.pdf"})
    assert by_key["ok"] is True and len(by_key["result"]["results"]) == len(chunks)
    assert by_name == by_key


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["orchard.txt", "kiln log.xlsx"])
async def test_a_real_document_with_no_indexed_text_is_not_called_missing(shelf, name):
    project_id, _keys = shelf
    out = await _call(project_id, "bill_section_map", {"document_id": name})
    assert out["result"] == {"status": "error",
                             "error": "no indexed text for that document in this project"}


@pytest.mark.parametrize("language", ["en", "ar"])
def test_the_new_reason_is_worded(language):
    from app.agents.core.computed_answer import REASONS

    assert REASONS[language][document_ref.NO_DOCUMENT]
