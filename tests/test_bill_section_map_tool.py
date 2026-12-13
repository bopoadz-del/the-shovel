"""The bill section map is a tool the model can call: registered in the base
package, offered on the driver path, listed in the catalogue, and answering
from the bill's derived copy (``bill_aggregate.sections``) inside the
caller's project only. The store's whole-document read, which the evidence
loop still uses for an item's rows, is checked here too. Neutral workbooks
only; ``tests/test_bill_sections_one_source.py`` covers the index itself."""
from __future__ import annotations

import json
import os
import uuid

import numpy as np
import pytest

from app.agents.asleep.bill_section_map import NAME, _error
from app.agents.core import tool_registry
from app.core import bill_table_geometry as g
from app.core.rag.vector_store import get_store

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _index(project_id: str, doc_id: str, chunks: list[str]) -> None:
    store = get_store()
    store.upsert_chunks(project_id, doc_id, chunks, np.zeros((len(chunks), store.dim), dtype="float32"))


def _ids():
    tag = uuid.uuid4().hex[:8]
    return f"p-{tag}", f"d-{tag}"


TWO_SECTIONS = ["Part 1 heading\nA1 item m3 40", "A2 item m3 12", "Part 2 heading\nB1 item m3 9",
                "B2 item m3 30", "end"]


@pytest.mark.parametrize("message", ["no project in scope", "provide document_id"])
def test_error_is_a_failed_result_carrying_its_message(message):
    assert _error(message) == {"name": NAME, "ok": False,
                               "result": {"status": "error", "error": message}}


@pytest.mark.parametrize("raise_errors", [False, True])
def test_the_store_raises_on_failure_only_when_asked(monkeypatch, raise_errors):
    store = get_store()
    project_id, doc_id = _ids()
    _index(project_id, doc_id, TWO_SECTIONS)
    assert len(store.chunks_for_docs(project_id, [doc_id], all_rows=True, raise_errors=raise_errors)) == 5

    def broken():
        raise RuntimeError("db down")
    monkeypatch.setattr(store, "_session_factory", broken)
    if raise_errors:
        with pytest.raises(RuntimeError):
            store.chunks_for_docs(project_id, [doc_id], all_rows=True, raise_errors=True)
    else:
        assert store.chunks_for_docs(project_id, [doc_id], all_rows=True) == []


@pytest.mark.parametrize("hat", [None, "qaqc"])
def test_the_sleeping_tool_is_on_no_tool_list_and_in_no_catalogue(hat):
    # Owner, 13 Dec: one bill path only (bill_rows_read -> row ids ->
    # bill_rows_aggregate). The section map sleeps: not registered, not
    # offered, no catalogue entry, no retrieval-tool credit.
    from app.agents.driver import catalogue, sources, tools
    from tests.test_driver_mode import _agent

    tool_registry.load()
    assert NAME not in tool_registry.tools_of("base")
    offered = tools.offered(_agent(), "synthetic-proj", hat, ["design", "qaqc"])
    names = [(t.get("function") or {}).get("name") for t in offered]
    assert NAME not in names
    assert {"bill_rows_read", "bill_rows_aggregate"} <= set(names)
    assert f"tool:{NAME}" not in {e["id"] for e in catalogue.entries()}
    assert NAME not in sources.RETRIEVAL_TOOLS
    with open(os.path.join(ROOT, "app", "agents", "manifests", "fork.base.json"), encoding="utf-8") as fh:
        assert NAME not in json.load(fh)["available_tools"]


def _turn(monkeypatch, project_id, first_call, answer):
    """One driver turn through ``loop.stream``: the scripted model makes one
    tool call, then writes ``answer``. Returns the text the user is shown."""
    import asyncio
    import json

    from app.agents.driver import llm, loop
    from tests.test_driver_mode import _agent

    name, args = first_call
    replies = [{"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                   "name": name, "arguments": json.dumps(args)}}]},
               {"content": answer}]

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        return {"status": "success", "message": replies.pop(0)}

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await fake_call(agent, messages, offered, model=model)
        if reply["message"].get("content"):
            yield "content", reply["message"]["content"]
        yield "done", reply

    monkeypatch.setattr(llm, "call", fake_call)
    monkeypatch.setattr(llm, "stream", fake_stream)

    async def go():
        return [e async for e in loop.stream(_agent(), user_message="Which sections does the bill print?",
                                             project_id=project_id)]
    events = asyncio.run(go())
    return "".join(e.get("content", "") for e in events if e.get("type") == "token")


@pytest.mark.parametrize("raise_errors", [False, True])
@pytest.mark.parametrize("project_id, doc_ids", [(None, ["d-x"]), ("", ["d-x"]), ("p-x", None), ("p-x", [])])
def test_the_store_reads_nothing_for_no_project_or_no_documents(project_id, doc_ids, raise_errors):
    # The empty-input guard answers before any read, with or without
    # raise_errors: nothing to read is not a failure.
    store = get_store()
    assert store.chunks_for_docs(project_id, doc_ids, all_rows=True, raise_errors=raise_errors) == []



def _row(path, desc):
    return g.BillRow(section=path[-1], source_page=1, fields={
        "description": desc, "unit": "m", "quantity": "2", "rate": "10", "total": "20.00"},
        extra={}, path=tuple(path))


PIPES = [_row(("Part 1", "300MM PIPES 2.5M DEEP"), "pipe"), _row(("Part 2", "Fittings"), "bend")]
DUCTS = [_row(("Part 6", "Roads"), "asphalt"), _row(("Part 7", "450MM DUCTS 1.2M COVER"), "duct")]


@pytest.fixture
def derived(tmp_path, monkeypatch):
    """A project whose one derived bill copy is written from ``rows``."""
    from app.core import bill_derived, projects

    def make(rows):
        project_id, doc_id = _ids()
        path = str(tmp_path / f"{doc_id}.xlsx")
        g.write_bill_workbook(rows, path)
        docs = [{"id": doc_id, "original_name": "bill.xlsx", "path": path,
                 "metadata": {"derivation": bill_derived.DERIVATION, "derived_from": "src"}}]
        monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs if pid == project_id else [])
        monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
        return project_id, doc_id
    return make


@pytest.mark.parametrize("rows, answer", [
    (PIPES, "Part 1 covers 300MM pipes 2.5M deep."),
    (DUCTS, "Part 7 covers 450MM ducts with 1.2M cover."),
])
def test_a_figure_quoted_from_a_heading_path_the_tool_returned_is_shown_whole(
        monkeypatch, derived, rows, answer):
    project_id, doc_id = derived(rows)
    # The one bill path: bill_rows_read prints each section's heading.
    shown = _turn(monkeypatch, project_id, ("bill_rows_read", {"document_id": doc_id}), answer)
    assert answer in shown


@pytest.mark.parametrize("rows, answer, unbacked", [
    (PIPES, "Part 1 covers 900MM pipes 2.5M deep.", "900"),
    (DUCTS, "Part 7 covers 450MM ducts with 3.8M cover.", "3.8"),
])
def test_a_figure_in_no_heading_path_is_still_removed(monkeypatch, derived, rows, answer, unbacked):
    # The credit is for what the tool returned, not for anything written
    # after it ran.
    project_id, doc_id = derived(rows)
    shown = _turn(monkeypatch, project_id, ("bill_rows_read", {"document_id": doc_id}), answer)
    assert unbacked not in shown
