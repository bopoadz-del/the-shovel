"""R19 PR 2: the document tools open the company's Master Corpus.

Two unrelated projects, each with documents of its own, and one company
Master Corpus (``MASTER_CORPUS_SOURCE_PROJECT_ID``, an invented id here):

* each project opens a Master Corpus document by name or id with
  ``fetch_document``, ``table_rows_read`` / ``table_rows_aggregate`` and
  ``bill_rows_read`` / ``bill_rows_aggregate``, the result labelled
  ``master_corpus``; its own documents are labelled ``own``;
* each lists its own documents, then the Master Corpus ones;
* neither ever opens the other's own document; a miss names the layers
  searched;
* with the variable unset nothing of the Master Corpus is reachable;
* a document of the project's own wins over a Master Corpus one of the
  same name;
* with no document named, a project's bills are its own alone.

Every document, project and figure here is made up by the test.
"""
from __future__ import annotations

import uuid

import openpyxl
import pytest

from app.agents.core import tool_registry
from app.core import bill_aggregate, bill_derived, document_ref, projects
from tests.test_bill_rows_by_id import _long_section, g


def _doc(key, name, **more):
    return {"id": key, "original_name": name, "path": None, **more}


def _sheet(path, rows):
    book = openpyxl.Workbook()
    for row in rows:
        book.active.append(row)
    book.save(path)
    return str(path)


def _text(path, words):
    path.write_text(words, encoding="utf-8")
    return str(path)


def _bill(tmp_path, key, name, source, n):
    path = str(tmp_path / f"{key}.xlsx")
    g.write_bill_workbook(_long_section(n), path)
    return _doc(key, name, path=path,
                metadata={"derivation": bill_derived.DERIVATION, "derived_from": source})


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Projects A and B and the company corpus, each holding its own rows."""
    tag = uuid.uuid4().hex[:8]
    a, b, corpus = f"pa-{tag}", f"pb-{tag}", f"corpus-{tag}"
    held = {
        a: [_doc(f"a1-{tag}", "alpha note.txt", file_path=_text(tmp_path / "a1.txt", "Alpha own words.")),
            _doc(f"a2-{tag}", "shared.txt", file_path=_text(tmp_path / "a2.txt", "The project's own copy.")),
            _doc(f"a3-{tag}", "alpha sheet.xlsx",
                 path=_sheet(tmp_path / "a3.xlsx", [["Item", "Count"], ["own", 2]]))],
        b: [_doc(f"b1-{tag}", "beta note.txt", file_path=_text(tmp_path / "b1.txt", "Beta own words.")),
            _doc(f"b2-{tag}", "beta sheet.xlsx",
                 path=_sheet(tmp_path / "b2.xlsx", [["Item", "Count"], ["beta", 6]])),
            _doc(f"b3-{tag}", "beta works.pdf"),
            _bill(tmp_path, f"b4-{tag}", "beta works.bill.xlsx", f"b3-{tag}", 2)],
        corpus: [_doc(f"c1-{tag}", "corpus note.txt",
                      file_path=_text(tmp_path / "c1.txt", "Corpus standing words.")),
                 _doc(f"c2-{tag}", "shared.txt", file_path=_text(tmp_path / "c2.txt", "The corpus copy.")),
                 _doc(f"c3-{tag}", "corpus sheet.xlsx",
                      path=_sheet(tmp_path / "c3.xlsx", [["Item", "Count"], ["first", 4], ["second", 9]])),
                 _doc(f"c4-{tag}", "corpus works.pdf"),
                 _bill(tmp_path, f"c5-{tag}", "corpus works.bill.xlsx", f"c4-{tag}", 3),
                 _bill(tmp_path, f"c6-{tag}", "corpus loose.bill.xlsx", f"gone-{tag}", 5)],
    }
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", corpus)
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "")
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: list(held.get(pid, [])))
    monkeypatch.setattr(projects, "count_documents", lambda pid, **_kw: len(held.get(pid, [])))
    monkeypatch.setattr(projects, "materialize_document_path", lambda d: d["path"])
    keys = {(pid, d["original_name"]): d["id"] for pid, docs in held.items() for d in docs}
    return {"a": a, "b": b, "corpus": corpus, "tag": tag, "keys": keys, "held": held}


async def _call(project_id, tool_name, args):
    tool_registry.load()
    return await tool_registry.get(tool_name).handler(
        tool_registry.ToolCall(agent=None, name=tool_name, args=args, project_id=project_id))


# -- the one resolver ---------------------------------------------------------

@pytest.mark.parametrize("who, layers", [
    ("a", ["own", "master_corpus"]), ("b", ["own", "master_corpus"]), ("corpus", ["own"]),
])
def test_places_are_the_project_then_its_company_corpus(world, who, layers):
    found = document_ref.places(world[who])
    assert [layer for _pid, layer in found] == layers
    assert [pid for pid, _layer in found] == [world[who], world["corpus"]][:len(layers)]


@pytest.mark.parametrize("who", ["a", "b"])
def test_places_without_a_configured_corpus_is_the_project_alone(world, monkeypatch, who):
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", "")
    assert document_ref.places(world[who]) == [(world[who], "own")]


@pytest.mark.parametrize("who, name, owner, layer", [
    ("a", "corpus note.txt", "corpus", "master_corpus"),
    ("b", "corpus sheet.xlsx", "corpus", "master_corpus"),
    ("a", "alpha note.txt", "a", "own"),
    ("a", "shared.txt", "a", "own"),
    ("b", "shared.txt", "corpus", "master_corpus"),
])
def test_locate_finds_own_first_then_the_corpus(world, who, name, owner, layer):
    doc, pid, found = document_ref.locate(world[who], name)
    assert (doc["id"], pid, found) == (world["keys"][(world[owner], name)], world[owner], layer)


@pytest.mark.parametrize("who, name", [("a", "beta note.txt"), ("b", "alpha note.txt"),
                                       ("a", "no such file")])
def test_locate_never_reaches_another_projects_own_document(world, who, name):
    assert document_ref.locate(world[who], name) == (None, world[who], "own")


@pytest.mark.parametrize("who, held_total", [("a", 3 + 6), ("b", 4 + 6)])
def test_no_such_document_names_both_places_searched(world, who, held_total):
    out = document_ref.no_such_document(world[who], "note", document_ref.places(world[who]))
    assert out["searched"] == ["own", "master_corpus"]
    assert out["documents_total"] == held_total
    assert {(d["filename"], d["layer"]) for d in out["documents"]} == {
        (n, "own") for (pid, n) in world["keys"] if pid == world[who] and "note" in n
    } | {("corpus note.txt", "master_corpus")}


# -- fetch_document -----------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["a", "b"])
@pytest.mark.parametrize("arg", ["filename", "document_id"])
async def test_each_project_fetches_a_corpus_document_by_name(world, who, arg):
    value = "corpus note.txt" if arg == "filename" else world["keys"][(world["corpus"], "corpus note.txt")]
    out = await _call(world[who], "fetch_document", {arg: value})
    assert out["ok"] is True
    assert (out["result"]["filename"], out["result"]["layer"]) == ("corpus note.txt", "master_corpus")
    assert out["result"]["content"] == "Corpus standing words."


@pytest.mark.asyncio
@pytest.mark.parametrize("who, words, layer", [
    ("a", "The project's own copy.", "own"),
    ("b", "The corpus copy.", "master_corpus"),
])
async def test_a_projects_own_document_wins_over_the_corpus_one_of_its_name(world, who, words, layer):
    out = await _call(world[who], "fetch_document", {"filename": "shared.txt"})
    assert (out["result"]["content"], out["result"]["layer"]) == (words, layer)


@pytest.mark.asyncio
@pytest.mark.parametrize("who, other", [("a", "beta note.txt"), ("b", "alpha note.txt")])
async def test_fetch_never_opens_another_projects_document(world, who, other):
    owner = "b" if who == "a" else "a"
    for value in (other, world["keys"][(world[owner], other)]):
        out = await _call(world[who], "fetch_document", {"filename": value})
        assert out["ok"] is False
        assert out["result"]["reason"] == "no_such_document_in_project"
        assert out["result"]["searched"] == ["own", "master_corpus"]
        assert other not in {d["filename"] for d in out["result"]["documents"]}


@pytest.mark.parametrize("libraries, expected", [
    ("", ["master_corpus"]),
    ("lib-one,lib-two", ["general_knowledge", "general_knowledge", "master_corpus"]),
])
def test_fetch_corpora_are_the_libraries_then_the_company_corpus(world, monkeypatch, libraries, expected):
    from app.agents.runtime import _fetch_corpora

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", libraries)
    found = _fetch_corpora(world["a"])
    assert [layer for _pid, layer in found] == expected
    assert found[-1][0] == world["corpus"]


@pytest.mark.parametrize("libraries", ["", "lib-one"])
@pytest.mark.parametrize("who", ["a", "b"])
def test_fetch_scope_is_the_retrieval_scope_with_the_corpus_layer(world, monkeypatch, libraries, who):
    """Every corpus retrieval merges into a project's turn (its own, the
    general-knowledge libraries, its company's Master Corpus) is one
    fetch_document opens, and no other."""
    from app.agents.runtime import _fetch_corpora
    from app.core.rag import retriever

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", libraries)
    retrieved = {world[who], *retriever._general_knowledge_project_ids(),
                 projects.company_corpus_id(world[who])}
    assert {world[who], *(pid for pid, _layer in _fetch_corpora(world[who]))} == retrieved


@pytest.mark.parametrize("who", ["a", "b"])
def test_fetch_document_content_reads_a_corpus_document_under_its_owner(world, monkeypatch, who):
    from app.agents.runtime import _fetch_document_content
    from app.core.rag import vector_store

    asked = []

    class _Store:
        def doc_chunk_texts(self, pid, ids):
            asked.append(pid)
            return {ids[0]: ["Indexed corpus passage."]}

    monkeypatch.setattr(vector_store, "get_store", lambda: _Store())
    monkeypatch.setattr("app.core.rag.retriever.available", lambda: True)
    content, doc, err = _fetch_document_content(world[who], "", "corpus note.txt")
    assert err is None
    assert (content["text"], content["layer"], content["source"]) == (
        "Indexed corpus passage.", "master_corpus", "chunks")
    assert asked == [world["corpus"]]


# -- list_project_documents ---------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["a", "b"])
async def test_the_list_is_own_documents_then_the_corpus(world, who):
    out = await _call(world[who], "list_project_documents", {})
    result = out["result"]
    own = [n for (pid, n) in world["keys"] if pid == world[who]]
    corpus = [n for (pid, n) in world["keys"] if pid == world["corpus"]]
    assert (result["total_documents"], result["own_documents"]) == (len(own) + len(corpus), len(own))
    listed = [(d["filename"], d.get("layer", "own")) for d in result["documents"]]
    assert listed == [(n, "own") for n in own] + [(n, "master_corpus") for n in corpus]
    assert all("layer" not in d for d in result["documents"][:len(own)])


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["a", "b"])
async def test_the_list_without_a_corpus_is_the_project_alone(world, monkeypatch, who):
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", "")
    out = await _call(world[who], "list_project_documents", {})
    own = [n for (pid, n) in world["keys"] if pid == world[who]]
    assert [d["filename"] for d in out["result"]["documents"]] == own
    assert out["result"]["own_documents"] == out["result"]["total_documents"] == len(own)


@pytest.mark.asyncio
@pytest.mark.parametrize("offset, first_layer", [(0, "own"), (3, "master_corpus")])
async def test_the_list_pages_across_the_two_layers(world, offset, first_layer):
    out = await _call(world["a"], "list_project_documents", {"offset": offset, "limit": 2})
    first = out["result"]["documents"][0]
    assert first.get("layer", "own") == first_layer
    assert out["result"]["next_offset"] == offset + 2


# -- table_rows_read / table_rows_aggregate -----------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["a", "b"])
@pytest.mark.parametrize("by", ["name", "id"])
async def test_each_project_reads_a_corpus_workbook(world, who, by):
    value = "corpus sheet.xlsx" if by == "name" else world["keys"][(world["corpus"], "corpus sheet.xlsx")]
    out = await _call(world[who], "table_rows_read", {"document_id": value, "sheet": 1})
    result = out["result"]
    assert out["ok"] is True
    assert (result["filename"], result["layer"], result["rows_total"]) == ("corpus sheet.xlsx", "master_corpus", 2)
    assert result["results"][0]["layer"] == "master_corpus"
    ids = [line.split(" | ", 1)[0] for line in result["rows"]]
    total = await _call(world[who], "table_rows_aggregate",
                        {"document_id": value, "row_ids": ids, "column": "B"})
    assert (total["result"]["count"], total["result"]["sum"], total["result"]["layer"]) == (
        2, 13.0, "master_corpus")


@pytest.mark.asyncio
@pytest.mark.parametrize("who, name", [("a", "alpha sheet.xlsx"), ("b", "beta sheet.xlsx")])
async def test_an_own_workbook_is_labelled_own(world, who, name):
    out = await _call(world[who], "table_rows_read", {"document_id": name, "sheet": 1})
    assert (out["ok"], out["result"]["layer"], out["result"]["results"][0]["layer"]) == (True, "own", "own")


@pytest.mark.asyncio
@pytest.mark.parametrize("who, other", [("a", "beta sheet.xlsx"), ("b", "alpha sheet.xlsx")])
async def test_table_rows_never_open_another_projects_workbook(world, who, other):
    owner = "b" if who == "a" else "a"
    for value in (other, world["keys"][(world[owner], other)]):
        out = await _call(world[who], "table_rows_read", {"document_id": value})
        assert out["ok"] is False
        assert (out["result"]["reason"], out["result"]["searched"]) == (
            "no_such_document_in_project", ["own", "master_corpus"])


# -- bill_rows_read / bill_rows_aggregate --------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["a", "b"])
@pytest.mark.parametrize("name", ["corpus works.pdf", "corpus works.bill.xlsx"])
async def test_each_project_reads_a_corpus_bill_named(world, who, name):
    out = await _call(world[who], "bill_rows_read", {"document_id": name, "section": 1})
    result = out["result"]
    assert out["ok"] is True
    assert (result["filename"], result["layer"]) == ("corpus works.bill.xlsx", "master_corpus")
    assert len(result["rows"]) == 3
    assert result["results"][0]["layer"] == "master_corpus"
    ids = [line.split(" | ", 1)[0] for line in result["rows"]]
    total = await _call(world[who], "bill_rows_aggregate", {"row_ids": ids, "document_id": name})
    assert total["ok"] is True
    assert [(b["layer"], b["count"]) for b in total["result"]["bills"]] == [("master_corpus", 3)]


@pytest.mark.parametrize("who, value, bill, layer", [
    ("a", "corpus works.pdf", "corpus works.bill.xlsx", "master_corpus"),
    ("b", "beta works.pdf", "beta works.bill.xlsx", "own"),
])
def test_bills_in_scope_for_a_named_document(world, who, value, bill, layer):
    docs, reply, owner, found = bill_aggregate._bills_in_scope(world[who], value)
    assert reply is None
    assert ([d["original_name"] for d in docs], found) == ([bill], layer)
    assert owner == (world["corpus"] if layer == "master_corpus" else world[who])


@pytest.mark.parametrize("who", ["a", "b"])
def test_bills_in_scope_tries_an_unresolved_value_in_the_corpus_too(world, who):
    """A derived copy may name a source that has no row of its own."""
    docs, reply, owner, layer = bill_aggregate._bills_in_scope(world[who], f"gone-{world['tag']}")
    assert reply is None
    assert ([d["original_name"] for d in docs], owner, layer) == (
        ["corpus loose.bill.xlsx"], world["corpus"], "master_corpus")


@pytest.mark.parametrize("who, reason, layer", [
    ("a", "no_derived_bill_sheet", "own"),
    ("b", None, "own"),
])
def test_with_no_document_named_the_bills_are_the_projects_own(world, who, reason, layer):
    docs, reply, owner, found = bill_aggregate._bills_in_scope(world[who], None)
    assert ((reply or {}).get("reason"), owner, found) == (reason, world[who], layer)
    assert all(d["id"] in {d2["id"] for d2 in world["held"][world[who]]} for d in docs)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name, args", [
    ("bill_rows_read", {}), ("bill_rows_aggregate", {"row_ids": ["x-1.2"]})])
async def test_a_project_without_a_bill_of_its_own_gets_none_unnamed(world, tool_name, args):
    out = await _call(world["a"], tool_name, args)
    assert out["ok"] is False
    assert out["result"]["reason"] == "no_derived_bill_sheet"


@pytest.mark.asyncio
@pytest.mark.parametrize("measure", ["quantity", "amount"])
async def test_an_id_of_another_corpus_bill_is_named_as_that_bill(world, measure):
    loose = await _call(world["a"], "bill_rows_read", {"document_id": "corpus loose.bill.xlsx", "section": 1})
    ids = [line.split(" | ", 1)[0] for line in loose["result"]["rows"]]
    out = await _call(world["a"], "bill_rows_aggregate",
                      {"row_ids": ids[:1], "measure": measure, "document_id": "corpus works.pdf"})
    refused = out["result"]["refused"]
    assert [(r["reason"], [d["filename"] for d in r["documents"]]) for r in refused] == [
        (bill_aggregate.OTHER_BILL, ["corpus loose.bill.xlsx"])]


@pytest.mark.asyncio
@pytest.mark.parametrize("who, other", [("a", "beta works.pdf"), ("b", "alpha note.txt")])
async def test_bills_never_open_another_projects_document(world, who, other):
    out = await _call(world[who], "bill_rows_read", {"document_id": other})
    assert out["ok"] is False
    assert (out["result"]["reason"], out["result"]["searched"]) == (
        "no_such_document_in_project", ["own", "master_corpus"])


@pytest.mark.parametrize("who, value, layer, rows", [
    ("b", "beta works.pdf", "own", 2),
    ("a", "corpus works.pdf", "master_corpus", 3),
    ("b", "corpus works.bill.xlsx", "master_corpus", 3),
])
def test_read_project_bill_labels_the_layer_it_read(world, who, value, layer, rows):
    out = bill_aggregate.read_project_bill(world[who], document_id=value, section=1)
    assert (out["status"], out["layer"], len(out["rows"])) == ("success", layer, rows)


# -- the variable unset: nothing of the corpus ----------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name, args", [
    ("fetch_document", {"filename": "corpus note.txt"}),
    ("table_rows_read", {"document_id": "corpus sheet.xlsx"}),
    ("bill_rows_read", {"document_id": "corpus works.pdf"}),
    ("bill_rows_aggregate", {"document_id": "corpus works.pdf", "row_ids": ["x-1.2"]}),
])
@pytest.mark.parametrize("who", ["a", "b"])
async def test_with_no_corpus_configured_none_of_it_opens(world, monkeypatch, tool_name, args, who):
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", "")
    out = await _call(world[who], tool_name, args)
    assert out["ok"] is False
    assert (out["result"]["reason"], out["result"]["searched"]) == ("no_such_document_in_project", ["own"])
