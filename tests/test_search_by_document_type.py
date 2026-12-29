"""``search_project_documents`` with ``doc_type``: the search is kept to the
documents the register types so, in the project's own documents and in its
company's Master Corpus, whatever else the project holds.

Whole path: the tool, the search function and the real store of a temporary
database hold invented documents; only the project-wide ranking is a stand-in,
so a pool the wanted type is missing from can be given exactly.
"""
from __future__ import annotations

import json
import uuid

import pytest

from app.agents.base.tools import handle_search_project_documents
from app.agents.driver import catalogue, step_lines
from app.agents.driver import catalogue_files as cf
from app.agents.driver import kernel_packs
from app.core import doc_index, document_ref, projects
from app.core.rag import retrieval_worker, retriever
from app.core.rag.vector_store import Chunk, VectorStore

QUERY = "qzballast layers"


def _add(pid, name, doc_type, visible=True):
    doc = projects.add_document(pid, name, f"s_{uuid.uuid4().hex}_{name}", f"/nowhere/{name}", 10)
    with projects.SessionLocal() as session:
        row = session.get(projects.Document, doc["id"])
        row.doc_type, row.retrieval_visible = doc_type, visible
        session.commit()
    return doc["id"]


def _chunk(chunk_id, doc_id, score, pid, layer="own", page=None):
    c = Chunk(chunk_id=chunk_id, project_id=pid, doc_id=doc_id, chunk_index=0,
              text=f"{QUERY} {chunk_id}", score=score, page=page)
    c.layer = layer
    return c


class _Call:
    name, search_turn, conversation_id = "search_project_documents", None, None

    def __init__(self, project_id, **args):
        self.project_id, self.args = project_id, {"query": QUERY, **args}


@pytest.fixture
def world(monkeypatch):
    """A project and its company corpus; what the project's ranking gives is
    ``pool``, what the store gives for one place's documents is ``store``."""
    own, corpus = (projects.create_project(f"{n} {uuid.uuid4().hex[:6]}")["id"] for n in ("Own", "Corpus"))
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", corpus)
    w = {"own": own, "corpus": corpus, "pool": [], "store": {}, "asked": [],
         "spec": _add(own, "volume 1.pdf", "qzspec"), "spec_2": _add(own, "volume 2.pdf", "QzSpec"),
         "hidden": _add(own, "volume 1 old.pdf", "qzspec", visible=False),
         "drawing": _add(own, "sheet 1.pdf", "qzdrawing"),
         "library": _add(corpus, "volume 9.pdf", "qzspec"),
         "library_drawing": _add(corpus, "sheet 9.pdf", "qzdrawing")}

    def bm25_search(_self, project_id, _query, k=50, doc_ids=None):
        w["asked"].append((project_id, sorted(doc_ids)))
        return list(w["store"].get(project_id, []))[:k]

    monkeypatch.setattr(VectorStore, "bm25_search", bm25_search)
    monkeypatch.setattr(retriever, "retrieve_with_filter", lambda q, pid, k, **_kw: (list(w["pool"]), 0))
    monkeypatch.setattr(retrieval_worker, "enabled", lambda: False)
    monkeypatch.setattr(doc_index, "_load_index", lambda _pid: {"documents": []})
    return w


# ── the documents of one type ────────────────────────────────────────────

@pytest.mark.parametrize("asked, own, library", [
    ("qzspec", ["spec", "spec_2"], ["library"]),
    (" QZDRAWING ", ["drawing"], ["library_drawing"]),
    ("no such type", [], []),
    ("", [], []),
])
def test_the_visible_documents_of_a_type_in_each_place_and_every_type_counted(world, asked, own, library):
    found, counts = document_ref.of_type(world["own"], asked)
    wanted = [(world["own"], "own", sorted(world[n] for n in own)),
              (world["corpus"], "master_corpus", sorted(world[n] for n in library))]
    assert [(o, layer, sorted(ids)) for o, layer, ids in found] == [p for p in wanted if p[2]]
    assert counts == {"qzspec": 2, "QzSpec": 1, "qzdrawing": 2}


# ── the search ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("asked, names, library", [
    ("qzspec", ["spec", "spec_2"], "library"), ("QzDrawing", ["drawing"], "library_drawing")])
async def test_the_store_ranks_exactly_that_types_documents_in_each_place(world, asked, names, library):
    other = "drawing" if "spec" in names else "spec"
    world["pool"] = [_chunk(f"p{i}", world[other], 0.9 - i / 100, world["own"]) for i in range(20)]
    world["store"] = {
        world["own"]: [_chunk("own-1", world[names[-1]], -3.0, world["own"], page=7)],
        world["corpus"]: [_chunk("lib-1", world[library], -9.0, world["corpus"])]}
    result = (await handle_search_project_documents(_Call(world["own"], doc_type=asked)))["result"]
    assert world["asked"] == [(world["own"], sorted(world[n] for n in names)), (world["corpus"], [world[library]])]
    # Twenty better-scored passages of another type push neither row out.
    assert [(r["document_id"], r["origin"]) for r in result["results"]] == [
        (world[names[-1]], "own"), (world[library], "master_corpus")]
    assert {r["doc_type"].lower() for r in result["results"]} == {asked.lower()}
    assert result["results"][0]["pages"] == [7]
    assert result["searched"] == (f"the {len(names) + 1} documents of type {asked} in this project "
                                  "and the company's library")


@pytest.mark.parametrize("scores", [(-9.0, -3.0), (4.0, 31.0)])
def test_the_projects_ranking_comes_first_then_the_stores_in_its_own_order(world, scores):
    """The two score on different scales (the store's may be negative, or far
    above one): neither the rows nor the passages inside one are sorted by
    score across them, and the store's order is kept whichever way it runs."""
    third = _add(world["own"], "volume 3.pdf", "qzspec")
    world["pool"] = [_chunk("held-low", world["spec"], 0.2, world["own"]),
                     _chunk("held-high", world["spec_2"], 0.6, world["own"])]
    world["store"] = {world["own"]: [
        _chunk("held-low", world["spec"], scores[1], world["own"]),
        _chunk("more", world["spec"], scores[1], world["own"]),
        _chunk("first", third, scores[0], world["own"]), _chunk("second", third, scores[1], world["own"])],
        world["corpus"]: [_chunk("lib", world["library"], scores[1], world["corpus"], "master_corpus")]}
    rows, trace = doc_index._search_project_documents_traced(world["own"], QUERY, 5, doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world["spec_2"], world["spec"], third, world["library"]]
    assert rows[1]["snippet"].index("held-low") < rows[1]["snippet"].index("more")
    assert rows[2]["snippet"].index("first") < rows[2]["snippet"].index("second")
    assert [c["chunk_id"] for c in trace["chunks"]].count("held-low") == 1


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("library, top_k, names", [
    (9.0, 5, ["spec", "library", "spec_2", "third"]),    # the best of all: after the project's first only
    (6.0, 5, ["spec", "spec_2", "library", "third"]),
    (2.0, 5, ["spec", "spec_2", "third", "library"]),    # a weak one passes nobody
    (5.0, 5, ["spec", "spec_2", "third", "library"]),    # as strong as the third: the project's goes first
    (9.0, 2, ["spec", "library"]), (2.0, 2, ["spec", "spec_2"]),
])
def test_a_library_document_stands_where_its_words_place_it(world, sign, library, top_k, names):
    """On both databases' scales (SQLite's score is negative)."""
    world["third"] = _add(world["own"], "volume 3.pdf", "qzspec")
    own = [("spec", 8.0), ("spec_2", 7.0), ("third", 5.0)]
    world["store"] = {
        world["own"]: [_chunk(n, world[n], sign * score, world["own"]) for n, score in own],
        world["corpus"]: [_chunk("lib", world["library"], sign * library, world["corpus"])]}
    rows, _ = doc_index._search_project_documents_traced(world["own"], QUERY, top_k, doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world[n] for n in names]


@pytest.mark.parametrize("ranked, words, order", [
    # found by meaning only ("m"): it cannot be compared, so it stays ahead
    (["m", "a", "b", "L"], [("a", 8), ("b", 3), ("L", 5)], ["m", "a", "L", "b"]),
    (["a", "b", "L", "M"], [("a", 4), ("b", 3), ("L", 6), ("M", 9)], ["a", "M", "L", "b"]),   # two of the library
    (["L", "a", "b"], [("a", 8), ("b", 7), ("L", 1)], ["L", "a", "b"]),                       # never moved down
    (["a", "L"], [("a", 8)], ["a", "L"]), (["L"], [("L", 2)], ["L"]), ([], [("L", 2)], []),
    # a stronger one of the library's does not push the next below a weaker one of the project's
    (["a", "b", "c", "d", "L", "M"], [("a", 8), ("b", 6), ("c", 4), ("d", 1), ("L", 9), ("M", 5)],
     ["a", "L", "b", "M", "c", "d"]),
    (["a", "b", "c", "L", "M", "N"], [("a", 9), ("b", 7), ("c", 5), ("L", 8), ("M", 6), ("N", 4)],
     ["a", "L", "b", "M", "c", "N"]),
    (["L", "a", "b", "M"], [("L", 2), ("a", 5), ("b", 3), ("M", 9)], ["L", "M", "a", "b"]),
    (["a", "L", "b", "M"], [("a", 9), ("L", 1), ("b", 5), ("M", 7)], ["a", "M", "L", "b"]),
])
def test_only_the_librarys_documents_move_and_only_up(ranked, words, order):
    passages = [_chunk(f"{d}1", d, -float(score), "p", "own" if d.islower() else "master_corpus")
                for d, score in words]
    assert doc_index._with_the_library_placed(ranked, passages) == order


@pytest.mark.parametrize("handed, names", [
    ((), ["spec", "library", "spec_2"]), (("lib-strong",), ["spec", "spec_2", "library"])])
def test_a_library_document_is_placed_by_the_passages_still_to_hand(world, handed, names):
    world["store"] = {
        world["own"]: [_chunk("s", world["spec"], -8.0, world["own"]), _chunk("s2", world["spec_2"], -7.0, world["own"])],
        world["corpus"]: [_chunk("lib-strong", world["library"], -9.0, world["corpus"]),
                          _chunk("lib-weak", world["library"], -1.0, world["corpus"])]}
    rows, _ = doc_index._search_project_documents_traced(
        world["own"], QUERY, 5, frozenset(handed), doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world[n] for n in names]


@pytest.mark.parametrize("top_k, rounds, names", [
    (1, 1, ["spec"]), (2, 2, ["spec", "spec_2"]), (5, 3, ["spec", "spec_2", "third"])])
def test_one_long_document_does_not_push_the_others_out(world, monkeypatch, top_k, rounds, names):
    """Each of the first two holds more matching passages than one ranking
    gives: the rest are ranked again without them, only while rows are short."""
    world["third"] = _add(world["own"], "volume 3.pdf", "qzspec")
    held = [_chunk(f"{n}-{i}", world[n], -score, world["own"])
            for n, score, many in (("spec", 8.0, 99), ("spec_2", 7.0, 99), ("third", 5.0, 1)) for i in range(many)]
    asked = []

    def bm25_search(_self, project_id, _query, k=50, doc_ids=None):
        if project_id != world["own"]:
            return []
        asked.append(set(doc_ids))
        return [c for c in held if c.doc_id in asked[-1]][:k]

    monkeypatch.setattr(VectorStore, "bm25_search", bm25_search)
    rows, _ = doc_index._search_project_documents_traced(world["own"], QUERY, top_k, doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world[n] for n in names]
    every = [world[n] for n in ("spec", "spec_2", "third")]
    assert asked == [set(every[n:]) for n in range(rounds)]


@pytest.mark.parametrize("long_ones, rounds", [(4, 5), (7, 5)])
def test_the_documents_are_ranked_again_at_most_five_times(world, monkeypatch, long_ones, rounds):
    names = [f"volume {i}.pdf" for i in range(10, 10 + long_ones)]
    ids = [world["spec"], *(_add(world["own"], n, "qzspec") for n in names)]
    held = [_chunk(f"{d}-{i}", d, -9.0, world["own"]) for d in ids for i in range(99)]
    asked = []

    def bm25_search(_self, project_id, _query, k=50, doc_ids=None):
        asked.append(project_id)
        return [c for c in held if project_id == world["own"] and c.doc_id in doc_ids][:k]

    monkeypatch.setattr(VectorStore, "bm25_search", bm25_search)
    rows, _ = doc_index._search_project_documents_traced(world["own"], QUERY, 20, doc_type="qzspec")
    assert (asked.count(world["own"]), len(rows)) == (rounds, rounds)


@pytest.mark.parametrize("handed", [1, 3])
def test_a_document_already_handed_is_not_counted_as_found(world, monkeypatch, handed):
    short = [_add(world["own"], f"short {i}.pdf", "qzspec") for i in range(6)]
    held = [_chunk(f"s{i}", d, -9.0 + i / 10, world["own"]) for i, d in enumerate(short[:handed])]
    held += [_chunk(f"long-{i}", world["spec"], -5.0, world["own"]) for i in range(99)]
    held += [_chunk(f"t{i}", d, -2.0, world["own"]) for i, d in enumerate(short[handed:])]
    monkeypatch.setattr(VectorStore, "bm25_search", lambda _s, pid, _q, k=50, doc_ids=None: [
        c for c in held if pid == world["own"] and c.doc_id in doc_ids][:k])
    rows, _ = doc_index._search_project_documents_traced(
        world["own"], QUERY, handed + 1, frozenset(f"s{i}" for i in range(handed)), doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world["spec"], *short[handed:]][:handed + 1]


@pytest.mark.parametrize("others", [2, 4])
def test_a_document_partly_handed_still_gives_its_other_passages(world, monkeypatch, others):
    """Its best page was handed earlier in the turn; a long document's many
    passages stand between that page and the ones still to give."""
    docs = [_add(world["own"], f"short {i}.pdf", "qzspec") for i in range(others)]
    held = [_chunk(f"best-{i}", d, -9.0, world["own"]) for i, d in enumerate(docs)]
    held += [_chunk(f"long-{i}", world["spec"], -5.0, world["own"]) for i in range(99)]
    held += [_chunk(f"rest-{i}", d, -2.0, world["own"]) for i, d in enumerate(docs)]
    monkeypatch.setattr(VectorStore, "bm25_search", lambda _s, pid, _q, k=50, doc_ids=None: [
        c for c in held if pid == world["own"] and c.doc_id in doc_ids][:k])
    handed = frozenset(f"best-{i}" for i in range(others))
    rows, trace = doc_index._search_project_documents_traced(world["own"], QUERY, 5, handed, doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world["spec"], *docs]
    ids = [c["chunk_id"] for c in trace["chunks"] + trace["not_handed"]]
    assert len(ids) == len(set(ids)) and {f"rest-{i}" for i in range(others)} <= set(ids)


@pytest.mark.parametrize("fails", [False, True])
def test_the_projects_own_ranking_still_answers_when_the_stores_fails(world, monkeypatch, fails):
    world["pool"] = [_chunk("p1", world["spec"], 0.5, world["own"]), _chunk("p2", world["drawing"], 0.9, world["own"])]
    world["store"] = {world["own"]: [_chunk("s1", world["spec_2"], -2.0, world["own"])]}
    if fails:
        monkeypatch.setattr(VectorStore, "bm25_search", lambda *_a, **_kw: 1 / 0)
    rows, _ = doc_index._search_project_documents_traced(world["own"], QUERY, 5, doc_type="qzspec")
    assert [r["document_id"] for r in rows] == [world["spec"]] + ([] if fails else [world["spec_2"]])


@pytest.mark.parametrize("layer, builds", [("own", False), ("master_corpus", True)])
def test_a_project_whose_other_types_are_indexed_is_not_indexed_again(world, monkeypatch, layer, builds):
    """Nothing of the type found is not "this project has no index": its rows
    of other types say it has one. Rows of the company's corpus alone do not."""
    pools = iter([[_chunk("p1", world["drawing"], 0.9, world["own"], layer)],
                  [_chunk("p2", world["spec"], 0.4, world["own"])]])
    monkeypatch.setattr(retriever, "retrieve_with_filter", lambda q, pid, k, **_kw: (next(pools), 0))
    monkeypatch.setattr(doc_index, "_load_index", lambda _pid: None)
    built = []
    monkeypatch.setattr(doc_index, "index_document", lambda _pid, did: built.append(did))
    rows, _ = doc_index._search_project_documents_traced(world["own"], QUERY, 5, doc_type="qzspec")
    assert bool(built) is builds
    # The search after the build is kept to the type as well.
    assert [r["document_id"] for r in rows] == ([world["spec"]] if builds else [])


@pytest.mark.parametrize("asked", ["no such type", "qzspe"])
async def test_a_type_the_register_does_not_hold_is_answered_with_the_types_there_are(world, asked):
    reply = await handle_search_project_documents(_Call(world["own"], doc_type=asked))
    assert reply == {"name": "search_project_documents", "ok": True, "result": {
        "results": [], "passages_found": 0, "matching_documents": 0, "searched": f"documents of type {asked}",
        "types": {"qzspec": 2, "QzSpec": 1, "qzdrawing": 2}}}
    assert world["asked"] == []


@pytest.mark.parametrize("asked", ["qzspec", "no such type"])
async def test_one_documents_search_is_the_same_with_a_type_beside_it(world, monkeypatch, asked):
    monkeypatch.setattr(doc_index, "_passages_of_type", lambda *_a: pytest.fail("searched by type"))
    world["pool"] = [_chunk("p1", world["spec"], 0.5, world["own"])]
    world["store"] = {world["own"]: [_chunk("d1", world["drawing"], -2.0, world["own"]),
                                     _chunk("d2", world["drawing"], -1.0, world["own"])]}
    plain, typed = [await handle_search_project_documents(_Call(world["own"], document_id=world["drawing"], **more))
                    for more in ({}, {"doc_type": asked})]
    assert typed == plain and len(plain["result"]["results"]) == 2
    assert plain["result"]["searched"] == f"the document {world['drawing']}"


@pytest.mark.parametrize("given", [{}, {"doc_type": "  "}])
async def test_without_a_type_the_search_is_called_as_before(world, monkeypatch, given):
    """The inner function is called with its old arguments, by position, and
    neither the register nor the store is asked for a type."""
    seen = []

    def traced(*args, **kwargs):
        seen.append((args, kwargs))
        return [], {"chunks": []}

    monkeypatch.setattr(doc_index, "_search_project_documents_traced", traced)
    monkeypatch.setattr(document_ref, "of_type", lambda *_a: pytest.fail("the register was asked for a type"))
    result = (await handle_search_project_documents(_Call(world["own"], **given)))["result"]
    assert seen == [((world["own"], QUERY, 5, frozenset(), None, False), {})]
    assert result["searched"].startswith("every indexed document of this project")


@pytest.mark.parametrize("doc_type, passed", [(None, {}), ("qzspec", {"doc_type": "qzspec"})])
def test_the_type_reaches_the_search_through_the_worker(monkeypatch, doc_type, passed):
    seen = []
    monkeypatch.setattr(doc_index, "_search_project_documents_traced",
                        lambda *args, **kwargs: seen.append((args, kwargs)) or ([], {}))
    retrieval_worker.search_documents_job("p1", QUERY, 5, None, frozenset(), None, False, doc_type)
    assert seen == [(("p1", QUERY, 5, frozenset(), None, False), passed)]


@pytest.mark.parametrize("subject_passes", [True, False])
async def test_the_type_travels_beside_the_other_scopes(monkeypatch, subject_passes):
    seen = []
    monkeypatch.setattr(doc_index, "_search_project_documents_traced",
                        lambda *args: seen.append(args) or ([], {}))
    monkeypatch.setattr(retrieval_worker, "enabled", lambda: False)
    await doc_index.search_project_documents("p1", QUERY, subject_passes=subject_passes, doc_type="qzspec")
    assert seen == [("p1", QUERY, 5, frozenset(), None, subject_passes, "qzspec")]


# ── what the model and the reader are told ───────────────────────────────

@pytest.mark.parametrize("tool", ["search_project_documents", "list_project_documents"])
def test_the_offer_and_the_registry_both_carry_the_type(tool):
    from app.agents.core import tool_registry
    from app.agents.runtime import Agent

    agent = Agent(name="a", description="d", system_prompt="s", allowed_blocks=[])
    offered = {t["function"]["name"]: t["function"]["parameters"] for t in agent.tool_definitions(project_id="p1")}
    assert offered[tool]["properties"]["doc_type"]["type"] == "string"
    assert "doc_type" not in offered[tool].get("required", [])
    assert tool_registry.get(tool).params["doc_type"].for_reader


@pytest.mark.parametrize("args, line", [
    ({"query": "ballast layers", "doc_type": "qzspec"}, "Project document search: ballast layers, qzspec"),
    ({"query": "ballast layers"}, "Project document search: ballast layers")])
def test_the_step_line_says_the_type(args, line):
    assert step_lines.what("search_project_documents", args, None) == line


@pytest.mark.parametrize("where", ["catalogue file", "pack line"])
def test_the_teaching_reaches_the_model(where):
    entry = catalogue.lookup(["tool:search_project_documents"])["entries"][0]
    said = entry["when_to_use"] if where == "catalogue file" else json.dumps(entry["teaching"], ensure_ascii=False)
    assert ("With doc_type: one result per document of that type only, its best-matching pages: "
            "the way to search every volume of one kind of document in one call.") in said


@pytest.mark.parametrize("check", [cf.drift, kernel_packs.check])
def test_the_files_and_the_packs_agree_with_the_code(check):
    assert check() == []
