"""R19: every project reads the company's Master Corpus as its own labelled layer.

Owner's order: a project retrieves from its own documents first, then the
company's Master Corpus as a STANDING layer (not a fallback that needs the
project to be empty), then general knowledge. The project's own documents
govern: a Master Corpus passage is placed after the project's own, carries
layer/class ``master_corpus`` and is cited by its own file name. One path
for every ask (no branch on the question's wording), and another project's
own documents are never read.

Harness: the vector store's ``search`` is faked (as in
tests/test_step0_retrieval_isolation.py) so scores are exact and every
project id the retriever asks for is recorded. Synthetic ids and text only.
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("RAG_EMBEDDING_MODEL", "fake")

import pytest

PROJ_A = "r19_proj_alpha"
PROJ_B = "r19_proj_beta"
EMPTY = "r19_proj_empty"
EMPTY_2 = "r19_proj_empty_two"
GK = "r19_curated_kb"
MC = "r19_company_corpus"
MC_2 = "r19_company_corpus_two"


def _chunk(chunk_id, project_id, score, text="filler content"):
    from app.core.rag.vector_store import Chunk

    return Chunk(chunk_id=chunk_id, project_id=project_id,
                 doc_id=f"doc-{chunk_id}", chunk_index=0, text=text, score=score)


def _corpora():
    """A and B each own one document; the company corpus holds one that
    outscores both, so only the layer rule can put it after the project's own."""
    return {
        PROJ_A: [_chunk("a_own", PROJ_A, 0.60)],
        PROJ_B: [_chunk("b_own", PROJ_B, 0.55)],
        MC: [_chunk("mc_doc", MC, 0.95)],
        GK: [],
    }


def _install(monkeypatch, per_project, *, master=MC, gk=GK, record=None):
    from app.core.rag import retriever as ret

    def fake_search(self, project_id, qvec, k, query_text=None):
        if record is not None:
            record.append(project_id)
        return [_chunk(c.chunk_id, c.project_id, c.score, c.text)
                for c in per_project.get(project_id, [])]

    monkeypatch.setattr("app.core.rag.vector_store.VectorStore.search", fake_search)
    monkeypatch.setattr(
        "app.core.rag.vector_store.VectorStore._verify_embedding_identity",
        lambda self: None,
    )
    monkeypatch.setattr(ret, "_doc_name_for_id", lambda _id: f"{_id}.pdf", raising=False)
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", gk)
    if master is None:
        monkeypatch.delenv("MASTER_CORPUS_SOURCE_PROJECT_ID", raising=False)
    else:
        monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", master)
    for var in ("RAG_GK_SCORE_MARGIN", "RAG_OWN_DOC_BOOST", "RAG_GK_TOPK_CAP",
                "RAG_GK_LEXICAL_FOLD"):
        monkeypatch.delenv(var, raising=False)
    return ret


# ── the resolver: the one place the per-company lookup goes ──────────────

@pytest.mark.parametrize(
    "env, gk, project_id, expected",
    [
        (MC, GK, PROJ_A, MC),                 # an ordinary project reads its company corpus
        (MC_2, GK, PROJ_B, MC_2),             # whatever id is configured, read at call time
        (MC, GK, None, MC),                   # no project: the configured corpus itself
        (f"  {MC_2}  ", GK, PROJ_A, MC_2),    # surrounding blanks are not part of the id
        (MC, GK, MC, None),                   # the corpus selected directly: its rows are own
        (MC, GK, "__alias__", None),          # the Master Corpus alias selected directly
        (MC, GK, GK, None),                   # a shared library belongs to no company
        (None, GK, PROJ_A, None),             # unset: CI / self-host, nothing to read
        ("   ", GK, PROJ_A, None),            # blank is unset
    ],
)
def test_company_corpus_id(monkeypatch, env, gk, project_id, expected):
    from app.core import projects

    if env is None:
        monkeypatch.delenv("MASTER_CORPUS_SOURCE_PROJECT_ID", raising=False)
    else:
        monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", env)
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", gk)
    if project_id == "__alias__":
        project_id = projects.MASTER_CORPUS_PROJECT_ID
    assert projects.company_corpus_id(project_id) == expected


@pytest.mark.parametrize("gk_env, expected", [
    (f"{GK},{MC}", [GK]),          # a stale env listing the corpus as GK: stripped
    (f"{MC},{GK},lib2", [GK, "lib2"]),
])
def test_general_knowledge_project_ids_never_hold_the_company_corpus(monkeypatch, gk_env, expected):
    from app.core.rag import retriever as ret

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", gk_env)
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", MC)
    assert ret._general_knowledge_project_ids() == expected


# ── the layer order ──────────────────────────────────────────────────────

class _L:
    def __init__(self, name, layer):
        self.name = name
        if layer is not None:
            self.layer = layer


@pytest.mark.parametrize(
    "layers, expected",
    [
        (["master_corpus", "own"], ["own", "master_corpus"]),
        (["master_corpus", "own", "master_corpus", "own"],
         ["own", "own", "master_corpus", "master_corpus"]),
        # general knowledge that outranked an own passage keeps its place
        (["general_knowledge", "master_corpus", "own"],
         ["general_knowledge", "own", "master_corpus"]),
        # general knowledge below the last own passage follows the Master Corpus
        (["own", "general_knowledge", "master_corpus"],
         ["own", "master_corpus", "general_knowledge"]),
        # no own passage: the Master Corpus leads general knowledge
        (["general_knowledge", "master_corpus"], ["master_corpus", "general_knowledge"]),
        ([None, "general_knowledge", "master_corpus"], [None, "master_corpus", "general_knowledge"]),
        (["general_knowledge", "own"], ["general_knowledge", "own"]),
    ],
)
def test_order_by_layer(layers, expected):
    from app.core.rag.retriever import order_by_layer

    items = [_L(f"c{i}", layer) for i, layer in enumerate(layers)]
    out = order_by_layer(items)
    assert [getattr(c, "layer", None) for c in out] == expected


@pytest.mark.parametrize("layers", [
    ["master_corpus", "own", "master_corpus", "own"],
    ["own", "general_knowledge", "own", "master_corpus", "master_corpus"],
])
def test_order_by_layer_keeps_rank_order_inside_a_layer(layers):
    from app.core.rag.retriever import order_by_layer

    items = [_L(f"c{i}", layer) for i, layer in enumerate(layers)]
    out = order_by_layer(items)
    for name in ("own", "master_corpus"):
        assert [c.name for c in out if c.layer == name] == [c.name for c in items if c.layer == name]


# ── retrieve_with_filter: two unrelated projects, one company corpus ─────

@pytest.mark.parametrize("active, other, own_id, other_id", [
    (PROJ_A, PROJ_B, "a_own", "b_own"),
    (PROJ_B, PROJ_A, "b_own", "a_own"),
])
def test_retrieve_with_filter_gives_own_then_master_corpus(monkeypatch, active, other, own_id, other_id):
    asked: list = []
    ret = _install(monkeypatch, _corpora(), record=asked)
    chunks, _ = ret.retrieve_with_filter("neutral query", active, k=5)
    assert [c.chunk_id for c in chunks] == [own_id, "mc_doc"]
    assert [c.layer for c in chunks] == ["own", "master_corpus"]
    assert other not in asked, f"another project's own rows were asked for: {asked}"
    assert all(c.chunk_id != other_id for c in chunks)


@pytest.mark.parametrize("empty", [EMPTY, EMPTY_2])
def test_retrieve_with_filter_empty_project_gets_the_master_corpus_layer(monkeypatch, empty):
    asked: list = []
    ret = _install(monkeypatch, _corpora(), record=asked)
    chunks, _ = ret.retrieve_with_filter("neutral query", empty, k=5)
    assert [(c.chunk_id, c.layer) for c in chunks] == [("mc_doc", "master_corpus")]
    assert PROJ_A not in asked and PROJ_B not in asked


@pytest.mark.parametrize("active", [PROJ_A, EMPTY])
def test_retrieve_with_filter_without_a_company_corpus_queries_none(monkeypatch, active):
    asked: list = []
    ret = _install(monkeypatch, _corpora(), master=None, record=asked)
    chunks, _ = ret.retrieve_with_filter("neutral query", active, k=5)
    assert MC not in asked
    assert all(c.layer != "master_corpus" for c in chunks)


@pytest.mark.parametrize("selected", ["source", "alias"])
def test_retrieve_with_filter_master_corpus_selected_directly_is_own(monkeypatch, selected):
    from app.core import projects

    pid = MC if selected == "source" else projects.MASTER_CORPUS_PROJECT_ID
    asked: list = []
    ret = _install(monkeypatch, {pid: [_chunk("m_row", pid, 0.4)], GK: []}, record=asked)
    chunks, _ = ret.retrieve_with_filter("neutral query", pid, k=5)
    assert [(c.chunk_id, c.layer) for c in chunks] == [("m_row", "own")]
    assert [p for p in asked if p not in (pid, GK)] == []


@pytest.mark.parametrize("active, k", [(PROJ_A, 5), (PROJ_B, 9)])
def test_retrieve_with_filter_asks_the_master_corpus_for_k_passages(monkeypatch, active, k):
    """The corpus's vector search is asked for ``k`` passages without the
    query text, so the store runs no hybrid search for it (whose vector leg
    fetches its own fixed number): a filtered vector search reads in
    proportion to the rows it must return over the corpus's share of the
    table (CI's per-statement database budget measures it). The general
    knowledge keeps its over-fetch and its query text."""
    ret = _install(monkeypatch, _corpora())
    from app.core.rag import vector_store as vs

    real = vs.VectorStore.search
    asked_k: dict = {}

    def sized(self, project_id, qvec, k, query_text=None):
        asked_k.setdefault(project_id, (k, query_text))
        return real(self, project_id, qvec, k, query_text=query_text)

    monkeypatch.setattr("app.core.rag.vector_store.VectorStore.search", sized)
    ret.retrieve_with_filter("neutral query", active, k=k)
    assert asked_k[MC] == (k, None)
    assert asked_k[GK] == (max(k * 12, 80), "neutral query")


@pytest.mark.parametrize("active, own_id", [(PROJ_A, "a_own"), (PROJ_B, "b_own")])
def test_retrieve_with_filter_master_corpus_failure_leaves_the_project(monkeypatch, active, own_id):
    ret = _install(monkeypatch, _corpora())
    from app.core.rag import vector_store as vs

    real = vs.VectorStore.search

    def flaky(self, project_id, qvec, k, query_text=None):
        if project_id == MC:
            raise RuntimeError("corpus offline")
        return real(self, project_id, qvec, k, query_text=query_text)

    monkeypatch.setattr("app.core.rag.vector_store.VectorStore.search", flaky)
    chunks, _ = ret.retrieve_with_filter("neutral query", active, k=5)
    assert [(c.chunk_id, c.layer) for c in chunks] == [(own_id, "own")]


# ── readiness and late scan read the same layer ──────────────────────────

class _Store:
    def __init__(self, with_chunks):
        self.with_chunks = set(with_chunks)

    def has_chunks(self, pid):
        return pid in self.with_chunks


@pytest.mark.parametrize("master, with_chunks, expected", [
    (MC, {MC}, True),          # empty project, company corpus indexed
    (None, {MC}, False),       # no company corpus configured
    (MC, {PROJ_A}, True),      # the project's own rows
    (MC, set(), False),
])
def test_project_has_any_chunks_counts_the_master_corpus_layer(monkeypatch, master, with_chunks, expected):
    from app.core.rag import retriever as ret

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "")
    if master is None:
        monkeypatch.delenv("MASTER_CORPUS_SOURCE_PROJECT_ID", raising=False)
    else:
        monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", master)
    assert ret._project_has_any_chunks(_Store(with_chunks), PROJ_A) is expected


@pytest.mark.parametrize("active, master, expected", [
    (PROJ_A, MC, [PROJ_A, MC]),
    (PROJ_B, MC_2, [PROJ_B, MC_2]),
    (MC, MC, [MC]),
    (PROJ_A, None, [PROJ_A]),
])
def test_late_scan_project_ids_add_the_company_corpus(monkeypatch, active, master, expected):
    from app.core.rag.retriever import _late_scan_project_ids

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", GK)
    if master is None:
        monkeypatch.delenv("MASTER_CORPUS_SOURCE_PROJECT_ID", raising=False)
    else:
        monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", master)
    assert _late_scan_project_ids(active) == expected
    assert PROJ_B not in _late_scan_project_ids(PROJ_A)


@pytest.mark.parametrize("master", [MC, MC_2])
def test_late_scan_project_ids_alias_reads_its_source(monkeypatch, master):
    from app.core import projects
    from app.core.rag.retriever import _late_scan_project_ids

    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", master)
    alias = projects.MASTER_CORPUS_PROJECT_ID
    assert _late_scan_project_ids(alias) == [alias, projects.MASTER_CORPUS_SOURCE_PROJECT_ID]


# ── the inject path: one path for every ask ──────────────────────────────

@pytest.mark.parametrize("ask", [
    "what does the specification say about the lap length",
    "compute rebar lap for 20 mm bar fy 420",
])
def test_rag_inject_hands_own_then_master_corpus_whatever_the_wording(monkeypatch, ask):
    _install(monkeypatch, _corpora())
    monkeypatch.setenv("RAG_CONFIDENCE_THRESHOLD", "0.1")
    from app.core.rag import inject as inj

    sys_msg, audit = inj.rag_inject(
        user_message=ask, project_id=PROJ_A,
        conversation_id=None, user_id=None, agent_name="project-assistant",
    )
    layers = [c.get("layer") for c in audit.get("chunks") or []]
    assert layers == ["own", "master_corpus"], audit
    assert audit.get("fallback_used") is True
    content = (sys_msg or {}).get("content") or ""
    assert "class=master_corpus" in content
    assert content.index("doc_id=doc-a_own") < content.index("doc_id=doc-mc_doc")
    assert "src=doc-mc_doc.pdf" in content
    assert "disclosed fallback" not in content


@pytest.mark.parametrize("classes, needle, present", [
    (("own", "master_corpus"), "the project's own figure governs", True),
    (("own", "master_corpus"), "company's Master Corpus", True),
    (("master_corpus",), "company's Master Corpus", True),
    (("master_corpus",), "the project's own figure governs", False),
])
def test_format_chunks_as_system_message_names_the_company_layer(classes, needle, present):
    from app.core.rag.inject import format_chunks_as_system_message

    chunks = []
    for i, layer in enumerate(classes):
        c = _chunk(f"x{i}", PROJ_A, 0.8 - i * 0.1)
        c.layer = layer
        c.source_name = f"file_{i}.pdf"
        chunks.append(c)
    msg = format_chunks_as_system_message(chunks, total_candidates=len(chunks))
    assert (needle in msg["content"]) is present
    assert "NOT this project" not in msg["content"]


# ── the answer carries no fallback wording ───────────────────────────────

@pytest.mark.parametrize("text", ["Here is the answer.", "The figure is 40 days."])
def test_postprocess_answer_adds_no_master_corpus_wording(text):
    from app.agents.runtime import _postprocess_answer

    with_layer = _postprocess_answer(text, None, [], fallback_used=True)
    without = _postprocess_answer(text, None, [], fallback_used=False)
    assert with_layer == without
    for phrase in ("no documents of its own", "fallback", "answering from the Master Corpus"):
        assert phrase not in with_layer


@pytest.mark.parametrize("calc_note", [
    "PLATFORM PRE-DISPATCH: construction_calc has ALREADY been run",
    "an ordinary question",
])
def test_postprocess_answer_keeps_the_answer_text_whole(calc_note):
    from app.agents.runtime import _postprocess_answer

    body = "Typical lap is 40d per the company standard."
    out = _postprocess_answer(
        body, None, [{"role": "user", "content": calc_note}],
        fallback_used=True, project_id=PROJ_A,
        audit_rec={"project_id": PROJ_A, "user_message_preview": calc_note},
    )
    assert "Typical lap is 40d" in out


# ── sources panel and provenance label the layer ─────────────────────────

@pytest.mark.parametrize("layer, label", [
    ("master_corpus", "Master Corpus"),
    ("own", "Project document"),
])
def test_build_sources_from_audit_labels_the_layer(layer, label):
    from app.agents.runtime import _build_sources_from_audit

    audit = {
        "project_id": PROJ_A,
        "user_message_preview": "compute rebar lap for 20 mm bar fy 420",
        "chunks": [{"doc_id": "doc-x", "chunk_index": 0, "chunk_id": "x",
                    "project_id": MC, "score": 0.9, "layer": layer}],
    }
    sources = _build_sources_from_audit(audit, final_text="")
    assert [s["layer"] for s in sources] == [layer]
    assert sources[0]["layer_label"] == label


@pytest.mark.parametrize("filename", ["company_standard.pdf", "corp_procedure_07.docx"])
def test_driver_panel_cites_master_corpus_by_its_file_name(filename):
    from app.agents.driver import sources

    trail = [{
        "role": "tool", "name": "search_project_documents",
        "content": json.dumps({"result": {"results": [{
            "document_id": "d_mc", "filename": filename, "title": "A content title",
            "snippet": "text", "score": 0.8, "origin": "master_corpus",
        }]}}),
    }]
    rows = sources.panel(trail, [])
    assert [(r["doc_name"], r["layer_label"]) for r in rows] == [(filename, "Master Corpus")]


@pytest.mark.parametrize("origin, expected", [
    ("master_corpus", "master_corpus"),
    ("general_knowledge", "general_knowledge"),
    ("own", "project_corpus"),
])
def test_tool_passage_records_keep_the_master_corpus_class(origin, expected):
    from app.agents.citation_provenance import _tool_passage_records

    msgs = [{
        "role": "tool", "name": "search_project_documents",
        "content": json.dumps({"result": {"results": [{
            "document_id": "d1", "filename": "f.pdf", "snippet": "body text",
            "score": 0.7, "origin": origin,
        }]}}),
    }]
    records = _tool_passage_records(msgs)
    assert [r.source_class for r in records] == [expected]


# ── a Master Corpus document the model can cite, it can open ─────────────

@pytest.fixture
def mc_document(monkeypatch, tmp_path):
    from app.core import projects as store
    from app.core import users as users_store

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "")
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", MC)
    store.init_db()
    users_store.init_db()
    users_store.ensure_user_exists("u1", email="u1@test.local")
    users_store.ensure_user_exists("system", email="system@test.local")
    store.create_project("Alpha", user_id="u1", project_id=PROJ_A)
    store.create_project("Company corpus", user_id="system", project_id=MC)
    path = tmp_path / "company_standard.txt"
    path.write_text("Company standard: minimum cover 40 mm.")
    return store.add_document(
        project_id=MC, original_name="company_standard.txt",
        stored_as="company_standard.txt", file_path=str(path),
    )


@pytest.mark.parametrize("by", ["id", "name"])
def test_fetch_document_content_opens_a_master_corpus_document(mc_document, by):
    from app.agents.runtime import _fetch_document_content

    if by == "id":
        content, doc, err = _fetch_document_content(PROJ_A, mc_document["id"], "")
    else:
        content, doc, err = _fetch_document_content(PROJ_A, "", "company_standard.txt")
    assert err is None, err
    assert doc["original_name"] == "company_standard.txt"
    assert "minimum cover 40 mm" in content["text"]


@pytest.mark.parametrize("master", [None, ""])
def test_fetch_document_content_without_a_company_corpus_does_not_open_it(mc_document, monkeypatch, master):
    from app.agents.runtime import _fetch_document_content

    if master is None:
        monkeypatch.delenv("MASTER_CORPUS_SOURCE_PROJECT_ID", raising=False)
    else:
        monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", master)
    content, _doc, err = _fetch_document_content(PROJ_A, mc_document["id"], "")
    assert content is None
    assert err


# ── edges the layer change touches ───────────────────────────────────────

@pytest.mark.parametrize("extra, owner, expected_tail", [
    (["x_owner"], "y_owner", ["x_owner", "y_owner"]),
    ([], "z_owner", ["z_owner"]),
])
def test_late_scan_project_ids_add_cited_owners(monkeypatch, extra, owner, expected_tail):
    from app.core.rag.retriever import _late_scan_project_ids

    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", MC)
    fused = {"c1": (_chunk("c1", owner, 0.5), 0.5, 0.0)}
    assert _late_scan_project_ids(PROJ_A, extra, fused) == [PROJ_A, MC] + expected_tail


@pytest.mark.parametrize("role", ["assistant", "user"])
def test_tool_passage_records_read_tool_messages_only(role):
    from app.agents.citation_provenance import _tool_passage_records

    payload = json.dumps({"result": {"results": [{
        "document_id": "d1", "filename": "f.pdf", "snippet": "body text",
        "score": 0.7, "origin": "master_corpus",
    }]}})
    assert _tool_passage_records([{"role": role, "content": payload}]) == []


@pytest.mark.parametrize("total", [0, 3])
def test_format_chunks_as_system_message_with_no_chunks_is_empty(total):
    from app.core.rag.inject import format_chunks_as_system_message

    assert format_chunks_as_system_message([], total_candidates=total) == {
        "role": "system", "content": "",
    }


@pytest.mark.parametrize("layer, bootstraps", [("master_corpus", True), ("own", False)])
def test_search_project_documents_traced_bootstraps_on_own_rows_only(monkeypatch, layer, bootstraps):
    """An unindexed project still gets its lazy index build when the only
    hits are the company's Master Corpus layer (that layer answers every
    project); a project with its own rows does not."""
    from app.core import doc_index
    from app.core.rag import retriever as ret

    hit = _chunk("h1", MC if layer == "master_corpus" else PROJ_A, 0.7)
    hit.layer = layer
    monkeypatch.setattr(ret, "retrieve_with_filter", lambda q, pid, k=5, **kw: ([hit], 0))
    monkeypatch.setattr(ret, "_doc_name_for_id", lambda _id: f"{_id}.pdf", raising=False)
    monkeypatch.setattr(doc_index, "_load_index", lambda pid: None)
    monkeypatch.setattr(doc_index._projects, "list_documents", lambda pid, **kw: [{"id": "d_new"}])
    indexed: list = []
    monkeypatch.setattr(doc_index, "index_document", lambda pid, did: indexed.append((pid, did)))
    rows, _trace = doc_index._search_project_documents_traced(PROJ_A, "neutral query", 5)
    assert (indexed == [(PROJ_A, "d_new")]) is bootstraps
    assert [r["origin"] for r in rows] == [layer]


@pytest.mark.parametrize("query", ["", "   "])
def test_search_project_documents_traced_blank_query_returns_nothing(query):
    from app.core import doc_index

    rows, _trace = doc_index._search_project_documents_traced(PROJ_A, query, 5)
    assert rows == []


@pytest.mark.parametrize("final_text, expected", [
    ("The cover is 40 mm.", []),
    ("Lap is 800 mm.\nSource: Rebar lap length — platform calculator (bar 20 mm)",
     ["Rebar lap length — platform calculator (bar 20 mm)"]),
])
def test_build_sources_from_audit_without_an_audit_record(final_text, expected):
    """No retrieval record (a turn with no excerpts): no document sources,
    only the calculator row the answer credits."""
    from app.agents.runtime import _build_sources_from_audit

    assert [s["doc_name"] for s in _build_sources_from_audit(None, final_text)] == expected


# ── the rescue passes search the company corpus too ──────────────────────

@pytest.mark.parametrize("active, query", [
    (PROJ_A, "manhole chamber benching gradient"),
    (PROJ_B, "geotextile separator overlap width"),
])
def test_a_corpus_passage_only_the_lexical_rescue_finds_comes_back_labelled(monkeypatch, active, query):
    """No semantic hit carries the asked words; the corpus passage that does is
    found only by the lexical rescue, and is returned in the master_corpus layer."""
    ret = _install(monkeypatch, _corpora())
    rescued = _chunk("mc_rescued", MC, 0.0, text=f"clause on {query} as built")
    asked: list = []

    def identifier_search(self, project_id, pairs, k=10):
        asked.append(project_id)
        return [rescued] if project_id == MC else []

    monkeypatch.setattr("app.core.rag.vector_store.VectorStore.identifier_search",
                        identifier_search, raising=False)
    chunks, _ = ret.retrieve_with_filter(query, active, k=5)
    assert MC in asked and active in asked
    assert ("mc_rescued", "master_corpus") in [(c.chunk_id, c.layer) for c in chunks]


@pytest.mark.parametrize("active", [PROJ_A, PROJ_B])
def test_the_recall_passes_are_handed_the_company_corpus(monkeypatch, active):
    """The recall passes after the semantic leg fetch from the same corpora it
    searched: the general knowledge and the company's Master Corpus."""
    ret = _install(monkeypatch, _corpora())
    seen: dict = {}
    real_quantity, real_titled = ret.recall_asked_quantity_chunks, ret.recall_titled_documents

    def quantity(*a, **kw):
        seen["quantity"] = list(kw.get("extra_pids") or [])
        return real_quantity(*a, **kw)

    def titled(*a, **kw):
        seen["titled"] = list(kw.get("extra_pids") or [])
        return real_titled(*a, **kw)

    monkeypatch.setattr(ret, "recall_asked_quantity_chunks", quantity)
    monkeypatch.setattr(ret, "recall_titled_documents", titled)
    ret.retrieve_with_filter("neutral query", active, k=5)
    assert seen["quantity"] == [GK, MC] and seen["titled"] == [GK, MC]


# ── a bill read from the company corpus says so ───────────────────────────

@pytest.mark.parametrize("layer", ["master_corpus", "own"])
def test_a_bill_read_with_no_section_named_keeps_its_layer(layer):
    """app.agents.base.bill_rows.read_hits: the sections index of a bill read
    with no section named is a passage labelled with the layer it came from."""
    from app.agents.base.bill_rows import read_hits

    hits = read_hits({"document_id": "d1", "filename": "bill.xlsx", "layer": layer,
                      "sections": [{"section": "1", "pages": "1-2", "items": 3, "total_lines": 1,
                                    "last_line": "Total", "heading": ["General"], "depth": 0}]})
    assert [(h["section"], h["layer"]) for h in hits] == [("sections", layer)]


@pytest.mark.parametrize("layer", ["master_corpus", "own"])
def test_more_than_one_bill_in_scope_names_the_layer_they_came_from(monkeypatch, layer):
    """app.core.bill_aggregate.read_project_bill: with two bills in scope and
    none named, the list it returns says which layer the bills are in."""
    from app.core import bill_aggregate

    docs = [{"id": "b1", "original_name": "one.xlsx"}, {"id": "b2", "original_name": "two.xlsx"}]
    monkeypatch.setattr(bill_aggregate, "_bills_in_scope",
                        lambda project_id, document_id: (docs, None, project_id, layer))
    reply = bill_aggregate.read_project_bill(PROJ_A)
    assert reply["error"] == "more than one bill; pass the document_id of the one to read"
    assert reply["layer"] == layer and reply["bills_total"] == 2
