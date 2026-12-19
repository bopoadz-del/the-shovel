"""STEP 0 — retrieval isolation regression + golden tests.

The invariants these lock (owner directive, 2026-07-17):

  0a  A project-scoped query can NEVER surface another project's own chunks,
      even when that other project's chunk outscores everything the active
      project has. Structural: the retriever only ever *asks* the vector store
      for the active project + the designated general-knowledge projects. A
      future "search every project, then rank" refactor must break these tests.

  0b  (R19) Every project reads the company's Master Corpus as its own
      labelled layer (layer="master_corpus"), whatever its size, placed after
      the project's own documents. Another project's own documents are never
      read. When the operator selects the Master Corpus itself, its chunks
      are OWN.

  regression  The live leak was a client corpus (drive_archive / example_infra_pack)
      listed in RAG_GENERAL_KNOWLEDGE_PROJECTS, silently merged UNLABELLED into
      every other project. The Master-Corpus source is structurally barred from
      the GK merge even when a stale env still lists it: it only ever arrives
      as its own labelled layer.

Harness mirrors tests/test_gk_ranking_knobs.py: the vector store's ``search`` is
faked so scores are exact, and queries avoid identifier/lexical overlap so the
identifier bonus and GK lexical bonus stay at zero.
"""
from __future__ import annotations

import pytest


ACTIVE = "p_active"
GK = "curated_kb"                 # a genuinely-general knowledge project
MASTER = "master_src"            # the company's Master Corpus
OTHER = "p_other_client"        # a third project — neither GK nor fallback


def _chunk(chunk_id, project_id, score, text="filler content"):
    from app.core.rag.vector_store import Chunk
    return Chunk(chunk_id=chunk_id, project_id=project_id,
                 doc_id=f"doc-{chunk_id}", chunk_index=0,
                 text=text, score=score)


def _install(monkeypatch, per_project, *, gk=GK, master=None, record=None):
    """Wire a fake vector store returning fixed candidates per project.

    ``per_project`` maps project_id -> list of Chunks. ``record`` (optional
    list) captures every project_id the retriever calls ``search`` with, so a
    test can assert the retriever never even *asks* for an unrelated project.
    """
    from app.core.rag import retriever as ret

    def fake_search(self, project_id, qvec, k, query_text=None):
        if record is not None:
            record.append(project_id)
        return list(per_project.get(project_id, []))

    monkeypatch.setattr("app.core.rag.vector_store.VectorStore.search", fake_search)
    # search is fully faked, so the store is just a shell — neutralise the
    # on-disk embedding-identity guard, which would otherwise trip on rows a
    # prior test wrote to the shared SQLite DB (the store cache + DB rows only
    # reset between tests under Postgres CI, not local SQLite).
    monkeypatch.setattr(
        "app.core.rag.vector_store.VectorStore._verify_embedding_identity",
        lambda self: None,
    )
    monkeypatch.setattr(ret, "_doc_name_for_id", lambda _id: "real.pdf", raising=False)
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


# ── 0a — structural isolation ─────────────────────────────────────────────

def test_unrelated_project_never_queried_even_when_it_would_outscore(monkeypatch):
    """Golden 0a: OTHER holds a 0.99 chunk that would dominate any ranking.
    A query scoped to ACTIVE must never even ASK the store for OTHER, so that
    chunk is structurally unreachable regardless of score."""
    asked: list = []
    ret = _install(
        monkeypatch,
        {
            ACTIVE: [_chunk("a1", ACTIVE, 0.55)],
            OTHER: [_chunk("leak", OTHER, 0.99)],   # never should be fetched
            GK: [],
        },
        master=MASTER,
        record=asked,
    )
    chunks, _ = ret.retrieve_with_filter("some neutral query", ACTIVE, k=5)
    assert OTHER not in asked, f"retriever asked for an unrelated project: {asked}"
    assert all(c.project_id != OTHER for c in chunks)
    assert [c.chunk_id for c in chunks] == ["a1"]
    assert chunks[0].layer == "own"


# ── 0b — the company's Master Corpus is a standing labelled layer ────────

@pytest.mark.parametrize("q", ["neutral query", "what does it say about the boundary wall"])
def test_empty_project_reads_the_master_corpus_as_its_labelled_layer(monkeypatch, q):
    """0b: an empty project is served the company corpus, labelled as that
    layer, and never another project's own rows."""
    asked: list = []
    ret = _install(
        monkeypatch,
        {ACTIVE: [], MASTER: [_chunk("m1", MASTER, 0.90)], GK: [],
         OTHER: [_chunk("leak", OTHER, 0.99)]},
        master=MASTER,
        record=asked,
    )
    chunks, _ = ret.retrieve_with_filter(q, ACTIVE, k=5)
    assert OTHER not in asked
    assert [(c.chunk_id, c.layer) for c in chunks] == [("m1", "master_corpus")]


@pytest.mark.parametrize("q", ["neutral query", "what does it say about the boundary wall"])
def test_thin_project_reads_own_first_then_the_master_corpus(monkeypatch, q):
    """A weak own match leads; the stronger company-corpus passage follows it."""
    ret = _install(
        monkeypatch,
        {ACTIVE: [_chunk("a_weak", ACTIVE, 0.20)],
         MASTER: [_chunk("m1", MASTER, 0.90)], GK: []},
        master=MASTER,
    )
    chunks, _ = ret.retrieve_with_filter(q, ACTIVE, k=5)
    assert [(c.chunk_id, c.layer) for c in chunks] == [
        ("a_weak", "own"), ("m1", "master_corpus"),
    ]


@pytest.mark.parametrize("q", ["neutral query", "what does it say about the boundary wall"])
def test_strong_project_reads_the_master_corpus_below_its_own(monkeypatch, q):
    """A populated project still reads the company corpus (a standing layer,
    not a fallback). The Master chunk (0.99) outscores the own chunk (0.80)
    and is still placed after it, labelled: never silent, never ahead."""
    ret = _install(
        monkeypatch,
        {ACTIVE: [_chunk("a1", ACTIVE, 0.80)],
         MASTER: [_chunk("m_big", MASTER, 0.99)], GK: []},
        master=MASTER,
    )
    chunks, _ = ret.retrieve_with_filter(q, ACTIVE, k=5)
    assert [c.chunk_id for c in chunks] == ["a1", "m_big"]
    assert [c.layer for c in chunks] == ["own", "master_corpus"]


def test_master_corpus_is_own_layer_when_it_is_the_active_project(monkeypatch):
    """When the operator selects the Master Corpus itself (project_id resolves
    to the source), its chunks are OWN, and it must not also self-fall-back."""
    ret = _install(
        monkeypatch,
        {MASTER: [_chunk("m1", MASTER, 0.30)], GK: []},
        master=MASTER,
    )
    chunks, _ = ret.retrieve_with_filter("neutral query", MASTER, k=5)
    assert [c.chunk_id for c in chunks] == ["m1"]
    assert chunks[0].layer == "own"


# ── regression — client corpus in GK env is structurally excluded ─────────

def test_master_source_excluded_from_gk_merge_even_when_listed(monkeypatch):
    """The live leak: MASTER listed in RAG_GENERAL_KNOWLEDGE_PROJECTS would
    silently merge into every populated project. It must be stripped from the
    GK merge set: it only surfaces as its own labelled layer."""
    ret = _install(
        monkeypatch,
        {ACTIVE: [_chunk("a1", ACTIVE, 0.80)],
         MASTER: [_chunk("m_big", MASTER, 0.99)], GK: [_chunk("g1", GK, 0.10)]},
        gk=f"{GK},{MASTER}",           # stale/misconfigured env lists MASTER as GK
        master=MASTER,
    )
    # Sanity: the exclusion happens in the id resolver itself.
    assert MASTER not in ret._general_knowledge_project_ids()
    chunks, _ = ret.retrieve_with_filter("neutral query", ACTIVE, k=5)
    assert all(
        c.layer == "master_corpus" for c in chunks if c.project_id == MASTER
    ), "company corpus blended in unlabelled via GK"
    assert [c.chunk_id for c in chunks][0] == "a1"


def test_no_master_env_preserves_empty_project_returns_nothing(monkeypatch):
    """CI / self-host default (no MASTER_CORPUS_SOURCE_PROJECT_ID): an empty
    project returns [] — the company layer is opt-in by config, so the
    pre-existing 'unindexed project' contract is unchanged."""
    ret = _install(
        monkeypatch,
        {ACTIVE: [], MASTER: [_chunk("m1", MASTER, 0.90)], GK: []},
        master=None,
    )
    chunks, _ = ret.retrieve_with_filter("neutral query", ACTIVE, k=5)
    assert chunks == []


# ── labelling wiring: inject audit + runtime answer + sources panel ───────

@pytest.mark.parametrize("q", ["neutral query", "what does it say about the boundary wall"])
def test_rag_inject_labels_the_master_corpus_layer(monkeypatch, q):
    ret = _install(
        monkeypatch,
        {ACTIVE: [], MASTER: [_chunk("m1", MASTER, 0.90)], GK: []},
        master=MASTER,
    )
    assert ret  # installed
    monkeypatch.setenv("RAG_CONFIDENCE_THRESHOLD", "0.4")
    from app.core.rag import inject as inj
    sys_msg, audit = inj.rag_inject(
        user_message=q, project_id=ACTIVE,
        conversation_id=None, user_id=None, agent_name="project-assistant",
    )
    assert audit.get("fallback_used") is True   # audit flag: the layer was handed
    assert [c.get("layer") for c in audit.get("chunks", [])] == ["master_corpus"]
    assert "class=master_corpus" in (sys_msg.get("content") or "")


@pytest.mark.parametrize("text", ["Here is the answer.", "The period is 28 days."])
def test_postprocess_adds_no_fallback_banner(text):
    from app.agents.runtime import _postprocess_answer
    out = _postprocess_answer(text, None, [], fallback_used=True)
    plain = _postprocess_answer(text, None, [], fallback_used=False)
    assert out == plain
    assert "no documents of its own" not in out


def test_sources_panel_tags_master_corpus_layer():
    from app.agents.runtime import _build_sources_from_audit
    audit = {
        "project_id": ACTIVE,
        "fallback_used": True,
        "chunks": [
            {"doc_id": "doc-m1", "chunk_index": 0, "chunk_id": "m1",
             "project_id": MASTER, "score": 0.9, "layer": "master_corpus"},
        ],
    }
    sources = _build_sources_from_audit(audit, final_text="")
    assert sources and sources[0]["layer"] == "master_corpus"
    assert sources[0]["layer_label"] == "Master Corpus"
