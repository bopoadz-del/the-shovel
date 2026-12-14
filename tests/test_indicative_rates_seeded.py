"""The indicative outside rates are seeded, come back for a plain pricing ask,
and are labelled as the lowest layer.

The knowledge file is data. This test reads no value out of it into code. It
proves:
- the file comes back from the same retrieval the model's search uses, among
  every other bundled knowledge note, for a pricing ask on two inputs, and the
  piece that carries the row also carries its country, its source as quoted
  and its period, and no Saudi currency;
- the file carries the label, the order of layers above it, and the rules on
  country, conversion and escalation.
Delete the label from the file and ``test_the_file_carries_the_label`` goes
red. The label sits in the file's lead, a separate indexed piece; the
retriever puts a document's lead before the first returned piece of that
document (``attach_doc_leads``), so the row comes back with its label. Remove
that call and ``test_the_row_comes_back_with_its_label`` goes red.
"""
from __future__ import annotations

import glob
import os
import re

import pytest

from app.core.rag import vector_store as vs

_NAME = "indicative_rates_au_uk.md"
_LABEL = "indicative only"
_ASKS = ("what does 200 mm blockwork cost", "price of a 200mm block wall per m2")


def _text() -> str:
    from app.core.knowledge_seed import KNOWLEDGE_DIR
    with open(os.path.join(KNOWLEDGE_DIR, _NAME), encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture
def every_note_ingested(monkeypatch, tmp_path):
    """Every bundled knowledge note, chunked the way the seeder chunks them."""
    from tests._isolated_store import give_documents_table
    from app.core.doc_index import chunk_markdown
    from app.core.knowledge_seed import KNOWLEDGE_DIR
    from app.core.rag.embeddings import get_embedder, reset_embedder_cache

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "")
    vs.reset_store_cache()
    reset_embedder_cache()
    emb = get_embedder()
    store = vs.get_store(dim=emb.dim)
    give_documents_table(store)
    for path in sorted(glob.glob(os.path.join(KNOWLEDGE_DIR, "*.md"))):
        with open(path, encoding="utf-8") as fh:
            chunks = chunk_markdown(fh.read(), target_chars=500, overlap=50)
        if chunks:
            store.upsert_chunks(project_id="knowledge_notes", doc_id=os.path.basename(path),
                                chunks=chunks, embeddings=emb.encode(chunks))
    return "knowledge_notes"


def _row_pieces(ask: str, project_id: str) -> list:
    from app.core.rag.retriever import retrieve_with_filter
    chunks, _noise = retrieve_with_filter(ask, project_id, k=8)
    return [c.text for c in chunks
            if c.doc_id == _NAME and re.search(r"200 mm hollow .*\| m2 \|", c.text)]


@pytest.mark.parametrize("ask", _ASKS)
def test_a_blockwork_ask_brings_back_the_row_with_country_source_and_period(every_note_ingested, ask):
    pieces = _row_pieces(ask, every_note_ingested)
    assert pieces, f"{ask!r} did not retrieve the 200 mm row of {_NAME}"
    piece = pieces[0]
    assert "Australia" in piece, piece
    assert re.search(r"as quoted: [^)]+, \w{3} \d{4}\)", piece), piece
    assert not re.search(r"\bSAR\b|riyal|Saudi rate", piece, re.IGNORECASE), piece


@pytest.mark.parametrize("ask", _ASKS)
def test_the_row_comes_back_with_its_label(every_note_ingested, ask):
    assert any(_LABEL in p for p in _row_pieces(ask, every_note_ingested))


@pytest.mark.parametrize("words", [
    _LABEL,
    "Never present one as a Saudi or UAE rate.",
])
def test_the_file_carries_the_label(words):
    assert words in _text()


@pytest.mark.parametrize("layer", [
    "project's documents", "the user", "the client", "golden norms", "local market",
])
def test_the_file_sits_below_every_other_layer(layer):
    lead = _text().split("\n## ", 1)[0]
    assert re.search(r"only when .*" + re.escape(layer), lead, re.IGNORECASE), layer


@pytest.mark.parametrize("rule", [
    r"Never convert the currency or escalate in time unless the user gives the index and its date",
    r"its country, the source as quoted, its period",
])
def test_the_file_states_country_source_period_and_no_conversion(rule):
    assert re.search(rule, _text()), rule


@pytest.mark.parametrize("field, value", [("approved", False), ("stage", 100)])
def test_the_line_enters_unapproved_at_stage_100(field, value):
    import json
    from app.agents.driver.kernel_packs import packs_dir
    with open(os.path.join(packs_dir(), "commercial.json"), encoding="utf-8") as fh:
        pack = json.load(fh)
    lines = [l for part in pack.values() if isinstance(part, list)
             for l in part if isinstance(l, dict) and l.get("id") == "knowledge:" + _NAME[:-3]]
    assert [l[field] for l in lines] == [value]


class _NoLeadLookup:
    """A store that has no per-document lookup (an older or remote store)."""


@pytest.mark.parametrize("n_pieces", [1, 3])
def test_a_store_without_the_lookup_is_not_a_failure(caplog, n_pieces):
    """A store with no ``chunks_for_docs`` returns the pieces as they were and
    logs no lookup failure: the missing lookup is not an error. Drop the guard
    in ``attach_doc_leads`` and the lookup is called on nothing, which logs a
    failure for every project: this goes red."""
    import logging
    from types import SimpleNamespace
    from app.core.rag.retriever import attach_doc_leads

    kept = [SimpleNamespace(project_id=f"p{i}", doc_id=f"d{i}", chunk_index=i, text=f"t{i}")
            for i in range(n_pieces)]
    with caplog.at_level(logging.WARNING, logger="app.core.rag.retriever"):
        out = attach_doc_leads(_NoLeadLookup(), kept)
    assert [c.text for c in out] == [f"t{i}" for i in range(n_pieces)]
    assert not [r for r in caplog.records if "doc lead" in r.getMessage()]
