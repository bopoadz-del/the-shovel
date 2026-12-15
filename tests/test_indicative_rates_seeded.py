"""The indicative outside rates are seeded, come back for a plain pricing ask,
and every figure carries the "indicative only" label.

The knowledge file is data. This test reads no value out of it into code. It
proves:
- the file comes back from the same retrieval the model's search uses, among
  every other bundled knowledge note, for pricing asks on two different
  sections, and the piece that carries the row also carries its country, its
  source as quoted and its period, and no Saudi currency;
- every ``## `` section heading carries the label and the chunker prefixes
  the heading to every piece, so a row comes back with its label however the
  sections rank against each other — the label is data, not retriever code;
- every priced row, by the table's structure, carries a currency, a unit, a
  country, a named source and a period;
- the file carries the label, the order of layers above it, and the rules on
  country, conversion and escalation.
Delete the label from one heading and the label tests go red. Drop the
currency from one priced row or the unit from another and the structure test
goes red.
"""
from __future__ import annotations

import glob
import os
import re

import pytest

from app.core.rag import vector_store as vs

_NAME = "indicative_reference_rates.md"
_LABEL = "indicative only"
_ASKS = ("what does 200 mm blockwork cost", "price of a 200mm block wall per m2")
_LABEL_CASES = (
    ("what does 200 mm blockwork cost", r"200 mm hollow .*\| m2 \|"),
    ("price of a 200mm block wall per m2", r"200 mm hollow .*\| m2 \|"),
    ("what does a socket outlet cost in the UK", r"Socket outlet .*\| point \|"),
)
_CURRENCY = re.compile(r"A\$|US\$|USD|£")
_PERIOD = re.compile(
    r"Q[1-4]\s+\d{4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+\d{4}"
    r"|\b\d{4}\b"
)
_COUNTRY = re.compile(r"Australia|Australian|\bUK\b|\bUS\b|United Kingdom|United States")


def _text() -> str:
    from app.core.knowledge_seed import KNOWLEDGE_DIR
    with open(os.path.join(KNOWLEDGE_DIR, _NAME), encoding="utf-8") as fh:
        return fh.read()


def _cells(row: str) -> list:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _priced_rows() -> list:
    """Every data row of every table that prices (a currency marker anywhere in
    the table), with its section heading and the nearest quoted-source line."""
    rows = []
    heading = ""
    quoted = ""
    lines = _text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            heading = line
        if "as quoted:" in line:
            quoted = line
        if line.startswith("|"):
            table = []
            while i < len(lines) and lines[i].startswith("|"):
                table.append(lines[i])
                i += 1
            if any(_CURRENCY.search(r) for r in table):
                for r in table[2:]:
                    rows.append((heading, quoted, table[0], r))
            continue
        i += 1
    return rows


_PRICED = _priced_rows()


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


def _doc_pieces(ask: str, project_id: str) -> list:
    from app.core.rag.retriever import retrieve_with_filter
    chunks, _noise = retrieve_with_filter(ask, project_id, k=8)
    return [c for c in chunks if c.doc_id == _NAME]


def _row_pieces(ask: str, project_id: str, row_re: str) -> list:
    return [c.text for c in _doc_pieces(ask, project_id) if re.search(row_re, c.text)]


@pytest.mark.parametrize("ask", _ASKS)
def test_a_blockwork_ask_brings_back_the_row_with_country_source_and_period(every_note_ingested, ask):
    pieces = _row_pieces(ask, every_note_ingested, r"200 mm hollow .*\| m2 \|")
    assert pieces, f"{ask!r} did not retrieve the 200 mm row of {_NAME}"
    piece = pieces[0]
    assert "Australia" in piece, piece
    assert re.search(r"as quoted: [^)]+, \w{3} \d{4}\)", piece), piece
    assert not re.search(r"\bSAR\b|riyal|Saudi rate", piece, re.IGNORECASE), piece


@pytest.mark.parametrize("ask, row_re", _LABEL_CASES)
def test_the_row_comes_back_with_its_label(every_note_ingested, ask, row_re):
    pieces = _row_pieces(ask, every_note_ingested, row_re)
    assert pieces, f"{ask!r} did not retrieve a priced row of {_NAME}"
    assert any(_LABEL in p for p in pieces), pieces[0]


@pytest.mark.parametrize("ask, row_re", _LABEL_CASES)
def test_the_best_ranked_piece_of_the_file_carries_the_label(every_note_ingested, ask, row_re):
    """Whichever piece of the file ranks first, the label is on it: the label
    sits in every section heading, which the chunker prefixes to every piece."""
    pieces = _doc_pieces(ask, every_note_ingested)
    assert pieces, f"{ask!r} did not retrieve {_NAME}"
    assert _LABEL in pieces[0].text, pieces[0].text


@pytest.mark.parametrize(
    "heading, quoted, header, row",
    _PRICED,
    ids=[re.sub(r"[^A-Za-z0-9]+", "-", _cells(r[3])[0]).strip("-").lower() or f"row-{n}"
         for n, r in enumerate(_PRICED)],
)
def test_every_priced_row_carries_currency_unit_country_source_and_period(heading, quoted, header, row):
    cells = _cells(row)
    header_cells = _cells(header)
    assert any(_CURRENCY.search(c) for c in cells + header_cells), row
    assert "unit" in [h.lower() for h in header_cells], header
    unit_index = [h.lower() for h in header_cells].index("unit")
    assert cells[unit_index], row
    assert _COUNTRY.search(f"{heading} {quoted} {row}"), row
    assert re.search(r"as quoted:\s*\S", quoted), heading
    assert _PERIOD.search(quoted), quoted


_HEADINGS = [line for line in _text().splitlines() if line.startswith("## ")]


@pytest.mark.parametrize("heading", _HEADINGS)
def test_every_section_heading_carries_the_label(heading):
    """The label is data in EVERY section heading, not only in the sections an
    ask above happens to reach: the chunker prefixes the heading to each piece."""
    assert len(_HEADINGS) >= 2, _HEADINGS
    assert _LABEL in heading, heading


@pytest.mark.parametrize("words", [
    _LABEL,
    "a figure here is general: it is used as it is and stated in the currency the user asks for, or else the project's",
])
def test_the_file_carries_the_label(words):
    assert words in _text()


@pytest.mark.parametrize("layer", [
    "project's documents", "the user", "the client", "golden norms", "market price files",
])
def test_the_file_sits_below_every_other_layer(layer):
    lead = _text().split("\n## ", 1)[0]
    assert re.search(r"only when .*" + re.escape(layer), lead, re.IGNORECASE), layer


@pytest.mark.parametrize("rule", [
    r"Never convert a figure or escalate it in time unless the user gives the index and its date",
    r"with the source as quoted, its period",
])
def test_the_file_states_source_period_and_no_conversion(rule):
    assert re.search(rule, _text()), rule


@pytest.mark.parametrize("field, value", [("approved", True), ("stage", 100), ("verified_by", "read")])
def test_the_line_is_on_at_stage_100_and_says_how_it_was_verified(field, value):
    import json
    from app.agents.driver.kernel_packs import packs_dir
    with open(os.path.join(packs_dir(), "commercial.json"), encoding="utf-8") as fh:
        pack = json.load(fh)
    lines = [l for part in pack.values() if isinstance(part, list)
             for l in part if isinstance(l, dict) and l.get("id") == "knowledge:" + _NAME[:-3]]
    assert [l[field] for l in lines] == [value]
