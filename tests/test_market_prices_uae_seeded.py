"""The UAE market prices and norms file is seeded, comes back for a plain
UAE ask, and every figure in it is pinned.

The knowledge file is data. The row checks read the table structure, not a
literal out of it: a priced row is known by the table's own header (a Unit
column), and a currency is checked against the section's own declaration.
Because a bare structure check cannot see a figure edited inside a correct
shape, the parsed rows are also pinned whole as a digest: the pin holds no
figure text, and any added, dropped or edited row -- a figure, a currency,
a period -- turns it red. Delete the file and every test here goes red.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re

import pytest

from app.core.rag import vector_store as vs

_NAME = "market_prices_uae.md"


def _knowledge_dir() -> str:
    from app.core.knowledge_seed import KNOWLEDGE_DIR
    return KNOWLEDGE_DIR


def _text() -> str:
    with open(os.path.join(_knowledge_dir(), _NAME), encoding="utf-8") as fh:
        return fh.read()


@pytest.fixture
def every_note_ingested(monkeypatch, tmp_path):
    """Every bundled knowledge note, chunked the way the seeder chunks them."""
    from tests._isolated_store import give_documents_table
    from app.core.doc_index import chunk_markdown
    from app.core.rag.embeddings import get_embedder, reset_embedder_cache

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "")
    vs.reset_store_cache()
    reset_embedder_cache()
    emb = get_embedder()
    store = vs.get_store(dim=emb.dim)
    give_documents_table(store)

    project_id = "knowledge_notes"
    for path in sorted(glob.glob(os.path.join(_knowledge_dir(), "*.md"))):
        with open(path, encoding="utf-8") as fh:
            chunks = chunk_markdown(fh.read(), target_chars=500, overlap=50)
        if chunks:
            store.upsert_chunks(
                project_id=project_id,
                doc_id=os.path.basename(path),
                chunks=chunks,
                embeddings=emb.encode(chunks),
            )
    return project_id


def test_the_seeder_picks_up_the_market_prices_file(monkeypatch, tmp_path):
    from app.core import projects as projects_mod
    from app.core.users import SYSTEM_USER_ID, ensure_user_exists
    import app.core.doc_index as di

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "training_material")
    monkeypatch.setattr(projects_mod, "_initialized", False)
    projects_mod.init_db()
    ensure_user_exists(SYSTEM_USER_ID, role="admin")
    monkeypatch.setattr(di, "index_document", lambda pid, did, **kw: {"indexed": 1})

    from app.core.knowledge_seed import seed_knowledge, _gk_project_id
    seed_knowledge()
    names = {(d.get("original_name") or d.get("name"))
             for d in projects_mod.list_documents(_gk_project_id())}
    assert _NAME in names


@pytest.mark.parametrize("ask", [
    "price of reinforcement bar in Dubai",
    "overtime pay rate UAE labour law",
])
def test_a_uae_ask_retrieves_the_file(every_note_ingested, ask):
    """Through the same door the model's search_general_knowledge tool uses
    (search_project_documents: over-fetch, best chunk per document, default
    top_k=5), a plain UAE ask returns this file among the top documents."""
    import asyncio
    from app.core.doc_index import search_project_documents

    hits = asyncio.run(search_project_documents(every_note_ingested, ask, 5))
    got = [h.get("doc_id") or h.get("document_id") for h in hits or []]
    assert _NAME in got, f"{ask!r} retrieved {got}"


def _sections(text: str) -> list[tuple[str, str]]:
    """(heading, body) per ``## `` section, in file order."""
    parts = re.split(r"^## ", text, flags=re.MULTILINE)
    return [(p.split("\n", 1)[0].strip(), p) for p in parts[1:]]


def _tables(body: str) -> list[list[list[str]]]:
    """The markdown tables of a section: a header row then data rows, each
    a list of stripped cells."""
    tables, current = [], []
    for line in body.splitlines():
        if line.startswith("|"):
            if not set(line) <= set("|- "):
                current.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return [t for t in tables if len(t) >= 2]


def _priced_rows():
    """Every data row of every priced table (a table with a Unit column),
    as (section heading, header, row)."""
    out = []
    for heading, body in _sections(_text()):
        for table in _tables(body):
            header = [h.lower() for h in table[0]]
            if "unit" in header:
                for row in table[1:]:
                    out.append((heading, table[0], row))
    return out


_MONEY_UNIT = re.compile(r"^(AED|USD)/|^%$")


def test_every_priced_row_carries_a_unit_a_publisher_and_a_period():
    rows = _priced_rows()
    assert len(rows) >= 2, "no priced table found"
    for heading, header, row in rows:
        cells = dict(zip((h.lower() for h in header), row))
        assert _MONEY_UNIT.match(cells.get("unit", "")), (heading, row)
        assert cells.get("publisher", ""), (heading, row)
        assert cells.get("period", ""), (heading, row)


def test_a_section_declaring_one_currency_holds_only_that_currency():
    """A section whose prose declares the source prints one currency only
    (AED or USD) must not price a row in another."""
    checked = 0
    for heading, body in _sections(_text()):
        declared = {m.group(1) for m in re.finditer(
            r"prints (AED|USD) only", body)}
        if not declared:
            continue
        checked += 1
        for table in _tables(body):
            header = [h.lower() for h in table[0]]
            if "unit" not in header:
                continue
            unit_col = header.index("unit")
            for row in table[1:]:
                assert row[unit_col].split("/", 1)[0] in declared, (
                    heading, row)
    assert checked, "no section declares a single currency"


def _canonical_rows() -> str:
    """Every data row of every table, in file order, as plain text."""
    lines = []
    for heading, body in _sections(_text()):
        for table in _tables(body):
            lines.append(" | ".join(table[0]))
            for row in table[1:]:
                lines.append(" | ".join(row))
    return "\n".join(lines)


# sha256 of _canonical_rows(): the rows pinned whole, with no figure text
# in the test. Recompute after an intended data edit and say so in the PR.
_ROWS_DIGEST = "4df7a5243c1b52c49ca2d57c71d85a5f61a9086ef5ca57fb9cc370f0b2b35b60"


def test_the_rows_are_the_rows_shipped():
    canonical = _canonical_rows()
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert digest == _ROWS_DIGEST, (
        "a table row was added, dropped or edited; if the edit is intended, "
        "update _ROWS_DIGEST and say so in the PR. Rows now:\n" + canonical)
