"""The KSA market prices file is seeded, comes back for a plain price ask
through the model's own general-knowledge tool, and every priced row is
checked by the table's own structure.

The knowledge file is data. The row checks read the table structure, not a
literal out of it: a priced row is known by the table's own header (Value,
Unit, Publisher, Period, Basis), a unit is checked as a currency amount, and
a row that declares itself a group average must equal the mean of the other
rows of its own table within the rounding its printed decimals allow.
Delete the file and every test here goes red.
"""
from __future__ import annotations

import glob
import os
import re

import pytest

from app.core.rag import vector_store as vs

_NAME = "market_prices_rebar_and_concrete.md"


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
    "rebar price per ton in Saudi Arabia",
    "ready-mix concrete price per m3 in KSA",
])
def test_a_price_ask_retrieves_the_file(every_note_ingested, monkeypatch, ask):
    """Through the tool the model is actually served --
    search_general_knowledge over the configured general-knowledge
    projects -- a plain price ask returns this file."""
    import asyncio

    from app.agents.base.knowledge import handle_search_general_knowledge
    from app.agents.core.tool_registry import ToolCall

    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", every_note_ingested)
    call = ToolCall(agent=None, name="search_general_knowledge",
                    args={"query": ask, "top_k": 8})
    out = asyncio.run(handle_search_general_knowledge(call))
    assert out["ok"], out
    hits = out["result"]["results"]
    got = [h.get("doc_id") or h.get("document_id") for h in hits]
    assert _NAME in got, f"{ask!r} retrieved {got}"


def _tables(text: str) -> list[list[list[str]]]:
    """The markdown tables of the file: a header row then data rows, each a
    list of stripped cells."""
    tables, current = [], []
    for line in text.splitlines():
        if line.startswith("|"):
            if not set(line) <= set("|- "):
                current.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return [t for t in tables if len(t) >= 2]


def _priced_tables() -> list[list[list[str]]]:
    """Every table whose header names a Unit column (a priced table)."""
    return [t for t in _tables(_text())
            if "unit" in [h.lower() for h in t[0]]]


def _priced_rows() -> list[tuple[list[str], list[str]]]:
    """(header, data row) for every data row of every priced table (a table
    with a Unit column)."""
    out = []
    for table in _priced_tables():
        header = [h.lower() for h in table[0]]
        for row in table[1:]:
            out.append((header, row))
    return out


_MONEY_UNIT = re.compile(r"^[A-Z]{3}/")


def _number(cell: str) -> float | None:
    try:
        return float(cell.replace(",", ""))
    except ValueError:
        return None


# Data rows of the priced tables, pinned so a dropped row cannot slip by
# unnoticed: on an intended data edit bump the count and say so in the PR.
_PRICED_ROW_COUNT = 15


@pytest.mark.parametrize("which", range(len(_priced_rows())))
def test_every_priced_row_carries_value_unit_publisher_period_basis(which):
    rows = _priced_rows()
    assert len(rows) == _PRICED_ROW_COUNT, (
        f"{len(rows)} priced rows, {_PRICED_ROW_COUNT} pinned: a row was "
        "added or dropped; if intended, bump _PRICED_ROW_COUNT and say so "
        "in the PR")
    header, row = rows[which]
    assert len(row) == len(header), (header, row)
    for need in ("value", "unit", "publisher", "period", "basis"):
        assert need in header, (need, header)
    cells = dict(zip(header, row))
    assert _number(cells["value"]) is not None, row
    assert _MONEY_UNIT.match(cells["unit"]), row
    assert cells["publisher"], row
    assert cells["period"], row
    assert cells["basis"], row


def test_each_group_average_row_is_the_mean_of_its_rows():
    """A row that declares itself a group average of its table's rows must
    equal that mean, within the rounding its own printed decimals allow."""
    averages = 0
    for table in _priced_tables():
        header = [h.lower() for h in table[0]]
        value_col = header.index("value")
        for row in table[1:]:
            if "group average" not in row[0].lower():
                continue
            averages += 1
            printed = row[value_col]
            shown = _number(printed)
            assert shown is not None, row
            others = [_number(r[value_col]) for r in table[1:]
                      if r is not row]
            assert all(v is not None for v in others), table[0]
            mean = sum(others) / len(others)
            decimals = len(printed.split(".", 1)[1]) if "." in printed else 0
            assert abs(shown - mean) <= 0.5 * 10 ** -decimals + 1e-9, (
                row, mean)
    assert averages >= 2, "no group-average row found"
