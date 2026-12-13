"""The general cost build-up norms are seeded and come back for a plain pricing ask.

The knowledge file is data. This test does not read a value out of it into
code. It proves three things:
- the seeder picks the file up;
- the file comes back from the same retrieval the model's search uses, among
  every other bundled knowledge note, for a pricing ask on two different
  inputs;
- the file states its order of priority (user, company, project documents,
  golden norms, general norms), every row names its source, and the
  file carries no "draft" marking.
Delete the file and every test here goes red.
"""
from __future__ import annotations

import glob
import os
import re

import pytest

from app.core.rag import vector_store as vs

_NAME = "cost_buildup_norms.md"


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


def test_the_seeder_picks_up_the_norms_file(monkeypatch, tmp_path):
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
    "price the rebar still to fix",
    "how much cement for the blinding",
])
def test_a_plain_pricing_ask_retrieves_the_norms(every_note_ingested, ask):
    from app.core.rag.retriever import retrieve_with_filter

    chunks, _noise = retrieve_with_filter(ask, every_note_ingested, k=8)
    got = [c.doc_id for c in chunks]
    assert _NAME in got, f"{ask!r} retrieved {got}"


@pytest.mark.parametrize("rank,layer", list(enumerate(
    ("the user", "client", "project's own documents", "shovel golden norms",
     "general norms"))))
def test_the_file_states_its_order_of_priority(rank, layer):
    section = _text().split("## Order of priority", 1)[1].split("\n## ", 1)[0]
    items = [" ".join(m.split()).lower() for m in re.findall(
        r"^\d+\.\s+(.+?)(?=^\d+\.|\Z)", section, re.MULTILINE | re.DOTALL)]
    assert len(items) == 5, items
    assert layer in items[rank], (layer, items[rank])


def _table_rows(text: str) -> list[list[str]]:
    rows = []
    for line in text.splitlines():
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0].lower() in ("norm", "kind of figure", "activity", "element"):
            continue
        rows.append(cells)
    return rows


@pytest.mark.parametrize("name", [_NAME, "where_to_find_it.md"])
def test_every_table_row_names_its_source(name):
    """A figure with no source is not taught (13:05Z). Each row ends in a
    non-empty source cell."""
    with open(os.path.join(_knowledge_dir(), name), encoding="utf-8") as fh:
        rows = _table_rows(fh.read())
    assert rows
    for cells in rows:
        assert len(cells) >= 2 and cells[-1], cells
    if name == _NAME:
        for cells in rows:
            assert len(cells) == 3, cells


_OWNER_SOURCE = re.compile(r"^owner, \d{1,2} [A-Z][a-z]{2} \d{4}$")


def _source_kind(cell: str) -> str:
    """The kind of source a cell names, or '' when it names none. A
    reference file counts only when it is a live note in docs/knowledge; a
    formula only by its id in the formula library."""
    if cell == "Shovel golden norm":
        return "golden"
    if _OWNER_SOURCE.match(cell):
        return "owner"
    if cell.startswith("the project's "):
        return "project"
    m = re.match(r"^formulas? ([a-z_]+)(?: and ([a-z_]+))?,", cell)
    if m:
        from app.lib import formula_registry
        ids = [i for i in m.groups() if i]
        return "formula" if all(formula_registry.get(i) for i in ids) else ""
    m = re.match(r"^([a-z0-9_]+)[ ,]", cell)
    if m and os.path.isfile(os.path.join(_knowledge_dir(), m.group(1) + ".md")):
        return "reference"
    return ""


def test_every_norm_source_is_a_known_kind():
    """Figures with no source are not taught (13:06Z). A source cell must
    name a golden norm, a live reference note, a formula, the project's
    documents, or the owner with a date; any other text is no source."""
    rows = _table_rows(_text())
    kinds = {cells[-1]: _source_kind(cells[-1]) for cells in rows}
    assert all(kinds.values()), {c: k for c, k in kinds.items() if not k}
    assert {"golden", "reference", "formula", "project", "owner"} <= set(kinds.values())


@pytest.mark.parametrize("cell,kind", [
    ("Shovel golden norm", "golden"),
    ("owner, 13 Dec 2026", "owner"),
    ("productivity_norms_planning_defaults, rebar row", "reference"),
    ("formula concrete_mix_proportions, the factor it uses", "formula"),
    ("formula no_such_formula_id, its factor", ""),
    ("a_note_that_does_not_exist, some row", ""),
    ("set in a test set", ""),
    ("owner", ""),
])
def test_source_kind_reads_a_cell(cell, kind):
    assert _source_kind(cell) == kind


@pytest.mark.parametrize("words", [
    "figures with no source are not taught",
    "works them out from the project's documents, uses a shovel golden norm "
    "or a reference row, or asks",
])
def test_the_file_says_unsourced_figures_are_not_taught(words):
    assert words in " ".join(_text().split()).lower()


def test_the_rules_for_every_answer_keep_the_three_lines():
    section = _text().split("## Rules for every answer", 1)[1].split("\n## ", 1)[0]
    flat = " ".join(section.split()).lower()
    for line in ("a named row always carries its figure",
                 "asked for and marked missing",
                 "never become a code default"):
        assert line in flat, line


def test_no_norm_is_marked_draft():
    assert not re.search(r"draft|owner to confirm", _text(), re.IGNORECASE)
