"""A search result names a page; the reader opens that page.

A long programme is thousands of short pieces. Search named the four pages
that held every date, and the reader could only be sent to a character
position, so the model guessed positions for sixteen rounds.

A stored page number is the page a piece STARTS on. The top of a page, or a
whole short page, lies in the piece begun before it, so the read begins there
and says so; a page nobody read is never called empty.
"""
from __future__ import annotations

import asyncio
import os

os.environ.setdefault("RAG_EMBEDDING_MODEL", "fake")

import numpy as np
import pytest

from app.agents.base.tools import handle_fetch_document
from app.agents.core.tool_registry import ToolCall
from app.agents.runtime import _page_span
from app.core import doc_index, projects
from app.core.rag import vector_store as vs

PROJECT = "page_reader_project"
PIECES = [("cover sheet", 1), ("crane 140 days", 49), ("pump 160 days", 49), ("crane starts", 208), ("no page", None)]


@pytest.fixture
def world(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_GENERAL_KNOWLEDGE_PROJECTS", "")
    monkeypatch.setenv("MASTER_CORPUS_SOURCE_PROJECT_ID", "")
    from app.core import users

    projects.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    projects.create_project("Pages", user_id="u1", project_id=PROJECT)
    store = vs.get_store()

    def add(name, pieces):
        path = tmp_path / name
        path.write_text(" ".join(t for t, _ in pieces))
        doc = projects.add_document(project_id=PROJECT, original_name=name, stored_as=name, file_path=str(path))
        store.upsert_chunks(PROJECT, doc["id"], [t for t, _ in pieces],
                            np.zeros((len(pieces), store.dim), dtype="float32"), pages=[p for _, p in pieces])
        return doc["id"]

    return {"programme": add("programme.txt", PIECES), "note": add("note.txt", [("one", None), ("two", None)])}


def _read(**args):
    return asyncio.run(handle_fetch_document(ToolCall(agent=None, name="fetch_document", args=args, project_id=PROJECT)))


@pytest.mark.parametrize("page, first, never", [
    (1, "cover sheet", "crane"), (49, "cover sheet", "crane starts"), ("208", "pump 160 days", "crane 140 days"),
])
def test_the_read_begins_in_the_piece_before_and_ends_before_the_next_page(world, page, first, never):
    out = _read(document_id=world["programme"], page=page)
    assert out["ok"] is True
    body = out["result"]["content"]
    assert body.startswith(first) and never not in body
    whole = _read(document_id=world["programme"])["result"]["content"]
    assert whole[out["result"]["read_from"]:out["result"]["read_to"]].strip() == body.strip()


@pytest.mark.parametrize("number, after", [(1, "crane 140 days"), (49, "crane starts")])
def test_the_part_after_a_page_is_reached_by_the_position_the_reply_names(world, number, after):
    page = _read(document_id=world["programme"], page=number)["result"]
    assert page["truncated"] is True and f"start={page['read_to']}" in page["next"]
    assert _read(document_id=world["programme"], start=page["read_to"])["result"]["content"].startswith(after)


def test_a_page_wins_over_a_start_given_with_it(world):
    assert _read(document_id=world["programme"], page=208, start=3)["result"]["content"].startswith("pump 160 days")


@pytest.mark.parametrize("page, says", [
    (999, "no stored page number reaches page 999; the last part of the text begins on page 208"), (0, "whole number from 1"), (-4, "whole number from 1"),
    ("page 49", "whole number from 1"), ("49-50", "whole number from 1"), (49.5, "whole number from 1"),
])
def test_a_page_that_is_not_there_is_refused_and_nothing_is_opened_in_its_place(world, page, says):
    out = _read(document_id=world["programme"], page=page)
    assert out["ok"] is False and says in out["result"]["error"] and "content" not in out["result"]


def test_a_document_without_page_numbers_says_so(world):
    out = _read(document_id=world["note"], page=2)
    assert out["ok"] is False and "carries no page numbers" in out["result"]["error"]


@pytest.mark.parametrize("blank", [None, ""])
def test_no_page_reads_from_the_start_as_before(world, blank):
    assert _read(document_id=world["programme"], page=blank)["result"]["read_from"] == 0


@pytest.mark.parametrize("pages, page, of, holds, says", [
    ([1, 2, 2, 3], 2, None, "a|b|c", "begins on page 1; page 2 starts inside it"),
    ([1, 2, 2, 3], 1, None, "a", "begins on page 1."),
    ([1, 2, 2, 3], 3, None, "c|d", "begins on page 2; page 3 starts inside it"),
    ([1, 1, 4, 4], 3, None, "b", "no part of the text starts on page 3"),        # a short page inside b
    ([1, 1, 4, 4], 6, 9, "d", "no part of the text starts on page 6"),           # the last piece may reach it
    ([None, 2, None, 3], 2, None, "a|b|c", "begins on a page not stored; page 2 starts inside it"),
    ([None, 2, None, 3], 1, None, "a", "no part of the text starts on page 1"),
    ([7, 7, 8, 8], 7, None, "a|b", "begins on page 7."),
])
def test_the_span_holds_every_piece_the_page_may_stand_in(pages, page, of, holds, says):
    texts = ["a", "b", "c", "d"]
    (start, end, said), error = _page_span(texts, pages, page, None, of)
    assert error is None and "\n\n".join(texts)[start:end].split() == holds.split("|")
    assert says in said and "may run on into the next page" in said


@pytest.mark.parametrize("pages, page, read, of, says", [
    ([5, 6], 2, None, None, "page 2 holds no text: this document's text begins on page 5"),
    ([1, 3], 20, 3, 40, "page 20 was not read, so what it holds is not known"),
    ([1, 3], 41, 3, 40, "this document has 40 pages; there is no page 41"),
    ([1, 3], 9, None, None, "read it with start=3"),
])
def test_a_page_that_cannot_be_opened_says_which_of_the_reasons_it_is(pages, page, read, of, says):
    span, error = _page_span(["a", "b"], pages, page, read, of)
    assert span is None and says in error


@pytest.mark.parametrize("asked, said", [(20, "page 20 was not read"), (41, "this document has 40 pages")])
def test_an_unread_page_of_a_partly_read_scan_is_never_called_empty(world, asked, said):
    from app.core.ingest_status import PARTIAL_OCR
    from app.core.models import Document
    from app.core.db import SessionLocal

    with SessionLocal() as session:
        row = session.get(Document, world["programme"])
        row.ingest_status, row.pages_ocrd, row.pages_in_file = PARTIAL_OCR, 3, 40
        session.commit()
    error = _read(document_id=world["programme"], page=asked)["result"]["error"]
    assert said in error and "partially read, pages 1-3 of 40" in error and "holds no text" not in error


@pytest.mark.parametrize("words", [90, 330])
def test_every_page_of_a_real_file_opens_with_its_first_and_last_words(world, tmp_path, words):
    """The page numbers and the pieces come from the product's own chunker."""
    fitz = pytest.importorskip("fitz")
    path, count = tmp_path / f"spec_{words}.pdf", 12
    pdf = fitz.open()
    for p in range(1, count + 1):
        body = f"TOP{p:03d} clause opens. " + " ".join(f"p{p}w{i}" for i in range(words)) + f" END{p:03d}."
        assert pdf.new_page().insert_textbox(fitz.Rect(30, 30, 570, 810), body, fontsize=7) > 0
    pdf.save(str(path))
    pdf.close()
    chunks, meta = doc_index._produce_chunks(str(path), path.name, ".pdf", PROJECT, "default", False)
    doc = projects.add_document(project_id=PROJECT, original_name=path.name, stored_as=path.name, file_path=str(path))
    store = vs.get_store()
    store.upsert_chunks(PROJECT, doc["id"], chunks, np.zeros((len(chunks), store.dim), dtype="float32"),
                        pages=doc_index._pages_for(chunks, meta))
    from app.core.models import Document
    from app.core.db import SessionLocal

    with SessionLocal() as session:
        session.get(Document, doc["id"]).pages_in_file = count
        session.commit()
    for p in range(1, count + 1):
        out = _read(document_id=doc["id"], page=p)
        assert out["ok"], (p, out["result"])
        text = out["result"]["content"]
        assert f"TOP{p:03d}" in text and f"END{p:03d}" in text and out["result"]["page_says"], p
    assert "there is no page 13" in _read(document_id=doc["id"], page=count + 1)["result"]["error"]


@pytest.mark.parametrize("name, pages", [("programme", [p for _, p in PIECES]), ("note", [None, None])])
def test_the_pages_come_in_the_order_of_the_texts(world, name, pages):
    from app.core.rag import vector_store

    store = vector_store.get_store()
    assert store.doc_chunk_pages(PROJECT, world[name]) == pages
    assert len(store.doc_chunk_texts(PROJECT, [world[name]])[world[name]]) == len(pages)


def test_pages_that_do_not_line_up_with_the_text_are_never_used():
    span, error = _page_span(["a", "b"], [1], 1)
    assert span is None and "no page numbers" in error


@pytest.mark.parametrize("texts", [["one", "", "a third piece", "the last"], ["caf\u00e9 \u2014 m\u00b3", "two\nlines", "x" * 5000, "end"]])
def test_the_characters_before_a_piece_are_those_of_the_joined_text(world, texts):
    store = vs.get_store()
    store.upsert_chunks(PROJECT, "doc-x", texts, np.zeros((len(texts), store.dim), dtype="float32"))
    held = store.doc_chunk_texts(PROJECT, ["doc-x"])["doc-x"]
    joined = "\n\n".join(held)
    for i, piece in enumerate(held):
        at = store.chars_before_chunk(PROJECT, "doc-x", i)
        assert joined[at:at + len(piece)] == piece and at == sum(len(t) + 2 for t in held[:i])


@pytest.mark.parametrize("query, piece, to_document", [("two", "two", False), ("one", "one", True), ("two", "two", True)])
def test_a_passage_found_where_there_are_no_pages_is_opened_by_its_start(world, monkeypatch, query, piece, to_document):
    """A scanned contract holds no page numbers: opening its page was refused
    eight times in twenty questions and nothing said where to read instead."""
    monkeypatch.setattr("app.core.rag.retrieval_worker.enabled", lambda: False)
    rows, _ = doc_index._search_project_documents_traced(PROJECT, query, 5, document_id=world["note"] if to_document else None)
    # The two pieces rank alike here (no vectors), so the row is the one that shows the piece.
    row = next(r for r in rows if r["document_id"] == world["note"] and piece in r["snippet"])
    assert "page" not in row and "pages" not in row
    starts = [row["start"]] if to_document else row["starts"]
    opened = [_read(document_id=world["note"], start=s)["result"]["content"] for s in starts]
    assert any(text.startswith(piece) for text in opened)


@pytest.mark.parametrize("page, position", [(49, "page"), (208, "page")])
def test_a_passage_with_its_page_keeps_it_and_no_start(world, page, position):
    from types import SimpleNamespace

    kept = [SimpleNamespace(project_id=PROJECT, doc_id=world["programme"], chunk_index=1, page=page)]
    assert doc_index._row_document_fields(world["programme"], kept)["pages"] == [page]
    assert "starts" not in doc_index._row_document_fields(world["programme"], kept)


@pytest.mark.parametrize("lost", ["index", "store"])
def test_a_start_that_is_not_known_is_left_out(world, monkeypatch, lost):
    from types import SimpleNamespace

    def down(*_a):
        raise RuntimeError("store down")

    if lost == "store":
        monkeypatch.setattr(type(vs.get_store()), "chars_before_chunk", down)
    chunk = SimpleNamespace(project_id=PROJECT, doc_id=world["note"], chunk_index=None if lost == "index" else 1, page=None)
    assert doc_index._passage_starts([chunk]) == []
    assert "starts" not in doc_index._row_document_fields(world["note"], [chunk])


@pytest.mark.parametrize("lacks", ["project_id", "chunk_index"])
def test_a_piece_that_does_not_say_which_one_it_is_gives_no_start_and_asks_nothing(monkeypatch, lacks):
    from types import SimpleNamespace

    from app.core import doc_index
    from app.core.rag import vector_store

    asked = []
    monkeypatch.setattr(vector_store, "get_store", lambda: SimpleNamespace(
        chars_before_chunk=lambda *which: asked.append(which) or 120))
    whole = {"project_id": "p", "doc_id": "d", "chunk_index": 3}
    assert doc_index._passage_starts([SimpleNamespace(**whole)]) == [120] and asked == [("p", "d", 3)]
    assert doc_index._passage_starts([SimpleNamespace(**whole), SimpleNamespace(**{**whole, lacks: None})]) == []
    assert len(asked) == 2
