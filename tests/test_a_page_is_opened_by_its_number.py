"""A search result names a page; the reader opens that page.

A long programme is thousands of short pieces. Search named the four pages
that held every date, and the reader could only be sent to a character
position, so the model guessed positions for sixteen rounds.
"""
from __future__ import annotations

import asyncio
import os

os.environ.setdefault("RAG_EMBEDDING_MODEL", "fake")

import numpy as np
import pytest

from app.agents.base.tools import handle_fetch_document
from app.agents.core.tool_registry import ToolCall
from app.agents.runtime import _page_start
from app.core import projects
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
    (1, "cover sheet", None), (49, "crane 140 days", "cover sheet"), ("208", "crane starts", "pump 160 days"),
])
def test_the_read_begins_at_the_first_text_of_the_page(world, page, first, never):
    out = _read(document_id=world["programme"], page=page)
    assert out["ok"] is True
    body = out["result"]["content"]
    assert body.startswith(first) and (never is None or never not in body)
    whole = _read(document_id=world["programme"])["result"]["content"]
    assert whole[out["result"]["read_from"]:] == body      # the position it names is the position it read


@pytest.mark.parametrize("number, first", [(49, "crane 140 days"), (208, "crane starts")])
def test_the_part_after_a_page_is_reached_by_the_position_the_reply_names(world, number, first):
    page = _read(document_id=world["programme"], page=number)["result"]
    again = _read(document_id=world["programme"], start=page["read_from"])["result"]
    assert again["content"] == page["content"] and page["content"].startswith(first)


def test_a_page_wins_over_a_start_given_with_it(world):
    assert _read(document_id=world["programme"], page=208, start=3)["result"]["content"].startswith("crane starts")


@pytest.mark.parametrize("page, says", [
    (50, "page 50 holds no text in this document; its text is on 3 pages between 1 and 208"),
    (999, "between 1 and 208"), (0, "whole number from 1"), (-4, "whole number from 1"),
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


@pytest.mark.parametrize("texts, pages, page, start", [
    (["ab", "cde", "f"], [1, 2, 2], 2, 4), (["ab", "cde", "f"], [None, 2, 3], 3, 9), (["ab"], [7], 7, 0),
])
def test_page_start_counts_the_joined_text(texts, pages, page, start):
    assert _page_start(texts, pages, page) == (start, None)
    assert "\n\n".join(texts)[start:].startswith(texts[pages.index(page)])


@pytest.mark.parametrize("name, pages", [("programme", [p for _, p in PIECES]), ("note", [None, None])])
def test_the_pages_come_in_the_order_of_the_texts(world, name, pages):
    from app.core.rag import vector_store

    store = vector_store.get_store()
    assert store.doc_chunk_pages(PROJECT, world[name]) == pages
    assert len(store.doc_chunk_texts(PROJECT, [world[name]])[world[name]]) == len(pages)


def test_pages_that_do_not_line_up_with_the_text_are_never_used():
    start, error = _page_start(["a", "b"], [1], 1)
    assert start == 0 and "no page numbers" in error
