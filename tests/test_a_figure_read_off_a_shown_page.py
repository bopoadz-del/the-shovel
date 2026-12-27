"""A figure the model read off a page it was shown has that page as its source.

The model is shown a page as an image (``look_at_page``). The picture is never
in the turn's messages: the only record of it is the tool's reply, which names
the document and the page. A figure of the answer whose own sentence, or the
bracket that closes it, names that document and that page is marked as read
from the page as an image: not checked against its text, because code never
read it. Every other figure is marked as before.

The messages the exit check reads are taken from real turns through the chat
route with the model scripted, as the loop hands them to the exit check; then
the exit check is asked about each answer. Two documents of different lengths,
two pages each; invented words only.
"""
from __future__ import annotations

import json
import uuid

import pytest

from app.agents import provenance_trail as pt
from app.agents.driver import loop
from app.core import projects as store
from tests.test_the_model_sees_the_page import _pdf

FLAG = "read from the page as an image; not checked against its text"
LOOK_ID = "look-1"

#: (file name, figure, the sentence that states it, how many pages). Every page
#: says the figure, so a document reader that opens the file holds it (R5). No
#: word of a sentence is a file's name or its stem: those name the document.
JOISTS = ("framing_plan_A.pdf", "450 mm", "The joists are at 450 mm centres", 9)
PLANKS = ("deck-schedule.pdf", "38 mm", "The deck planks are 38 mm thick", 4)
CASES = [(JOISTS, 3), (JOISTS, 7), (PLANKS, 2), (PLANKS, 4)]


@pytest.fixture
def project(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from app.core import users

    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    project_id = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("A project", user_id="u1", project_id=project_id)

    def add(document) -> dict:
        name, _figure, sentence, pages = document
        path = tmp_path / name
        _pdf(path, [f"Sheet {n}. {sentence}." for n in range(1, pages + 1)])
        return store.add_document(project_id=project_id, original_name=name,
                                  stored_as=name, file_path=str(path))

    return project_id, add


def _call(name, args, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _handed(monkeypatch, project_id, calls, question):
    """The messages the loop hands the exit check at the end of one turn in
    which the model makes ``calls`` (one round each) and then answers."""
    from fastapi.testclient import TestClient

    from app.agents.driver import llm
    from app.main import app
    from tests._dev_key import DEV_KEY

    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setattr(store, "get_project_accessible", lambda pid, uid=None: {"id": pid, "name": "P"})
    handed, rounds = [], list(calls)
    real = loop._account

    def spy(marked, shown, msgs, work=None):
        handed.append([dict(m) for m in msgs])
        return real(marked, shown, msgs, work)

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        if rounds:
            yield "done", {"status": "success", "message": {"content": "", "tool_calls": [rounds.pop(0)]}}
            return
        yield "content", "Read."
        yield "done", {"status": "success", "message": {"content": "Read."}}

    monkeypatch.setattr(loop, "_account", spy)
    monkeypatch.setattr(llm, "stream", fake_stream)
    body = {"message": question, "project_id": project_id, "history": []}
    with TestClient(app) as client:
        client.post("/v1/chat/stream", json=body,
                    headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"})
    assert handed, "the turn never reached the exit check"
    return handed[-1]


def _looked(monkeypatch, project, document, page, read_first=False):
    project_id, add = project
    doc = add(document)
    calls = [_call("fetch_document", {"document_id": doc["id"]}, "read-1")] if read_first else []
    calls.append(_call("look_at_page", {"document_id": doc["id"], "page": page}, LOOK_ID))
    msgs = _handed(monkeypatch, project_id, calls, "What does the sheet show?")
    shown = [m for m in msgs if m.get("role") == "tool" and m.get("tool_call_id") == LOOK_ID]
    assert len(shown) == 1 and json.loads(shown[0]["content"])["ok"] is True  # the page was shown
    return doc, msgs


def _checked(answer, msgs, figure, citation):
    out, trail, report = loop.exit_check(answer, msgs, shared=True)
    assert figure in out and citation in out  # the figure and its citation stay as written
    entry = next(e for e in trail if e["figure"] == figure)
    return entry, report


def _other(document, page):
    return page - 1 if page > 1 else page + 1


# --- R1: the document and the page shown this turn ------------------------------

@pytest.mark.parametrize("document,page", CASES)
def test_a_figure_cited_to_the_page_shown_has_that_page_as_its_source(monkeypatch, project, document, page):
    name, figure, sentence, _pages = document
    doc, msgs = _looked(monkeypatch, project, document, page)
    citation = f"({name}, page {page})"
    entry, report = _checked(f"{sentence} {citation}.", msgs, figure, citation)
    assert entry["source"] == pt.SOURCE_PAGE_IMAGE == "page_image"
    assert (entry["doc_name"], entry["page"], entry["doc_id"]) == (name, page, doc["id"])
    assert entry["traces_to"] == LOOK_ID
    assert entry["flag"] == FLAG == pt.FLAG_PAGE_IMAGE
    assert figure not in report["figures_unsourced"]
    assert f"page {page}" not in report["bare_numbers_unheld"]


@pytest.mark.parametrize("document,page", CASES)
def test_the_page_may_be_cited_in_the_bracket_that_closes_the_sentence(monkeypatch, project, document, page):
    name, figure, sentence, _pages = document
    _doc, msgs = _looked(monkeypatch, project, document, page)
    for citation in (f"[source: {name}, p. {page}]", f"({name.rsplit('.', 1)[0]}, pp. {page})"):
        entry, report = _checked(f"{sentence}. {citation}", msgs, figure, citation)
        assert (entry["source"], entry["page"], entry["flag"]) == ("page_image", page, FLAG)
        assert figure not in report["figures_unsourced"]


# --- R2: another page of that document, not shown this turn ----------------------

@pytest.mark.parametrize("document,page", CASES)
def test_a_figure_cited_to_a_page_not_shown_has_no_source(monkeypatch, project, document, page):
    name, figure, sentence, _pages = document
    _doc, msgs = _looked(monkeypatch, project, document, page)
    citation = f"({name}, page {_other(document, page)})"
    entry, report = _checked(f"{sentence} {citation}.", msgs, figure, citation)
    assert (entry["source"], entry["flag"]) == (None, pt.FLAG_NONE)
    assert figure in report["figures_unsourced"]


# --- R3: a page cited, and no page was shown this turn ----------------------------

@pytest.mark.parametrize("document,page", CASES)
def test_a_figure_cited_to_a_page_when_no_page_was_shown_has_no_source(monkeypatch, project, document, page):
    project_id, add = project
    name, figure, sentence, _pages = document
    add(document)
    msgs = _handed(monkeypatch, project_id, [_call("list_project_documents", {}, "list-1")],
                   "What does the sheet show?")
    assert not any(m.get("tool_call_id") == LOOK_ID for m in msgs)
    citation = f"({name}, page {page})"
    entry, report = _checked(f"{sentence} {citation}.", msgs, figure, citation)
    assert (entry["source"], entry["flag"]) == (None, pt.FLAG_NONE)
    assert figure in report["figures_unsourced"]
    assert f"page {page}" in report["bare_numbers_unheld"]


# --- R4: a page shown, and the answer names no document or page -------------------

@pytest.mark.parametrize("document,page", CASES)
def test_a_figure_that_names_no_document_or_page_has_no_source(monkeypatch, project, document, page):
    name, figure, sentence, _pages = document
    _doc, msgs = _looked(monkeypatch, project, document, page)
    for answer, citation in ((f"{sentence}.", sentence),
                             (f"{sentence} (page {page}).", f"(page {page})"),          # no document
                             (f"{sentence} ({name}).", f"({name})"),                    # no page
                             (f"From {name}, page {page}:\n{sentence}.", sentence)):   # not its sentence
        entry, report = _checked(answer, msgs, figure, citation)
        assert (entry["source"], entry["flag"]) == (None, pt.FLAG_NONE), answer
        assert figure in report["figures_unsourced"]


# --- R5: a figure a passage already holds keeps that source -----------------------

@pytest.mark.parametrize("document,page", CASES)
def test_a_figure_a_passage_holds_keeps_that_source_when_a_page_was_also_shown(
        monkeypatch, project, document, page):
    name, figure, sentence, _pages = document
    doc, msgs = _looked(monkeypatch, project, document, page, read_first=True)
    citation = f"({name}, page {page})"
    entry, report = _checked(f"{sentence} {citation}.", msgs, figure, citation)
    assert entry["source"] == pt.SOURCE_PROJECT
    assert entry["doc_id"] == doc["id"] and entry["flag"] != FLAG
    assert figure not in report["figures_unsourced"]


@pytest.mark.parametrize("document, page, dims, figure", [
    (JOISTS, 3, {"length_m": 10, "width_m": 5, "depth_m": 0.2}, "10 m3"),
    (PLANKS, 2, {"length_m": 12, "width_m": 6, "depth_m": 0.25}, "18 m3"),
])
def test_a_figure_a_calculator_gave_keeps_that_source_when_a_page_was_also_shown(
        monkeypatch, project, document, page, dims, figure):
    project_id, add = project
    name = document[0]
    doc = add(document)
    msgs = _handed(monkeypatch, project_id, [
        _call("construction_calc", {"calculation": "concrete_volume", "params": dims}, "calc-1"),
        _call("look_at_page", {"document_id": doc["id"], "page": page}, LOOK_ID)], "How much concrete?")
    citation = f"({name}, page {page})"
    entry, report = _checked(f"The slab takes {figure} of concrete {citation}.", msgs, figure, citation)
    assert entry["source"] == pt.SOURCE_CALCULATOR and entry["flag"] != FLAG
    assert figure not in report["figures_unsourced"]
