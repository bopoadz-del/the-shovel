"""The answering model looks at a page of a project document itself.

``look_at_page`` names a document the caller may open and one of its pages.
Code renders the page and the driver loop sends it to the model as an image
after the round's tool replies. The tool's own text holds the document and the
page, never the picture, and no record of the turn keeps it. Every test writes
its own PDFs and the provider is faked; invented words only.
"""
from __future__ import annotations

import json
import uuid

import pytest

from app.agents.base import page_view
from app.agents.core import tool_registry
from app.agents.driver import loop
from app.core import projects as store

PNG = b"\x89PNG\r\n\x1a\n"
#: Two documents of different lengths, and the words each page carries.
PLANKS = ("planks.pdf", ["North bay planks", "South bay planks"])
JOISTS = ("joists.pdf", ["Joist row one", "Joist row two", "Joist row three"])


def _pdf(path, pages: list[str]) -> None:
    import fitz  # PyMuPDF

    doc = fitz.open()
    for words in pages:
        doc.new_page(width=300, height=200).insert_text((40, 60), words)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def project(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIVER_MODE", "on")
    from app.core import users

    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    project_id = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("A project", user_id="u1", project_id=project_id)

    def add(name: str, pages: list[str]) -> dict:
        path = tmp_path / name
        _pdf(path, pages)
        return store.add_document(project_id=project_id, original_name=name,
                                  stored_as=name, file_path=str(path))

    return project_id, add


async def _look(project_id, args):
    tool_registry.load()
    assert tool_registry.get(page_view.LOOK).handler is page_view.handle_look_at_page
    return await page_view.handle_look_at_page(tool_registry.ToolCall(
        agent=None, name=page_view.LOOK, args=args, project_id=project_id))


# --- the tool: the page as a picture, the reply as words ----------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("document,page", [(PLANKS, 1), (PLANKS, 2), (JOISTS, 1), (JOISTS, 3)])
async def test_a_page_comes_back_as_a_picture_and_the_reply_holds_no_bytes(project, document, page):
    project_id, add = project
    name, pages = document
    doc = add(name, pages)
    out = await _look(project_id, {"document_id": doc["id"], "page": page})
    assert out["ok"] is True
    assert out["result"] == {"document_id": doc["id"], "filename": name, "page": page, "pages": len(pages)}
    assert out[page_view.SHOWN]["png"].startswith(PNG)
    # the words of the reply are small and carry no picture
    assert len(json.dumps(out["result"])) < 300


@pytest.mark.asyncio
@pytest.mark.parametrize("document,page", [(PLANKS, 2), (JOISTS, 3)])
async def test_the_picture_is_the_page_asked_for(project, document, page):
    import fitz  # PyMuPDF

    project_id, add = project
    name, pages = document
    doc = add(name, pages)
    asked = (await _look(project_id, {"document_id": name, "page": page}))[page_view.SHOWN]["png"]
    first = (await _look(project_id, {"document_id": doc["id"], "page": 1}))[page_view.SHOWN]["png"]
    assert asked != first
    with fitz.open(doc["file_path"]) as held:
        assert asked == held[page - 1].get_pixmap(dpi=200).tobytes("png")


@pytest.mark.asyncio
@pytest.mark.parametrize("document,zone", [(PLANKS, [0, 0, 150, 100]), (JOISTS, [30, 40, 200, 80])])
async def test_a_zone_shows_that_part_of_the_page_and_is_named_in_the_reply(project, document, zone):
    project_id, add = project
    name, pages = document
    doc = add(name, pages)
    whole = await _look(project_id, {"document_id": doc["id"], "page": 1})
    part = await _look(project_id, {"document_id": doc["id"], "page": 1, "zone": zone})
    assert part["result"]["zone"] == [float(v) for v in zone]
    assert len(part[page_view.SHOWN]["png"]) < len(whole[page_view.SHOWN]["png"])
    assert str(zone[2]) in page_view.caption(part["result"]) and "zone" not in page_view.caption(whole["result"])


@pytest.mark.asyncio
@pytest.mark.parametrize("document,past", [(PLANKS, 3), (JOISTS, 4), (JOISTS, 40)])
async def test_a_page_past_the_end_is_refused_with_the_page_count(project, document, past):
    project_id, add = project
    name, pages = document
    doc = add(name, pages)
    out = await _look(project_id, {"document_id": doc["id"], "page": past})
    assert out["ok"] is False and page_view.SHOWN not in out
    assert f"has {len(pages)} pages; there is no page {past}" in out["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_a_user_of_another_project_is_refused_as_the_document_reader_refuses(project, document):
    from app.agents.base.tools import handle_fetch_document

    project_id, add = project
    name, pages = document
    doc = add(name, pages)
    other = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("Another project", user_id="u1", project_id=other)
    for wanted in (doc["id"], name):
        out = await _look(other, {"document_id": wanted, "page": 1})
        read = await handle_fetch_document(tool_registry.ToolCall(
            agent=None, name="fetch_document", args={"document_id": wanted}, project_id=other))
        assert out["ok"] is False and read["ok"] is False and page_view.SHOWN not in out
        assert out["result"] == read["result"]   # the same refusal, word for word


@pytest.mark.asyncio
@pytest.mark.parametrize("args,said", [
    ({"page": 1}, "provide document_id"),
    ({"document_id": "x", "page": "two"}, "page is a whole number from 1"),
    ({"document_id": "x", "page": 0}, "page is a whole number from 1"),
    ({"document_id": "x", "zone": [1, 2, 3]}, "zone is four numbers"),
    ({"document_id": "x", "zone": [50, 50, 10, 10]}, "greater than"),
])
async def test_a_call_the_tool_cannot_read_says_which_input(project, args, said):
    out = await _look(project[0], args)
    assert out["ok"] is False and said in out["result"]["error"] and page_view.SHOWN not in out


@pytest.mark.asyncio
@pytest.mark.parametrize("name,body", [("notes.pdf", b"not a pdf at all"), ("list.pdf", b"")])
async def test_a_file_that_cannot_be_drawn_is_reported_and_nothing_is_shown(project, tmp_path, name, body):
    project_id, _add = project
    path = tmp_path / name
    path.write_bytes(body)
    doc = store.add_document(project_id=project_id, original_name=name, stored_as=name, file_path=str(path))
    out = await _look(project_id, {"document_id": doc["id"], "page": 1})
    assert out["ok"] is False and page_view.SHOWN not in out
    assert name in out["result"]["error"] and "could not be shown as an image" in out["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("document", [PLANKS, JOISTS])
async def test_off_the_driver_path_no_picture_is_made(project, monkeypatch, document):
    # only the driver loop takes the picture off a reply: no other path is handed one
    project_id, add = project
    doc = add(*document)
    monkeypatch.setenv("DRIVER_MODE", "off")
    out = await _look(project_id, {"document_id": doc["id"], "page": 1})
    assert out["ok"] is False and page_view.SHOWN not in out
    assert "only on the driver path" in out["result"]["error"]


# --- what is sent to the model ------------------------------------------------

def _messages(rounds: int) -> list[dict]:
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "What does page 2 show?"}]
    for n in range(rounds):
        msgs += [{"role": "assistant", "content": "", "tool_calls": [
                      {"id": f"c{n}", "type": "function", "function": {"name": "look_at_page", "arguments": "{}"}}]},
                 {"role": "tool", "name": "look_at_page", "tool_call_id": f"c{n}", "content": "{}"}]
    return msgs


@pytest.mark.parametrize("rounds", [1, 3])
def test_with_no_page_shown_the_messages_sent_are_the_turns_own(rounds):
    msgs = _messages(rounds)
    assert loop._with_pages(msgs, []) is msgs


@pytest.mark.parametrize("rounds,shown_after", [(1, [1]), (3, [1, 3])])
def test_a_page_is_sent_after_its_rounds_tool_replies_and_is_not_added_to_the_turn(rounds, shown_after):
    from app.core import bill_page_read

    msgs = _messages(rounds)
    before = json.dumps(msgs)
    pages = [(2 + 2 * n, bill_page_read.page_read_messages(f"page of round {n}", PNG + bytes([n])))
             for n in shown_after]
    sent = loop._with_pages(msgs, pages)
    assert json.dumps(msgs) == before and len(sent) == len(msgs) + len(shown_after)
    for (at, shown), n in zip(pages, range(len(pages))):
        where = sent.index(shown[0])
        assert sent[where - 1]["role"] == "tool" and where == at + n
    assert [m for m in sent if not isinstance(m.get("content"), list)] == msgs


@pytest.mark.parametrize("picture", [PNG + b"one", PNG + b"another page"])
def test_the_request_carries_the_image_part_whole(monkeypatch, picture):
    import base64

    from app.agents.driver import llm
    from app.agents.runtime import _llm_config, _sanitize_messages_for_provider
    from app.core import bill_page_read

    monkeypatch.setenv("DEEPSEEK_API_KEY", "invented-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    shown = bill_page_read.page_read_messages("planks.pdf, page 2, as an image.", picture)
    sent = loop._with_pages(_messages(1), [(4, shown)])
    assert _sanitize_messages_for_provider(sent)[-1] == shown[0]   # a content list passes unchanged

    class Agent:
        model, temperature, max_tokens, name = "", 0.2, 1000, "driver"

    payload = llm._payload(_llm_config(), Agent(), sent, None, "", stream=True)
    parts = [part for m in payload["messages"] if isinstance(m.get("content"), list) for part in m["content"]]
    images = [part for part in parts if part.get("type") == "image_url"]
    assert len(images) == 1
    assert images[0]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(picture).decode("ascii")
    assert [part["text"] for part in parts if part.get("type") == "text"] == ["planks.pdf, page 2, as an image."]


# --- a whole turn through the public route -------------------------------------

def _call(name, args, call_id):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.mark.parametrize("document,page", [(PLANKS, 2), (JOISTS, 3)])
def test_a_turn_shows_the_model_the_page_and_keeps_no_picture(project, monkeypatch, caplog, document, page):
    import logging

    from fastapi.testclient import TestClient

    from app.agents.driver import llm
    from app.main import app
    from tests._dev_key import DEV_KEY

    project_id, add = project
    name, pages = document
    doc = add(name, pages)
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setattr(store, "get_project_accessible", lambda pid, uid=None: {"id": pid, "name": "P"})
    seen = []

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        seen.append(([dict(m) for m in messages], [t["function"]["name"] for t in offered or []]))
        if len(seen) == 1:
            yield "done", {"status": "success", "message": {"content": "", "tool_calls": [
                _call(page_view.LOOK, {"document_id": doc["id"], "page": page}, "c1")]}}
            return
        yield "content", "The page is a plan."
        yield "done", {"status": "success", "message": {"content": "The page is a plan."}}

    monkeypatch.setattr(llm, "stream", fake_stream)
    body = {"message": f"What does page {page} of {name} show?", "project_id": project_id, "history": []}
    with caplog.at_level(logging.INFO), TestClient(app) as client:
        text = client.post("/v1/chat/stream", json=body,
                           headers={"Authorization": "Bearer " + DEV_KEY, "X-Fork-Driver": "on"}).text
    assert len(seen) == 2
    first, offered = seen[0]
    assert page_view.LOOK in offered                                  # the tool is offered
    assert not any(isinstance(m.get("content"), list) for m in first)  # no page before it is asked for
    second = seen[1][0]
    # the tool's own message: the document and the page, no picture
    reply = next(m for m in second if m.get("role") == "tool")
    held = json.loads(reply["content"])
    assert held["result"] == {"document_id": doc["id"], "filename": name, "page": page, "pages": len(pages)}
    assert page_view.SHOWN not in held and "png" not in reply["content"] and "base64" not in reply["content"]
    # the page, once, right after the tool reply
    shown = [m for m in second if isinstance(m.get("content"), list)]
    assert len(shown) == 1 and second[second.index(shown[0]) - 1] is reply
    images = [part for part in shown[0]["content"] if part.get("type") == "image_url"]
    assert len(images) == 1 and images[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert shown[0]["content"][0]["text"] == f"{name}, page {page}, as an image."
    # nothing the turn sends back or writes down holds the picture
    picture = images[0]["image_url"]["url"][len("data:image/png;base64,"):]
    assert picture[:60] not in text and "data:image/png" not in text
    assert not any(picture[:60] in record.getMessage() for record in caplog.records)


# --- where a named document is looked for --------------------------------------

@pytest.mark.parametrize("document,where", [(PLANKS, "own"), (JOISTS, "own"), (PLANKS, "shared"), (JOISTS, "shared")])
def test_a_document_is_looked_for_in_the_project_then_in_the_shared_documents(monkeypatch, project, document, where):
    from app.agents.base.page_view import _document
    from app.core.rag import retriever

    project_id, add = project
    name, pages = document
    shared = f"shared-{project_id}"
    store.create_project("Shared", user_id="u1", project_id=shared)
    monkeypatch.setattr(retriever, "_general_knowledge_project_ids", lambda: [shared])
    doc = add(name, pages)
    if where == "shared":
        doc = store.add_document(project_id=shared, original_name="shared-" + name,
                                 stored_as="shared-" + name, file_path=doc["file_path"])
    assert _document(project_id, doc["id"])["id"] == doc["id"]                       # by its id
    assert _document(project_id, doc["original_name"])["id"] == doc["id"]            # by its file name
    assert _document(project_id, "no-such-document") is None
    # a project that is neither the caller's nor a shared one is not looked in
    other = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("Another project", user_id="u1", project_id=other)
    monkeypatch.setattr(retriever, "_general_knowledge_project_ids", lambda: [])
    assert _document(other, doc["id"]) is None
