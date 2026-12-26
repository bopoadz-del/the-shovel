"""One turn, both halves: what the server sends is what the page is tested on.

Three turns are run through ``POST /v1/chat/stream`` with only the model and
the passages scripted: one that ends, one the user stops while the answer is
being written, one the user stops while a search runs and no word is out. Each
must be, event for event, the turn kept in ``fixtures/steps_stream_turns.json``.
``ProjectWorkspace.stepsPanel.visible.test.mjs`` plays that same file into the
real page. So a field renamed, dropped or added on one side is red here or
there, and neither half is proven against a stand-in of the other.

When the stream changes on purpose, the failing test names the file it wrote:
read it, put it in place of the kept one, and run the page's test.
"""
import asyncio
import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import doc_index, project_identity, turn_gate
from app.core import projects as store
from app.main import app
from tests.conftest import requires_construction_kit
from tests.lane5_core_support import call
from tests.test_stop_keeps_the_words import _actor, _ask, _shown, _stop, _until, _what_goes_out

KEPT = Path(__file__).parent / "fixtures" / "steps_stream_turns.json"

_PROJECT = "Zorvath Quay"
_DOC_ID = "3f2b8c1e-9a7d-4c1b-8f7e-0123456789ab"
_PASSAGE = "The invented wall is cast at a quarter metre."
#: The events of a turn's own work, and what of its last one the page puts on
#: the answer. The rest comes with the clock (heartbeats, timings) or belongs
#: to other panels, which have their own tests.
_OF_THE_TURN = ("tool_call", "tool_result", "sheet", "token", "error", "end")
_OF_THE_END = ("type", "content", "sheet", "ended", "message_id")


def _sheet(length, width, thickness, factor):
    return {"givens": [{"id": "g1", "what": "slab length", "value": length, "unit": "m"},
                       {"id": "g2", "what": "slab width", "value": width, "unit": "m"},
                       {"id": "g3", "what": "slab thickness", "value": thickness, "unit": "m"},
                       {"id": "g4", "what": "wastage factor", "value": factor, "unit": "-"}],
            "plan": [{"id": "s1", "entry": "formula:concrete_volume", "output": "volume_m3",
                      "inputs": {"length_m": "g1", "width_m": "g2", "thickness_m": "g3"}},
                     {"id": "s2", "entry": "formula:arithmetic_step", "output": "value",
                      "inputs": {"a": "s1", "b": "g4", "operator": "multiply"}}]}


_WRITTEN = "The slab takes 90 m3 of concrete, measured on the sheet from your three sizes. "

#: Each turn: the question, the model's replies (calls, or the pieces of its
#: words), and how it ends -- by itself, while the model writes, or while the
#: second search runs.
TURNS = {
    "ended": {
        "question": "How much concrete does an 18 m by 9 m slab, 0.3 m thick, need with 5 percent wastage?",
        "replies": [
            [("search_project_documents", {"query": f"slab thickness {_PROJECT}", "document_ids": [_DOC_ID]}),
             ("sheet_update", _sheet(18, 9, 0.3, 1.05))],
            [("run_step", {"step": "s1"}),
             ("construction_calc", {"calculation": "concrete_volume", "params": {"length_m": 18, "width_m": 9}}),
             ("construction_calc", {"calculation": "tolerance_check", "params": {"measured": 1}})],
            # The second step names an output its formula does not have: it
            # fails, the model mends its plan and runs it again.
            [("run_step", {"step": "s2"})],
            [("sheet_update", {"plan": [{"id": "s2", "entry": "formula:arithmetic_step", "output": "result",
                                         "inputs": {"a": "s1", "b": "g4", "operator": "multiply"}}]}),
             ("run_step", {"step": "s2"})],
            ["The slab needs 48.6 m3 of concrete. ", "With the wastage it is 51.03 m3."]],
    },
    "stopped while it wrote": {
        "question": "How much concrete does a 20 m by 15 m slab, 0.3 m thick, need?",
        "replies": [
            [("sheet_update", _sheet(20, 15, 0.3, 1.1))],
            [("run_step", {"step": "s1"})],
            [_WRITTEN, "The wastage comes on top. ", "The next"]],
        "on_screen": _WRITTEN,
    },
    "stopped before a word": {
        "question": "What does the specification say about the wall?",
        "replies": [
            [("search_project_documents", {"query": "wall thickness"})],
            [("search_project_documents", {"query": "wall cover"})]],
        "on_screen": "",
    },
}


def _script(monkeypatch, turn, holding):
    """The model and the passages of ``turn``; ``holding`` is set where the
    user will press Stop."""
    from app.agents.driver import llm

    left, stopped = list(turn["replies"]), "on_screen" in turn
    searches = []

    async def stream(_agent, _messages, _offered, model="", timeout=120.0):
        reply = left.pop(0)
        if isinstance(reply[0], tuple):
            nth = len(turn["replies"]) - len(left)
            calls = [call(name, args, f"c{nth}-{i}") for i, (name, args) in enumerate(reply)]
            yield "done", {"status": "success", "message": {
                "content": "", "reasoning_content": "I weigh the clause first.", "tool_calls": calls}}
            return
        for piece in reply:
            yield "content", piece
        if stopped:
            holding.set()
            await asyncio.sleep(30)
        yield "done", {"status": "success", "message": {"content": "".join(reply)}}

    async def passages(_project_id, query, top_k=5, **_kw):
        searches.append(query)
        if stopped and len(searches) == 2:
            holding.set()
            await asyncio.sleep(30)
        return [{"document_id": _DOC_ID, "chunk_index": i, "filename": name, "original_name": name,
                 "score": .9 - i / 10, "page": i + 1, "snippet": _PASSAGE}
                for i, name in enumerate(["Invented specification.pdf", "Invented wall drawing.pdf"])]

    monkeypatch.setattr(llm, "stream", stream)
    monkeypatch.setattr(doc_index, "search_project_documents", passages)


def _events(body):
    return [json.loads(line[6:]) for line in body.splitlines() if line.startswith("data: {")]


def _play(client, monkeypatch, turn):
    """``turn`` as the user has it: ask, press Stop where it is stopped, open
    the conversation again. Returns what was sent, said and stored."""
    headers, user_id = _actor(client, "steps-both-halves")
    pid = client.post("/v1/projects", json={"name": _PROJECT}, headers=headers).json()["id"]
    conv = f"ws-{pid}-{time.time_ns()}"
    world = {"headers": {**headers, "X-Fork-Driver": "sheet"}, "pid": pid, "conv": conv,
             "key": turn_gate.turn_key(user_id, conv)}
    holding, frames = threading.Event(), _what_goes_out(monkeypatch)
    _script(monkeypatch, turn, holding)
    try:
        asker, out = _ask(client, world, turn["question"])
        said = None
        if "on_screen" in turn:
            assert holding.wait(60)
            _until(lambda: _shown(frames).startswith(turn["on_screen"]) and (
                turn["on_screen"] or sum('"tool_call"' in f for f in frames) == 2))
            said = _stop(client, world).json()
        asker.join(60)
        assert out["status"] == 200, out
        stored = client.get(f"/v1/agents/conversations/{conv}/messages", headers=headers).json()["messages"]
    finally:
        store.archive_project(pid)
    return {"pid": pid, "conv": conv, "body": out["body"], "said": said, "stored": stored}


def _as_kept(turn, played):
    """The turn without what differs from run to run: ids get a fixed name,
    and the words of the answer are one event, however they were cut."""
    text = json.dumps({"events": _events(played["body"]), "stop": played["said"], "stored": played["stored"]})
    for nth, row in enumerate(played["stored"], 1):
        text = text.replace(row["id"], f"row-{nth}")
    text = text.replace(project_identity.neutral_id(played["pid"]), "PRJ-000000")
    seen = json.loads(text.replace(played["conv"], "conversation"))
    events = []
    for event in seen["events"]:
        if event["type"] not in _OF_THE_TURN:
            continue
        if event["type"] == "token" and events and events[-1]["type"] == "token":
            events[-1]["content"] += event["content"]
            continue
        if event["type"] == "end":
            event = {key: event[key] for key in _OF_THE_END if key in event}
        if isinstance(event.get("sheet"), dict):
            event["sheet"].pop("turn")  # the conversation and the time of asking
        events.append(event)
    return {"question": turn["question"], "events": events, "stop": seen["stop"],
            "stored": [{key: row[key] for key in ("id", "role", "content")} for row in seen["stored"]]}


@requires_construction_kit
@pytest.mark.parametrize("name", list(TURNS))
def test_a_turn_reaches_the_page_as_the_pages_own_test_has_it(monkeypatch, tmp_path, name):
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setenv("CHAT_STREAM_HEARTBEAT_SECONDS", "0.5")
    with TestClient(app) as client:
        played = _play(client, monkeypatch, TURNS[name])
    # Whatever is sent, in any field: no passage, no reasoning, no project name.
    for never in (_PROJECT, _PASSAGE, "I weigh the clause"):
        assert never not in played["body"]
    now = _as_kept(TURNS[name], played)
    fresh = tmp_path / "turn.json"
    fresh.write_text(json.dumps({name: now}, indent=1, ensure_ascii=False), encoding="utf-8")
    kept = json.loads(KEPT.read_text(encoding="utf-8")) if KEPT.exists() else {}
    assert now == kept.get(name), f"the server now sends another turn: {fresh}"


