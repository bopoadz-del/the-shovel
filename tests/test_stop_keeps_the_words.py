"""A stopped answer is kept: what was on the screen, and that it was stopped.

Real turns through ``POST /v1/chat/stream`` in driver mode, with only the
model scripted; Stop is pressed on ``POST /v1/chat/stop`` while the turn runs,
waits for a slot, or has ended, and the conversation is then opened again
(``GET /v1/agents/conversations/{id}/messages``).
"""
import asyncio
import json
import logging
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core import agent_memory, turn_gate
from app.core import projects as store
from app.main import app
from app.routers import chat
from tests._fixture_values import PW_10
from tests.lane5_core_support import call, install_driver_stream

_LONG = "The slab is cast in two pours, the first one from the core to the grid line."


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DRIVER_MODE", "on")
    monkeypatch.setenv("CHAT_STREAM_HEARTBEAT_SECONDS", "0.5")
    with TestClient(app) as c:
        yield c


def _actor(client, name):
    who = {"email": f"{name}@example.com", "password": PW_10}
    r = client.post("/v1/users/register", json=who)
    assert r.status_code in (201, 409), r.text
    r = client.post("/v1/users/login", json=who).json()
    return {"Authorization": f"Bearer {r['token']}"}, r["user"]["id"]


@pytest.fixture
def world(client):
    headers, user_id = _actor(client, "stop-words-owner")
    pid = client.post("/v1/projects", json={"name": "stop words"}, headers=headers).json()["id"]
    conv = f"ws-{pid}-{time.time_ns()}"
    yield {"headers": headers, "conv": conv, "pid": pid, "key": turn_gate.turn_key(user_id, conv)}
    store.archive_project(pid)


def _rows(client, world):
    r = client.get(f"/v1/agents/conversations/{world['conv']}/messages", headers=world["headers"])
    assert r.status_code == 200, r.text
    return [(m["role"], m["content"]) for m in r.json()["messages"]]


def _stop(client, world, headers=None):
    return client.post("/v1/chat/stop", json={"conversation_id": world["conv"]},
                       headers=headers or world["headers"])


def _ask(client, world, question):
    """Send ``question`` on a thread; (thread, what came back)."""
    out = {}

    def send():
        r = client.post("/v1/chat/stream", headers=world["headers"], json={
            "message": question, "project_id": world["pid"], "conversation_id": world["conv"]})
        out.update(status=r.status_code, body=r.text)

    asker = threading.Thread(target=send, daemon=True)
    asker.start()
    return asker, out


def _until(true, seconds=30):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not come in time"
        time.sleep(0.01)


def _what_goes_out(monkeypatch):
    """The frames of the turn as they leave the server, as they leave."""
    frames, real = [], chat.close_on_escape

    async def noted(stream, **kw):
        async for frame in real(stream, **kw):
            frames.append(frame)
            yield frame

    monkeypatch.setattr(chat, "close_on_escape", noted)
    return frames


def _shown(frames):
    lines = "".join(frames).splitlines()
    events = [json.loads(line[6:]) for line in lines if line.startswith("data: {")]
    return "".join(e.get("content", "") for e in events if e.get("type") == "token")


def _model_that_writes_then_holds(monkeypatch, pieces, holding):
    from app.agents.driver import llm

    async def stream(_agent, _messages, _offered, model="", timeout=120.0):
        for piece in pieces:
            yield "content", piece
        holding.set()
        await asyncio.sleep(30)
        yield "done", {"status": "success", "message": {"content": "".join(pieces)}}

    monkeypatch.setattr(llm, "stream", stream)


@pytest.mark.parametrize("pieces, on_screen", [
    # The loop holds the last finished sentence until the next one ends.
    ((_LONG + " ", "It is cured for a week. ", "The props"), _LONG + " "),
    ((_LONG + "\n\n", "It is cured for a week. ", "The props stay for two. ", "Then"),
     _LONG + "\n\nIt is cured for a week. "),
    (("The slab is",), ""),
    ((), ""),                                                  # stopped before the first word
])
def test_a_stopped_answer_is_stored_as_it_stood_on_the_screen(client, world, monkeypatch, pieces, on_screen):
    holding, frames = threading.Event(), _what_goes_out(monkeypatch)
    _model_that_writes_then_holds(monkeypatch, pieces, holding)
    asker, out = _ask(client, world, "How is the slab cast?")
    assert holding.wait(30)
    _until(lambda: _shown(frames) == on_screen)
    r = _stop(client, world).json()
    asker.join(15)
    shown = _shown([out["body"]])
    assert shown == on_screen
    kept = f"{shown.rstrip()}\n\n_You stopped this answer._" if on_screen else "You stopped this answer."
    assert _rows(client, world) == [("user", "How is the slab cast?"), ("assistant", kept)]
    row = agent_memory.get_messages(world["conv"])[-1]
    assert r == {"conversation_id": world["conv"], "stopped": True, "message_id": row["id"]}
    assert not row.get("provenance")
    # Pressed again: nothing to stop, and nothing more is stored.
    assert _stop(client, world).json() == {"conversation_id": world["conv"], "stopped": False}
    assert len(_rows(client, world)) == 2


@pytest.mark.parametrize("question", ["How is the slab cast?", "Who signs the pour card?"])
def test_a_turn_stopped_in_the_queue_never_runs(client, world, monkeypatch, question):
    """The slot comes after the Stop: the turn gives it back and says 409."""
    freed, asked_model = [], []
    waiting, slot = threading.Event(), threading.Event()

    async def acquire():
        waiting.set()
        while not slot.is_set():
            await asyncio.sleep(0.01)
        return lambda: freed.append("slot")

    async def stream(*_a, **_kw):
        asked_model.append(1)
        yield "done", {"status": "success", "message": {"content": _LONG}}

    from app.agents.driver import llm

    monkeypatch.setattr(turn_gate, "acquire", acquire)
    monkeypatch.setattr(llm, "stream", stream)
    asker, out = _ask(client, world, question)
    assert waiting.wait(30)
    assert _stop(client, world).json() == {"conversation_id": world["conv"], "stopped": True}
    slot.set()
    asker.join(15)
    assert out["status"] == 409 and "You stopped this answer." in out["body"]
    assert freed == ["slot"] and asked_model == []
    assert turn_gate.at_door(world["key"]) is None
    assert _rows(client, world) == []


@pytest.mark.parametrize("question", ["How is the slab cast?", "Who signs the pour card?"])
def test_a_stop_while_the_project_is_read_ends_the_turn_before_it_starts(client, world, monkeypatch, question):
    freed = []

    async def take_slot():
        return lambda: freed.append("slot")

    async def stopped_meanwhile(_project_id):
        assert turn_gate.stop(world["key"]) is True
        return None

    monkeypatch.setattr(turn_gate, "acquire", take_slot)
    monkeypatch.setattr(chat, "_turn_identity", stopped_meanwhile)
    asker, out = _ask(client, world, question)
    asker.join(15)
    assert out["status"] == 409 and freed == ["slot"]
    assert turn_gate.at_door(world["key"]) is None and _rows(client, world) == []


@pytest.mark.parametrize("answer", [_LONG, _LONG + " It is cured for a week."])
def test_a_stop_that_comes_with_the_last_words_adds_no_second_answer(client, world, monkeypatch, answer):
    """The answer is being stored when Stop is pressed: it is stored whole,
    and the Stop stores nothing beside it."""
    from app.agents.driver import llm

    async def scripted(_agent, _messages, _offered, model="", timeout=120.0):
        return {"status": "success", "message": {"content": answer}}

    monkeypatch.setattr(llm, "call", scripted)
    install_driver_stream(monkeypatch)
    writing, go_on, real = threading.Event(), threading.Event(), agent_memory.append_message

    def slow_append(conversation_id, role, content, *rest):
        if role == "assistant":
            writing.set()
            go_on.wait(10)
        return real(conversation_id, role, content, *rest)

    monkeypatch.setattr(agent_memory, "append_message", slow_append)
    asker, _out = _ask(client, world, "How is the slab cast?")
    assert writing.wait(30)
    said = {}
    presser = threading.Thread(target=lambda: said.update(_stop(client, world).json()), daemon=True)
    presser.start()
    _until(lambda: getattr(turn_gate.at_door(world["key"]), "stopped", True))
    go_on.set()
    presser.join(15), asker.join(15)
    assert said == {"conversation_id": world["conv"], "stopped": True}
    rows = _rows(client, world)
    assert [role for role, _ in rows] == ["user", "assistant"]
    assert rows[1][1].startswith(answer) and "You stopped" not in rows[1][1]


@pytest.mark.parametrize("who", ["stop-words-stranger", "stop-words-guest"])
def test_another_user_can_neither_stop_the_turn_nor_add_to_it(client, world, monkeypatch, who):
    holding = threading.Event()
    _model_that_writes_then_holds(monkeypatch, [_LONG], holding)
    asker, _out = _ask(client, world, "How is the slab cast?")
    assert holding.wait(30)
    stranger, _id = _actor(client, who)
    assert _stop(client, world, headers=stranger).status_code in (403, 404)
    door = turn_gate.at_door(world["key"])
    assert door.stopped is False and turn_gate.in_flight(world["key"]) == "How is the slab cast?"
    assert _rows(client, world) == [("user", "How is the slab cast?")]
    assert _stop(client, world).json()["stopped"] is True
    asker.join(15)


@pytest.mark.parametrize("fault", ["disk is full", "store is down"])
def test_a_store_that_fails_does_not_keep_the_turn_from_stopping(client, world, monkeypatch, caplog, fault):
    holding, real = threading.Event(), agent_memory.append_message

    def broken_append(conversation_id, role, content, *rest):
        if role == "assistant":
            raise OSError(fault)
        return real(conversation_id, role, content, *rest)

    monkeypatch.setattr(agent_memory, "append_message", broken_append)
    _model_that_writes_then_holds(monkeypatch, [_LONG], holding)
    caplog.set_level(logging.INFO)
    asker, _out = _ask(client, world, "How is the slab cast?")
    assert holding.wait(30)
    assert _stop(client, world).json() == {"conversation_id": world["conv"], "stopped": True}
    asker.join(15)
    assert not asker.is_alive() and turn_gate.at_door(world["key"]) is None
    assert f"was not stored conversation={world['conv']}" in caplog.text and fault in caplog.text


@pytest.mark.parametrize("words, kept", [
    (["Nine ", "days. "], "Nine days.\n\n_You stopped this answer._"),
    (["Two metres"], "Two metres\n\n_You stopped this answer._"),
    ([], "You stopped this answer."), (["\n", " "], "You stopped this answer.")])
def test_the_stored_words_are_the_ones_the_page_writes(words, kept):
    assert chat._stopped_answer(words) == kept
    page = (Path(__file__).parents[1] / "frontend/src/lib/streamOutcome.js").read_text(encoding="utf-8")
    assert f"STOPPED_MESSAGE = '{chat.STOPPED_MESSAGE}'" in page


@pytest.mark.parametrize("asked, stored, words, kept", [
    (True, False, ["Nine days."], ["assistant", "Nine days.\n\n_You stopped this answer._", []]),
    (True, False, [], ["assistant", "You stopped this answer.", []]),
    (False, False, ["Nine days."], None), (True, True, ["Nine days."], None)])
def test_what_a_stop_leaves_behind(monkeypatch, asked, stored, words, kept):
    rows = []
    monkeypatch.setattr(agent_memory, "append_message", lambda *row: rows.append(row) or {"id": 7})
    door = turn_gate.Door("q", asked=asked, stored=stored)
    assert chat._keep_stopped_answer(door, "conv-1", words) == ({"id": 7} if kept else None)
    assert rows == ([("conv-1", *kept)] if kept else [])


@pytest.mark.parametrize("door, refused", [
    (None, False), (turn_gate.Door("q"), False), (turn_gate.Door("q", stopped=True), True)])
def test_only_a_stopped_turn_is_refused(door, refused):
    from fastapi import HTTPException

    if not refused:
        assert chat._refuse_if_stopped(door) is None
        return
    with pytest.raises(HTTPException) as said:
        chat._refuse_if_stopped(door)
    assert (said.value.status_code, said.value.detail) == (409, "You stopped this answer.")


@pytest.mark.parametrize("final, retrieve_first", [("project-assistant", True), ("heavy-reasoning", False)])
def test_a_turn_run_again_does_not_keep_the_words_of_its_first_run(monkeypatch, final, retrieve_first):
    """The first run is thrown away before the page saw a word of it: its
    words are not the turn's, and its question is not asked twice."""
    import app.agents as agents
    import app.agents.runtime as runtime

    key = turn_gate.turn_key("u", f"again-{final}")
    runs, first_wrote = [], asyncio.Event()

    class Again:
        name = "project-assistant"

        async def chat_stream(self, _prompt, **_kw):
            door = turn_gate.at_door(key)
            runs.append((list(door.words), door.asked, door.stored))
            if len(runs) == 1:
                door.asked, door.words, door.stored = True, ["thrown away"], True
                first_wrote.set()
                await asyncio.sleep(30)
            yield {"type": "token", "content": "kept"}

    async def routed(_prompt, agent):
        await first_wrote.wait()
        return agent, {"requested": "project-assistant", "final": final, "retrieve_first": retrieve_first}

    async def no_action(_prompt, has_documents=False):
        return {"action": None}

    monkeypatch.setattr(chat, "understand_intent", no_action, raising=False)
    monkeypatch.setattr(runtime, "select_agent_for_message", routed, raising=False)
    monkeypatch.setattr(agents, "get_agent", lambda _name: Again())
    leave = turn_gate.arrive(key, "q")

    async def go():
        return "".join([f async for f in chat._predispatch_concurrent_stream(
            prompt="dune sand", history=[], project_id=None, user_id="u", conversation_id=key[-1],
            attached_docs=[], document_ids=[], body={}, session_id="s", rid="r")])

    try:
        assert "kept" in asyncio.run(asyncio.wait_for(go(), 20))
        assert runs == [([], False, False), ([], True, False)]
    finally:
        leave()


@pytest.mark.parametrize("rounds", [1, 2])
def test_a_turn_no_door_knows_is_answered_as_before(monkeypatch, rounds):
    """The other door to the same loop records no turn: no Stop, same rows."""
    from app.agents.driver import llm
    from tests.lane5_core_support import agent, run_driver

    left = [{"content": "", "tool_calls": [call("catalogue_lookup", {"ids": ["formula:none"]}, f"c{n}")]}
            for n in range(rounds)] + [{"content": _LONG}]

    async def scripted(_agent, _messages, _offered, model="", timeout=120.0):
        return {"status": "success", "message": left.pop(0)}

    monkeypatch.setattr(llm, "call", scripted)
    install_driver_stream(monkeypatch)
    rows = []
    monkeypatch.setattr(agent_memory, "get_or_create_conversation", lambda *_a, **_kw: None)
    monkeypatch.setattr(agent_memory, "append_message", lambda *row: rows.append(row[1]) or {"id": 1})
    events = run_driver(agent(), user_message="How is the slab cast?", conversation_id="no-door", user_id="u")
    assert events[-1]["type"] == "end" and rows == ["user", "assistant"]
    assert [e["call"] for e in events if e["type"] == "tool_result"] == [f"{n + 1}.1" for n in range(rounds)]
