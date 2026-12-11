"""The user's Stop ends the turn's WORK, not only its stream.

A real turn through ``POST /v1/chat/stream`` in driver mode: the project
assistant's speculative stream, the core loop, the driver loop, one or two tool calls,
then a further model call that is in flight (the model is scripted at
``llm.call``; everything above it is the product's own path). While that call
is in flight the owner presses Stop (``POST /v1/chat/stop``).

After the stop: the stop says it stopped a turn; the in-flight model call is
cancelled; no model call starts after it; no answer token reaches the page;
the turn's slot and its record at the door are free; and the server log
carries one line for the stop (conversation, stopped) and one for the turn.

Certification is run, not read: delete the ``finally: await
_end_with_turn(owned)`` in ``_predispatch_concurrent_stream`` and the model
call runs on after the stop (red here).
"""
import asyncio
import logging
import threading
import time

import pytest
from fastapi.testclient import TestClient

from app.core import projects as store
from app.core import turn_gate
from app.main import app
from tests._fixture_values import PW_10
from tests.lane5_core_support import call, install_driver_stream

_HELD_S = 4.0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DRIVER_MODE", "on")
    monkeypatch.setenv("CHAT_STREAM_HEARTBEAT_SECONDS", "0.5")
    with TestClient(app) as c:
        yield c


def _owner(client):
    email = "stop-work-owner@example.com"
    r = client.post("/v1/users/register", json={"email": email, "password": PW_10})
    assert r.status_code in (201, 409), r.text
    r = client.post("/v1/users/login", json={"email": email, "password": PW_10})
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["user"]["id"]


@pytest.mark.parametrize("tool_rounds", [1, 2])
def test_stop_cancels_the_in_flight_model_call_and_no_more_work_starts(client, monkeypatch, caplog,
                                                                         tool_rounds):
    from app.agents.driver import llm

    calls = []
    in_flight = threading.Event()
    cancelled = threading.Event()

    async def scripted_model(_agent, messages, offered, model="", timeout=120.0):
        calls.append(time.monotonic())
        if len(calls) <= tool_rounds:
            n = len(calls)
            return {"status": "success", "message": {"content": "", "tool_calls": [
                call("construction_calc", {"calculation": "excavation_volume",
                                           "params": {"length_m": 2 * n, "width_m": 3, "depth_m": 4}},
                     f"c{n}")]}}
        in_flight.set()
        try:
            await asyncio.sleep(_HELD_S)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return {"status": "success", "message": {"content": "an answer after the stop"}}

    monkeypatch.setattr(llm, "call", scripted_model)
    install_driver_stream(monkeypatch)

    headers, user_id = _owner(client)
    pid = client.post("/v1/projects", json={"name": "stop work"}, headers=headers).json()["id"]
    conv = f"ws-{pid}-{int(time.time() * 1000)}"
    key = ("chat-turn", user_id, conv)
    out = {}

    def ask():
        r = client.post("/v1/chat/stream", headers=headers, json={
            "message": "How much earth comes out of the pit?",
            "project_id": pid, "conversation_id": conv})
        out["status"], out["body"] = r.status_code, r.text

    caplog.set_level(logging.INFO)
    try:
        asker = threading.Thread(target=ask, daemon=True)
        asker.start()
        assert in_flight.wait(30), f"the second model call never started (calls={len(calls)})"
        assert turn_gate.in_flight(key) is not None

        r = client.post("/v1/chat/stop", json={"conversation_id": conv}, headers=headers)
        stopped_at = time.monotonic()
        assert r.status_code == 200, r.text
        assert r.json()["stopped"] is True, r.json()

        asker.join(15)
        assert not asker.is_alive(), "the stream did not end after the stop"
        # Past the moment the held call would have answered on its own.
        time.sleep(_HELD_S + 1.5)

        assert cancelled.is_set(), "the in-flight model call ran on after the stop"
        assert [t for t in calls if t > stopped_at] == [], "a model call started after the stop"
        assert len(calls) == tool_rounds + 1, calls
        assert '"type": "token"' not in out["body"], out["body"][-400:]
        assert turn_gate.in_flight(key) is None
        assert key not in turn_gate._BY_KEY
        logs = caplog.text
        assert f"chat.stop conversation={conv} stopped=True" in logs
        assert f"chat turn stopped conversation={conv}" in logs
    finally:
        store.archive_project(pid)


def test_a_stop_with_no_turn_running_says_so_and_logs_it(client, monkeypatch, caplog):
    """Case (a) of a stop that did not stop: no turn under the key. The answer
    says ``stopped: false`` and the log carries the same line with
    ``stopped=False``, both before any turn ran and after one ran to its end,
    so a log read tells this apart from a stop that cancelled a turn."""
    from app.agents.driver import llm

    async def scripted_model(_agent, messages, offered, model="", timeout=120.0):
        return {"status": "success", "message": {"content": "an answer"}}

    monkeypatch.setattr(llm, "call", scripted_model)
    install_driver_stream(monkeypatch)

    headers, user_id = _owner(client)
    pid = client.post("/v1/projects", json={"name": "stop nothing"}, headers=headers).json()["id"]
    conv = f"ws-{pid}-{int(time.time() * 1000)}"
    key = ("chat-turn", user_id, conv)
    caplog.set_level(logging.INFO)
    try:
        r = client.post("/v1/chat/stop", json={"conversation_id": conv}, headers=headers)
        assert r.status_code == 200, r.text
        assert r.json() == {"conversation_id": conv, "stopped": False}
        assert caplog.text.count(f"chat.stop conversation={conv} stopped=False") == 1

        r = client.post("/v1/chat/stream", headers=headers, json={
            "message": "How much earth comes out of the pit?",
            "project_id": pid, "conversation_id": conv})
        assert r.status_code == 200, r.text
        assert turn_gate.in_flight(key) is None

        r = client.post("/v1/chat/stop", json={"conversation_id": conv}, headers=headers)
        assert r.status_code == 200, r.text
        assert r.json()["stopped"] is False, r.json()
        assert caplog.text.count(f"chat.stop conversation={conv} stopped=False") == 2
        assert f"chat.stop conversation={conv} stopped=True" not in caplog.text
    finally:
        store.archive_project(pid)


# ── _end_with_turn (app.routers.chat), and the heavy-reasoning stream ───────


def test_end_with_turn_cancels_what_runs_and_leaves_what_ended():
    from app.routers.chat import _end_with_turn

    async def go():
        async def forever():
            await asyncio.Event().wait()

        async def quick():
            return 7

        running = asyncio.create_task(forever())
        ended = asyncio.create_task(quick())
        await asyncio.sleep(0)
        await _end_with_turn([running, ended])
        await _end_with_turn([])
        return running, ended

    running, ended = asyncio.run(go())
    assert running.cancelled()
    assert not ended.cancelled() and ended.result() == 7


@pytest.mark.parametrize("events_before_stop", [0, 2])
def test_a_stopped_heavy_reasoning_stream_cancels_its_agent(monkeypatch, events_before_stop):
    from app.routers import chat as chat_router

    seen = {"cancelled": False, "returned": False}

    class _HeldAgent:
        async def chat(self, *, on_event, **_kwargs):
            for i in range(events_before_stop):
                await on_event("iteration", {"n": i})
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                seen["cancelled"] = True
                raise
            seen["returned"] = True
            return {"status": "success", "answer": "late"}

    monkeypatch.setattr("app.agents.get_agent",
                        lambda name: _HeldAgent() if name == "heavy-reasoning" else None,
                        raising=False)

    async def go():
        frames = []

        async def read():
            async for f in chat_router._stream_from_heavy_reasoning(
                    user_message="q", project_id=None, user_id="u", history=[], session_id="s"):
                frames.append(f)

        reader = asyncio.create_task(read())
        for _ in range(20):
            await asyncio.sleep(0)
        assert len(frames) == 1 + events_before_stop  # start, then the agent's events
        reader.cancel()
        await asyncio.gather(reader, return_exceptions=True)
        for _ in range(5):
            await asyncio.sleep(0)
        # Checked while the loop still runs: asyncio.run cancels leftover
        # tasks when it closes, which would hide an orphaned agent.
        return dict(seen)

    assert asyncio.run(go()) == {"cancelled": True, "returned": False}
