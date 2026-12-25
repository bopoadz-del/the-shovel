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

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core import projects as store
from app.core import turn_gate
from app.main import app
from tests._fixture_values import PW_10
from tests.lane5_core_support import call, install_driver_stream

#: The held call never answers on its own while a test runs: only the stop can
#: end it. At 4 seconds a busy machine sent the stop after the call had answered.
_HELD_S = 120.0
#: How long the stop has to reach the call, and how long after it the test
#: watches for work that starts anyway.
_LANDS_S, _WATCH_S = 15, 1.5


def _assert_no_ordinary_end_record(records, conv):
    """A stopped turn's end on the server log is the stop line, never an
    ordinary ending: no DRIVER_TURN line and no end event or first token in
    its TURN_TIMING line (the live signature of a stop that did not land)."""
    import json as _json

    lines = [r.getMessage() for r in records]
    assert not [m for m in lines if m.startswith("DRIVER_TURN ") and conv in m], "a stopped turn wrote DRIVER_TURN"
    timing = [_json.loads(m.split(" ", 1)[1]) for m in lines if m.startswith("TURN_TIMING ") and conv in m]
    assert timing, "a stopped turn wrote no TURN_TIMING line"
    assert all("end_event" not in t and "first_token" not in t for t in timing), timing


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
        assert cancelled.wait(_LANDS_S), "the in-flight model call ran on after the stop"
        time.sleep(_WATCH_S)
        assert [t for t in calls if t > stopped_at] == [], "a model call started after the stop"
        assert len(calls) == tool_rounds + 1, calls
        assert '"type": "token"' not in out["body"], out["body"][-400:]
        assert turn_gate.in_flight(key) is None
        assert key not in turn_gate._BY_KEY
        logs = caplog.text
        assert f"chat.stop conversation={conv} stopped=True" in logs
        assert f"chat turn stopped conversation={conv}" in logs
        _assert_no_ordinary_end_record(caplog.records, conv)
    finally:
        store.archive_project(pid)


@pytest.mark.parametrize("turn_ran_first", [False, True])
def test_a_stop_with_no_turn_running_says_so_and_logs_it(client, monkeypatch, caplog, turn_ran_first):
    """Case (a) of a stop that did not stop: no turn under the key. The answer
    says ``stopped: false`` and the log carries one line with ``stopped=False``,
    before any turn ran and after one ran to its end, so a log read tells this
    apart from a stop that cancelled a turn."""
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
        if turn_ran_first:
            r = client.post("/v1/chat/stream", headers=headers, json={
                "message": "How much earth comes out of the pit?",
                "project_id": pid, "conversation_id": conv})
            assert r.status_code == 200, r.text
            assert '"type": "token"' in r.text, r.text[-400:]
        assert turn_gate.in_flight(key) is None

        r = client.post("/v1/chat/stop", json={"conversation_id": conv}, headers=headers)
        assert r.status_code == 200, r.text
        assert r.json() == {"conversation_id": conv, "stopped": False}
        assert [m for m in caplog.messages if m.startswith("chat.stop ")] == [
            f"chat.stop conversation={conv} stopped=False"]
        assert f"chat turn stopped conversation={conv}" not in caplog.text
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


class _HeldSSE(httpx.AsyncByteStream):
    """A provider SSE body that sends one opening chunk, then holds the
    connection open the way a slow provider does before its first token."""

    def __init__(self, opened, cancelled):
        self._opened, self._cancelled = opened, cancelled

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        self._opened.set()
        try:
            await asyncio.sleep(_HELD_S)
        except asyncio.CancelledError:
            self._cancelled.set()
            raise
        yield b'data: {"choices":[{"delta":{"content":"an answer after the stop"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    async def aclose(self):
        return None


def _tool_call_sse(n):
    import json
    chunk = {"choices": [{"delta": {"tool_calls": [{
        "index": 0, "id": f"c{n}", "type": "function",
        "function": {"name": "construction_calc", "arguments": json.dumps(
            {"calculation": "excavation_volume",
             "params": {"length_m": 2 * n, "width_m": 3, "depth_m": 4}})}}]},
        "finish_reason": "tool_calls"}]}
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


@pytest.mark.parametrize("tool_rounds", [1, 2])
def test_stop_ends_a_provider_stream_held_open_on_the_products_own_egress(client, monkeypatch, caplog,
                                                                          tool_rounds):
    """The same stop, with nothing above the HTTP transport replaced: the
    driver's real ``llm.stream`` -> ``llm_client.provider_stream`` ->
    ``httpx.AsyncClient.stream``. The provider is an in-process transport
    (no network) that answers ``tool_rounds`` tool calls, then holds the next
    response open. The stop must end that open provider stream, start no
    further provider request, and send no token."""
    from app.agents.runtime import _llm_config
    from app.core import llm_client

    requests = []
    opened = threading.Event()
    cancelled = threading.Event()

    async def provider(request):
        requests.append(time.monotonic())
        if len(requests) <= tool_rounds:
            return httpx.Response(200, content=_tool_call_sse(len(requests)),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, stream=_HeldSSE(opened, cancelled),
                              headers={"content-type": "text/event-stream"})

    async def in_process_client(_timeout):
        return httpx.AsyncClient(transport=httpx.MockTransport(provider))

    monkeypatch.setenv(_llm_config()["env_key"], "in-process-provider")
    monkeypatch.setattr(llm_client, "_shared_client", in_process_client)

    headers, user_id = _owner(client)
    pid = client.post("/v1/projects", json={"name": "stop egress"}, headers=headers).json()["id"]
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
        assert opened.wait(30), f"the held provider stream never opened (requests={len(requests)})"
        assert turn_gate.in_flight(key) is not None

        r = client.post("/v1/chat/stop", json={"conversation_id": conv}, headers=headers)
        stopped_at = time.monotonic()
        assert r.status_code == 200, r.text
        assert r.json()["stopped"] is True, r.json()

        asker.join(15)
        assert not asker.is_alive(), "the stream did not end after the stop"
        assert cancelled.wait(_LANDS_S), "the open provider stream ran on after the stop"
        time.sleep(_WATCH_S)
        assert [t for t in requests if t > stopped_at] == [], "a provider request started after the stop"
        assert len(requests) == tool_rounds + 1, requests
        assert '"type": "token"' not in out["body"], out["body"][-400:]
        assert "an answer after the stop" not in out["body"]
        assert turn_gate.in_flight(key) is None
        assert key not in turn_gate._BY_KEY
        assert f"chat.stop conversation={conv} stopped=True" in caplog.text
        assert f"chat turn stopped conversation={conv}" in caplog.text
        _assert_no_ordinary_end_record(caplog.records, conv)
    finally:
        store.archive_project(pid)
