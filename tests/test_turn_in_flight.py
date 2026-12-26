"""A turn is known to the server from the moment it is asked, and the
messages read says so (``turn_gate.arrive`` / ``in_flight``; the ``turn`` key
of ``GET /v1/agents/conversations/{id}/messages``).

A page that reopens a conversation cannot tell from the stored rows alone
that a question is still being answered: a queued turn, or a turn on a path
that stores its question with its answer, has no row yet. Certification is
run, not read: make ``in_flight`` return ``None``, make ``leave`` do nothing,
or drop the ``turn`` key from the read, and a test here goes red.
"""
import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from app.core import projects as store
from app.core import turn_gate
from app.main import app
from app.routers import agents, chat
from app.routers.chat import _stop_key
from tests._fixture_values import PW_10


@pytest.fixture(autouse=True)
def _clean_door():
    turn_gate._AT_DOOR.clear()
    yield
    turn_gate._AT_DOOR.clear()


@pytest.mark.parametrize("question", ["How many tower cranes?", "Prepare the schedule"])
def test_arrive_then_leave(question):
    key = ("chat-turn", "u1", "c1")
    assert turn_gate.in_flight(key) is None
    leave = turn_gate.arrive(key, question)
    assert turn_gate.in_flight(key) == question
    assert turn_gate.in_flight(("chat-turn", "u2", "c1")) is None
    assert turn_gate.in_flight(("chat-turn", "u1", "c2")) is None
    leave()
    assert turn_gate.in_flight(key) is None
    leave()  # twice is harmless
    assert turn_gate.in_flight(key) is None


@pytest.mark.parametrize("first, second", [("first", "second"), ("How many cranes?", "And for 60 floors?")])
def test_a_later_turn_is_not_ended_by_the_earlier_turns_leave(first, second):
    key = ("chat-turn", "u1", "c1")
    leave_first = turn_gate.arrive(key, first)
    leave_second = turn_gate.arrive(key, second)
    leave_first()
    assert turn_gate.in_flight(key) == second
    leave_second()
    assert turn_gate.in_flight(key) is None


@pytest.mark.parametrize("question", ["anything", "Prepare the schedule"])
def test_no_key_records_nothing(question):
    leave = turn_gate.arrive(None, question)
    assert turn_gate._AT_DOOR == {}
    leave()
    assert turn_gate.in_flight(None) is None
    assert turn_gate._AT_DOOR == {}


@pytest.mark.parametrize("frames", [["a"], ["a", "b", "c"]])
def test_the_turn_leaves_when_its_stream_ends_with_or_without_a_reader(frames):
    """The release handed to ``hold_until_done`` is where the router leaves
    the door: the record lasts exactly as long as the turn."""
    key = ("chat-turn", "u1", "c1")

    async def scenario(read_all: bool):
        leave = turn_gate.arrive(key, "q")
        started = asyncio.Event()
        go = asyncio.Event()

        async def stream():
            started.set()
            await go.wait()
            for f in frames:
                yield f

        freed = []
        gen = turn_gate.hold_until_done(stream(), lambda: freed.append(1), key=key, leave=leave)
        first = asyncio.ensure_future(gen.__anext__())
        await started.wait()
        assert turn_gate.in_flight(key) == "q"   # running, nothing produced yet
        go.set()
        got = [await first]
        if read_all:
            async for item in gen:
                got.append(item)
            assert got == frames
        else:
            await gen.aclose()                    # the reader goes away
            for _ in range(50):
                if turn_gate.in_flight(key) is None:
                    break
                await asyncio.sleep(0.01)
        assert turn_gate.in_flight(key) is None
        assert freed == [1]

    asyncio.run(scenario(True))
    asyncio.run(scenario(False))


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _register(client, email):
    r = client.post("/v1/users/register", json={"email": email, "password": PW_10})
    assert r.status_code in (201, 409), r.text
    r = client.post("/v1/users/login", json={"email": email, "password": PW_10})
    return {"token": r.json()["token"], "id": r.json()["user"]["id"]}


def _h(actor):
    return {"Authorization": f"Bearer {actor['token']}"}


@pytest.fixture
def world(client):
    owner = _register(client, "in-flight-owner@example.com")
    other = _register(client, "in-flight-other@example.com")
    pid = client.post("/v1/projects", json={"name": "in flight"}, headers=_h(owner)).json()["id"]
    yield {"owner": owner, "other": other, "conv": f"ws-{pid}-{int(time.time() * 1000)}"}
    store.archive_project(pid)


@pytest.mark.parametrize("question", ["How many tower cranes?", "Prepare the schedule"])
def test_the_messages_read_reports_the_callers_turn_in_flight(client, world, question):
    conv = world["conv"]
    url = f"/v1/agents/conversations/{conv}/messages"
    r = client.get(url, headers=_h(world["owner"]))
    assert r.status_code == 200
    assert r.json()["turn"] == {"running": False, "question": None}
    assert r.json()["messages"] == []

    leave = turn_gate.arrive(_stop_key(world["owner"]["id"], conv), question)
    r = client.get(url, headers=_h(world["owner"]))
    assert r.json()["turn"] == {"running": True, "question": question}
    assert r.json()["messages"] == []            # no row is stored yet

    leave()
    assert client.get(url, headers=_h(world["owner"])).json()["turn"] == {"running": False, "question": None}


@pytest.mark.parametrize("question", ["the owner's question", "How many tower cranes?"])
def test_another_users_turn_is_never_reported(client, world, question):
    conv = world["conv"]
    turn_gate.arrive(_stop_key(world["owner"]["id"], conv), question)
    r = client.get(f"/v1/agents/conversations/{conv}/messages", headers=_h(world["other"]))
    assert r.status_code == 404
    assert question not in r.text


@pytest.mark.parametrize("question", ["How many tower cranes?", "Prepare the schedule"])
def test_a_send_is_in_flight_while_it_waits_for_a_slot_and_not_after_it_is_refused(
        client, world, monkeypatch, question):
    """The door comes before the queue: a turn still waiting for a slot is
    already in flight for its conversation, and a refused one is not left
    behind as running."""
    from fastapi import HTTPException

    conv = world["conv"]
    key = _stop_key(world["owner"]["id"], conv)
    seen = []

    async def busy():
        seen.append(turn_gate.in_flight(key))
        raise HTTPException(status_code=503, detail=turn_gate.BUSY_MESSAGE)

    monkeypatch.setattr(turn_gate, "acquire", busy)
    r = client.post("/v1/chat/stream", headers=_h(world["owner"]),
                    json={"message": question, "conversation_id": conv})
    assert r.status_code == 503, r.text
    assert seen == [question]
    assert turn_gate.in_flight(key) is None


@pytest.mark.parametrize("user, conv", [("u1", "ws-p-1"), ("u2", "ws-q-9")])
def test_turn_in_flight_reads_the_callers_key(user, conv):
    """``agents._turn_in_flight`` (what ``get_conversation_messages`` puts in
    its ``turn`` key) reads the door under the caller's own key."""
    assert agents._turn_in_flight(user, conv) == {"running": False, "question": None}
    leave = turn_gate.arrive(_stop_key(user, conv), f"asked by {user}")
    assert agents._turn_in_flight(user, conv) == {"running": True, "question": f"asked by {user}"}
    assert agents._turn_in_flight("someone-else", conv) == {"running": False, "question": None}
    leave()
    assert agents._turn_in_flight(user, conv) == {"running": False, "question": None}


@pytest.mark.parametrize("error", [RuntimeError("identity read failed"), ValueError("bad project")])
def test_a_turn_that_fails_before_its_stream_starts_frees_its_slot_and_leaves_the_door(
        world, monkeypatch, error):
    """Between taking a slot and handing the turn to ``hold_until_done``
    nothing owns it yet (``chat_stream_v1``): a failure there ends the turn."""
    conv = world["conv"]
    key = _stop_key(world["owner"]["id"], conv)
    freed = []

    async def take_slot():
        return lambda: freed.append("slot")

    async def failing_identity(_project_id):
        raise error

    monkeypatch.setattr(turn_gate, "acquire", take_slot)
    monkeypatch.setattr(chat, "_turn_identity", failing_identity)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/v1/chat/stream", headers=_h(world["owner"]),
                   json={"message": "any question", "conversation_id": conv})
    assert r.status_code == 500
    assert freed == ["slot"]
    assert turn_gate.in_flight(key) is None


@pytest.mark.parametrize("question", ["How many tower cranes?", "Prepare the schedule"])
def test_a_send_that_is_refused_at_the_door_leaves_no_turn_behind(client, world, monkeypatch, question):
    """``chat_stream_v1`` with no chat to run: refused, and nothing is in
    flight. The time the caller's check took is on record all the same."""
    from app.core import turn_timing

    noted = []
    real = turn_timing.record
    monkeypatch.setattr(turn_timing, "record", lambda stage, *rest: noted.append(stage) or real(stage, *rest))
    monkeypatch.setattr(chat, "BLOCK_REGISTRY", {})
    r = client.post("/v1/chat/stream", headers=_h(world["owner"]),
                    json={"message": question, "conversation_id": world["conv"]})
    assert r.status_code == 500 and "Chat block not available" in r.text
    assert noted == ["auth"]
    assert turn_gate.in_flight(_stop_key(world["owner"]["id"], world["conv"])) is None
