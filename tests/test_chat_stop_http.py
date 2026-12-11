"""``POST /v1/chat/stop`` (``app.routers.chat.chat_stop_v1``) over HTTP.

The page's Stop calls this. It must refuse a request with no conversation,
refuse another user's conversation without touching its turn, and for the
caller's own conversation hand ``turn_gate.stop`` the caller's own key and
say whether a turn was stopped.

Certification is run, not read: make ``chat_stop_v1`` return ``None``, drop
its 422 check, or turn that ``raise`` into ``pass``, and a test here goes red.
"""
import logging
import time

import pytest
from fastapi.testclient import TestClient

from app.core import projects as store
from app.core import turn_gate
from app.main import app
from tests._fixture_values import PW_10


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
def world(client, monkeypatch):
    owner = _register(client, "stop-http-owner@example.com")
    stranger = _register(client, "stop-http-stranger@example.com")
    pid = client.post("/v1/projects", json={"name": "stop http"}, headers=_h(owner)).json()["id"]
    calls = []
    answer = {"value": False}

    def fake_stop(key):
        calls.append(key)
        return answer["value"]

    monkeypatch.setattr(turn_gate, "stop", fake_stop)
    yield {"owner": owner, "stranger": stranger,
           "conv": f"ws-{pid}-{int(time.time() * 1000)}",
           "calls": calls, "answer": answer}
    store.archive_project(pid)


@pytest.mark.parametrize("body", [{}, {"conversation_id": ""}, {"conversation_id": 7}, []])
def test_stop_without_a_conversation_is_refused(client, world, body):
    r = client.post("/v1/chat/stop", json=body, headers=_h(world["owner"]))
    assert r.status_code == 422, r.text
    assert world["calls"] == []


@pytest.mark.parametrize("running", [True, False])
def test_stop_hands_the_callers_own_key_and_says_what_happened(client, world, running, caplog):
    caplog.set_level(logging.INFO)
    world["answer"]["value"] = running
    r = client.post("/v1/chat/stop", json={"conversation_id": world["conv"]},
                    headers=_h(world["owner"]))
    assert r.status_code == 200, r.text
    assert r.json() == {"conversation_id": world["conv"], "stopped": running}
    assert world["calls"] == [("chat-turn", world["owner"]["id"], world["conv"])]
    # One log line per stop, saying which it was, so a log read alone tells a
    # stop that found no turn from one that cancelled a turn.
    lines = [m for m in caplog.messages if m.startswith("chat.stop ")]
    assert lines == [f"chat.stop conversation={world['conv']} stopped={running}"]


@pytest.mark.parametrize("who", ["stranger", None])
def test_stop_on_another_users_conversation_touches_nothing(client, world, who, caplog):
    caplog.set_level(logging.INFO)
    headers = _h(world[who]) if who else {}
    r = client.post("/v1/chat/stop", json={"conversation_id": world["conv"]}, headers=headers)
    assert r.status_code in (401, 403, 404), r.text
    assert world["calls"] == []
    assert [m for m in caplog.messages if m.startswith("chat.stop ")] == []
