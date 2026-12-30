"""A note is saved under a name the tool makes valid, and read under the same name.

The platform's rule for a note's name stays: letters, digits, '-' or '_', at
most 64 characters. write_memory and read_memory make the name given fit it
(``saved_name``): a file extension at its end is dropped and every run of other
characters becomes one '_'. The note is read back by the name the model gave;
names that come out the same share the note. A name with nothing valid in it
is refused in the words of the rule. Through the public chat route with a
scripted model; every name and note is invented.
"""
from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from app.agents.base.memory import saved_name
from app.agents.driver import llm
from app.core import llm_memory, users
from app.main import app
from tests._fixture_values import PW_06

_RUN = uuid.uuid4().hex[:8]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _driver(monkeypatch):
    monkeypatch.setenv("DRIVER_MODE", "request")

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            if text:
                yield "content", text
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)


def _project(client):
    email = f"name-{_RUN}-{uuid.uuid4().hex[:6]}@x.com"
    client.post("/v1/users/register", json={"email": email, "password": PW_06})
    # An admin's turn writes the project's notes, which this file reads back.
    users.set_role(users.get_user_by_email(email)["id"], "admin")
    h = {"Authorization": f"Bearer {client.post('/v1/users/login', json={'email': email, 'password': PW_06}).json()['token']}"}
    r = client.post("/v1/projects", json={"name": "Note names"}, headers=h)
    assert r.status_code in (200, 201), r.text
    return h, r.json()["id"]


def _calls(client, monkeypatch, h, pid, calls):
    """One turn in which the model makes ``calls`` (name, args) one by one,
    then answers. Returns the result of each, in order."""
    replies = [{"content": "", "tool_calls": [{"id": f"m{i}", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]} for i, (name, args) in enumerate(calls)]
    replies.append({"content": "Done."})
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)
    body = {"message": "keep this", "project_id": pid, "history": [],
            "conversation_id": f"ws-{pid}-{uuid.uuid4().int % 10**13}"}
    r = client.post("/v1/chat/stream", json=body, headers={**h, "X-Fork-Driver": "on"})
    assert r.status_code == 200, r.text
    got = {m["tool_call_id"]: json.loads(m["content"]) for m in seen[-1] if m.get("role") == "tool"}
    return [got[f"m{i}"] for i in range(len(calls))]


@pytest.mark.parametrize("name,kept", [("a.b.md", "a_b"), ("terms payment.txt", "terms_payment")])
def test_a_name_made_valid_is_saved_and_read_back_by_the_name_given(client, monkeypatch, name, kept):
    h, pid = _project(client)
    data = {"kind": "standing_term", "term": "retention", "page": 12}
    wrote, read = _calls(client, monkeypatch, h, pid, [
        ("write_memory", {"name": name, "data": json.dumps(data)}), ("read_memory", {"name": name})])
    assert wrote["ok"] is True and wrote["result"]["written"] == kept == saved_name(name)
    assert read["ok"] is True and read["result"]["data"] == data and read["result"]["name"] == kept
    assert [n["name"] for n in llm_memory.listing(pid)] == [kept]


@pytest.mark.parametrize("first,second,kept", [("v1.2", "v1.3", ["v1_2", "v1_3"]),
                                               ("rev 1", "rev 2", ["rev_1", "rev_2"])])
def test_names_that_differ_are_two_notes(client, monkeypatch, first, second, kept):
    h, pid = _project(client)
    _calls(client, monkeypatch, h, pid, [("write_memory", {"name": first, "data": '{"n": "one"}'}),
                                         ("write_memory", {"name": second, "data": '{"n": "two"}'})])
    assert sorted(n["name"] for n in llm_memory.listing(pid)) == kept
    assert [llm_memory.read(pid, k)["data"]["n"] for k in kept] == ["one", "two"]


@pytest.mark.parametrize("name,kept", [("standing_terms_payment.md", "standing_terms_payment"),
                                       ("site diary/week 3", "site_diary_week_3")])
def test_the_reply_names_the_saved_name_when_it_differs(client, monkeypatch, name, kept):
    h, pid = _project(client)
    (wrote,) = _calls(client, monkeypatch, h, pid, [("write_memory", {"name": name, "data": "{}"})])
    assert wrote["result"]["written"] == kept
    assert repr(kept) in wrote["result"]["saved_as"] and repr(name) in wrote["result"]["saved_as"]


@pytest.mark.parametrize("name", ["standing_terms", "how-to_2"])
def test_the_reply_says_nothing_of_a_name_already_valid(client, monkeypatch, name):
    h, pid = _project(client)
    (wrote,) = _calls(client, monkeypatch, h, pid, [("write_memory", {"name": name, "data": "{}"})])
    assert wrote["result"]["written"] == name and "saved_as" not in wrote["result"]


@pytest.mark.parametrize("name", ["", "..."])
def test_a_name_with_nothing_valid_in_it_is_refused_in_the_words_of_the_rule(client, monkeypatch, name):
    h, pid = _project(client)
    wrote, read = _calls(client, monkeypatch, h, pid, [("write_memory", {"name": name, "data": "{}"}),
                                                       ("read_memory", {"name": name})])
    for got in (wrote, read):
        assert got["ok"] is False
        assert "use letters, digits, '-' or '_', at most 64 characters" in got["result"]["error"]
    assert llm_memory.listing(pid) == []


@pytest.mark.parametrize("name", ["_paths", "notes_", "__plan__"])
def test_a_valid_name_is_kept_as_it_is_and_every_listed_note_opens(client, monkeypatch, name):
    """An underscore at either end is valid, so it is no part to strip: a note
    already stored under such a name opens by the name the list shows."""
    h, pid = _project(client)
    llm_memory.write(pid, name, '{"n": "stored before"}', "t1")
    listed, read, wrote = _calls(client, monkeypatch, h, pid, [
        ("list_memory", {}), ("read_memory", {"name": name}),
        ("write_memory", {"name": name, "data": '{"n": "written again"}'})])
    assert [n["name"] for n in listed["result"]["notes"]] == [name]
    assert read["ok"] is True and read["result"]["data"] == {"n": "stored before"}
    assert wrote["result"]["written"] == name and wrote["result"]["replaced"] is True
    assert "saved_as" not in wrote["result"]
    assert [n["name"] for n in llm_memory.listing(pid)] == [name]


@pytest.mark.parametrize("name,kept", [("_paths.json", "_paths"), ("_PLAN_.JSON", "_PLAN_"), (" notes_ ", "notes"),
                                       ("\t_paths\n", "paths"), ("_paths.json ", "paths"), (" ___ ", ""),
                                       ("_a b_", "a_b")])
def test_only_a_name_that_is_not_valid_is_changed(name, kept):
    assert saved_name(name) == kept
