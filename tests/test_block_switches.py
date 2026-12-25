"""One switch per block: off unless set, off while a needed setting is
missing, and never on on premise when it reaches outside. The routes name what
is on, to a signed-in user, and what is missing, by name only, to an admin.
The features declared here are invented."""
from __future__ import annotations

import uuid

import pytest
from fastapi.testclient import TestClient

from app.core import deployment_profile, earlier_chats, features, turn_facts
from app.core.features import Feature
from app.main import app
from tests._fixture_values import PASSWORD


@pytest.fixture
def declared(monkeypatch):
    """Two invented features beside the real ones, gone after the test."""
    monkeypatch.setattr(features, "_FEATURES", dict(features._FEATURES))
    monkeypatch.setattr(features, "on_premise", lambda: False)
    for name in ("KITE_ENABLED", "HARBOUR_ENABLED", "HARBOUR_ID", "HARBOUR_SECRET"):
        monkeypatch.delenv(name, raising=False)
    features.register(Feature("kite", "KITE_ENABLED"))
    features.register(Feature("harbour", "HARBOUR_ENABLED", needs=("HARBOUR_ID", "HARBOUR_SECRET"), outside=True))


@pytest.mark.parametrize("value,want", [("true", True), (" ON ", True), ("1", True), ("Yes", True),
                                        ("false", False), ("", False), ("enabled", False), (None, False)])
def test_a_feature_is_on_only_when_its_switch_says_so(declared, monkeypatch, value, want):
    if value is not None:
        monkeypatch.setenv("KITE_ENABLED", value)
    assert features.switched("kite") is want
    assert features.on("kite") is want
    assert ("kite" in features.all_on()) is want


@pytest.mark.parametrize("given,left", [((), ["HARBOUR_ID", "HARBOUR_SECRET"]),
                                        (("HARBOUR_ID",), ["HARBOUR_SECRET"]),
                                        (("HARBOUR_ID", "HARBOUR_SECRET"), [])])
def test_a_feature_with_a_setting_missing_is_off_and_names_it_without_its_value(declared, monkeypatch, given, left):
    monkeypatch.setenv("HARBOUR_ENABLED", "true")
    for name in given:
        monkeypatch.setenv(name, "the-value-itself")
    assert features.missing("harbour") == left
    assert features.on("harbour") is (not left)
    row = next(r for r in features.report() if r["name"] == "harbour")
    assert (row["switched"], row["on"], row["missing"]) == (True, not left, left)
    assert "the-value-itself" not in repr(features.report())


@pytest.mark.parametrize("name,outside", [("kite", False), ("harbour", True)])
def test_on_premise_only_a_feature_that_reaches_outside_is_off(declared, monkeypatch, name, outside):
    for env in ("KITE_ENABLED", "HARBOUR_ENABLED", "HARBOUR_ID", "HARBOUR_SECRET"):
        monkeypatch.setenv(env, "true")
    assert features.on(name) is True
    monkeypatch.setattr(features, "on_premise", lambda: True)
    assert features.on(name) is (not outside)


def test_a_deployment_that_does_not_say_where_it_runs_counts_as_on_premise(monkeypatch):
    def unknown():
        raise deployment_profile.DeploymentProfileError("no profile")

    monkeypatch.setattr(deployment_profile, "deployment_profile", unknown)
    assert features.on_premise() is True
    monkeypatch.setattr(deployment_profile, "deployment_profile", lambda: deployment_profile.ONPREM)
    assert features.on_premise() is True
    monkeypatch.setattr(deployment_profile, "deployment_profile", lambda: "somewhere-else")
    assert features.on_premise() is False


@pytest.mark.parametrize("name", ["kite", "harbour"])
def test_one_name_is_one_feature(declared, name):
    same = features.get(name)
    assert features.register(same) is same
    with pytest.raises(ValueError):
        features.register(Feature(name, "ANOTHER_SWITCH"))
    with pytest.raises(KeyError):
        features.get(name + "-undeclared")
    assert features.names() == sorted(features.names()) and name in features.names()


# -- the routes -------------------------------------------------------------------

@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def _headers(client, admin=False):
    email = f"feat-{uuid.uuid4().hex[:10]}@example.com"
    client.post("/v1/users/register", json={"email": email, "password": PASSWORD})
    if admin:
        from app.core.db import SessionLocal
        from app.core.models import User

        with SessionLocal() as db:
            db.query(User).filter(User.email == email).one().role = "admin"
            db.commit()
    token = client.post("/v1/users/login", json={"email": email, "password": PASSWORD}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


@pytest.mark.parametrize("value,want", [("true", True), ("false", False), (None, False)])
def test_a_signed_in_user_is_told_what_is_on_and_nothing_else(client, monkeypatch, value, want):
    switch = earlier_chats.FEATURE.switch
    monkeypatch.delenv(switch, raising=False)
    if value is not None:
        monkeypatch.setenv(switch, value)
    res = client.get("/v1/features", headers=_headers(client))
    assert res.status_code == 200 and set(res.json()) == {"on"}
    assert ("earlier_chats" in res.json()["on"]) is want
    assert client.get("/v1/features").status_code in (401, 403)


@pytest.mark.parametrize("value", ["true", "false"])
def test_only_an_admin_sees_the_switches(client, monkeypatch, value):
    monkeypatch.setenv(earlier_chats.FEATURE.switch, value)
    assert client.get("/v1/admin/features", headers=_headers(client)).status_code == 403
    assert client.get("/v1/admin/features").status_code in (401, 403)
    res = client.get("/v1/admin/features", headers=_headers(client, admin=True))
    assert res.status_code == 200
    row = next(r for r in res.json()["features"] if r["name"] == "earlier_chats")
    assert (row["switch"], row["on"], row["missing"]) == (earlier_chats.FEATURE.switch, value == "true", [])


# -- the page's zone reaches the turn, and the answer records what it read ----------

@pytest.mark.parametrize("sent,held", [("Asia/Riyadh", "Asia/Riyadh"), ("Mars/Olympus", ""), (None, "")])
def test_the_chat_door_sets_the_zone_the_browser_named(client, monkeypatch, sent, held):
    from app.routers import chat

    seen = []
    real = turn_facts.set
    monkeypatch.setattr(chat.turn_facts, "set", lambda facts: (seen.append(facts), real(facts))[1])
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    body = {"message": "hello", **({"time_zone": sent} if sent else {})}
    res = client.post("/v1/chat/stream", json=body, headers=_headers(client))
    assert res.status_code == 200
    assert [(f.channel, f.zone, f.present) for f in seen] == [(turn_facts.PAGE, held, True)]


@pytest.mark.parametrize("doc,made_by,held", [
    ("specdoc1", "driver", {"ids": ["specdoc1"], "complete": True}),
    ("notedoc2", "older path", {"ids": ["notedoc2"], "complete": False}),
    ("specdoc1", "workflow", None)])
def test_an_answer_is_recorded_from_the_turn_that_made_it(doc, made_by, held):
    """An agent's turn runs in a task of its own. The driver notes every call;
    the older path may not, so its list is never called whole; an answer a
    workflow stored has no turn to read, and nothing is claimed for it."""
    import asyncio
    import json

    from app.agents import answer_exit
    from app.core import agent_memory
    from app.routers.exit_frames import with_answer_exit
    from app.routers.hat_frames import _decode, _encode

    chat_id = f"feat-{uuid.uuid4().hex}"
    agent_memory.get_or_create_conversation(chat_id, "project-assistant", owner_id=chat_id, project_id="p1")

    async def agents_turn(stores):
        answer_exit.open_turn("Where is it?")
        if made_by == "driver":
            answer_exit.note_every_call()
        answer_exit.note_tool_message(
            {"id": "c1", "function": {"name": "search_project_documents", "arguments": "{}"}},
            {"role": "tool", "name": "search_project_documents", "tool_call_id": "c1", "content": json.dumps(
                {"ok": True, "result": {"results": [{"document_id": doc, "snippet": "x"}]}})})
        if stores:
            agent_memory.append_message(chat_id, "assistant", "It is set out there.")

    async def frames():
        # A turn given up for a workflow ran first: what it read is not the workflow's.
        await asyncio.create_task(agents_turn(stores=made_by != "workflow"))
        if made_by == "workflow":
            agent_memory.append_message(chat_id, "assistant", "It is set out there.")
        yield _encode({"type": "token", "content": "It is set out there."})
        yield _encode({"type": "end"})

    async def go():
        return [_decode(f) async for f in with_answer_exit(frames(), "Where is it?")]

    end = [e for e in asyncio.run(go()) if e and e.get("type") == "end"][0]
    assert end["message_id"] and "read_documents" not in end
    (row,) = agent_memory.own_messages(["p1"], chat_id)
    assert row["read_documents"] == held


@pytest.mark.parametrize("role", ["user", None])
def test_the_routes_answer_from_the_one_list_and_refuse_anyone_but_an_admin(declared, monkeypatch, role):
    from fastapi import HTTPException

    from app.routers import features as routes

    monkeypatch.setenv("KITE_ENABLED", "true")
    assert "kite" in routes.features_on(auth={"user_id": "u1"})["on"]
    with pytest.raises(HTTPException) as refused:
        routes.admin_features(auth={"role": role})
    assert refused.value.status_code == 403
    assert {"kite", "harbour"} <= {row["name"] for row in routes.admin_features(auth={"role": "admin"})["features"]}
