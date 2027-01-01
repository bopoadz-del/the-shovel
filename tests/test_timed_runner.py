"""What runs the Scheduler's questions: once, as their user, with today's
access, and never twice whatever dies. The clock is passed in and the model is
scripted; the turn, its checks and its store are the real ones."""
from __future__ import annotations

import asyncio
import contextvars
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from app.agents.core import tool_registry
from app.agents.driver import llm, trace_store
from app.core import (agent_memory, jwt_auth, llm_memory, privileges, projects, timed_actions as store, timed_runner,
                      turn_facts, turn_gate, usage_tracker, users)
from app.core.db import SessionLocal
from app.core.models import TimedAction, TimedActionRun, User
from app.routers import chat as chat_routes
from tests._fixture_values import PASSWORD
from tests.conftest import requires_construction_kit
from tests.lane5_core_support import install_driver_stream

NOW = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)
DUE = datetime(2026, 3, 3, 4, 0, tzinfo=timezone.utc)  # 08:00 in Dubai
MINUTE = timedelta(minutes=1)
QUESTIONS = ["List the late submittals.", "ما هي المستندات المتأخرة؟"]


@pytest.fixture(scope="module")
def web():
    from app.main import app

    with TestClient(app) as held:
        yield held


class Model:
    """Answers with who the server says is asking, and keeps what it was sent."""

    def __init__(self):
        self.sent, self.offered, self.workflows, self.replies, self.wait = [], [], [], [], 0.0

    async def call(self, _agent, messages, offered, model="", timeout=120.0):
        self.sent.append([dict(m) for m in messages])
        self.offered.append({t["function"]["name"] for t in offered or []})
        self.workflows.append({w for t in offered or [] if t["function"]["name"] == "run_workflow"
                               for w in t["function"]["parameters"]["properties"]["workflow"]["enum"]})
        await asyncio.sleep(self.wait)
        if self.replies:
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return {"status": "success", "message": reply}
        return {"status": "success", "message": {"content": f"Answer for {privileges.caller_user()}."}}


@pytest.fixture(autouse=True)
def model(monkeypatch, tmp_path, web):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DRIVER_MODE", "request")
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    held = Model()
    monkeypatch.setattr(llm, "call", held.call)
    yield held
    trace_store.forget_held()


def _person():
    return users.create_user(f"r{os.urandom(5).hex()}@example.com", PASSWORD, email_verified=True)


def _item(user=None, project=None, **more):
    user = user or _person()
    project = project or projects.create_project("Synthetic", user_id=user["id"])["id"]
    fields = {"title": "Late", "question": QUESTIONS[0], "first_local": "2026-03-03T08:00",
              "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai", **more}
    return store.save(user["id"], project, fields, now=NOW)


def _runs(item):
    with SessionLocal() as s:
        return [store._dict(r) for r in s.execute(select(TimedActionRun).where(
            TimedActionRun.action_id == item["id"]).order_by(TimedActionRun.due_at)).scalars()]


def _set(table, row_id, **values):
    with SessionLocal() as s:
        s.execute(update(table).where(table.id == row_id).values(**values))
        s.commit()


def _look(at, looks=1):
    """``looks`` looks at the time ``at``, each to the end of what it started."""
    async def go():
        for _ in range(looks):
            await timed_runner.look(lambda: at)
            while timed_runner._runs:
                await asyncio.wait(set(timed_runner._runs), timeout=60)
                await asyncio.sleep(0)
    asyncio.run(go())


# -- claiming and taking -------------------------------------------------

@pytest.mark.parametrize("runners", [2, 5])
def test_several_runners_make_one_run_and_one_start(runners):
    item = _item()
    with ThreadPoolExecutor(runners) as pool:
        claimed = list(pool.map(lambda _n: store.claim_due(DUE), range(runners)))
        taken = list(pool.map(lambda n: store.take_run(DUE, f"w{n}"), range(runners)))
    assert sum(claimed) == 1 and len(_runs(item)) == 1
    assert len([t for t in taken if t]) == 1 and _runs(item)[0]["attempt"] == 1
    assert store.get(item["id"], item["user_id"])["next_run_at"] == "2026-03-04T04:00:00Z"
    assert store.claim_due(DUE) == 0


@pytest.mark.parametrize("late,states", [
    (timedelta(0), ["waiting"]), (timedelta(days=2, hours=5), ["missed", "missed", "waiting"]),
    (timedelta(days=2, hours=6), ["missed", "missed", "missed"])])
def test_after_a_stop_only_the_latest_time_runs_and_only_if_not_too_late(late, states):
    item = _item()
    store.claim_due(DUE + late)
    assert [r["state"] for r in _runs(item)] == states
    assert store.moment(store.get(item["id"], item["user_id"])["next_run_at"]) > DUE + late


@pytest.mark.parametrize("days", [25, 40])
def test_a_long_stop_says_how_many_were_missed(days):
    item = _item()
    store.claim_due(DUE + timedelta(days=days, hours=1))
    missed = [r for r in _runs(item) if r["state"] == "missed"]
    assert len(missed) == store.MISSED_LISTED and f"{days - store.MISSED_LISTED} earlier" in missed[0]["reason"]


@pytest.mark.parametrize("first,rule", [("2026-03-03T08:00", ""), ("2026-03-03T08:00", "FREQ=DAILY;COUNT=1")])
def test_an_item_with_no_time_left_is_over(first, rule):
    item = _item(first_local=first, repeat_rule=rule)
    store.claim_due(DUE)
    after = store.get(item["id"], item["user_id"])
    assert (after["state"], after["next_run_at"]) == ("done", None) and len(_runs(item)) == 1


@pytest.mark.parametrize("broken", ["FREQ=NEVER", "FREQ=HOURLY;BYMINUTE=0,5"])
def test_one_item_that_cannot_be_read_holds_up_nobody(broken):
    bad, good = _item(), _item()
    _set(TimedAction, bad["id"], repeat_rule=broken)
    store.claim_due(DUE)
    after = store.get(bad["id"], bad["user_id"])
    assert after["state"] == "stopped" and after["reason"] and len(_runs(good)) == 1


@pytest.mark.parametrize("silent,taken", [(2 * MINUTE, False), (4 * MINUTE, True)])
def test_a_silent_run_is_taken_over_and_its_old_runner_can_do_nothing(silent, taken):
    item = _item()
    store.claim_due(DUE)
    old = store.take_run(DUE, "old")
    assert store.beat(old, DUE + MINUTE)
    new = store.take_run(DUE + MINUTE + silent, "new")
    assert bool(new) is taken
    if taken:
        assert new["taken_over"] and new["attempt"] == 2
        assert not store.beat(old, DUE) and not store.finish(old, store.DONE, now=DUE)
        assert not store.in_chat(old, "x") and store.try_again(old, DUE) is None and not store.wait_for_room(old, DUE)
        assert _runs(item)[0]["worker"] == "new" and store.finish(new, store.DONE, now=DUE)


@pytest.mark.parametrize("waited,state", [(timedelta(hours=5), "running"), (timedelta(hours=6), "missed")])
def test_a_run_that_waited_too_long_is_missed(waited, state):
    item = _item()
    store.claim_due(DUE)
    assert bool(store.take_run(DUE + waited, "w")) is (state == "running")
    assert _runs(item)[0]["state"] == state


@pytest.mark.parametrize("most", [1, 2])
def test_a_person_has_one_run_at_a_time_and_so_many_a_day(monkeypatch, most):
    monkeypatch.setattr(store, "MAX_RUNS_A_DAY", most)
    user = _person()
    items = [_item(user) for _ in range(most + 1)]
    other = _item()
    store.claim_due(DUE)
    first, theirs = store.take_run(DUE, "a"), store.take_run(DUE, "b")
    assert {first["user_id"], theirs["user_id"]} == {user["id"], other["user_id"]}
    assert store.take_run(DUE, "c") is None
    mine = first if first["user_id"] == user["id"] else theirs
    for _ in range(most):
        store.finish(mine, store.DONE, now=DUE)
        mine = store.take_run(DUE, "d")
    assert mine is None
    states = sorted(r["state"] for i in items for r in _runs(i))
    assert states == ["done"] * most + ["skipped"]


@pytest.mark.parametrize("end,state", [
    ({"complete": True, "ended": "answer"}, "done"), ({"complete": True, "ended": None}, "done"),
    ({"complete": True, "ended": "asked_input"}, "needs_you"), ({"complete": False, "ended": "ceiling"}, "failed"),
    ({"complete": False, "ended": None}, "failed"), (None, "stopped"),
    ({}, "stopped"), ({"answers": "q1"}, "stopped")])
def test_how_a_run_ended(end, state):
    assert store.outcome(end) == state


@pytest.mark.parametrize("states,after", [
    (["failed", "failed", "failed"], "paused"), (["failed", "failed", "done", "failed"], "on"),
    (["failed", "failed", "needs_you", "failed"], "on"), (["failed", "skipped", "failed", "failed"], "paused")])
def test_three_failures_in_a_row_pause_the_item(states, after):
    item = _item()
    for day, state in enumerate(states):
        at = DUE + timedelta(days=day)
        store.claim_due(at)
        assert store.finish(store.take_run(at, "w"), state, "why", now=at)
    held = store.get(item["id"], item["user_id"])
    assert held["state"] == after and (after == "on" or ("why" in held["reason"] and held["next_run_at"] is None))
    assert [r["failed_tries"] for r in _runs(item)] == [int(s == "failed") for s in states]


# -- whole runs ----------------------------------------------------------

@pytest.mark.parametrize("asked", [QUESTIONS, QUESTIONS[::-1]])
def test_two_users_due_at_once_get_their_own_answers_in_their_own_chats(web, model, asked):
    one, two = _person(), _person()
    project = projects.create_project("Synthetic", user_id=one["id"])["id"]
    theirs = projects.create_project("Synthetic", user_id=two["id"])["id"]
    items = [_item(one, project, question=asked[0]), _item(two, theirs, question=asked[1])]
    _look(DUE, 2)
    chats = []
    for item, question in zip(items, asked):
        (run,) = _runs(item)
        assert run["state"] == "done", run
        kept = agent_memory.get_messages(run["conversation_id"])
        assert [m["role"] for m in kept] == ["user", "assistant"] and kept[0]["content"] == question
        assert kept[1]["id"] == run["message_id"] and f"Answer for {item['user_id']}." in kept[1]["content"]
        chats.append(run["conversation_id"])
    assert len(model.sent) == 2 and len(set(chats)) == 2 and privileges.caller_user() is None
    for user, own, other in ((one, project, chats[1]), (two, theirs, chats[0])):
        head = {"Authorization": f"Bearer {jwt_auth.create_token(user['id'])}"}
        assert web.get(f"/v1/projects/{own}/conversations", headers=head).json() == {"conversations": []}
        reply = web.post("/v1/chat/stream", json={"message": "hello", "conversation_id": other}, headers=head)
        assert reply.status_code == 404
        assert not agent_memory.own_sessions([own], user["id"], None)
    # Off, or with the item gone, the chat is one like any other.
    store.remove(items[0]["id"], one["id"])
    head = {"Authorization": f"Bearer {jwt_auth.create_token(one['id'])}"}
    listed = web.get(f"/v1/projects/{project}/conversations", headers=head).json()["conversations"]
    assert [c["id"] for c in listed] == [chats[0]]


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_run_says_what_it_is_and_brings_nothing_of_the_one_before(model, question):
    item = _item(question=question)
    model.replies = [{"content": "The first run's own words."}]
    _look(DUE)
    _look(DUE + timedelta(days=1))
    assert [r["state"] for r in _runs(item)] == ["done", "done"]
    first, second = model.sent
    assert "first run's own words" not in json.dumps(second, default=str)
    said = " ".join(str(m["content"]) for m in second)
    assert "timed run planned for Wednesday 2026-03-04 08:00" in said and "Asia/Dubai" in said
    assert [m["content"] for m in second if m["role"] == "user"] == [m["content"] for m in first if m["role"] == "user"]


@pytest.mark.parametrize("change", ["access", "archived", "user", "unverified"])
def test_what_is_no_longer_allowed_stops_the_item(monkeypatch, model, change):
    item = _item()
    if change == "archived":
        projects.archive_project(item["project_id"])
    elif change == "access":
        other = _person()
        with SessionLocal() as s:
            from app.core.models import Project
            s.execute(update(Project).where(Project.id == item["project_id"]).values(user_id=other["id"]))
            s.commit()
    elif change == "unverified":
        _set(User, item["user_id"], email_verified=False)
    else:
        monkeypatch.setattr(users, "get_user_by_id", lambda _u: None)
    _look(DUE, 2)
    after = store.get(item["id"], item["user_id"])
    assert after["state"] == "stopped" and after["reason"] == _runs(item)[0]["reason"] and model.sent == []


@pytest.mark.parametrize("role", ["admin", "user"])
def test_the_role_is_todays(monkeypatch, role):
    item, seen = _item(), []
    _set(User, item["user_id"], role=role)
    real = chat_routes.open_turn

    async def watched(auth, *args, **kw):
        seen.append(auth)
        return await real(auth, *args, **kw)
    monkeypatch.setattr(chat_routes, "open_turn", watched)
    _look(DUE)
    assert [a["role"] for a in seen] == [role] and _runs(item)[0]["state"] == "done"


@pytest.mark.parametrize("over", [True, False])
def test_the_platforms_cap_is_asked_before_a_run(monkeypatch, model, over):
    item = _item()
    monkeypatch.setenv("USAGE_DAILY_CAP_USD", "3")
    monkeypatch.setattr(usage_tracker, "is_over_cap", lambda user, cap: over and (user, cap) == (item["user_id"], 3.0))
    _look(DUE)
    assert _runs(item)[0]["state"] == ("skipped" if over else "done") and len(model.sent) == (0 if over else 1)


@pytest.mark.parametrize("busy", [1, 3])
def test_a_busy_server_is_tried_again_and_costs_no_retry(monkeypatch, model, busy):
    item, left = _item(), [None] * busy
    real = turn_gate.acquire

    async def acquire():
        if left:
            left.pop()
            raise HTTPException(503, "busy")
        return await real()
    monkeypatch.setattr(turn_gate, "acquire", acquire)
    for n in range(busy):
        _look(DUE + n * MINUTE, 2)
        (run,) = _runs(item)
        assert (run["state"], run["failed_tries"], run["conversation_id"]) == ("waiting", 0, None)
    _look(DUE + busy * MINUTE)
    (run,) = _runs(item)
    assert (run["state"], run["failed_tries"], run["attempt"]) == ("done", 0, busy + 1) and len(model.sent) == 1


@pytest.mark.parametrize("second,state", [("fails", "failed"), ("answers", "done")])
def test_a_failed_try_gets_one_more_ten_minutes_later_in_a_new_chat(monkeypatch, model, second, state):
    item, chats, real = _item(), [], chat_routes.open_turn

    async def watched(auth, body, **kw):
        chats.append(body["conversation_id"])
        if len(chats) == 1 or second == "fails":
            raise RuntimeError("inner words")
        return await real(auth, body, **kw)
    monkeypatch.setattr(chat_routes, "open_turn", watched)
    _look(DUE)
    assert _runs(item)[0]["state"] == "waiting" and _runs(item)[0]["failed_tries"] == 1
    _look(DUE + 9 * MINUTE)
    assert len(chats) == 1
    _look(DUE + 10 * MINUTE, 2)
    (run,) = _runs(item)
    assert run["state"] == state and len(set(chats)) == 2 and run["conversation_id"] == chats[1]
    assert "inner words" not in str(run["reason"]) and agent_memory.get_conversation(chats[0]) is None


@pytest.mark.parametrize("end,state", [({"complete": True, "ended": "answer"}, "done"),
                                       ({"complete": False, "ended": "ceiling"}, "failed"),
                                       ({"complete": True, "ended": "asked_input"}, "needs_you")])
def test_a_process_killed_after_the_answer_was_stored_asks_nothing_again(model, end, state):
    item = _item()
    store.claim_due(DUE)
    dead = store.take_run(DUE, "dead")
    chat = agent_memory.new_workspace_chat_id(item["project_id"])
    store.in_chat(dead, chat)
    agent_memory.get_or_create_conversation(chat, "a", project_id=item["project_id"], owner_id=item["user_id"])
    told = agent_memory.append_message(chat, "assistant", "It was here.", None, end)
    _look(DUE + 4 * MINUTE, 2)
    (run,) = _runs(item)
    assert (run["state"], run["message_id"], run["conversation_id"]) == (state, told["id"], chat)
    assert model.sent == [] and agent_memory.get_conversation(chat)


@pytest.mark.parametrize("asked", [True, False])
def test_a_process_killed_before_an_answer_is_asked_once_more(model, asked):
    item = _item()
    store.claim_due(DUE)
    dead = store.take_run(DUE, "dead")
    chat = agent_memory.new_workspace_chat_id(item["project_id"])
    if asked:
        store.in_chat(dead, chat)
        agent_memory.get_or_create_conversation(chat, "a", project_id=item["project_id"], owner_id=item["user_id"])
        agent_memory.append_message(chat, "user", QUESTIONS[0])
    _look(DUE + 4 * MINUTE, 2)
    (run,) = _runs(item)
    assert (run["state"], run["failed_tries"], len(model.sent)) == ("done", 1, 1)
    assert run["conversation_id"] != chat and agent_memory.get_conversation(chat) is None


@pytest.mark.parametrize("how", ["remove", "stop", "taken"])
def test_a_runner_that_lost_its_run_stops_the_turn_and_writes_nothing(monkeypatch, model, how):
    monkeypatch.setattr(timed_runner, "BEAT_S", 0.05)
    model.wait = 30
    item = _item()

    async def go():
        await timed_runner.look(lambda: DUE)
        while not model.sent:
            await asyncio.sleep(0.01)
        chat = _runs(item)[0]["conversation_id"]
        if how == "taken":
            _set(TimedActionRun, _runs(item)[0]["id"], worker="another")
        else:
            getattr(store, how)(item["id"], item["user_id"])
        await asyncio.wait_for(asyncio.gather(*timed_runner._runs), 10)
        for _ in range(100):
            if not turn_gate._BY_KEY.get(turn_gate.turn_key(item["user_id"], chat)):
                break
            await asyncio.sleep(0.02)
        return chat, turn_gate._BY_KEY.get(turn_gate.turn_key(item["user_id"], chat))

    chat, running = asyncio.run(go())
    assert running is None and agent_memory.last_answer(chat) is None
    assert agent_memory.get_conversation(chat) is not None  # not this runner's to remove
    assert [r["state"] for r in _runs(item)] == {"remove": [], "stop": ["stopped"], "taken": ["running"]}[how]


@pytest.mark.parametrize("wait", [5, 30])
def test_a_server_that_stops_leaves_the_run_to_the_next(monkeypatch, model, wait):
    model.wait = wait
    item = _item()

    async def go():
        await timed_runner.look(lambda: DUE)
        while not model.sent:
            await asyncio.sleep(0.01)
        await asyncio.wait_for(timed_runner.stop(), 4)
        await asyncio.sleep(0)
        assert not timed_runner._runs
    asyncio.run(go())
    assert _runs(item)[0]["state"] == "running" and agent_memory.last_answer(_runs(item)[0]["conversation_id"]) is None
    model.wait = 0
    _look(DUE + 4 * MINUTE, 2)
    assert _runs(item)[0]["state"] == "done"


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_user_can_stop_a_run_like_a_turn_on_the_page(model, question):
    model.wait = 30
    item = _item(question=question)

    async def go():
        await timed_runner.look(lambda: DUE)
        while not model.sent:
            await asyncio.sleep(0.01)
        said = await chat_routes.stop_turn({"user_id": item["user_id"], "role": "user"}, _runs(item)[0]["conversation_id"])
        await asyncio.wait_for(asyncio.gather(*timed_runner._runs), 10)
        return said
    assert asyncio.run(go())["stopped"] is True
    assert (_runs(item)[0]["state"], _runs(item)[0]["failed_tries"]) == ("stopped", 0)


@pytest.mark.parametrize("switch", ["false", ""])
def test_off_nothing_runs_and_nothing_is_said(monkeypatch, web, model, switch):
    item = _item()
    _look(DUE)
    chat = _runs(item)[0]["conversation_id"]
    monkeypatch.setenv("SCHEDULER_ENABLED", switch)

    async def go():
        timed_runner.start()
        return timed_runner._task
    assert asyncio.run(go()) is None
    head = {"Authorization": f"Bearer {jwt_auth.create_token(item['user_id'])}"}
    listed = web.get(f"/v1/projects/{item['project_id']}/conversations", headers=head).json()["conversations"]
    assert [c["id"] for c in listed] == [chat]
    assert "scheduler" not in web.get("/v1/features", headers=head).json()["on"]


# -- what a run may use --------------------------------------------------

def _storing():
    return [n for n in tool_registry.driver_tools() if tool_registry.get(n).stores]


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_run_is_offered_no_tool_that_saves_outside_its_chat(model, question):
    item = _item(question=question)
    _look(DUE)
    assert _runs(item)[0]["state"] == "done"
    outside = {n for n in _storing() if not tool_registry.get(n).stores_in_chat}
    assert outside and not outside & model.offered[0]
    ctx = contextvars.Context()
    ctx.run(turn_facts.set, turn_facts.Facts(channel=turn_facts.TIMED, present=False))
    for name in _storing():
        kept = tool_registry.get(name).stores_in_chat
        assert (ctx.run(tool_registry.driver_refusal, name) == "") is kept
        assert (ctx.run(tool_registry.unavailable_refusal, name) == "") is kept
        assert tool_registry.driver_refusal(name) == ""


@pytest.mark.parametrize("name,args", [("remember_fact", {"key": "a", "value": "b"}),
                                       ("write_memory", {"name": "n", "data": {"a": "b"}})])
def test_a_run_that_calls_a_storing_tool_anyway_is_refused(model, name, args):
    item = _item()
    model.replies = [{"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": name, "arguments": json.dumps(args)}}]}, {"content": "Nothing was kept."}]
    _look(DUE)
    assert _runs(item)[0]["state"] == "done"
    told = [m["content"] for m in model.sent[1] if m.get("role") == "tool"]
    assert len(told) == 1 and "nothing was stored" in told[0]


@pytest.mark.parametrize("bad", ["a", "b"])
def test_only_a_storing_tool_says_it_stores_in_its_chat(bad):
    with pytest.raises(ValueError):
        tool_registry.tool(f"x_{bad}", owner="base", display_name="X", stores=False, stores_in_chat=True)


@pytest.mark.parametrize("before", ["the question is stored", "a word is out"])
def test_a_run_stopped_at_any_moment_is_not_asked_again(monkeypatch, model, before):
    model.wait = 30
    item, real = _item(), agent_memory.append_message

    def slow(*args, **kw):
        import time
        time.sleep(0.3)
        return real(*args, **kw)
    if before == "the question is stored":
        monkeypatch.setattr(agent_memory, "append_message", slow)

    async def go():
        await timed_runner.look(lambda: DUE)
        key = None
        while not turn_gate._BY_KEY.get(key) or (before != "the question is stored" and not model.sent):
            await asyncio.sleep(0.005)
            key = turn_gate.turn_key(item["user_id"], _runs(item)[0]["conversation_id"])
        await chat_routes.stop_turn({"user_id": item["user_id"], "role": "user"}, key[-1])
        await asyncio.wait_for(asyncio.gather(*timed_runner._runs), 10)
    asyncio.run(go())
    assert (_runs(item)[0]["state"], _runs(item)[0]["failed_tries"]) == ("stopped", 0)


# -- workflows, a delegated turn, and the sources of the answer ----------

ACTIVITIES = [{"id": "A", "name": "Excavate", "duration": 5, "predecessors": []},
              {"id": "B", "name": "Blinding", "duration": 2, "predecessors": ["A"]}]
ROWS = [{"id": n, "name": name, "wbs": ["Substructure"], "predecessors": before,
         "duration_days": {"value": days, "basis": {"label": "Method statement, 4.2"}}}
        for n, name, before, days in [("1", "Excavate", [], 5), ("2", "Blinding", [{"id": "1", "type": "FS"}], 2)]]
#: What a run may leave behind: its chat, its own rows, and records of work.
ITS_OWN = {"conversations", "messages", "timed_actions", "timed_action_runs", "audit_events", "runs", "workflows"}


def _workflow(name, params):
    return {"content": "", "tool_calls": [{"id": f"c-{name}", "type": "function", "function": {
        "name": "run_workflow", "arguments": json.dumps({"workflow": name, "deliverable": True, "params": params})}}]}


def _saved(user):
    """Everything saved but what a run may leave behind."""
    from app.core.models import Base

    with SessionLocal() as s:
        return {name: sorted(map(repr, s.execute(table.select()).all())) for name, table in Base.metadata.tables.items()
                if name not in ITS_OWN and name != "chunks"
                and s.connection().dialect.has_table(s.connection(), name)}


@requires_construction_kit
@pytest.mark.parametrize("name,params", [
    ("bar_chart", {"activities": ACTIVITIES, "start_date": "2026-04-06", "work_weekdays": [0, 1, 2, 3, 4]}),
    ("generate_wbs", {"rows": ROWS, "start_date": "2026-04-06"}),
    ("rfi_generator", {"issues": [{"subject": "Depth at grid B", "question": "Which depth governs?"}]})])
def test_a_workflow_a_run_makes_leaves_everything_else_as_it_was(model, name, params):
    item = _item()
    _look(DUE)  # an ordinary run first: what every turn works out once is there
    before = _saved(item["user_id"])
    model.replies = [_workflow(name, params), {"content": "It is below."}]
    _look(DUE + timedelta(days=1))
    run = _runs(item)[1]
    told = [json.loads(m["content"]) for m in model.sent[-1] if m.get("role") == "tool"]
    assert run["state"] == "done" and len(told) == 1 and told[0]["ok"], told
    assert _saved(item["user_id"]) == before


@requires_construction_kit
@pytest.mark.parametrize("params", [{"cde_project_id": "1", "subject": "a"}, {"cde_project_id": "2", "subject": "b"}])
def test_a_workflow_that_sends_something_out_is_neither_offered_nor_run(monkeypatch, model, params):
    from app.agents.driver import routes
    from app.core import cde
    from app.dependencies import get_block_instance

    sent = []

    async def post(*args, **_kw):
        sent.append(args)
        raise cde.CdeError("the register's own refusal")
    monkeypatch.setattr(cde, "post_rfi_draft", post)
    item = _item()
    model.replies = [_workflow("cde_post_rfi", params), {"content": "Not posted."}]
    _look(DUE)
    assert sent == [] and _runs(item)[0]["state"] == "done"
    assert len(model.workflows[0]) > 1 and "cde_post_rfi" not in model.workflows[0]
    told = [m["content"] for m in model.sent[1] if m.get("role") == "tool"]
    assert "nobody is here" in told[0]
    away = contextvars.Context()
    away.run(turn_facts.set, turn_facts.Facts(channel=turn_facts.TIMED, present=False))
    saving = [w for w in routes.catalogue() if (routes.cards()[w] or {}).get("stores")]
    assert saving == ["cde_post_rfi"] and all(away.run(routes.held_back, w) for w in saving)
    assert not any(routes.held_back(w) for w in routes.catalogue())
    # The same action by the block's own door: refused too, and sent with somebody there.
    act = get_block_instance("construction")
    refused = away.run(asyncio.run, act.execute({"action": "cde_post_rfi", **params}, {}))
    assert "nobody is here" in str(refused) and sent == []
    asyncio.run(act.execute({"action": "cde_post_rfi", **params}, {}))
    assert len(sent) == 1


@pytest.mark.parametrize("name,args", [("remember_fact", {"key": "a", "value": "b"}),
                                       ("write_memory", {"name": "n", "data": {"a": "b"}}),
                                       ("set_timed_action", {"title": "t", "question": "q", "first_local": "2030-01-01T08:00"}),
                                       ("cancel_timed_action", {"id": "x"})])
def test_a_turn_a_run_delegates_to_is_refused_the_same(name, args):
    from app.agents import get_agent

    call = {"id": "c", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    async def go(present):
        turn_facts.set(turn_facts.Facts(channel=turn_facts.TIMED, present=present, zone="Asia/Dubai"))
        agent = get_agent("project-assistant")
        offered = {t["function"]["name"] for t in agent.tool_definitions(project_id="p")}
        return offered, await agent._run_tool_call(call, "", "p", "ws-p-1", _depth=1, _call_stack=["a"])

    offered, said = asyncio.run(go(False))
    assert name not in offered or not tool_registry.get(name).driver
    assert not said["ok"] and "nothing was stored" in said["result"]["error"]
    assert "nobody is here" in said["result"]["error"]


@pytest.mark.parametrize("name,says,figure", [
    ("Piling Specification.txt", "Piles to the north abutment shall be 18.5 m long.", "18.5 m"),
    ("Culvert Notes.txt", "The headwall footing width shall be 2400 mm throughout.", "2400 mm")])
def test_a_runs_answer_has_the_sources_the_same_question_has_by_hand(web, model, tmp_path, name, says, figure):
    question = f"What does {name} say?"
    item = _item(question=question)
    path = tmp_path / name
    path.write_text(says)
    doc = projects.add_document(item["project_id"], name, stored_as=name, file_path=str(path))["id"]
    script = [{"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
        "name": "fetch_document", "arguments": json.dumps({"filename": name})}}]},
        {"content": f"It says {figure} [source: {name}]."}]
    model.replies = list(script)
    _look(DUE)
    (run,) = _runs(item)
    model.replies = list(script)
    chat = agent_memory.new_workspace_chat_id(item["project_id"])
    head = {"Authorization": f"Bearer {jwt_auth.create_token(item['user_id'])}", "X-Fork-Driver": "sheet"}
    web.post("/v1/chat/stream", headers=head,
             json={"message": question, "project_id": item["project_id"], "conversation_id": chat})
    timed, by_hand = (agent_memory.get_messages(c)[-1] for c in (run["conversation_id"], chat))
    assert run["state"] == "done" and timed["content"] == by_hand["content"]
    assert timed["provenance"] == by_hand["provenance"] and timed["citations"] == by_hand["citations"]
    assert doc in json.dumps(timed["provenance"])


@pytest.mark.parametrize("ahead", [0, 90])
def test_the_runners_own_clock_is_the_time_now_and_names_its_zone(ahead):
    now = timed_runner._clock() + timedelta(seconds=ahead)
    assert abs((now - datetime.now(timezone.utc)).total_seconds() - ahead) < 5
    assert now.utcoffset() == timedelta(0)


@pytest.mark.parametrize("switch,runs", [("true", True), ("false", False)])
def test_the_loop_runs_once_while_the_switch_is_on_and_ends_when_stopped(monkeypatch, switch, runs):
    monkeypatch.setenv("SCHEDULER_ENABLED", switch)
    looks = []

    async def look():
        looks.append(1)

    async def go():
        monkeypatch.setattr(timed_runner, "_task", None)
        timed_runner.start()
        first = timed_runner._task
        timed_runner.start()
        await asyncio.sleep(0.05)
        assert (first is not None) is runs and timed_runner._task is first and looks == [1] * runs
        await timed_runner.stop()
        assert timed_runner._task is None and (first is None or first.cancelled())
    monkeypatch.setattr(timed_runner, "look", look)
    asyncio.run(go())


@pytest.mark.parametrize("said", ["The library could not be read.", "لا يمكن فتح المستند."])
def test_a_run_that_failed_says_what_its_turn_said(monkeypatch, model, said):
    async def broken(_auth, _body, **_kw):
        async def frames():
            yield ": wait\n\n"
            yield f"data: {json.dumps({'type': 'error', 'message': said})}\n\n"
            yield "data: [DONE]\n\n"
        return frames()
    monkeypatch.setattr(chat_routes, "open_turn", broken)
    item = _item()
    _look(DUE)
    _look(DUE + 10 * MINUTE)
    (run,) = _runs(item)
    assert (run["state"], run["reason"]) == ("failed", said) and model.sent == []


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_run_taken_from_this_process_before_its_chat_was_written_asks_nothing(monkeypatch, model, question):
    monkeypatch.setattr(store, "in_chat", lambda _run, _chat: False)
    item = _item(question=question)
    _look(DUE)
    assert model.sent == [] and _runs(item)[0]["state"] == "running"


@pytest.mark.parametrize("stores,present,held", [(True, False, True), (True, True, False), (False, False, False),
                                                 (None, False, False)])
def test_a_workflow_that_saves_is_held_back_only_while_nobody_is_there(monkeypatch, stores, present, held):
    from app.agents.driver import routes

    monkeypatch.setattr(routes, "cards", lambda: {"one": {} if stores is None else {"stores": stores}})
    away = contextvars.Context()
    away.run(turn_facts.set, turn_facts.Facts(channel=turn_facts.TIMED, present=present))
    assert away.run(routes.held_back, "one") is held and away.run(routes.held_back, "unknown") is False


def _asks(tool, args, nth):
    return {"content": "", "tool_calls": [{"id": f"c{nth}", "type": "function",
                                           "function": {"name": tool, "arguments": json.dumps(args)}}]}


@pytest.mark.parametrize("quantity,unit", [(40, "nr"), (125, "m3")])
def test_a_run_that_asks_something_back_needs_the_user(model, quantity, unit):
    item = _item()
    model.replies = [
        _asks("sheet_update", {"givens": [{"id": "g1", "value": quantity, "unit": unit}],
                               "plan": [{"id": "s1", "entry": "formula:unit_cost_total", "inputs": {"quantity": "g1"}}]}, 1),
        _asks("sheet_update", {"missing": [{"for": "s1", "input": "unit_rate", "label": "unit rate"}]}, 2),
        {"content": "I need the unit rate for the items to finish."}]
    _look(DUE)
    (run,) = _runs(item)
    answer = agent_memory.last_answer(run["conversation_id"])
    assert run["state"] == "needs_you" and answer["turn_end"]["ended"] == "asked_input"
    _look(DUE + 10 * MINUTE)
    assert len(_runs(item)) == 1 and len(model.sent) == 3  # not asked again


@pytest.mark.parametrize("question", QUESTIONS)
def test_a_turn_on_the_page_names_the_card_it_put_up(web, model, question):
    from app.core import confirm

    user = _person()
    project = projects.create_project("Synthetic", user_id=user["id"])["id"]
    chat = agent_memory.new_workspace_chat_id(project)
    first = datetime.now(timezone.utc) + timedelta(days=2)
    model.replies = [_asks("set_timed_action", {
        "title": "Weekly", "question": question, "first_local": f"{first:%Y-%m-%dT%H:%M}", "repeat_rule": "FREQ=WEEKLY",
        "time_zone": "Asia/Dubai"}, 1), {"content": "Press Start to begin."}]
    head = {"Authorization": f"Bearer {jwt_auth.create_token(user['id'])}", "X-Fork-Driver": "sheet"}
    said = web.post("/v1/chat/stream", headers=head, json={
        "message": f"Every week from then on: {question}", "project_id": project, "conversation_id": chat})
    ends = [e for e in (json.loads(line[6:]) for line in said.text.splitlines() if line.startswith("data: {"))
            if e.get("type") == "end"]
    (card,) = confirm.listing(user["id"], chat)
    assert [e["confirm"] for e in ends] == [[card["id"]]] and card["state"] == confirm.WAITING


@pytest.mark.parametrize("left", ["another run's", "the server's start"])
def test_a_run_sees_nothing_of_the_task_that_started_it(monkeypatch, left):
    held, seen = contextvars.ContextVar("held", default="nothing"), []

    async def call(*_a, **_k):
        seen.append(held.get())
        return {"status": "success", "message": {"content": "None is late."}}
    monkeypatch.setattr(llm, "call", call)
    item = _item()
    token = held.set(left)
    try:
        _look(DUE)
    finally:
        held.reset(token)
    assert seen == ["nothing"] and _runs(item)[0]["state"] == "done"


@pytest.mark.parametrize("first,second", [("beam_tables", "rate_checks"), ("rate_checks", "beam_tables")])
def test_a_run_reads_its_own_users_notes_and_the_projects(model, first, second):
    one, two = _person(), _person()
    project = projects.create_project("Synthetic", user_id=one["id"])["id"]
    llm_memory.write(project, first, {"n": 1}, owner=one["id"])
    llm_memory.write(project, second, {"n": 2}, owner=two["id"])
    llm_memory.write(project, "for_everyone", {"n": 3})
    _item(one, project)
    _look(DUE)
    told = "\n".join(str(m["content"]) for m in model.sent[0])
    assert f"- {first} |" in told and "- for_everyone |" in told and second not in told


@pytest.mark.parametrize("ends", [0, 1])
def test_a_runs_next_try_is_held_while_the_last_one_leaves(monkeypatch, ends):
    tries, stopped = [{"id": "r-1", "nth": 0}, {"id": "r-1", "nth": 1}], []

    async def carry(run, _clock):
        try:
            await asyncio.sleep(0 if run["nth"] == ends else 30)
        except asyncio.CancelledError:
            stopped.append(run["nth"])
            raise
    monkeypatch.setattr(store, "claim_due", lambda _now: None)
    monkeypatch.setattr(store, "take_run", lambda _now, _worker, left=list(tries): left.pop(0) if left else None)
    monkeypatch.setattr(timed_runner, "_carry", carry)

    async def go():
        await timed_runner.look(lambda: DUE)
        while len(timed_runner._runs) > 1:
            await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(timed_runner._runs) == 1
        await asyncio.wait_for(timed_runner.stop(), 4)
    asyncio.run(go())
    assert stopped == [1 - ends]


@pytest.mark.parametrize("stranded", [1, 3])
def test_a_run_task_left_on_a_dead_loop_is_dropped_before_the_next_look(web, stranded):
    """timed_runner._this_loop: tasks the runner kept from a loop that is gone
    are dropped on the next loop, not gathered (which would raise)."""
    async def strand():
        async def forever():
            await asyncio.sleep(3600)
        for _ in range(stranded):
            timed_runner._runs.add(asyncio.create_task(forever()))

    dead = asyncio.new_event_loop()
    dead.run_until_complete(strand())
    dead.close()
    assert len(timed_runner._runs) == stranded  # still referenced, now on a loop that is gone

    async def go():  # as tests/timed_support.run_what_is_due does it
        await timed_runner.look(lambda: NOW)
        await asyncio.gather(*timed_runner._runs)

    asyncio.run(go())  # before the fix: RuntimeError, Future attached to a different loop
    assert timed_runner._runs == set()
