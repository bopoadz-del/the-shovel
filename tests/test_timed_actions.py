"""The Scheduler's items: when they are due, whose they are, and that nothing
is saved on the model's word. The clock is passed in."""
from __future__ import annotations

import asyncio
import contextvars
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import func, select, update

from app.agents.base import timed_action_tools as tools
from app.agents.core import tool_registry
from app.agents.core.tool_registry import ToolCall
from app.core import agent_memory, confirm, privileges, projects, timed_actions as store, turn_facts, users
from app.core.db import SessionLocal
from app.core.models import TimedAction, TimedActionRun
from app.routers import confirmations as cards_door, timed_actions as items_door
from tests._db_watch import RecordedSession, statements
from tests._fixture_values import PASSWORD
from tests._routes import served

NOW = datetime(2026, 3, 2, 6, 0, tzinfo=timezone.utc)  # a Monday
QUESTIONS = ["List the late submittals.", "ما هي المستندات المتأخرة؟"]


@pytest.fixture(autouse=True)
def on(monkeypatch):
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")


def _person(role="user"):
    row = users.create_user(f"t{os.urandom(5).hex()}@example.com", PASSWORD, role=role, email_verified=True)
    return row, projects.create_project("Synthetic", user_id=row["id"])["id"]


def _fields(**more):
    return {"title": "Late submittals", "question": QUESTIONS[0], "first_local": "2026-03-03T08:00",
            "repeat_rule": "FREQ=DAILY", "time_zone": "Asia/Dubai", **more}


def _runs(item_id):
    with SessionLocal() as s:
        return [store._dict(r) for r in s.execute(select(TimedActionRun).where(
            TimedActionRun.action_id == item_id).order_by(TimedActionRun.due_at)).scalars()]


# -- when ----------------------------------------------------------------

@pytest.mark.parametrize("zone,first,want", [
    # Clocks go forward on 29 March at 01:00 UTC, and back on 25 October.
    ("Europe/London", "2026-03-28T08:00", ["2026-03-28T08:00:00Z", "2026-03-29T07:00:00Z", "2026-03-30T07:00:00Z"]),
    ("Europe/London", "2026-10-24T08:00", ["2026-10-24T07:00:00Z", "2026-10-25T08:00:00Z", "2026-10-26T08:00:00Z"]),
    # Forward on 8 March, and back on 1 November.
    ("America/New_York", "2026-03-07T08:00", ["2026-03-07T13:00:00Z", "2026-03-08T12:00:00Z", "2026-03-09T12:00:00Z"]),
    # No clock change.
    ("Asia/Dubai", "2026-03-28T08:00", ["2026-03-28T04:00:00Z", "2026-03-29T04:00:00Z", "2026-03-30T04:00:00Z"]),
])
def test_eight_oclock_stays_eight_oclock(zone, first, want):
    assert [store.utc(t) for t in store.next_times(first, "FREQ=DAILY", zone, NOW)] == want


@pytest.mark.parametrize("zone,first,rule,want", [
    # 01:30 does not exist on 29 March: an hour later. 01:00 and 02:00 are then one time, run once.
    ("Europe/London", "2026-03-29T01:30", "", ["2026-03-29T01:30:00Z"]),
    ("Europe/London", "2026-03-29T01:00", "FREQ=HOURLY", ["2026-03-29T01:00:00Z", "2026-03-29T02:00:00Z",
                                                          "2026-03-29T03:00:00Z"]),
    # 01:30 occurs twice on 25 October, and on 1 November: once.
    ("Europe/London", "2026-10-25T01:30", "FREQ=DAILY;COUNT=2", ["2026-10-25T00:30:00Z", "2026-10-26T01:30:00Z"]),
    ("America/New_York", "2026-11-01T01:30", "FREQ=DAILY;COUNT=2", ["2026-11-01T05:30:00Z", "2026-11-02T06:30:00Z"]),
])
def test_an_hour_that_is_missing_or_occurs_twice_runs_once(zone, first, rule, want):
    assert [store.utc(t) for t in store.next_times(first, rule, zone, NOW)] == want


@pytest.mark.parametrize("first,rule,want", [
    ("2026-03-31T08:00", "FREQ=MONTHLY;BYMONTHDAY=-1", ["2026-03-31", "2026-04-30", "2026-05-31"]),
    ("2026-03-31T08:00", "FREQ=MONTHLY", ["2026-03-31", "2026-05-31", "2026-07-31"]),
    ("2026-03-04T08:00", "FREQ=YEARLY;BYMONTH=2;BYMONTHDAY=29", ["2028-02-29"]),
    ("2026-03-04T08:00", "RRULE:FREQ=WEEKLY;BYDAY=SU;UNTIL=20260315", ["2026-03-08", "2026-03-15"]),
    ("2026-03-04T08:00", "freq=weekly;byday=su;until=20260315T075959", ["2026-03-08"]),
    ("2026-03-04T08:00", "FREQ=DAILY;COUNT=2;UNTIL=30000101", ["2026-03-04", "2026-03-05"]),
    ("2026-03-04T08:00", "", ["2026-03-04"]),
])
def test_repeats(first, rule, want):
    assert [store.utc(t)[:10] for t in store.next_times(first, rule, "Asia/Dubai", NOW)] == want


@pytest.mark.parametrize("rule", ["FREQ=HOURLY;BYMONTH=2;BYMONTHDAY=30", "FREQ=DAILY;BYMONTH=4;BYMONTHDAY=31",
                                  "FREQ=DAILY;BYSETPOS=2",
                                  "FREQ=DAILY;BYSETPOS=" + ",".join(["2"] * 200),
                                  "FREQ=MONTHLY;BYMONTH=2;BYDAY=MO;BYSETPOS=20,21,22,23,24,25,26,27,28,29,30,31"])
def test_a_rule_that_never_matches_answers_quickly(rule):
    began = time.process_time()
    assert store.next_times("2026-03-04T08:00", rule, "Asia/Dubai", NOW) == []
    assert time.process_time() - began < 3
    with pytest.raises(store.NotPossible, match="five years"):
        store.checked(_fields(repeat_rule=rule), NOW)


@pytest.mark.parametrize("rule", [
    # a line or a second rule inside a value, which dateutil would read as well
    "FREQ=WEEKLY;BYDAY=SU\nDTSTART:20270103T080000", "RRULE:FREQ=WEEKLY;BYDAY=SU\nRDATE:20270101T080000",
    "FREQ=WEEKLY;BYDAY=SU RRULE:FREQ=DAILY", "FREQ=DAILY;WKST=MO RRULE:FREQ=SECONDLY EXRULE:FREQ=SECONDLY",
    # one good number and one that no hour, day, week, month or year has
    "FREQ=MONTHLY;BYMONTHDAY=1,32", "FREQ=MONTHLY;BYMONTHDAY=1,-40", "FREQ=MONTHLY;BYMONTHDAY=1,0_0",
    "FREQ=YEARLY;BYMONTH=1,13", "FREQ=YEARLY;BYMONTH=-1", "FREQ=YEARLY;BYYEARDAY=1,400",
    "FREQ=HOURLY;BYHOUR=8,25", "FREQ=DAILY;BYHOUR=-1", "FREQ=DAILY;BYMINUTE=60", "FREQ=MONTHLY;BYDAY=MO;BYSETPOS=1,0",
    "FREQ=MONTHLY;BYMONTHDAY=1,", "FREQ=DAILY;BYHOUR=٨",
    # a numbered weekday where there is no such one to count
    "FREQ=WEEKLY;BYDAY=2MO", "FREQ=DAILY;BYDAY=2MO", "FREQ=MONTHLY;BYDAY=1MO,6MO", "FREQ=MONTHLY;BYDAY=1MO,-10MO",
    "FREQ=YEARLY;BYDAY=1MO,54MO", "FREQ=YEARLY;BYMONTH=6;BYDAY=1MO,6MO",
    "FREQ=DAILY;WKST=XX", "FREQ=DAILY;COUNT=1_0", "FREQ=DAILY;UNTIL=20260231",
])
def test_a_rule_with_anything_wrong_in_it_is_refused_whole(rule):
    began = time.process_time()
    with pytest.raises(store.NotPossible, match="RFC 5545"):
        store.checked(_fields(repeat_rule=rule), NOW)
    assert time.process_time() - began < 1


@pytest.mark.parametrize("first,rule,want", [
    ("2026-03-04T08:00", "FREQ=MONTHLY;BYDAY=+2MO,-1FR", ["2026-03-09", "2026-03-27", "2026-04-13"]),
    ("2026-03-04T08:00", "FREQ=YEARLY;BYDAY=53TH", ["2026-12-31"]),
    ("2026-03-04T08:00", "FREQ=YEARLY;BYMONTH=6,11;BYDAY=1SU,1SU", ["2026-06-07", "2026-11-01", "2027-06-06"]),
    ("2026-03-04T08:00", "FREQ=MONTHLY;BYDAY=MO,TU,WE,TH,FR;BYSETPOS=-1", ["2026-03-31", "2026-04-30", "2026-05-29"]),
    ("2026-03-04T08:00", "FREQ=WEEKLY;INTERVAL=2;WKST=SU;BYDAY=SU,WE", ["2026-03-04", "2026-03-15", "2026-03-18"]),
])
def test_a_rule_as_rfc_5545_has_it_runs_as_it_says(first, rule, want):
    assert [store.utc(t)[:10] for t in store.next_times(first, rule, "Asia/Dubai", NOW)][:len(want)] == want


@pytest.mark.parametrize("bad,said", [
    ({"repeat_rule": "FREQ=WEEKLY;BYMONTHDAY=1"}, "no meaning"), ({"repeat_rule": "FREQ=YEARLY;BYWEEKNO=20"}, "week number"),
    ({"repeat_rule": "FREQ=YEARLY;INTERVAL=2;BYWEEKNO=1;BYDAY=MO"}, "week number"), ({"repeat_rule": "FREQ=WEEKLY;BYYEARDAY=100"}, "no meaning"),
    ({"repeat_rule": "FREQ=MONTHLY;BYYEARDAY=100"}, "no meaning"),
    ({"title": "Late\0"}, "cannot be stored"), ({"question": "Late \ud800?"}, "cannot be stored"),
    ({"repeat_rule": "FREQ=MONTHLY;BYDAY=MO,1TU"}, "cannot be used"), ({"repeat_rule": "FREQ=WEEKLY;BYDAY=WE,FR;BYSETPOS=1"}, "cannot be used"),
    ({"repeat_rule": "FREQ=YEARLY;BYDAY=MO;BYSETPOS=1,2,3,4,5,6,7,8,9,10,11,12,13"}, "at most 12"),
    ({"repeat_rule": "FREQ=DAILY;BYSECOND=0,1;COUNT=1"}, "60 minutes"),
    ({"repeat_rule": "FREQ=HOURLY;BYMINUTE=0,30"}, "60 minutes"), ({"repeat_rule": "FREQ=MINUTELY"}, "60 minutes"),
    ({"repeat_rule": "FREQ=YEARLY;BYMONTH=6;BYHOUR=8;BYMINUTE=0,59"}, "60 minutes"),
    ({"repeat_rule": "FREQ=DAILY;INTERVAL=0"}, "RFC 5545"), ({"repeat_rule": "every sunday"}, "RFC 5545"),
    ({"repeat_rule": "FREQ=YEARLY;BYDAY=99MO"}, "RFC 5545"), ({"repeat_rule": "FREQ=YEARLY;BYDAY=60SU,1MO"}, "RFC 5545"),
    ({"repeat_rule": "FREQ=MONTHLY;BYMONTHDAY=0"}, "RFC 5545"), ({"repeat_rule": "FREQ=YEARLY;BYYEARDAY=1,+0"}, "RFC 5545"),
    ({"repeat_rule": "FREQ=DAILY;BYHOUR=" + ",".join(["9"] * 300)}, "at most 500"), ({"repeat_rule": "FREQ=DAILY" + " " * 3 + ";" * 600}, "at most 500"),
    ({"first_local": "2027-03-04"}, "clock time"), ({"first_local": "2027-W10-1T08:00"}, "clock time"), ({"first_local": "2027-03-04T08:00+04:00"}, "clock time"),
    ({"repeat_rule": "INTERVAL=2;BYDAY=SU"}, "how often"), ({"repeat_rule": "FREQ=SECONDLY"}, "how often"),
    ({"repeat_rule": "FREQ=DAILY;FREQ=WEEKLY"}, "RFC 5545"), ({"repeat_rule": "FREQ=DAILY;BYDAY=XX"}, "RFC 5545"),
    ({"repeat_rule": "FREQ=DAILY;DTSTART=20200101"}, "RFC 5545"), ({"repeat_rule": "FREQ=HOURLY;BYSETPOS=2"}, "cannot"),
    ({"repeat_rule": "FREQ=DAILY;UNTIL=20260401T000000Z"}, "no Z"),
    ({"repeat_rule": "FREQ=DAILY;UNTIL=99999999"}, "RFC 5545"), ({"repeat_rule": "FREQ=DAILY;UNTIL=24010229"}, "RFC 5545"), ({"repeat_rule": "FREQ=DAILY;UNTIL=24010228T996000"}, "RFC 5545"),
    ({"time_zone": "Mars/Base"}, "time zone"), ({"time_zone": ""}, "time zone"),
    ({"first_local": "2026-03-02T09:59"}, "2026-03-02 10:00 in Asia/Dubai"), ({"first_local": "soon"}, "first time"),
    ({"first_local": "2026-03-04T08:00+04:00"}, "first time"), ({"title": " "}, "title"),
    ({"title": "x" * 121}, "title"), ({"question": ""}, "question"), ({"question": "x" * 4001}, "question"),
])
def test_what_cannot_be_saved_says_why(bad, said):
    with pytest.raises(store.NotPossible, match=said):
        store.checked(_fields(**bad), NOW)


# -- a user's items ------------------------------------------------------

@pytest.mark.parametrize("question", QUESTIONS)
def test_an_item_is_saved_changed_paused_started_and_stopped(question):
    row, project = _person()
    me = row["id"]
    item = store.save(me, project, _fields(question=question), now=NOW)
    assert (item["state"], item["next_run_at"], item["question"]) == ("on", "2026-03-03T04:00:00Z", question)
    paused = store.pause(item["id"], me, NOW)
    assert (paused["state"], paused["next_run_at"]) == ("paused", None) and store.claim_due(NOW + timedelta(days=3)) == 0
    # From now on, not from where it stood: nothing that passed is made up for.
    later = NOW + timedelta(days=10)
    assert store.start(item["id"], me, later)["next_run_at"] == "2026-03-13T04:00:00Z"
    # The first time has passed; an edit that keeps it is no fault.
    kept = store.save(me, project, _fields(title="New"), item["id"], later)
    assert (kept["id"], kept["title"], kept["next_run_at"]) == (item["id"], "New", "2026-03-13T04:00:00Z")
    with pytest.raises(store.NotPossible, match="passed"):
        store.save(me, project, _fields(first_local="2026-03-04T08:00"), item["id"], later)
    assert store.stop(item["id"], me, later)["state"] == "stopped" and store.get(item["id"], me)
    assert store.remove(item["id"], me) and not store.remove(item["id"], me) and store.get(item["id"], me) is None


@pytest.mark.parametrize("most", [2, 3])
def test_only_so_many_items_are_active(monkeypatch, most):
    monkeypatch.setattr(store, "MAX_ITEMS", most)
    row, project = _person()
    items = [store.save(row["id"], project, _fields(title=f"n{n}"), now=NOW) for n in range(most)]
    with pytest.raises(store.NotPossible, match=str(most)):
        store.save(row["id"], project, _fields(), now=NOW)
    assert store.save(row["id"], project, _fields(title="again"), items[0]["id"], NOW)["title"] == "again"
    store.pause(items[0]["id"], row["id"], NOW)
    extra = store.save(row["id"], project, _fields(), now=NOW)
    with pytest.raises(store.NotPossible):
        store.start(items[0]["id"], row["id"], NOW)
    assert extra["state"] == "on"


@pytest.mark.parametrize("presses", [2, 6])
def test_run_now_pressed_at_the_same_moment_is_one_run(presses):
    row, project = _person()
    item = store.save(row["id"], project, _fields(), now=NOW)
    with ThreadPoolExecutor(presses) as pool:
        got = list(pool.map(lambda _n: store.run_now(item["id"], row["id"], NOW), range(presses)))
    assert len({g["id"] for g in got}) == 1 and len(_runs(item["id"])) == 1
    assert store.run_now(item["id"], row["id"], NOW + timedelta(minutes=1))["id"] == got[0]["id"]
    run = store.take_run(NOW, "w")
    assert store.finish(run, store.DONE, now=NOW)
    again = store.run_now(item["id"], row["id"], NOW)
    assert again["id"] != got[0]["id"] and again["due_at"] > got[0]["due_at"]


@pytest.fixture
def web(monkeypatch):
    from app.core import timed_runner
    from app.main import app

    monkeypatch.setattr(timed_runner, "start", lambda: None)  # what waits here stays waiting

    with TestClient(app) as client:
        yield client


def _signed_in(web, role="user"):
    row, project = _person(role)
    token = web.post("/v1/users/login", json={"email": row["email"], "password": PASSWORD}).json()["token"]
    return row, project, {"Authorization": f"Bearer {token}"}


def _soon(days=2):
    return f"{datetime.now(timezone.utc) + timedelta(days=days):%Y-%m-%dT08:00}"


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_routes_serve_the_owner_and_nobody_else(web, question):
    (_a, project, mine), (_b, other, theirs) = _signed_in(web), _signed_in(web, "admin")
    body = {"project_id": project, **_fields(question=question, first_local=_soon())}
    assert web.post("/v1/timed-actions", json=body, headers=theirs).status_code == 404
    item = web.post("/v1/timed-actions", json=body, headers=mine).json()
    at = f"/v1/timed-actions/{item['id']}"
    for method, path, sent in [("put", at, _fields()), ("delete", at, None), ("get", at + "/runs", None),
                               *[("post", f"{at}/{do}", None) for do in ("pause", "start", "run", "seen")],
                               ("post", "/v1/timed-actions/preview", {**_fields(), "id": item["id"]})]:
        more = {"json": sent} if sent else {}
        assert getattr(web, method)(path, headers=theirs, **more).status_code == 404, path
    assert web.get("/v1/timed-actions", headers=theirs).json() == {"items": []}
    assert store.get(item["id"], _a["id"])["state"] == "on" and _runs(item["id"]) == []

    assert web.put(at, json=_fields(title="Two", first_local=_soon(3)), headers=mine).json()["title"] == "Two"
    assert web.put(at, json=_fields(first_local="2020-01-01T08:00"), headers=mine).status_code == 422
    first, second = (web.post(at + "/run", headers=mine).json() for _ in range(2))
    assert first["id"] == second["id"] and first["state"] == "waiting" and "worker" not in first
    listed = web.get(f"/v1/timed-actions?project_id={project}", headers=mine).json()["items"]
    assert [i["last_run"]["id"] for i in listed] == [first["id"]]
    assert web.get(f"/v1/timed-actions?project_id={other}", headers=mine).json() == {"items": []}
    assert web.post(at + "/pause", headers=mine).json()["state"] == "paused"
    assert web.get(at + "/runs", headers=mine).json()["runs"][0]["state"] == "stopped"
    assert web.get("/v1/timed-actions", headers=mine).json()["items"][0]["new_results"] == 1
    assert web.post(at + "/seen", headers=mine).status_code == 200
    assert web.get("/v1/timed-actions", headers=mine).json()["items"][0]["new_results"] == 0
    assert web.post(at + "/start", headers=mine).json()["state"] == "on"
    shown = web.post("/v1/timed-actions/preview", json=_fields(title="", question="", first_local=_soon()), headers=mine)
    assert len(shown.json()["next"]) == 3 and shown.json()["shown"][0].endswith("08:00")
    assert web.delete(at, headers=mine).status_code == 200 and web.get(at + "/runs", headers=mine).status_code == 404


@pytest.mark.parametrize("path", ["/v1/timed-actions", "/v1/timed-actions/x/runs"])
def test_the_routes_are_not_there_while_off_and_not_for_a_key(web, monkeypatch, path):
    from app.dependencies import require_user

    _row, _project, mine = _signed_in(web)
    web.app.dependency_overrides[require_user] = lambda: {"user_id": _row["id"], "role": "admin", "auth_method": "api_key"}
    try:
        for asked in (path, "/v1/confirmations?conversation_id=c"):
            assert web.get(asked).status_code == 403
    finally:
        del web.app.dependency_overrides[require_user]
    assert web.get("/v1/timed-actions", headers=mine).status_code == 200
    monkeypatch.setenv("SCHEDULER_ENABLED", "false")
    assert web.get(path, headers=mine).status_code == 404
    assert web.post("/v1/timed-actions", headers=mine, json={"project_id": "p"}).status_code == 404


# -- the tools -----------------------------------------------------------

def _call(*args, **more):
    """In a context of its own: who is asking stays inside the call."""
    return contextvars.copy_context().run(_call_as, *args, **more)


def _call_as(name, user, project, args, message="", depth=0, history=(), zone="Asia/Dubai"):
    privileges.set_caller_user(user)
    turn_facts.set(turn_facts.Facts(zone=zone))
    chat = f"ws-{project}-1700000000000"
    handler = {"timed_actions": tools.handle_timed_actions, "set_timed_action": tools.handle_set_timed_action,
               "cancel_timed_action": tools.handle_cancel_timed_action}[name]
    return asyncio.run(handler(ToolCall(
        agent=None, name=name, args=args, tool_call={}, api_key="", project_id=project, conversation_id=chat,
        depth=depth, call_stack=[], user_message=message, history=list(history))))


def _items(user):
    with SessionLocal() as s:
        return s.execute(select(func.count()).select_from(TimedAction).where(TimedAction.user_id == user)).scalar_one()


def _args(**more):
    args = _fields(first_local=_soon(), **more)
    args.pop("time_zone")
    return args


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_tool_alone_starts_nothing_and_two_presses_save_one(question):
    row, project = _person()
    me = {"user_id": row["id"]}
    out = _call("set_timed_action", row["id"], project, _args(question=question))
    assert out["ok"] and len(out["result"]["next_times"]) == 3 and _items(row["id"]) == 0
    card = confirm.shown(confirm.get(out["confirm"], row["id"]))
    rows = dict(map(tuple, card["card"]["rows"]))
    assert rows["Question"] == question and rows["Time zone"] == "Asia/Dubai" and card["card"]["button"] == "Start"
    assert [r[1] for r in card["card"]["rows"][3:]] == out["result"]["next_times"]

    async def presses():
        with pytest.raises(HTTPException) as old:
            await confirm.confirm(card["id"], "an-old-version", me)
        with pytest.raises(HTTPException) as other:
            await confirm.confirm(card["id"], card["version"], {"user_id": "someone-else"})
        both = await asyncio.gather(*(confirm.confirm(card["id"], card["version"], me) for _ in range(2)),
                                    return_exceptions=True)
        return old.value.status_code, other.value.status_code, sorted(getattr(b, "status_code", 200) for b in both)

    assert asyncio.run(presses()) == (409, 404, [200, 409]) and _items(row["id"]) == 1
    saved = store.listing(row["id"], project)[0]
    assert saved["question"] == question and saved["state"] == "on"

    changed = _call("set_timed_action", row["id"], project, _args(title="Other", replaces=saved["id"]))
    assert store.get(saved["id"], row["id"])["title"] == "Late submittals"  # it runs until the press
    row2 = confirm.get(changed["confirm"], row["id"])
    asyncio.run(confirm.confirm(row2["id"], row2["version"], me))
    assert store.get(saved["id"], row["id"])["title"] == "Other" and _items(row["id"]) == 1


@pytest.mark.parametrize("change", ["access", "archived", "gone", "past"])
def test_a_press_is_checked_against_today(monkeypatch, change):
    row, project = _person()
    item = store.save(row["id"], project, _fields(first_local=_soon()))
    out = _call("set_timed_action", row["id"], project, _args(replaces=item["id"]))
    card = confirm.get(out["confirm"], row["id"])
    if change == "archived":
        projects.archive_project(project)
    elif change == "gone":
        store.remove(item["id"], row["id"])
    elif change == "access":
        monkeypatch.setattr(projects, "can_access_project", lambda *a, **k: False)
    else:
        store.stop(item["id"], row["id"])
        with SessionLocal() as s:
            s.execute(update(TimedAction).values(first_local="2026-01-01T08:00"))
            s.commit()
        monkeypatch.setattr(store, "_now", lambda now=None: datetime.now(timezone.utc) + timedelta(days=9))
    with pytest.raises(HTTPException) as no:
        asyncio.run(confirm.confirm(card["id"], card["version"], {"user_id": row["id"]}))
    assert no.value.status_code == (403 if change in ("access", "archived") else 409)


@pytest.mark.parametrize("args,message,said", [
    ({"question": "List the 7 oldest RFIs."}, "list the oldest ones", "7"),
    ({"title": "Top 12", "question": "List the RFIs."}, "list 7", "12"),
    ({"first_local": "2020-01-01T08:00"}, "", "It is now"), ({"time_zone": "Mars/Base"}, "", "time zone"),
    ({"replaces": "nothing"}, "", "no such item"), ({"repeat_rule": "FREQ=MINUTELY"}, "", "60 minutes")])
def test_the_tool_refuses_in_words_and_prepares_nothing(args, message, said):
    row, project = _person()
    out = _call("set_timed_action", row["id"], project, {**_args(), **args}, message)
    assert not out["ok"] and said in out["result"]["error"] and "Nothing was prepared" in out["result"]["error"]
    assert confirm.listing(row["id"], f"ws-{project}-1700000000000") == []


@pytest.mark.parametrize("message,history", [("the 7 oldest", ()), ("yes", ({"role": "user", "content": "7 of them"},))])
def test_a_figure_the_user_wrote_may_be_in_the_question(message, history):
    row, project = _person()
    assert _call("set_timed_action", row["id"], project, _args(question="List the 7 oldest RFIs."), message,
                 history=history)["ok"]


@pytest.mark.parametrize("name", ["set_timed_action", "cancel_timed_action"])
def test_no_delegated_turn_no_missing_project_and_no_system_user(name):
    row, project = _person()
    item = store.save(row["id"], project, _fields(first_local=_soon()))
    args = {**_args(), "id": item["id"]}
    for user, where, depth, said in [(row["id"], project, 1, "delegated"), (row["id"], None, 0, "in no project"),
                                     (users.SYSTEM_USER_ID, project, 0, "signed-in"), (None, project, 0, "signed-in")]:
        out = _call(name, user, where, args, depth=depth)
        assert not out["ok"] and said in out["result"]["error"]
    assert store.get(item["id"], row["id"])["state"] == "on"


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_chat_lists_and_stops_only_this_users_items_of_this_project(question):
    (one, project), (two, _p2) = _person(), _person()
    item = store.save(one["id"], project, _fields(question=question, first_local=_soon()))
    run = store.run_now(item["id"], one["id"])
    listed = _call("timed_actions", one["id"], project, {})["result"]["items"]
    assert [i["id"] for i in listed] == [item["id"]] and listed[0]["last_run"]["state"] == "waiting"
    assert _call("timed_actions", two["id"], project, {})["result"]["items"] == []
    assert not _call("cancel_timed_action", two["id"], project, {"id": item["id"]})["ok"]
    other = projects.create_project("Another", user_id=one["id"])["id"]
    assert not _call("cancel_timed_action", one["id"], other, {"id": item["id"]})["ok"]
    assert store.get(item["id"], one["id"])["state"] == "on"
    assert _call("cancel_timed_action", one["id"], project, {"id": item["id"]})["ok"]
    assert store.get(item["id"], one["id"])["state"] == "stopped"
    assert [(r["id"], r["state"]) for r in _runs(item["id"])] == [(run["id"], "stopped")]


# -- cards and chats -----------------------------------------------------

@pytest.mark.parametrize("how", ["clear_conversation", "delete_conversation"])
def test_a_cleared_or_deleted_chat_takes_its_cards_with_it(how):
    row, project = _person()
    chat = f"ws-{project}-1700000000000"
    agent_memory.get_or_create_conversation(chat, "a", project_id=project, owner_id=row["id"])
    out = _call("set_timed_action", row["id"], project, _args())
    getattr(agent_memory, how)(chat)
    after = confirm.get(out["confirm"], row["id"])
    assert (after["state"], after["payload"], after["card"]) == ("cancelled", None, None)


@pytest.mark.parametrize("pid", ["alpha", "with-hyphens-in-it"])
def test_a_new_chat_id_is_the_projects_and_never_the_same_twice(monkeypatch, pid):
    from app.routers.agents import _enforce_conversation_access, _workspace_project_candidates

    monkeypatch.setattr(agent_memory.time, "time_ns", lambda: 1_700_000_000_123_456_789)
    ids = {agent_memory.new_workspace_chat_id(pid) for _ in range(20)}
    assert len(ids) == 20 and all(_workspace_project_candidates(i)[1] == pid for i in ids)
    monkeypatch.setattr(projects, "can_access_project", lambda p, **_k: p == pid)
    for chat in ids:
        _enforce_conversation_access(chat, {"user_id": "u"})
    monkeypatch.setattr(projects, "can_access_project", lambda p, **_k: False)
    with pytest.raises(HTTPException):
        _enforce_conversation_access(ids.pop(), {"user_id": "u"})


@pytest.mark.parametrize("end", [{"complete": True, "ended": "answer"}, {"complete": False, "ended": None}, None])
def test_how_a_turn_ended_is_kept_with_its_answer_and_not_told(web, end):
    row, project, mine = _signed_in(web)
    chat = agent_memory.new_workspace_chat_id(project)
    agent_memory.get_or_create_conversation(chat, "a", project_id=project, owner_id=row["id"])
    assert agent_memory.last_answer(chat) is None
    agent_memory.append_message(chat, "assistant", "first")
    told = agent_memory.append_message(chat, "assistant", "last", None, end)
    agent_memory.append_message(chat, "user", "after")
    assert agent_memory.last_answer(chat) == {"id": told["id"], "turn_end": end}
    assert "turn_end" not in str(agent_memory.get_messages(chat)) and "turn_end" not in str(told)


@pytest.mark.parametrize("name", ["set_timed_action", "cancel_timed_action", "timed_actions"])
def test_a_tool_of_the_scheduler_is_there_only_while_it_is_on(monkeypatch, name):
    assert name in tool_registry.driver_tools() and tool_registry.driver_refusal(name) == ""
    monkeypatch.setenv("SCHEDULER_ENABLED", "no")
    assert name not in tool_registry.driver_tools() and "switched off" in tool_registry.driver_refusal(name)


@pytest.mark.parametrize("rule,words", [
    ("", "Once"), ("FREQ=DAILY", "Every day"), ("FREQ=WEEKLY;BYDAY=SU,MO", "Every week on Sunday, Monday"),
    ("FREQ=HOURLY;INTERVAL=6", "Every 6 hours"), ("RRULE:FREQ=MONTHLY", "Every month"),
    ("FREQ=MONTHLY;BYDAY=1MO", "FREQ=MONTHLY;BYDAY=1MO"), ("FREQ=DAILY;COUNT=3", "FREQ=DAILY;COUNT=3"),
    ("FREQ=MONTHLY;BYDAY=MO", "FREQ=MONTHLY;BYDAY=MO"), ("FREQ=YEARLY;BYDAY=TU,WE", "FREQ=YEARLY;BYDAY=TU,WE")])
def test_a_repeat_is_said_in_words_and_one_with_more_in_it_as_written(rule, words):
    assert store.repeat_words(rule) == words


@pytest.mark.parametrize("dialect,locks", [("postgresql", ["timed_actions:u-1"]), ("sqlite", [])])
def test_two_changes_by_one_user_wait_for_each_other(dialect, locks):
    asked = RecordedSession(dialect)
    store._one_at_a_time(asked, "u-1")
    assert asked.locks == locks


@pytest.mark.parametrize("times", [1, 3])
def test_the_tables_are_looked_for_once(times):
    store.init_db()
    with statements() as run:
        for _ in range(times):
            store.init_db()
    assert run == []


@pytest.mark.parametrize("why,status", [("project", 403), ("item", 409), ("time", 409), (None, None)])
def test_a_press_is_checked_again_before_anything_is_saved(why, status):
    row, pid = _person()
    user = row["id"]
    fields = _fields(first_local=_soon())
    if why == "project":
        pid = _person()[1]
    elif why == "time":
        fields["first_local"] = "2020-01-01T08:00"
    payload = {"project_id": pid, "fields": fields, "replaces": "gone" if why == "item" else "", "deliver_to": []}
    if why is None:
        assert tools._check(payload, {"user_id": user}) is None
    else:
        with pytest.raises(HTTPException) as stop:
            tools._check(payload, {"user_id": user})
        assert stop.value.status_code == status
    assert _items(user) == 0


@pytest.mark.parametrize("why", ["gone", "times", None])
def test_the_press_saves_or_says_why_not(why):
    row, pid = _person()
    fields = _fields(first_local="2020-01-01T08:00" if why == "times" else _soon(), repeat_rule="")
    payload = {"project_id": pid, "fields": fields, "replaces": "gone" if why == "gone" else "", "deliver_to": []}
    done = tools._do({"payload": payload}, {"user_id": row["id"]})
    if why is None:
        end = asyncio.run(done)["result"]
        assert end["said"].startswith("Started. Next: ") and end["said"].endswith(", Asia/Dubai.")
        assert store.get(end["timed_action"], row["id"])["next_run_at"] == end["next_run_at"]
    else:
        with pytest.raises(confirm.NotDone):
            asyncio.run(done)
    assert _items(row["id"]) == (1 if why is None else 0)


@pytest.mark.parametrize("switch,want", [("true", True), ("false", False)])
def test_the_tools_are_there_only_while_the_switch_is_on(monkeypatch, switch, want):
    monkeypatch.setenv("SCHEDULER_ENABLED", switch)
    assert tools._available() is want


@pytest.mark.parametrize("name,needs", [("one", []), ("two", ["id"])])
def test_a_tool_takes_no_argument_it_does_not_declare(name, needs):
    made = tools._fn(name, "words", {"id": {"type": "string"}}, needs)
    assert made["type"] == "function" and made["function"]["name"] == name
    assert made["function"]["parameters"]["additionalProperties"] is False
    assert made["function"]["parameters"]["required"] == needs


@pytest.mark.parametrize("door,function,method,path", [
    (items_door, items_door.list_items, "GET", "/v1/timed-actions"),
    (items_door, items_door.add_item, "POST", "/v1/timed-actions"),
    (items_door, items_door.preview, "POST", "/v1/timed-actions/preview"),
    (items_door, items_door.change_item, "PUT", "/v1/timed-actions/{item_id}"),
    (items_door, items_door.remove_item, "DELETE", "/v1/timed-actions/{item_id}"),
    (items_door, items_door.pause_item, "POST", "/v1/timed-actions/{item_id}/pause"),
    (items_door, items_door.start_item, "POST", "/v1/timed-actions/{item_id}/start"),
    (items_door, items_door.run_item, "POST", "/v1/timed-actions/{item_id}/run"),
    (items_door, items_door.mark_seen, "POST", "/v1/timed-actions/{item_id}/seen"),
    (items_door, items_door.list_runs, "GET", "/v1/timed-actions/{item_id}/runs"),
    (cards_door, cards_door.list_confirmations, "GET", "/v1/confirmations"),
    (cards_door, cards_door.press_confirmation, "POST", "/v1/confirmations/{confirmation_id}/confirm"),
    (cards_door, cards_door.remove_confirmation, "DELETE", "/v1/confirmations/{confirmation_id}"),
])
def test_each_route_is_where_the_page_asks_and_asks_who_is_there(door, function, method, path):
    from app.main import app

    assert served(app, function) == (method, path, {door._person})


@pytest.mark.parametrize("how", ["press", "take back"])
def test_a_card_is_read_pressed_and_taken_back_over_http(web, how):
    row, project, mine = _signed_in(web)
    chat = f"ws-{project}-1700000000001"
    fields = _fields(first_local=_soon())
    card = confirm.propose(tools.CARD_KIND, row["id"], project, chat,
                           {"project_id": project, "fields": fields, "replaces": "", "deliver_to": []}, {"title": "t"})
    (shown,) = web.get(f"/v1/confirmations?conversation_id={chat}", headers=mine).json()["confirmations"]
    assert (shown["id"], shown["state"], shown["card"]) == (card["id"], "waiting", {"title": "t"})
    at = f"/v1/confirmations/{card['id']}"
    if how == "press":
        done = web.post(f"{at}/confirm", headers=mine, json={"version": shown["version"]}).json()
        assert done["state"] == "done" and _items(row["id"]) == 1
    else:
        assert web.delete(at, headers=mine).json() == {"status": "ok"} and _items(row["id"]) == 0
    assert web.delete(at, headers=mine).status_code == 409
    assert web.delete("/v1/confirmations/none", headers=mine).status_code == 404


@pytest.mark.parametrize("named,ok", [("", False), ("Asia/Riyadh", True)])
def test_a_turn_with_no_zone_asks_for_one(named, ok):
    row, project = _person()
    out = _call("set_timed_action", row["id"], project, {**_args(), "time_zone": named}, zone="")
    assert out["ok"] is ok and (out["result"].get("time_zone") if ok else "Ask the user for it" in out["result"]["error"])


@pytest.mark.parametrize("rule,opens", [("", False), ("FREQ=DAILY;COUNT=2", False), ("FREQ=DAILY", True)])
def test_an_item_whose_times_have_passed_does_not_start_again(rule, opens):
    row, project = _person()
    item = store.save(row["id"], project, _fields(repeat_rule=rule), now=NOW)
    store.pause(item["id"], row["id"], NOW)
    later = NOW + timedelta(days=30)
    if opens:
        assert store.start(item["id"], row["id"], later)["state"] == "on"
    else:
        with pytest.raises(store.NotPossible, match="have all passed"):
            store.start(item["id"], row["id"], later)
        assert store.get(item["id"], row["id"])["state"] == "paused"


@pytest.mark.parametrize("figure,shown", [("1234567890", "1234567890"), ("0.0000125", "0.0000125")])
def test_a_figure_the_user_did_not_write_is_named_with_every_digit(figure, shown):
    row, project = _person()
    out = _call("set_timed_action", row["id"], project, _args(question=f"Is {figure} still the rate?"), message="Ask daily.")
    assert not out["ok"] and f"did not write {shown}." in out["result"]["error"] and "confirm" not in out
