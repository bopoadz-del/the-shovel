"""The chat save of a project's calendar (``set_project_calendar``).

Tool call -> shape check -> profile -> schedule workbook and the next turn's
assembled input. ``handle_set_project_calendar`` of
``app.agents.base.calendar_tool``; ``require_user`` and ``require_api_key`` of
``app.dependencies`` bind the caller; ``set_caller_user`` and ``caller_user``
of ``app.core.privileges``.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import uuid

import pytest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials

from app.agents.base.calendar_tool import SCHEMA
from app.agents.driver import context as driver_context
from app.agents.driver import tools as driver_tools
from app import dependencies
from app.agents.runtime import get_agent
from app.core import audit
from app.core import projects as store
from app.core import users as users_store
from app.core.privileges import caller_user, set_caller_role, set_caller_user
from app.dependencies import require_api_key, require_user
from tests.test_project_calendar_chain import (  # noqa: F401 -- client is a fixture
    CALENDARS, _completion, _milestones, _profile, _project, _user, client)

TOOL = "set_project_calendar"


def _run(user_id, pid, args, *, role="user", depth=0):
    call = {"id": "c1", "function": {"name": TOOL, "arguments": json.dumps(args)}}

    def go():
        set_caller_user(user_id)
        set_caller_role(role)
        agent = get_agent("project-assistant")
        return asyncio.run(agent._run_tool_call(call, project_id=pid, _depth=depth))

    return contextvars.copy_context().run(go)


def _args(days, holidays, first_day):
    return {"work_weekdays": days, "holidays": holidays, "week_starts_on": first_day}


@pytest.mark.parametrize("days, holidays, first_day, stored, finish", CALENDARS)
def test_a_calendar_saved_in_chat_dates_the_workbook_and_the_next_turn_reads_it(
        client, monkeypatch, days, holidays, first_day, stored, finish):
    records = []
    monkeypatch.setattr(audit, "record",
                        lambda event, **details: records.append((event, details)))
    headers, user_id = _user(client, "chat")
    pid, other = _project(client, headers, "chat"), _project(client, headers, "other")

    got = _run(user_id, pid, _args(days, holidays, first_day))

    week = {"work_weekdays": stored, "holidays": holidays}
    assert got["ok"] is True, got
    assert got["result"]["profile"] == {"working_week": week, "week_starts_on": first_day}
    assert _completion(_milestones(client, headers, pid)) == finish
    line = f"working_week: {week}"
    assert line in driver_context.project_profile(pid, user_id)
    assert "working_week" not in driver_context.project_profile(other, user_id)
    assert [d for e, d in records if e == "project.calendar_changed"] == [
        {"project_id": pid, "user_id": user_id, "working_week": week,
         "week_starts_on": first_day}]


@pytest.mark.parametrize("first_day", [6, 0])
def test_a_null_first_day_keeps_the_saved_one(client, first_day):
    headers, user_id = _user(client, "keep")
    pid = _project(client, headers, "keep")
    assert _run(user_id, pid, _args([6, 0, 1], [], first_day))["ok"] is True
    assert _run(user_id, pid, _args([1, 2, 3], [], None))["ok"] is True
    assert _profile(client, headers, pid) == {
        "working_week": {"work_weekdays": [1, 2, 3], "holidays": []},
        "week_starts_on": first_day}


SAVED = {"working_week": {"work_weekdays": [1, 3, 5], "holidays": ["2027-02-09"]},
         "week_starts_on": 2}


def _saved_project(client, tag):
    headers, user_id = _user(client, tag)
    pid = _project(client, headers, tag)
    assert _run(user_id, pid, _args([1, 3, 5], ["2027-02-09"], 2))["ok"] is True
    return user_id, pid


def _stored(pid):
    return store.get_project(pid, doc_limit=0)["profile"]


@pytest.mark.parametrize("args, missing", [
    ({"week_starts_on": 4}, "work_weekdays and holidays"),
    ({}, "work_weekdays and holidays"),
    ({"work_weekdays": [0, 2]}, "holidays"),
    ({"holidays": []}, "work_weekdays"),
    (_args(None, None, None), "work_weekdays and holidays"),
    (_args([], None, 4), "holidays"),
    (_args(None, [], 4), "work_weekdays"),
], ids=["first-day-only", "empty", "weekdays-only", "holidays-only", "all-null",
        "null-holidays", "null-weekdays"])
def test_a_list_left_out_is_refused_and_the_saved_calendar_stands(client, args, missing):
    user_id, pid = _saved_project(client, "partial")
    got = _run(user_id, pid, args)
    assert got["ok"] is False, got
    assert got["result"]["error"].startswith(f"{missing} not given:")
    assert got["result"]["error"].endswith("Nothing was changed.")
    assert _stored(pid) == SAVED


@pytest.mark.parametrize("args, after", [
    (_args([], [], None), {"week_starts_on": 2}),
    ({"work_weekdays": [], "holidays": []}, {"week_starts_on": 2}),
    (_args([0, 2], ["2027-03-01"], 4),
     {"working_week": {"work_weekdays": [0, 2], "holidays": ["2027-03-01"]},
      "week_starts_on": 4}),
    ({"work_weekdays": [6], "holidays": []},
     {"working_week": {"work_weekdays": [6], "holidays": []}, "week_starts_on": 2}),
], ids=["clear", "clear-no-first-day", "all-given", "no-first-day"])
def test_both_lists_given_replace_the_saved_ones(client, args, after):
    user_id, pid = _saved_project(client, "whole")
    assert _run(user_id, pid, args)["ok"] is True
    assert _stored(pid) == after


@pytest.mark.parametrize("args, words", [
    (_args([7], [], None), "cannot be read"),
    (_args([0, 1], ["5 January"], None), "are not dates"),
    (_args([0, 1], [], 9), "week_starts_on 9"),
])
def test_a_wrong_shape_is_refused_in_words_and_changes_nothing(client, args, words):
    headers, user_id = _user(client, "shape")
    pid = _project(client, headers, "shape")
    got = _run(user_id, pid, args)
    assert got["ok"] is False
    assert words in got["result"]["error"]
    assert got["result"]["error"].endswith("Nothing was changed.")
    assert _profile(client, headers, pid) is None


@pytest.mark.parametrize("days", [[6, 0, 1], [0, 1, 2, 3]])
def test_only_the_owner_or_an_admin_saves_in_chat(client, days):
    headers, user_id = _user(client, "own")
    _, stranger = _user(client, "other")
    pid = _project(client, headers, "own")
    for who in (stranger, None):
        got = _run(who, pid, _args(days, [], None))
        assert got["ok"] is False
        assert "owner or an admin" in got["result"]["error"]
    assert _profile(client, headers, pid) is None
    assert _run(stranger, pid, _args(days, [], None), role="admin")["ok"] is True
    assert _profile(client, headers, pid)["working_week"]["work_weekdays"] == days


@pytest.mark.parametrize("depth, in_project, words", [
    (1, True, "delegated"),
    (2, True, "delegated"),
    (0, False, "no project"),
])
def test_a_delegated_turn_or_a_chat_in_no_project_saves_nothing(
        client, depth, in_project, words):
    headers, user_id = _user(client, "depth")
    pid = _project(client, headers, "depth")
    got = _run(user_id, pid if in_project else None, _args([0, 1], [], None),
               depth=depth)
    assert got["ok"] is False
    assert words in got["result"]["error"]
    assert _profile(client, headers, pid) is None


@pytest.mark.parametrize("missing", ["no-such-project", f"gone-{uuid.uuid4().hex[:8]}"],
                         ids=["absent", "absent-suffixed"])
def test_an_admin_is_told_a_project_does_not_exist(client, missing):
    got = _run("u1", missing, _args([0, 1], [], None), role="admin")
    assert got["ok"] is False
    assert "not found" in got["result"]["error"]


@pytest.mark.parametrize("dependency", [require_user, require_api_key])
def test_a_signed_in_request_binds_its_user(client, dependency):
    for tag in ("one", "two"):
        headers, user_id = _user(client, tag)
        token = headers["Authorization"].split(" ", 1)[1]
        creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=token)

        async def go():
            await dependency(creds)
            return caller_user()

        assert contextvars.copy_context().run(asyncio.run, go()) == user_id


@pytest.mark.parametrize("dependency", [require_user, require_api_key])
def test_a_request_with_no_credentials_is_refused(dependency):
    with pytest.raises(HTTPException) as refused:
        asyncio.run(dependency(None))
    assert refused.value.status_code == 401


@pytest.mark.parametrize("hat", [None, "planning"])
def test_the_driver_path_offers_the_tool_with_its_declared_schema(hat):
    offered = [t["function"] for t in driver_tools.offered(
        get_agent("project-assistant"), "p1", hat, [])
        if t["function"]["name"] == TOOL]
    assert offered == [SCHEMA["function"]]


@pytest.mark.parametrize("dependency", [require_user, require_api_key])
@pytest.mark.parametrize("key_role", ["admin", "user"])
def test_an_api_key_request_binds_the_system_user(
        client, monkeypatch, dependency, key_role):
    monkeypatch.setattr(dependencies.auth_manager, "validate_key",
                        lambda creds: {"role": key_role, "valid": True})
    creds = HTTPAuthorizationCredentials(scheme="Bearer", credentials=f"k-{key_role}")

    async def go():
        await dependency(creds)
        return caller_user()

    assert contextvars.copy_context().run(asyncio.run, go()) == users_store.SYSTEM_USER_ID
