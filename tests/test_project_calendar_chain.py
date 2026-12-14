"""A project's calendar is saved once and every later answer reads it.

Route -> shape check -> profile -> schedule workbook. The week, the holidays
and the first day of the week are the project's own: none is assumed, a shape
that is not a calendar is refused in words with nothing changed, and only the
project's owner or an admin changes it.
"""
from __future__ import annotations

import asyncio
import io
import uuid

import openpyxl
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.core import agent_memory, audit
from app.core import projects as store
from app.core import users as users_store
from app.core.conversation_wbs import stage_conversation_wbs
from app.core.project_calendar import (
    WorkingWeekError,
    calendar_changed_note,
    calendar_settings,
)
from app.main import app
from app.routers.projects import ProjectCalendarRequest, set_calendar

_RUN = uuid.uuid4().hex[:8]
_PASSWORD = "Calendar-chain-9!"
START = "2027-01-03"  # a Sunday

_LOADED = [
    {"id": "A", "wbs": "1.1", "name": "Excavate", "duration": 3,
     "predecessors": [], "manpower": 4},
    {"id": "B", "wbs": "1.2", "name": "Pour", "duration": 5,
     "predecessors": ["A"], "manpower": 6},
]

# (week as sent, holidays, first day of week, week as stored, completion date)
CALENDARS = [
    pytest.param([6, 0, 1, 2, 3], [], 6, [6, 0, 1, 2, 3], "2027-01-12",
                 id="sun-thu"),
    pytest.param([0, 1, 2, 3, 4, 5], ["2027-01-05"], 0, [0, 1, 2, 3, 4, 5],
                 "2027-01-13", id="mon-sat-holiday"),
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _user(client, tag: str) -> tuple[dict, str]:
    """(headers, user id) of a new signed-in user."""
    email = f"cal-{tag}-{uuid.uuid4().hex[:6]}-{_RUN}@x.com"
    reg = client.post("/v1/users/register",
                      json={"email": email, "password": _PASSWORD})
    assert reg.status_code in (200, 201), reg.text
    token = client.post("/v1/users/login",
                        json={"email": email, "password": _PASSWORD}).json()["token"]
    headers = {"Authorization": f"Bearer {token}"}
    probe = client.post("/v1/projects", json={"name": f"probe {email}"},
                        headers=headers)
    return headers, probe.json()["user_id"]


def _project(client, headers, tag: str) -> str:
    res = client.post("/v1/projects", json={"name": f"cal {tag} {uuid.uuid4().hex[:6]}"},
                      headers=headers)
    assert res.status_code == 201, res.text
    return res.json()["id"]


def _save(client, headers, pid, days, holidays, first_day):
    return client.put(f"/v1/projects/{pid}/calendar", headers=headers, json={
        "work_weekdays": days, "holidays": holidays, "week_starts_on": first_day})


def _profile(client, headers, pid):
    res = client.get(f"/v1/projects/{pid}", headers=headers)
    assert res.status_code == 200, res.text
    return res.json()["profile"]


def _milestones(client, headers, pid):
    res = client.post("/v1/schedule/export", headers=headers, json={
        "activities": _LOADED, "meta": {"project": "P", "start_date": START},
        "project_id": pid})
    assert res.status_code == 200, res.text
    return openpyxl.load_workbook(res.json()["file_path"])["Milestones"]


def _completion(sheet) -> str:
    for row in sheet.iter_rows(min_row=4, values_only=True):
        if row[0] == "PROJECT COMPLETION":
            return str(row[3])
    raise AssertionError("no PROJECT COMPLETION row")


@pytest.mark.parametrize("days, holidays, first_day, stored, finish", CALENDARS)
def test_a_saved_calendar_dates_the_workbook_and_keeps_other_keys(
        client, monkeypatch, days, holidays, first_day, stored, finish):
    records = []
    monkeypatch.setattr(audit, "record",
                        lambda event, **details: records.append((event, details)))
    headers, user_id = _user(client, "save")
    pid = _project(client, headers, "save")
    store.set_project_profile(pid, {"sector": f"sector-{first_day}"})

    res = _save(client, headers, pid, days, holidays, first_day)

    assert res.status_code == 200, res.text
    expected = {
        "sector": f"sector-{first_day}",
        "working_week": {"work_weekdays": stored, "holidays": holidays},
        "week_starts_on": first_day,
    }
    assert res.json()["profile"] == expected
    assert _profile(client, headers, pid) == expected
    sheet = _milestones(client, headers, pid)
    assert _completion(sheet) == finish
    assert sheet["A2"].value is None
    changes = [d for e, d in records if e == "project.calendar_changed"]
    assert changes == [{"project_id": pid, "user_id": user_id,
                        "working_week": expected["working_week"],
                        "week_starts_on": first_day}]


@pytest.mark.parametrize("first_days", [(6, 0), (5, 1)])
def test_the_first_day_of_the_week_moves_no_date(client, first_days):
    headers, _ = _user(client, "first")
    pid = _project(client, headers, "first")
    finishes = []
    for first_day in first_days:
        assert _save(client, headers, pid, [6, 0, 1, 2, 3], [], first_day).status_code == 200
        assert _profile(client, headers, pid)["week_starts_on"] == first_day
        finishes.append(_completion(_milestones(client, headers, pid)))
    assert finishes == ["2027-01-12", "2027-01-12"]


@pytest.mark.parametrize("cleared", [[], None])
def test_a_cleared_calendar_is_not_set_and_the_workbook_asks(client, cleared):
    headers, _ = _user(client, "clear")
    pid = _project(client, headers, "clear")
    assert _profile(client, headers, pid) is None
    assert "working week" in str(_milestones(client, headers, pid)["A2"].value)
    assert _save(client, headers, pid, [6, 0, 1], [], 6).status_code == 200

    res = _save(client, headers, pid, cleared, cleared, None)

    assert res.status_code == 200, res.text
    assert _profile(client, headers, pid) is None
    assert "working week" in str(_milestones(client, headers, pid)["A2"].value)


@pytest.mark.parametrize("days, holidays, first_day, words", [
    ([7], [], None, "are not weekdays"),
    ([0, 0, 1], [], None, "name a weekday twice"),
    (["Sunday"], [], None, "not weekday numbers"),
    ([0, 1], ["5 January"], None, "are not dates"),
    ([], ["2027-01-05"], None, "holidays need the worked weekdays"),
    (None, ["2027-12-02"], 0, "holidays need the worked weekdays"),
    ([0, 1], [], 9, "week_starts_on 9 is not a weekday number"),
    ([0, 1], [], -1, "week_starts_on -1 is not a weekday number"),
    ([0, 1], [], "6", "week_starts_on '6' is not a weekday number"),
    ([0, 1], [], True, "week_starts_on True is not a weekday number"),
])
def test_a_shape_that_is_no_calendar_is_refused_and_changes_nothing(
        client, days, holidays, first_day, words):
    headers, _ = _user(client, "bad")
    pid = _project(client, headers, "bad")
    assert _save(client, headers, pid, [6, 0, 1], [], 6).status_code == 200
    before = _profile(client, headers, pid)

    res = _save(client, headers, pid, days, holidays, first_day)

    assert res.status_code == 422, res.text
    assert words in res.json()["detail"]
    assert _profile(client, headers, pid) == before


@pytest.mark.parametrize("body", [
    {},
    {"work_weekdays": [0], "holidays": []},
    {"work_weekdays": [0], "holidays": [], "week_starts_on": None, "workdays": [1]},
])
def test_a_body_that_leaves_a_field_out_or_adds_one_clears_nothing(client, body):
    headers, _ = _user(client, "body")
    pid = _project(client, headers, "body")
    assert _save(client, headers, pid, [6, 0, 1], [], 6).status_code == 200
    before = _profile(client, headers, pid)

    res = client.put(f"/v1/projects/{pid}/calendar", headers=headers, json=body)

    assert res.status_code == 422, res.text
    assert _profile(client, headers, pid) == before


@pytest.mark.parametrize("days", [[6, 0, 1], [0, 1, 2, 3]])
def test_only_the_owner_or_an_admin_changes_it(client, days):
    owner, _ = _user(client, "owner")
    stranger, _ = _user(client, "stranger")
    admin, admin_id = _user(client, "admin")
    users_store.set_role(admin_id, "admin")
    private = _project(client, owner, "private")
    shared = _project(client, owner, "shared")
    assert store.approve_project(shared)

    hidden = _save(client, stranger, private, days, [], 0)
    refused = _save(client, stranger, shared, days, [], 0)

    assert hidden.status_code == 404, hidden.text
    assert refused.status_code == 403, refused.text
    assert "owner or an admin" in refused.json()["detail"]
    assert _profile(client, owner, private) is None
    assert _profile(client, owner, shared) is None
    for pid in (private, shared):
        by_admin = _save(client, admin, pid, days, [], 0)
        assert by_admin.status_code == 200, by_admin.text
        assert _profile(client, owner, pid)["working_week"]["work_weekdays"] == days


@pytest.mark.parametrize("days", [[6, 0, 1], [0, 1, 2, 3]])
def test_the_alias_and_its_source_are_one_calendar(client, monkeypatch, days):
    headers, user_id = _user(client, "alias")
    source = _project(client, headers, "alias")
    alias = f"alias-{uuid.uuid4().hex[:6]}"
    monkeypatch.setattr(store, "MASTER_CORPUS_PROJECT_ID", alias)
    monkeypatch.setattr(store, "MASTER_CORPUS_SOURCE_PROJECT_ID", source)

    assert store.may_change_calendar(alias, user_id, "user")
    updated = store.set_project_calendar(
        alias, {"working_week": {"work_weekdays": days, "holidays": []}})

    assert updated["id"] == alias
    assert store.get_project(source)["profile"]["working_week"]["work_weekdays"] == days


@pytest.mark.parametrize("missing", ["no-such-project", f"gone-{_RUN}"],
                         ids=["absent", "absent-suffixed"])
def test_a_project_that_does_not_exist_is_nobodys(missing):
    assert not store.may_change_calendar(missing, None, None)
    assert not store.may_change_calendar(missing, "someone", "user")
    assert store.set_project_calendar(missing, {"week_starts_on": 0}) is None


def _staged_workbook(client, headers, pid, staged_week, route="schedule"):
    """The Milestones sheet of a workbook downloaded from a conversation: its
    schedule download, or the download of the answer that showed the WBS."""
    cid = f"ws-{pid}-{uuid.uuid4().int % 10**12}"
    stage_conversation_wbs(cid, {"activities": _LOADED, "start_date": START,
                                 "working_week": staged_week})
    base = f"/v1/projects/{pid}/conversations/{cid}/export"
    if route == "schedule":
        res = client.post(f"{base}/schedule", headers=headers)
    else:
        agent_memory.get_or_create_conversation(cid, "project_assistant", pid)
        agent_memory.append_message(cid, "assistant", "Work breakdown structure")
        res = client.post(f"{base}?format=xlsx", headers=headers)
    assert res.status_code == 200, res.text
    return openpyxl.load_workbook(io.BytesIO(res.content))["Milestones"]


# (week the schedule was staged on, week the project declares afterwards)
WEEKS_LATER = [
    pytest.param([6, 0, 1, 2, 3], [0, 1, 2, 3, 4], [], id="other-weekdays"),
    pytest.param([0, 1, 2, 3, 4], [0, 1, 2, 3, 4], ["2027-01-05"],
                 id="holiday-added"),
]


@pytest.mark.parametrize("route", ["schedule", "message"])
@pytest.mark.parametrize("staged_days, later_days, later_holidays", WEEKS_LATER)
def test_a_staged_schedule_keeps_its_dates_and_says_the_calendar_differs(
        client, staged_days, later_days, later_holidays, route):
    headers, _ = _user(client, "stale")
    pid = _project(client, headers, "stale")
    week = {"work_weekdays": staged_days, "holidays": []}

    before = _staged_workbook(client, headers, pid, week, route)
    assert _save(client, headers, pid, staged_days, [], None).status_code == 200
    same = _staged_workbook(client, headers, pid, week, route)
    assert _save(client, headers, pid, later_days, later_holidays, None).status_code == 200
    after = _staged_workbook(client, headers, pid, week, route)

    assert before["A2"].value is None
    assert same["A2"].value is None
    assert "calendar now differs" in after["A2"].value
    assert _completion(after) == _completion(before)


@pytest.mark.parametrize("junk", ["every day", [9]])
def test_an_unreadable_profile_week_is_named_and_the_workbook_still_downloads(
        client, junk):
    headers, _ = _user(client, "junk")
    pid = _project(client, headers, "junk")
    store.set_project_profile(pid, {"working_week": {"work_weekdays": junk}})

    sheet = _staged_workbook(client, headers, pid,
                             {"work_weekdays": [0, 1, 2, 3, 4], "holidays": []})

    assert "could not be read" in sheet["A2"].value


@pytest.mark.parametrize("days, holidays", [
    ([], ["2027-01-05"]),
    (None, ["2027-12-02"]),
])
def test_holidays_without_worked_weekdays_are_no_calendar(days, holidays):
    with pytest.raises(WorkingWeekError, match="holidays need the worked weekdays"):
        calendar_settings(days, holidays, None)


@pytest.mark.parametrize("days, first_day", [([6, 0, 1], 6), ([0, 1, 2, 3], 0)])
def test_the_settings_are_the_week_as_given(days, first_day):
    assert calendar_settings(days, [], first_day) == {
        "working_week": {"work_weekdays": days, "holidays": []},
        "week_starts_on": first_day,
    }


@pytest.mark.parametrize("used, declared", [([6, 0, 1], [0, 1, 2]), ([0, 1], [0, 1, 2])])
def test_the_note_is_given_only_for_a_declared_week_that_differs(used, declared):
    staged = {"work_weekdays": used, "holidays": []}
    profile = {"working_week": {"work_weekdays": declared, "holidays": []}}

    assert calendar_changed_note(staged, {}) is None
    assert calendar_changed_note(staged, {"working_week": staged}) is None
    assert "calendar now differs" in calendar_changed_note(staged, profile)


@pytest.mark.parametrize("days", [[6, 0, 1], [0, 1, 2, 3]])
def test_the_route_itself_saves_for_the_owner_and_refuses_another_reader(client, days):
    owner_headers, owner_id = _user(client, "direct-owner")
    _, stranger_id = _user(client, "direct-stranger")
    pid = _project(client, owner_headers, "direct")
    assert store.approve_project(pid)
    body = ProjectCalendarRequest(work_weekdays=days, holidays=[], week_starts_on=0)

    with pytest.raises(HTTPException) as refused:
        asyncio.run(set_calendar(pid, body, {"user_id": stranger_id, "role": "user"}))
    saved = asyncio.run(set_calendar(pid, body, {"user_id": owner_id, "role": "user"}))

    assert refused.value.status_code == 403
    assert saved["profile"]["working_week"]["work_weekdays"] == days
