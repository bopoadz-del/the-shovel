"""Smoke tests for the roadmap-named ``/v1/schedule`` router.

The router is a thin shim over existing schedule capabilities; these tests only
prove the endpoints are wired and return success envelopes.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests._dev_key import DEV_KEY
from tests import _wbs_fakes

H = {"Authorization": "Bearer " + DEV_KEY}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_schedule_cpm_endpoint(client):
    payload = {
        "activities": [
            {"id": "A", "duration": 3, "predecessors": []},
            {"id": "B", "duration": 5, "predecessors": [{"predecessor_id": "A"}]},
        ]
    }
    r = client.post("/v1/schedule/cpm", json=payload, headers=H)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["status"] == "success"
    assert data["project_duration"] == 8


@pytest.mark.parametrize("week, per_week", [([6, 0, 1, 2, 3], 5), ([5, 6, 0, 1, 2, 3], 6)])
def test_schedule_manpower_endpoint(client, week, per_week):
    payload = {
        "activities": [
            {
                "id": "A",
                "duration": 12,
                "predecessors": [],
                "resources": [{"trade": "labor", "count": 4}],
            }
        ],
        "work_weekdays": week,
    }
    r = client.post("/v1/schedule/manpower", json=payload, headers=H)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["status"] == "success"
    assert data["by_trade_totals"]["labor"] > 0
    # weeks are the project's declared week: 12 working days in weeks of per_week
    assert len(data["periods"]) == -(-12 // per_week)


@pytest.mark.parametrize("unit", ["week", "month"])
def test_schedule_manpower_endpoint_without_a_week_asks_for_it(client, unit):
    payload = {"activities": [{"id": "A", "duration": 5, "predecessors": [],
                               "resources": [{"trade": "labor", "count": 4}]}],
               "period_unit": unit}
    r = client.post("/v1/schedule/manpower", json=payload, headers=H)
    assert r.status_code == 422
    assert f"{unit}ly periods need the project's working week" in r.text


def test_schedule_fasttrack_endpoint(client):
    payload = {
        "activities": [
            {"id": "A", "duration": 10, "predecessors": []},
            {"id": "B", "duration": 8, "predecessors": [{"predecessor_id": "A"}]},
        ],
        "reductions": {"A": 3},
        "total_delay_days": 10,
    }
    r = client.post("/v1/schedule/fasttrack", json=payload, headers=H)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["status"] == "success"
    assert data["days_saved"] >= 0
    assert data["scenarios"]


def test_schedule_generate_endpoint(client, monkeypatch):
    _wbs_fakes.install(monkeypatch, min_activities=30)
    payload = {"brief": "small office building", "target_count": 30, "project_type": "building"}
    r = client.post("/v1/schedule/generate", json=payload, headers=H)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["status"] == "success"
    assert data["actual_count"] >= 30


@pytest.mark.parametrize("path, handler", [("/v1/schedule/manpower", "schedule_manpower"),
                                           ("/v1/schedule/fasttrack", "schedule_fasttrack"),
                                           ("/v1/schedule/generate", "schedule_generate"),
                                           ("/v1/schedule/cpm", "schedule_cpm"),
                                           ("/v1/schedule/export", "schedule_export")])
def test_each_schedule_route_is_served_by_its_handler(path, handler):
    # The generate, CPM, manpower and export routes carry the project's working
    # week; the tests in this file and in test_working_week_every_entry_point
    # drive them and their refusals, so a mutant of a handler is seen here.
    from app.routers import schedule
    served = [r.endpoint for r in app.routes
              if getattr(r, "path", None) == path and "POST" in getattr(r, "methods", ())]
    assert served and served[0] is getattr(schedule, handler)


_TWO = [{"id": "A", "duration": 3, "predecessors": []},
        {"id": "B", "duration": 5, "predecessors": [{"predecessor_id": "A"}]}]


@pytest.mark.parametrize("week, finish", [([6, 0, 1, 2, 3], "2027-01-13"),
                                          ([5, 6, 0, 1, 2, 3], "2027-01-12")])
def test_schedule_cpm_endpoint_dates_on_the_declared_week(client, week, finish):
    # Start Sunday 3 January 2027; 8 working days on each declared week.
    payload = {"activities": _TWO, "project_start": "2027-01-03", "work_weekdays": week}
    r = client.post("/v1/schedule/cpm", json=payload, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["project_finish"] == finish


@pytest.mark.parametrize("project_id, finish", [("p-sun", "2027-01-13"), ("p-sat", "2027-01-12")])
def test_schedule_cpm_endpoint_reads_the_project_week(client, monkeypatch, project_id, finish):
    from app.core import project_calendar
    weeks = {"p-sun": [6, 0, 1, 2, 3], "p-sat": [5, 6, 0, 1, 2, 3]}
    monkeypatch.setattr(project_calendar, "project_profile",
                        lambda pid: {"working_week": {"work_weekdays": weeks[pid]}})
    payload = {"activities": _TWO, "project_start": "2027-01-03", "project_id": project_id}
    r = client.post("/v1/schedule/cpm", json=payload, headers=H)
    assert r.status_code == 200, r.text
    assert r.json()["project_finish"] == finish


@pytest.mark.parametrize("start", ["2027-01-03", "2027-02-07"])
def test_schedule_cpm_endpoint_with_a_start_and_no_week_asks_for_it(client, start):
    r = client.post("/v1/schedule/cpm", json={"activities": _TWO, "project_start": start},
                    headers=H)
    assert r.status_code == 422
    assert "working week" in r.text


@pytest.mark.parametrize("week, finish", [([6, 0, 1, 2, 3], "2027-06-20"),
                                          ([5, 6, 0, 1, 2, 3], "2027-05-23")])
def test_schedule_generate_endpoint_dates_on_the_declared_week(client, monkeypatch, week, finish):
    # The fake brief gives a 120-working-day chain from Sunday 3 January 2027:
    # 24 five-day weeks end 20 June, 20 six-day weeks end 23 May.
    from datetime import date
    _wbs_fakes.install(monkeypatch, min_activities=30)
    payload = {"brief": "small office building", "target_count": 30,
               "project_type": "building", "start_date": "2027-01-03",
               "work_weekdays": week}
    r = client.post("/v1/schedule/generate", json=payload, headers=H)
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["summary"]["total_duration_days"] == 120
    assert data["summary"]["project_finish"] == finish
    assert data["summary"]["work_weekdays"] == week
    starts = [date.fromisoformat(a["early_start_date"]) for a in data["activities"]]
    assert starts and all(d.weekday() in week for d in starts)
