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
                                           ("/v1/schedule/fasttrack", "schedule_fasttrack")])
def test_each_schedule_route_is_served_by_its_handler(path, handler):
    # The manpower route carries the project's working week; the tests above
    # drive it and its refusal, so a mutant of the handler is seen here.
    from app.routers import schedule
    served = [r.endpoint for r in app.routes
              if getattr(r, "path", None) == path and "POST" in getattr(r, "methods", ())]
    assert served and served[0] is getattr(schedule, handler)
