"""The project's declared working week reaches every entry point that dates.

Each door that writes the cost-loaded workbook or cuts manpower periods takes
the week from the call, the staged programme or the project's profile, and
none assumes one:

- ``/v1/schedule/export`` (``schedule_export`` -> ``ScheduleExcelWriterBlock``)
- the planned ``cost_load`` step (``PlanExecutor._step_cost_load``) and the
  args ``build_schedule_plan`` gives it
- the chat's per-answer spreadsheet (``export_conversation_message``)
- the schedule offer payloads (``_export_descriptor``,
  ``_build_exports_from_audit``)
- the manpower histogram with no placed days and no week asks for the week
  (``_histogram_week_or_ask`` in ``ConstructionContainer.resource_histogram``).
- ``/v1/schedule/generate`` (``schedule_generate``) keeps the declared week
  and names an unreadable one.

Modules under test: app.routers.schedule, app.blocks.schedule_excel_writer,
app.core.plan_executor, app.core.predefined_reasoning, app.routers.exports,
app.agents.runtime, app.containers.construction.schedule.

Two activities, A (3 days) then B (5 days), from Sunday 3 January 2027: the
programme is 8 working days, so completion is the 8th day worked on the
declared week.
"""
from __future__ import annotations

import asyncio
import io
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests._dev_key import DEV_KEY

H = {"Authorization": "Bearer " + DEV_KEY}
START = "2027-01-03"  # a Sunday

# (declared week, holidays, completion date, first weekly row, row heading)
# The completion date is the last day worked: the 8th worked day from START.
WEEKS = [
    ([6, 0, 1, 2, 3], [], "2027-01-12", "1-5"),
    ([0, 1, 2, 3, 4], [], "2027-01-13", "1-5"),
    ([5, 6, 0, 1, 2, 3], [], "2027-01-11", "1-6"),
    ([6, 0, 1, 2, 3], ["2027-01-05"], "2027-01-13", "1-5"),
]

# cost-loaded shape (what /v1/schedule/export takes)
_LOADED = [
    {"id": "A", "wbs": "1.1", "name": "Excavate", "duration": 3,
     "predecessors": [], "manpower": 4},
    {"id": "B", "wbs": "1.2", "name": "Pour", "duration": 5,
     "predecessors": ["A"], "manpower": 6},
]

# generate_wbs shape (what the staged WBS and the cost_load step carry)
_WBS_ACTS = [
    {"id": "A", "name": "Excavate", "duration_days": 3, "predecessors": [],
     "wbs_phase": "Substructure", "resources": ["Civil"]},
    {"id": "B", "name": "Pour", "duration_days": 5, "predecessors": ["A"],
     "wbs_phase": "Substructure", "resources": ["Concrete"]},
]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _week(days, holidays):
    return {"work_weekdays": days, "holidays": holidays}


def _completion(wb) -> str:
    ms = wb["Milestones"]
    for row in ms.iter_rows(min_row=4, values_only=True):
        if row[0] == "PROJECT COMPLETION":
            return str(row[3])
    raise AssertionError("no PROJECT COMPLETION row")


def _first_period(wb) -> tuple[str, str]:
    cl = wb["Cost Loading"]
    return str(cl.cell(3, 1).value), str(cl.cell(4, 2).value)


def _assert_on_week(wb, finish, first_row):
    assert _completion(wb) == finish
    assert _first_period(wb) == ("Week", first_row)
    assert wb["Milestones"]["A2"].value is None


def _assert_asks_for_week(wb):
    assert "working week" in str(wb["Milestones"]["A2"].value)
    assert "working week" in str(wb["Cost Loading"]["A2"].value)
    assert _first_period(wb)[0] == "Working day"


# ── /v1/schedule/export ────────────────────────────────────────────────────

@pytest.mark.parametrize("days, holidays, finish, first_row", WEEKS)
def test_schedule_export_meta_week_dates_the_workbook(client, days, holidays, finish, first_row):
    r = client.post("/v1/schedule/export", headers=H, json={
        "activities": _LOADED,
        "meta": {"project": "P", "start_date": START,
                 "working_week": _week(days, holidays)}})
    assert r.status_code == 200, r.text
    _assert_on_week(openpyxl.load_workbook(r.json()["file_path"]), finish, first_row)


@pytest.mark.parametrize("days, holidays, finish, first_row", WEEKS)
def test_schedule_export_call_week_dates_the_workbook(client, days, holidays, finish, first_row):
    r = client.post("/v1/schedule/export", headers=H, json={
        "activities": _LOADED, "meta": {"project": "P", "start_date": START},
        "work_weekdays": days, "holidays": holidays})
    assert r.status_code == 200, r.text
    _assert_on_week(openpyxl.load_workbook(r.json()["file_path"]), finish, first_row)


@pytest.mark.parametrize("project_id, days, finish, first_row", [
    ("p-sun", [6, 0, 1, 2, 3], "2027-01-12", "1-5"),
    ("p-sat", [5, 6, 0, 1, 2, 3], "2027-01-11", "1-6"),
])
def test_schedule_export_reads_the_project_profile_week(
        client, monkeypatch, project_id, days, finish, first_row):
    from app.core import project_calendar
    weeks = {project_id: days}
    monkeypatch.setattr(project_calendar, "project_profile",
                        lambda pid: {"working_week": {"work_weekdays": weeks[pid]}})
    r = client.post("/v1/schedule/export", headers=H, json={
        "activities": _LOADED, "meta": {"project": "P", "start_date": START},
        "project_id": project_id})
    assert r.status_code == 200, r.text
    _assert_on_week(openpyxl.load_workbook(r.json()["file_path"]), finish, first_row)


@pytest.mark.parametrize("start", ["2027-01-03", "2027-02-07"])
def test_schedule_export_without_a_week_asks_for_it(client, start):
    r = client.post("/v1/schedule/export", headers=H, json={
        "activities": _LOADED, "meta": {"project": "P", "start_date": start}})
    assert r.status_code == 200, r.text
    _assert_asks_for_week(openpyxl.load_workbook(r.json()["file_path"]))


@pytest.mark.parametrize("bad", [[9], ["x"]])
def test_schedule_export_with_an_unreadable_week_names_it(client, bad):
    r = client.post("/v1/schedule/export", headers=H, json={
        "activities": _LOADED,
        "meta": {"project": "P", "start_date": START,
                 "working_week": {"work_weekdays": bad}}})
    assert r.status_code == 422
    assert "work_weekdays" in r.text or "weekday" in r.text


# ── /v1/schedule/generate ──────────────────────────────────────────────────

@pytest.mark.parametrize("days, holidays", [([6, 0, 1, 2, 3], ["2027-01-05"]),
                                            ([0, 1, 2, 3, 4], [])])
def test_schedule_generate_keeps_the_declared_week(client, monkeypatch, days, holidays):
    from tests import _wbs_fakes
    _wbs_fakes.install(monkeypatch, min_activities=30)
    r = client.post("/v1/schedule/generate", headers=H, json={
        "brief": "small office building", "target_count": 30, "project_type": "building",
        "start_date": START, "work_weekdays": days, "holidays": holidays})
    assert r.status_code == 200, r.text
    assert r.json()["working_week"] == _week(days, holidays)


@pytest.mark.parametrize("bad", [[9], [7]])
def test_schedule_generate_with_an_unreadable_week_names_it(client, monkeypatch, bad):
    from tests import _wbs_fakes
    _wbs_fakes.install(monkeypatch, min_activities=30)
    r = client.post("/v1/schedule/generate", headers=H, json={
        "brief": "small office building", "target_count": 30, "project_type": "building",
        "start_date": START, "work_weekdays": bad})
    assert r.status_code == 422
    assert f"work_weekdays {bad} are not weekdays" in r.json()["detail"]


# ── the planned cost_load step ─────────────────────────────────────────────

def _cost_load(args, wbs_week=None, data=None):
    from app.core.plan_executor import PlanExecutor
    from app.schemas.execution_plan import ExecutionPlan, PlanStep
    from app.schemas.project_session import ProjectSession

    s = ProjectSession.new("ww-cost-load")
    s.data["wbs"] = {"activities": [dict(a) for a in _WBS_ACTS],
                     "start_date": START, "working_week": wbs_week}
    s.data.update(data or {})
    res = asyncio.run(PlanExecutor().run(
        ExecutionPlan(steps=[PlanStep(type="cost_load", args=args)]), s))
    return res, s


@pytest.mark.parametrize("days, holidays, finish, first_row", WEEKS)
def test_cost_load_uses_the_week_the_wbs_was_dated_on(days, holidays, finish, first_row):
    res, s = _cost_load({"project_name": "P"}, wbs_week=_week(days, holidays))
    assert res.status == "success", res
    _assert_on_week(openpyxl.load_workbook(s.data["schedule_workbook_path"]), finish, first_row)


@pytest.mark.parametrize("days, holidays, finish, first_row", WEEKS)
def test_cost_load_step_week_wins(days, holidays, finish, first_row):
    # The staged WBS says Mon-Fri; the step's own declared week wins.
    res, s = _cost_load({"project_name": "P", "work_weekdays": days, "holidays": holidays},
                        wbs_week=_week([0, 1, 2, 3, 4], []))
    assert res.status == "success", res
    _assert_on_week(openpyxl.load_workbook(s.data["schedule_workbook_path"]), finish, first_row)


@pytest.mark.parametrize("project_id, days, finish, first_row", [
    ("p-sun", [6, 0, 1, 2, 3], "2027-01-12", "1-5"),
    ("p-sat", [5, 6, 0, 1, 2, 3], "2027-01-11", "1-6"),
])
def test_cost_load_reads_the_project_profile_week(monkeypatch, project_id, days, finish, first_row):
    from app.core import project_calendar
    monkeypatch.setattr(project_calendar, "project_profile",
                        lambda pid: {"working_week": {"work_weekdays": {project_id: days}[pid]}})
    res, s = _cost_load({"project_name": "P", "project_id": project_id})
    assert res.status == "success", res
    _assert_on_week(openpyxl.load_workbook(s.data["schedule_workbook_path"]), finish, first_row)


@pytest.mark.parametrize("start", ["2027-01-03", "2027-02-07"])
def test_cost_load_without_a_week_asks_for_it(start):
    res, s = _cost_load({"project_name": "P", "start_date": start})
    assert res.status == "success", res
    _assert_asks_for_week(openpyxl.load_workbook(s.data["schedule_workbook_path"]))


@pytest.mark.parametrize("wbs", [{}, {"activities": [], "start_date": START}])
def test_cost_load_without_staged_activities_fails_the_step(wbs):
    from app.core.plan_executor import PlanExecutor
    from app.schemas.execution_plan import ExecutionPlan, PlanStep
    from app.schemas.project_session import ProjectSession

    s = ProjectSession.new("ww-cost-load-empty")
    s.data["wbs"] = wbs
    res = asyncio.run(PlanExecutor().run(
        ExecutionPlan(steps=[PlanStep(type="cost_load",
                                      args={"work_weekdays": [6, 0, 1, 2, 3]})]), s))
    assert res.status == "error"
    assert "build_wbs" in res.step_results[0].error
    assert "schedule_workbook_path" not in s.data


@pytest.mark.parametrize("bad", [[9], ["x"]])
def test_cost_load_with_an_unreadable_week_fails_the_step(bad):
    res, _s = _cost_load({"project_name": "P", "work_weekdays": bad})
    assert res.status == "error"
    assert "weekday" in res.step_results[0].error


@pytest.mark.parametrize("days, holidays", [([6, 0, 1, 2, 3], ["2027-01-05"]),
                                            ([5, 6, 0, 1, 2, 3], [])])
def test_build_schedule_plan_passes_the_week_to_cost_load(days, holidays):
    from app.core.predefined_reasoning import build_schedule_plan
    plan = build_schedule_plan({"message": "schedule it", "project_id": "proj-9",
                                "params": {"brief": "two pours", "work_weekdays": days,
                                           "holidays": holidays}})
    cost_load = next(s for s in plan.steps if s.type == "cost_load")
    assert cost_load.args["work_weekdays"] == days
    assert cost_load.args["holidays"] == holidays
    assert cost_load.args["project_id"] == "proj-9"


# ── offers that carry the week to the export endpoints ─────────────────────

@pytest.mark.parametrize("days, holidays", [([6, 0, 1, 2, 3], ["2027-01-05"]),
                                            ([0, 1, 2, 3, 4], [])])
def test_export_descriptor_forwards_the_week(days, holidays):
    from app.core.predefined_reasoning import _export_descriptor
    desc = _export_descriptor({"project_id": "proj-9", "message": "schedule it",
                               "params": {"brief": "two pours", "start_date": START,
                                          "work_weekdays": days, "holidays": holidays}})
    assert desc["payload"]["work_weekdays"] == days
    assert desc["payload"]["holidays"] == holidays


@pytest.mark.parametrize("days, holidays", [([6, 0, 1, 2, 3], ["2027-01-05"]),
                                            ([5, 6, 0, 1, 2, 3], [])])
def test_schedule_offer_carries_the_week_the_programme_was_dated_on(days, holidays):
    from app.agents.runtime import _build_exports_from_audit
    call = {"name": "generate_wbs", "result": {
        "status": "success", "brief": "two pours", "target_count": 20,
        "activities_total": 2, "start_date": START,
        "working_week": _week(days, holidays)}}
    exports = _build_exports_from_audit({"project_id": "proj-9", "chunks": []}, "done", [call])
    assert exports, "no schedule offer"
    assert exports[0]["payload"]["work_weekdays"] == days
    assert exports[0]["payload"]["holidays"] == holidays


# ── the chat's per-answer spreadsheet ──────────────────────────────────────

def _staged_answer(client, tmp_path, monkeypatch, week, profile_week=None):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    from app.core import agent_memory
    from app.core.conversation_wbs import stage_conversation_wbs
    r = client.post("/v1/projects", json={"name": "WW Chat", "client": "ACME"}, headers=H)
    assert r.status_code == 201, r.text
    pid = r.json()["id"]
    if profile_week is not None:
        from app.routers import exports as exports_router
        real = exports_router._check_owner

        def with_profile(project_id, user_id):
            proj = dict(real(project_id, user_id))
            proj["profile"] = {"working_week": profile_week}
            return proj
        monkeypatch.setattr(exports_router, "_check_owner", with_profile)
    cid = f"ws-{pid}"
    agent_memory.get_or_create_conversation(cid, "project-assistant", pid)
    agent_memory.append_message(cid, "user", "Build the schedule")
    agent_memory.append_message(
        cid, "assistant",
        "Schedule built: 2 activities over 8 working days (2 on the critical path).")
    snap = stage_conversation_wbs(cid, {
        "status": "success", "brief": "Build the schedule", "actual_count": 2,
        "activities": [dict(a) for a in _WBS_ACTS], "start_date": START,
        "working_week": week, "summary": {"total_duration_days": 8}})
    assert snap is not None
    r = client.post(
        f"/v1/projects/{pid}/conversations/{cid}/export?format=xlsx&message_index=0",
        headers=H)
    assert r.status_code == 200, r.text
    return openpyxl.load_workbook(io.BytesIO(r.content))


@pytest.mark.parametrize("days, holidays, finish, first_row", WEEKS)
def test_chat_spreadsheet_keeps_the_staged_week(client, tmp_path, monkeypatch,
                                                days, holidays, finish, first_row):
    wb = _staged_answer(client, tmp_path, monkeypatch, _week(days, holidays))
    _assert_on_week(wb, finish, first_row)


@pytest.mark.parametrize("days, finish, first_row", [
    ([6, 0, 1, 2, 3], "2027-01-12", "1-5"),
    ([5, 6, 0, 1, 2, 3], "2027-01-11", "1-6"),
])
def test_chat_spreadsheet_reads_the_project_profile_week(client, tmp_path, monkeypatch,
                                                         days, finish, first_row):
    wb = _staged_answer(client, tmp_path, monkeypatch, None,
                        profile_week={"work_weekdays": days})
    _assert_on_week(wb, finish, first_row)


def test_chat_spreadsheet_without_a_week_asks_for_it(client, tmp_path, monkeypatch):
    _assert_asks_for_week(_staged_answer(client, tmp_path, monkeypatch, None))


# ── the manpower histogram with no placed days ─────────────────────────────

def _zero_duration_xer(src: Path, dst: Path) -> Path:
    """The fixture programme with every TASK's duration set to 0 hours."""
    out, in_task = [], False
    for line in src.read_text().splitlines():
        if line.startswith("%T"):
            in_task = line.split("\t")[1].strip() == "TASK"
        elif in_task and line.startswith("%F"):
            col = line.split("\t").index("target_drtn_hr_cnt")
        elif in_task and line.startswith("%R"):
            parts = line.split("\t")
            parts[col] = "0"
            line = "\t".join(parts)
        out.append(line)
    dst.write_text("\n".join(out) + "\n")
    return dst


@pytest.mark.parametrize("fixture", ["no_taskrsrc.xer", "resource_loaded.xer"])
@pytest.mark.parametrize("period_unit", ["week", "month"])
def test_histogram_with_no_durations_and_no_week_asks_for_the_week(tmp_path, fixture, period_unit):
    from app.containers.construction import ConstructionContainer
    path = _zero_duration_xer(Path("tests/fixtures") / fixture, tmp_path / fixture)
    out = asyncio.run(ConstructionContainer().resource_histogram(
        {}, {"schedule_file": str(path), "period_unit": period_unit}))
    assert out["status"] == "error", out
    assert "working week" in out["error"]


@pytest.mark.parametrize("fixture", ["no_taskrsrc.xer", "resource_loaded.xer"])
@pytest.mark.parametrize("days", [[6, 0, 1, 2, 3], [0, 1, 2, 3, 4]])
def test_histogram_with_no_durations_and_a_week_has_no_periods(tmp_path, fixture, days):
    from app.containers.construction import ConstructionContainer
    path = _zero_duration_xer(Path("tests/fixtures") / fixture, tmp_path / fixture)
    out = asyncio.run(ConstructionContainer().resource_histogram(
        {}, {"schedule_file": str(path), "work_weekdays": days}))
    assert out["status"] == "success", out
    assert out["periods"] == []
    assert out["work_weekdays"] == days


@pytest.mark.parametrize("days", [[6, 0, 1, 2, 3], [5, 6, 0, 1, 2, 3]])
def test_period_bounds_with_nothing_placed_and_a_week_is_empty(days):
    from app.lib.pm_computations import period_bounds
    from app.schemas.cpm import WorkCalendar
    assert period_bounds("week", 0, WorkCalendar(work_weekdays=days)) == []


# ── build_histogram_plan: the declared week reaches the histogram step ───────

@pytest.mark.parametrize("days, holidays", [([6, 0, 1, 2, 3], ["2027-01-05"]),
                                            ([0, 1, 2, 3, 4], [])])
def test_build_histogram_plan_passes_the_week_to_resource_histogram(days, holidays):
    from app.core.predefined_reasoning import build_histogram_plan
    plan = build_histogram_plan({"message": "manpower histogram please",
                                 "project_id": "proj-9",
                                 "params": {"brief": "two pours", "start_date": START,
                                            "work_weekdays": days, "holidays": holidays}})
    step = next(s for s in plan.steps if s.type == "resource_histogram")
    assert step.args["work_weekdays"] == days
    assert step.args["holidays"] == holidays
    assert step.args["project_start"] == START
    assert step.args["project_id"] == "proj-9"


# ── every date the workbook shows is a worked day; the finish is the last one ─

@pytest.mark.parametrize("days, holidays", [([6, 0, 1, 2, 3], ["2027-01-05"]),
                                            ([0, 1, 2, 3, 4], [])])
def test_every_workbook_date_is_a_worked_day_and_the_finish_the_last(client, days, holidays):
    from datetime import date
    from app.schemas.cpm import WorkCalendar
    cal = WorkCalendar(work_weekdays=days,
                       holidays=[date.fromisoformat(h) for h in holidays])
    r = client.post("/v1/schedule/export", headers=H, json={
        "activities": _LOADED,
        "meta": {"project": "P", "start_date": START, "working_week": _week(days, holidays)}})
    assert r.status_code == 200, r.text
    wb = openpyxl.load_workbook(r.json()["file_path"])
    found = []
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                v = cell.value
                if isinstance(v, str) and len(v) == 10:
                    try:
                        d = date.fromisoformat(v)
                    except ValueError:
                        continue
                    found.append((ws.title, cell.coordinate, d))
    assert found, "no date cells found"
    for sheet, coord, d in found:
        assert cal.is_working(d), \
            f"{sheet}!{coord} shows {d}, not a worked day of the declared week"
    ms = wb["Milestones"]
    headers = [c.value for c in ms[3]]
    day_col = headers.index("Finish (working day)")
    date_col = headers.index("Finish Date")
    start = date.fromisoformat(START)
    rows = [row for row in ms.iter_rows(min_row=4, values_only=True)
            if isinstance(row[day_col], int) and row[date_col]]
    assert rows
    for row in rows:
        last_worked = cal.nth_working_day(start, row[day_col] - 1)
        assert date.fromisoformat(row[date_col]) == last_worked, (
            f"{row[0]}: finish {row[date_col]} is not its last worked day "
            f"{last_worked}")
