"""Schedules follow the project's own declared working week.

A project's working week (which weekdays are worked, Monday=0, and its
holidays) is project data. Nothing assumes Monday to Friday, or any week, on
the project's behalf: dates and weekly periods come only on the declared week,
and without one the answer says so and asks for it. Day-index CPM (durations,
float and the critical path in working days) needs no calendar.
"""
from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from app.core.project_calendar import (
    MISSING_WORKING_WEEK,
    WorkingWeekError,
    calendar_for_call,
    declared_work_calendar,
    needs_working_week,
)
from app.lib.pm_computations import (
    compute_cpm,
    peak_crew,
    period_bounds,
    resource_histogram,
)
from app.schemas.cpm import (
    Activity,
    CPMInput,
    Dependency,
    ResourceAssignment,
    WorkCalendar,
)

SUN_THU = [6, 0, 1, 2, 3]
SAT_THU = [5, 6, 0, 1, 2, 3]
START = date(2027, 1, 3)  # a Sunday

# (week, holidays, the finish of a 10-working-day activity from START, days per week)
# The finish is the engine's early-finish date: offset 10 on the working calendar.
WEEKS = [
    pytest.param(SUN_THU, [], date(2027, 1, 17), 5, id="sun-thu"),
    pytest.param(SAT_THU, [], date(2027, 1, 14), 6, id="sat-thu"),
    # Tuesday 5 January a holiday: the Sunday to Thursday week loses a day
    pytest.param(SUN_THU, [date(2027, 1, 5)], date(2027, 1, 18), 5, id="sun-thu-holiday"),
]


def _act(id_, dur, preds=(), crew=0):
    return Activity(id=id_, duration=dur,
                    predecessors=[Dependency(predecessor_id=p) for p in preds],
                    resources=[ResourceAssignment(trade="General", count=crew)] if crew else [])


# ── the calendar has no default week ────────────────────────────────────────

def test_a_calendar_has_no_default_week():
    with pytest.raises(ValidationError):
        WorkCalendar()


@pytest.mark.parametrize("days, words", [
    ([7], "are not weekdays"),
    ([0, 0, 1], "name a weekday twice"),
    ([], "at least 1"),
])
def test_a_week_that_is_not_a_week_is_refused(days, words):
    # WorkCalendar._weekdays_in_a_week refuses a day outside Monday=0..Sunday=6
    # and a day named twice; an empty week fails the field's own minimum.
    with pytest.raises(ValidationError, match=words):
        WorkCalendar(work_weekdays=days)


@pytest.mark.parametrize("week, holidays, finish, per_week", WEEKS)
def test_working_dates_follow_the_declared_week(week, holidays, finish, per_week):
    cal = WorkCalendar(work_weekdays=week, holidays=holidays)
    assert cal.days_per_week == per_week
    assert cal.nth_working_day(START, 10) == finish
    dates = cal.working_dates(START, 12)
    assert all(d.weekday() in week and d not in holidays for d in dates)
    assert date(2027, 1, 8) not in dates  # Friday is never worked on either week


# ── CPM: dates on the declared week, working days without one ───────────────

@pytest.mark.parametrize("week, holidays, finish, per_week", WEEKS)
def test_cpm_dates_follow_the_declared_week(week, holidays, finish, per_week):
    cal = WorkCalendar(work_weekdays=week, holidays=holidays)
    out = compute_cpm(CPMInput(project_start=START, calendar=cal,
                               activities=[_act("A", 4), _act("B", 6, ["A"])]))
    assert out.project_duration == 10
    assert out.project_finish == finish
    b = next(r for r in out.results if r.id == "B")
    assert b.early_start == cal.nth_working_day(START, 4)


@pytest.mark.parametrize("first, second", [(4, 6), (3, 2)])
def test_cpm_without_a_week_keeps_working_days(first, second):
    out = compute_cpm(CPMInput(activities=[_act("A", first), _act("B", second, ["A"])]))
    assert out.project_duration == first + second
    assert out.critical_path == ["A", "B"]
    assert out.project_finish is None


def test_cpm_with_a_start_and_no_week_refuses_naming_the_week():
    with pytest.raises(ValueError) as caught:
        compute_cpm(CPMInput(project_start=START, activities=[_act("A", 4)]))
    assert "calendar dates from the project start need" in str(caught.value)
    assert MISSING_WORKING_WEEK in str(caught.value)


# ── the one reader: explicit arguments win over the profile ─────────────────

@pytest.mark.parametrize("explicit, profiled", [(SUN_THU, SAT_THU), (SAT_THU, SUN_THU)])
def test_explicit_week_wins_over_the_profile(explicit, profiled):
    profile = {"working_week": {"work_weekdays": profiled}}
    cal = declared_work_calendar({"work_weekdays": explicit}, profile)
    assert cal.work_weekdays == explicit


@pytest.mark.parametrize("declared, holidays", [
    ({"work_weekdays": "5, 6, 0, 1, 2, 3", "holidays": "2027-01-05"}, [date(2027, 1, 5)]),
    ({"work_weekdays": SAT_THU, "holidays": ["2027-01-05", "2027-01-06"]},
     [date(2027, 1, 5), date(2027, 1, 6)]),
])
def test_the_profile_week_is_read_when_the_call_names_none(declared, holidays):
    cal = declared_work_calendar({}, {"working_week": declared})
    assert cal.work_weekdays == SAT_THU
    assert cal.holidays == holidays


def test_no_week_declared_is_none():
    assert declared_work_calendar({}, {}) is None
    assert calendar_for_call({"period_unit": "week"}) is None


@pytest.mark.parametrize("declared, words", [
    ({"work_weekdays": ["Sunday"]}, "are not weekday numbers"),
    ({"work_weekdays": [9]}, "are not weekdays"),
    ({"work_weekdays": [6, 0], "holidays": ["5 Jan"]}, "are not dates"),
])
def test_a_bad_declaration_is_refused_with_its_reason(declared, words):
    with pytest.raises(WorkingWeekError, match=words):
        declared_work_calendar(declared)


@pytest.mark.parametrize("project_id, week", [("p1", SUN_THU), ("p2", None)])
def test_the_project_profile_supplies_the_week(monkeypatch, project_id, week):
    from app.core import project_calendar

    monkeypatch.setattr(project_calendar, "project_profile",
                        lambda pid: {"working_week": {"work_weekdays": SUN_THU}} if pid == "p1" else None)
    cal = calendar_for_call({"period_unit": "week"}, {"project_id": project_id})
    assert (cal.work_weekdays if cal else None) == week


def test_an_unreadable_profile_is_named_not_taken_as_no_week(monkeypatch):
    from app.core import projects

    def broken(*_a, **_k):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(projects, "get_project", broken)
    with pytest.raises(WorkingWeekError, match="could not be read from its profile"):
        calendar_for_call({"project_id": "p1"})


# ── the histogram: a week is the declared week's length ─────────────────────

@pytest.mark.parametrize("week, holidays, finish, per_week", WEEKS)
def test_histogram_week_is_the_declared_week(week, holidays, finish, per_week):
    cal = WorkCalendar(work_weekdays=week, holidays=holidays)
    acts = [_act("A", 12, crew=3)]
    out = compute_cpm(CPMInput(activities=acts))
    hist = resource_histogram(out.results, acts, period_unit="week", calendar=cal)
    # 12 working days: two full weeks of `per_week` days and the rest
    assert len(hist.periods) == -(-12 // per_week)
    assert period_bounds("week", 12, cal)[0] == (0, per_week)


@pytest.mark.parametrize("start, first_month_days", [
    (date(2026, 12, 27), 5),  # Sun 27 .. Thu 31 December: five Sun-Thu working days
    (date(2027, 1, 28), 2),   # Thu 28, Sun 31 January: two (Fri 29, Sat 30 are not worked)
])
def test_histogram_month_is_a_calendar_month_from_the_start(start, first_month_days):
    cal = WorkCalendar(work_weekdays=SUN_THU)
    bounds = period_bounds("month", 10, cal, start)
    assert bounds == [(0, first_month_days), (first_month_days, 10)]


def test_histogram_without_a_week_refuses_naming_it():
    acts = [_act("A", 12, crew=3)]
    out = compute_cpm(CPMInput(activities=acts))
    with pytest.raises(ValueError) as caught:
        resource_histogram(out.results, acts, period_unit="week")
    assert "weekly periods need" in str(caught.value)
    assert MISSING_WORKING_WEEK in str(caught.value)


def test_monthly_histogram_without_a_start_asks_for_it():
    acts = [_act("A", 12, crew=3)]
    out = compute_cpm(CPMInput(activities=acts))
    with pytest.raises(ValueError, match="monthly periods need the project start date"):
        resource_histogram(out.results, acts, period_unit="month",
                           calendar=WorkCalendar(work_weekdays=SUN_THU))


# ── the tracker workbook: rows are the declared week ────────────────────────

def _workbook(working_week=None, start_date="2027-01-03"):
    from app.lib.pm_excel import generate_cost_loaded_schedule

    meta = {"project": "Test", "start_date": start_date}
    if working_week is not None:
        meta["working_week"] = working_week
    acts = [{"id": "A", "name": "Dig", "wbs": "1", "duration": 4, "manpower": 2},
            {"id": "B", "name": "Pour", "wbs": "1", "duration": 8, "manpower": 3,
             "predecessors": "A"}]
    return generate_cost_loaded_schedule(meta, acts)


@pytest.mark.parametrize("week, holidays, finish, per_week", WEEKS)
def test_tracker_rows_are_the_declared_week(week, holidays, finish, per_week):
    wb = _workbook({"work_weekdays": week, "holidays": [h.isoformat() for h in holidays]})
    cl = wb["Cost Loading"]
    assert cl.cell(3, 1).value == "Week"
    assert cl.cell(4, 2).value == f"1-{per_week}"
    mp = wb["Manpower Histogram"]
    rows = list(mp.iter_rows(values_only=True))
    head = next(i for i, row in enumerate(rows) if row[:3] == ("Week", "Working days", "Manpower"))
    # 12 working days in weeks of the declared length, the first one full
    assert rows[head + 1][1] == f"1-{per_week}"
    weeks = [row for row in rows[head + 1:] if isinstance(row[0], int)]
    assert len(weeks) == -(-12 // per_week)
    ms = wb["Milestones"]
    headers = [c.value for c in ms[3]]
    assert "Finish Date" in headers
    completion = next(row for row in ms.iter_rows(min_row=4, values_only=True)
                      if row[0] == "PROJECT COMPLETION")
    cal = WorkCalendar(work_weekdays=week, holidays=holidays)
    # the finish date is the last day worked: the 12th worked day from START
    assert completion[headers.index("Finish Date")] == cal.nth_working_day(START, 11).isoformat()


@pytest.mark.parametrize("start_date, asks_for_dates", [("2027-01-03", True), (None, False)])
def test_tracker_without_a_week_has_no_week_and_no_dates(start_date, asks_for_dates):
    wb = _workbook(start_date=start_date)
    cl = wb["Cost Loading"]
    assert cl.cell(3, 1).value == "Working day"
    assert MISSING_WORKING_WEEK in str(cl["A2"].value)
    ms = wb["Milestones"]
    assert "Finish Date" not in [c.value for c in ms[3]]
    assert ("Milestone dates need" in str(ms["A2"].value)) is asks_for_dates
    assert not any("Week" == c.value for c in cl[3])


# ── the doors: blocks and the container read the declared week ──────────────

_NET = [{"id": "A", "duration": 4}, {"id": "B", "duration": 6,
                                      "predecessors": [{"predecessor_id": "A"}]}]


@pytest.mark.parametrize("week, holidays, finish, per_week", WEEKS)
@pytest.mark.asyncio
async def test_cpm_engine_dates_on_the_declared_week(week, holidays, finish, per_week):
    from app.blocks.cpm_engine import CPMEngineBlock

    out = await CPMEngineBlock().process(
        {"activities": _NET, "project_start": START.isoformat()},
        {"work_weekdays": week, "holidays": [h.isoformat() for h in holidays]})
    assert out["status"] == "success", out
    assert out["project_finish"] == finish.isoformat()


@pytest.mark.parametrize("net, duration", [(_NET, 10), (_NET[:1], 4)])
@pytest.mark.asyncio
async def test_cpm_engine_without_a_week_keeps_days_and_refuses_dates(net, duration):
    from app.blocks.cpm_engine import CPMEngineBlock

    days = await CPMEngineBlock().process({"activities": net}, {})
    assert days["status"] == "success" and days["project_duration"] == duration
    dated = await CPMEngineBlock().process({"activities": net, "project_start": START.isoformat()}, {})
    assert dated["status"] == "error"
    # the CPM kernel's own refusal: it names the week and assumes none
    assert "need the project's working week" in dated["error"]
    assert "no working week is assumed" in dated["error"]


@pytest.mark.parametrize("week, per_week", [(SUN_THU, 5), (SAT_THU, 6)])
@pytest.mark.asyncio
async def test_container_histogram_weeks_are_the_declared_week(week, per_week):
    from app.containers.construction import ConstructionContainer

    rows = [{"id": "Q1", "name": "pour", "duration_days": 12}]
    out = await ConstructionContainer().resource_histogram(
        {"activities": rows}, {"work_weekdays": week})
    assert out["status"] == "success", out
    assert out["period_count"] == -(-12 // per_week)
    assert out["work_weekdays"] == week


@pytest.mark.parametrize("unit", ["week", "month"])
@pytest.mark.asyncio
async def test_container_histogram_without_a_week_asks_for_it(unit):
    from app.containers.construction import ConstructionContainer

    out = await ConstructionContainer().resource_histogram(
        {"activities": [{"id": "Q1", "name": "pour", "duration_days": 12}]}, {"period_unit": unit})
    assert out["status"] == "error"
    assert f"{unit}ly periods need {MISSING_WORKING_WEEK}" in out["error"]


@pytest.mark.parametrize("unit", ["week", "month"])
@pytest.mark.asyncio
async def test_manpower_planner_without_a_week_asks_for_it(unit):
    from app.blocks.manpower_planner import ManpowerPlannerBlock

    out = await ManpowerPlannerBlock().process(
        {"activities": [{"id": "A", "name": "dig", "duration": 12, "manpower": 4}],
         "period_unit": unit}, {})
    assert out["status"] == "error"
    assert f"{unit}ly periods need {MISSING_WORKING_WEEK}" in out["error"]


def test_the_tools_take_the_projects_week():
    from app.agents.core import tool_registry

    for name in ("generate_wbs", "resource_histogram"):
        params = tool_registry.get(name).params
        assert {"work_weekdays", "holidays"} <= set(params)


# ── the refusal words, the day peak and the planning tool ──────────────────

@pytest.mark.parametrize("what", ["calendar dates", "weekly periods"])
def test_needs_working_week_names_what_needs_it(what):
    assert needs_working_week(what) == f"{what} need {MISSING_WORKING_WEEK}."


@pytest.mark.parametrize("crews, peak", [((3, 4), 7.0), ((5, 0), 5.0)])
def test_peak_crew_is_the_busiest_day_and_needs_no_week(crews, peak):
    # A and B both start on day 0, so the busiest day carries both crews.
    acts = [_act("A", 4, crew=crews[0]), _act("B", 6, crew=crews[1])]
    out = compute_cpm(CPMInput(activities=acts))
    assert peak_crew(out.results, acts) == peak


@pytest.mark.parametrize("blocks", [["calculator"], []])
def test_the_histogram_tool_needs_the_construction_container(blocks):
    import asyncio
    from types import SimpleNamespace

    from app.agents.core.tool_registry import ToolCall
    from app.agents.hats.planning.tools import handle_resource_histogram
    call = ToolCall(agent=SimpleNamespace(allowed_blocks=blocks),
                    name="resource_histogram", args={"work_weekdays": SUN_THU})
    out = asyncio.run(handle_resource_histogram(call))
    assert out["ok"] is False
    assert "construction container not in agent's allowed_blocks" in out["result"]["error"]


@pytest.mark.parametrize("week, holidays", [(SUN_THU, ["2027-01-05"]), (SAT_THU, [])])
def test_the_histogram_tool_hands_the_week_to_the_container(monkeypatch, tmp_path, week, holidays):
    import asyncio
    from types import SimpleNamespace

    import app.dependencies as deps
    from app.agents.core.tool_registry import ToolCall
    from app.agents.hats.planning.tools import handle_resource_histogram

    seen = {}

    class _Container:
        async def resource_histogram(self, params, data):
            seen.update(data)
            return {"status": "success", "periods": []}

    monkeypatch.setattr(deps, "get_block_instance", lambda name: _Container())
    xer = tmp_path / "plan.xer"
    xer.write_text("ERMHDR", encoding="utf-8")
    call = ToolCall(agent=SimpleNamespace(allowed_blocks=["construction"]),
                    name="resource_histogram", project_id="p-week",
                    args={"schedule_file": str(xer), "work_weekdays": week,
                          "holidays": holidays, "start_date": "2027-01-03"})
    out = asyncio.run(handle_resource_histogram(call))
    assert out["ok"] is True
    assert seen["work_weekdays"] == week
    assert seen["holidays"] == holidays
    assert seen["start_date"] == "2027-01-03"
    assert seen["project_id"] == "p-week"


# ── edges the week work passes through ─────────────────────────────────────

@pytest.mark.parametrize("n", [-1, -5])
def test_nth_working_day_refuses_a_negative_offset(n):
    with pytest.raises(ValueError, match="n must be >= 0"):
        WorkCalendar(work_weekdays=SUN_THU).nth_working_day(START, n)


@pytest.mark.parametrize("first", [None, ["not", "a", "mapping"]])
def test_calendar_for_call_skips_a_source_that_is_not_a_mapping(first):
    cal = calendar_for_call(first, {"work_weekdays": SAT_THU})
    assert cal.work_weekdays == SAT_THU


@pytest.mark.parametrize("project_id", [None, ""])
def test_no_project_means_no_profile_to_read(monkeypatch, project_id):
    from app.core import projects
    from app.core.project_calendar import project_profile

    monkeypatch.setattr(projects, "get_project", lambda *a, **k: {
        "profile": {"working_week": {"work_weekdays": SUN_THU}}})
    assert project_profile(project_id) is None


@pytest.mark.parametrize("wbs", [None, "a WBS as text"])
def test_a_snapshot_needs_a_wbs_mapping(wbs):
    from app.core.conversation_wbs import snapshot_from_wbs
    assert snapshot_from_wbs(wbs) is None


@pytest.mark.parametrize("week", [SUN_THU, SAT_THU])
def test_a_crew_of_nobody_puts_nobody_on_site(week):
    acts = [_act("A", 4), _act("B", 6, preds=["A"])]
    out = compute_cpm(CPMInput(activities=acts))
    hist = resource_histogram(out.results, acts, period_unit="week",
                              calendar=WorkCalendar(work_weekdays=week))
    assert hist.peak_total == 0.0
    assert hist.peak_period == ""


@pytest.mark.parametrize("missing", ["B", "C"])
def test_histogram_refuses_an_activity_with_no_cpm_result(missing):
    acts = [_act("A", 4, crew=2)]
    out = compute_cpm(CPMInput(activities=acts))
    with pytest.raises(ValueError, match=f"Activity '{missing}' has no CPM result"):
        resource_histogram(out.results, [*acts, _act(missing, 3, crew=1)],
                           period_unit="week", calendar=WorkCalendar(work_weekdays=SUN_THU))


@pytest.mark.parametrize("week, per_week", [(SUN_THU, 5), (SAT_THU, 6)])
def test_taskrsrc_with_no_matching_task_still_spans_the_network(week, per_week):
    # TASKRSRC rows naming no scheduled task: the periods still cover the
    # network's own span, cut into the declared week.
    from app.lib.pm_computations import histogram_from_taskrsrc
    acts = [_act("A", 12, crew=1)]
    out = compute_cpm(CPMInput(activities=acts))
    hist = histogram_from_taskrsrc(
        [{"task_code": "ZZ", "target_qty": 8.0, "rsrc_name": "Labour"}],
        period_unit="week", results=out.results, activities=acts,
        calendar=WorkCalendar(work_weekdays=week))
    assert len(hist.periods) == -(-12 // per_week)


@pytest.mark.parametrize("start, months", [("2027-01-03", 1), ("2026-12-27", 2)])
@pytest.mark.asyncio
async def test_container_month_histogram_reads_the_start_date(start, months):
    from app.containers.construction import ConstructionContainer
    from app.containers.construction.schedule import _histogram_calendar

    (cal, first), refusal = _histogram_calendar({}, {"work_weekdays": SUN_THU, "start_date": start})
    assert refusal is None and cal.work_weekdays == SUN_THU
    assert first == date.fromisoformat(start)

    out = await ConstructionContainer().resource_histogram(
        {"activities": [{"id": "Q1", "name": "pour", "duration_days": 12}]},
        {"period_unit": "month", "work_weekdays": SUN_THU, "start_date": start})
    assert out["status"] == "success", out
    assert out["period_count"] == months


@pytest.mark.parametrize("unit", ["week", "month"])
@pytest.mark.asyncio
async def test_container_histogram_refuses_a_start_that_is_not_a_date(unit):
    from app.containers.construction import ConstructionContainer

    out = await ConstructionContainer().resource_histogram(
        {"activities": [{"id": "Q1", "name": "pour", "duration_days": 12}]},
        {"period_unit": unit, "work_weekdays": SUN_THU, "start_date": "next spring"})
    assert out["status"] == "error"
    assert "is not a date" in out["error"]


@pytest.mark.parametrize("project_id", ["p-one", "p-two"])
def test_histogram_predispatch_switched_off_runs_nothing(monkeypatch, project_id):
    import asyncio
    from types import SimpleNamespace

    import app.dependencies as deps
    from app.agents import runtime

    called = []

    class _Container:
        async def resource_histogram(self, params, data):
            called.append(data)
            return {"status": "success", "periods": []}

    monkeypatch.setenv("AGENT_HISTOGRAM_PREDISPATCH", "0")
    monkeypatch.setattr(deps, "get_block_instance", lambda name: _Container())
    monkeypatch.setattr(runtime, "_message_wants_resource_histogram", lambda msg: True)
    monkeypatch.setattr(runtime, "_resolve_histogram_schedule_file",
                        lambda pid, msg: ("/tmp/plan.xer", "plan.xer"))
    out = asyncio.run(runtime._predispatch_resource_histogram(
        SimpleNamespace(allowed_blocks=["construction"]),
        [{"role": "user", "content": "manpower histogram please"}], project_id))
    assert out is None
    assert called == []


# ── generate_wbs: the programme's dates sit on the declared week ───────────

def _structured(monkeypatch):
    from app.core import llm_client

    async def fake(system, user, **kwargs):
        return {"activities": [
            {"name": "Excavate", "source_span": "excavate", "duration_days": 4, "predecessors": []},
            {"name": "Pour", "source_span": "pour", "duration_days": 6, "predecessors": ["Excavate"]},
        ]}
    monkeypatch.setattr(llm_client, "complete_json", fake)


@pytest.mark.parametrize("week, holidays, finish, per_week", WEEKS)
@pytest.mark.asyncio
async def test_generate_wbs_dates_follow_the_declared_week(monkeypatch, week, holidays, finish, per_week):
    from app.containers.construction import ConstructionContainer

    _structured(monkeypatch)
    out = await ConstructionContainer().generate_wbs(
        {"brief": "The job: excavate then pour."},
        {"target_count": 40, "start_date": START.isoformat(), "work_weekdays": week,
         "holidays": [h.isoformat() for h in holidays]})
    assert out["status"] == "success", out
    assert out["summary"]["total_duration_days"] == 10
    assert out["summary"]["project_finish"] == finish.isoformat()
    assert out["summary"]["work_weekdays"] == week
    assert out["working_week"]["work_weekdays"] == week
    assert "dates_not_given" not in out["summary"]


@pytest.mark.parametrize("start", ["2027-01-03", "2027-02-07"])
@pytest.mark.asyncio
async def test_generate_wbs_with_a_start_and_no_week_stays_in_working_days(monkeypatch, start):
    from app.containers.construction import ConstructionContainer

    _structured(monkeypatch)
    out = await ConstructionContainer().generate_wbs(
        {"brief": "The job: excavate then pour."},
        {"target_count": 40, "start_date": start})
    assert out["status"] == "success", out
    assert out["summary"]["total_duration_days"] == 10
    assert "project_finish" not in out["summary"]
    assert out["working_week"] is None
    assert out["summary"]["dates_not_given"] == f"Calendar dates need {MISSING_WORKING_WEEK}."
    assert not any("early_finish_date" in a for a in out["activities"])


@pytest.mark.parametrize("week, words", [([9], "are not weekdays"), (["Friday"], "are not weekday numbers")])
@pytest.mark.asyncio
async def test_generate_wbs_refuses_a_week_that_is_not_one(monkeypatch, week, words):
    from app.containers.construction import ConstructionContainer

    _structured(monkeypatch)
    out = await ConstructionContainer().generate_wbs(
        {"brief": "The job: excavate then pour."},
        {"target_count": 40, "start_date": START.isoformat(), "work_weekdays": week})
    assert out["status"] == "error"
    assert words in out["error"]
    assert out["needs_input"] == ["work_weekdays"]


@pytest.mark.parametrize("profile, week", [
    ({"working_week": {"work_weekdays": SUN_THU}}, SUN_THU),
    ({"working_week": {"work_weekdays": SAT_THU, "holidays": ["2027-01-05"]}}, SAT_THU),
])
def test_the_profile_on_record_is_read_for_the_project(monkeypatch, profile, week):
    from app.core import projects
    from app.core.project_calendar import project_profile

    seen = []

    def record(project_id, **kwargs):
        seen.append(project_id)
        return {"id": project_id, "profile": profile}

    monkeypatch.setattr(projects, "get_project", record)
    assert project_profile("p-week") == profile
    assert seen == ["p-week"]
    assert calendar_for_call({}, {"project_id": "p-week"}).work_weekdays == week


@pytest.mark.parametrize("profile", ["not a mapping", None])
def test_a_profile_that_is_not_a_mapping_declares_no_week(monkeypatch, profile):
    from app.core import projects
    from app.core.project_calendar import project_profile

    monkeypatch.setattr(projects, "get_project", lambda *a, **k: {"profile": profile})
    assert project_profile("p-week") is None
    assert calendar_for_call({}, {"project_id": "p-week"}) is None


# ── a week of the wrong SHAPE is refused plainly, at every door ─────────────
# "5" meaning "5 days a week" is the most likely mis-declaration; a number, a
# float, a bool or a dict is not a list of weekday numbers, and the refusal
# names the expected form instead of escaping as a raw TypeError or a 500.

@pytest.mark.parametrize("bad", [5, 5.0, True, {"days": [0, 1, 2]}])
def test_a_work_weekdays_value_that_is_not_a_list_is_refused(bad):
    with pytest.raises(WorkingWeekError) as caught:
        declared_work_calendar({"work_weekdays": bad})
    assert "work_weekdays" in str(caught.value) and "list" in str(caught.value)


@pytest.mark.parametrize("bad", [5, 5.0, True, {"2027-01-05": "x"}])
def test_a_holidays_value_that_is_not_a_list_is_refused(bad):
    with pytest.raises(WorkingWeekError) as caught:
        declared_work_calendar({"work_weekdays": SUN_THU, "holidays": bad})
    assert "holidays" in str(caught.value) and "list" in str(caught.value)


@pytest.mark.parametrize("bad", [5, True])
@pytest.mark.asyncio
async def test_generate_wbs_refuses_a_week_of_the_wrong_shape(monkeypatch, bad):
    from app.containers.construction import ConstructionContainer

    _structured(monkeypatch)
    out = await ConstructionContainer().generate_wbs(
        {"brief": "The job: excavate then pour."},
        {"target_count": 40, "start_date": START.isoformat(), "work_weekdays": bad})
    assert out["status"] == "error"
    assert "work_weekdays" in out["error"] and "list" in out["error"]
    assert out["needs_input"] == ["work_weekdays"]


@pytest.mark.parametrize("bad", [5, {"days": [0, 1, 2]}])
@pytest.mark.asyncio
async def test_resource_histogram_refuses_a_week_of_the_wrong_shape(bad):
    from app.containers.construction import ConstructionContainer

    out = await ConstructionContainer().resource_histogram(
        {"activities": [{"id": "Q1", "name": "pour", "duration_days": 12}]},
        {"period_unit": "week", "work_weekdays": bad, "start_date": START.isoformat()})
    assert out["status"] == "error"
    assert "work_weekdays" in out["error"] and "list" in out["error"]
