"""The planning faults of the "Points to check" lists, each on two sets of figures.

Schedule files read into figures (critical marks, spans, floats, milestones),
delay analysis, programmes built from a bill or from rows, the workbooks and
the planning calculators. All figures are invented.
"""
from __future__ import annotations

from datetime import date, timedelta

import asyncio

import pytest

from app.agents.hats.commercial.formulas.labour_material_reconciliation import labour_productivity_report_line
from app.agents.hats.planning.formulas import productivity_benchmarks as pb
from app.agents.hats.planning.formulas.construction_formulas import supervision_ratio
from app.agents.hats.planning.formulas.construction_formulas_planning import (
    cpm_network, productivity_manpower_duration)
from app.agents.hats.planning.formulas.project_control import cash_flow, crew_sizing, manhours_scurve
from app.blocks.cpm_engine import CPMEngineBlock
from app.blocks.fasttrack_analyzer import FastTrackAnalyzerBlock
from app.blocks.primavera_parser import PrimaveraParserBlock
from app.containers import construction as con
from app.containers.construction import ConstructionContainer
from app.containers.construction.schedule import _typed_programme_activities
from app.lib import boq_schedule as bs
from app.lib import formula_registry
from app.lib.construction_formulas import run_calculation
from app.lib.pm_computations import compute_cpm, histogram_from_taskrsrc, peak_crew, run_cpm
from app.lib.pm_excel import generate_cost_loaded_schedule, generate_evm_workbook, time_phased_man_days
from app.lib.schedule_bridge import _heads, _manpower, bridge_activity
from app.lib.schedule_rows import build_from_rows, row_duration, run_network, schedule_from_rows
from app.schemas.cpm import Activity, CPMInput, Dependency, ResourceAssignment, WorkCalendar
from app.schemas.schedule import FastTrackScenario, ScheduleScope

SUN_THU = [6, 0, 1, 2, 3]
MON_FRI = [0, 1, 2, 3, 4]


@pytest.fixture
def site():
    c = ConstructionContainer()
    c.wire("primavera_parser", PrimaveraParserBlock())
    return c


# ── schedule files ─────────────────────────────────────────────────────────

def _xer(path, tasks):
    """A small P6 export: (code, name, type, days, float in days or None, start, finish)."""
    cols = ["task_id", "proj_id", "clndr_id", "task_code", "task_name", "task_type", "target_drtn_hr_cnt",
            "total_float_hr_cnt", "early_start_date", "early_end_date"]
    lines = ["ERMHDR\t19.12", "%T\tPROJECT", "%F\tproj_id\tproj_short_name", "%R\t1\tJOB",
             "%T\tCALENDAR", "%F\tclndr_id\tclndr_name\tday_hr_cnt", "%R\t7\tSITE\t8",
             "%T\tTASK", "%F\t" + "\t".join(cols)]
    for n, (code, name, kind, days, tf, start, finish) in enumerate(tasks, start=1):
        lines.append("%R\t" + "\t".join([str(n), "1", "7", code, name, kind, str(days * 8),
                                          "" if tf is None else str(tf * 8), f"{start} 08:00", f"{finish} 17:00"]))
    path.write_text("\n".join(lines + ["%E"]), encoding="cp1252")
    return str(path)


def _xml(path, rows):
    body = "".join("<Activity>" + "".join(f"<{k}>{v}</{k}>" for k, v in r.items()) + "</Activity>" for r in rows)
    path.write_text(f"<Project>{body}</Project>", encoding="utf8")
    return str(path)


def _two_programmes(tmp_path, slip):
    base = _xer(tmp_path / "base.xer", [
        ("A", "Raft", "TT_Task", 10, 0, "2026-03-01", "2026-03-10"),
        ("B", "Fence", "TT_Task", 4, 6, "2026-03-01", "2026-03-04")])
    late = (date(2026, 3, 10) + timedelta(days=slip)).isoformat()
    built = _xer(tmp_path / "built.xer", [
        ("A", "Raft", "TT_Task", 10 + slip, 0, "2026-03-01", late),
        ("B", "Fence", "TT_Task", 4, 6 + slip, "2026-03-01", "2026-03-04")])
    return base, built


@pytest.mark.parametrize("delay", [10, 17])
@pytest.mark.asyncio
async def test_a_delay_on_an_activity_the_file_marks_critical_is_counted(site, tmp_path, delay):
    base, built = _two_programmes(tmp_path, delay)
    events = [{"id": "e1", "activity_id": "A", "delay_days": delay, "date": "2026-03-05"},
              {"id": "e2", "activity_id": "B", "delay_days": 3, "date": "2026-03-02"}]
    for method, total in (("time_impact", delay), ("windows", delay),
                          ("impacted_as_planned", delay), ("collapsed_as_built", delay)):
        out = await site.forensic_delay_analysis(
            {"baseline_file": base, "updated_file": built, "delay_events": events}, {"method": method})
        assert out["status"] == "success", out
        assert out["delay_calculation"]["total_delay_days"] == total, method
        assert out["project_duration"]["baseline"] == 10
        assert out["project_duration"]["as_built"] == 10 + delay
    # Days are added to days: the file's hours never meet the delay's days.
    base_data = await site._parse_xer_file(base)
    hit = site._run_time_impact_analysis(base_data, {}, events)["critical_path_impacts"]
    assert hit == [{"activity": "A", "original": 10, "delay_added": delay,
                    "new_duration": 10 + delay, "critical": True}]
    assert "float_consumed" not in str(site._run_windows_analysis(base_data, {}, events))


@pytest.mark.parametrize("slip, days", [(5, 15), (21, 31)])
@pytest.mark.asyncio
async def test_the_impacted_and_collapsed_methods_work_from_the_files_durations(site, tmp_path, slip, days):
    base, built = _two_programmes(tmp_path, slip)
    b, u = await site._parse_xer_file(base), await site._parse_xer_file(built)
    assert (b["project_duration"], u["project_duration"]) == (10, days)
    event = [{"id": "e", "delay_days": slip, "critical": True}]
    iap = site._run_impacted_as_planned(b, u, event)
    assert (iap["predicted_impacted_duration"], iap["model_bias_days"]) == (days, 0)
    cab = site._run_collapsed_as_built(b, u, event)
    assert (cab["total_delay_days"], cab["critical_path_impacts"][0]["apportioned_days"]) == (slip, slip)
    # A file with no dates gives no duration, and no delay is made out of that.
    dateless = {"activities": []}
    assert site._run_impacted_as_planned(dateless, u, event)["predicted_impacted_duration"] is None
    assert site._run_collapsed_as_built(dateless, u, event)["total_delay_days"] is None


@pytest.mark.parametrize("was, now, added", [
    ({"A": True, "B": False}, {"A": True, "B": True}, ["B"]),
    ({"A": True, "B": True, "C": False}, {"A": False, "B": True, "C": True}, ["C"]),
])
def test_the_critical_path_comparison_reads_the_readers_mark(site, was, now, added):
    def data(marks):
        return {"activities": [{"id": k, "is_critical": v} for k, v in marks.items()]}
    out = site._analyze_critical_path_changes(data(was), data(now))
    assert out["newly_critical"] == added and out["critical_path_unchanged"] is False
    assert out["baseline_critical_count"] == sum(was.values())


@pytest.mark.parametrize("act, critical", [
    ({"is_critical": True, "total_float": 5}, True), ({"critical": False, "total_float": 0}, False),
    ({"total_float": -2}, True), ({"total_float": 3}, False), ({"is_critical": None, "total_float": None}, None)])
def test_on_critical_path_and_an_events_own_word(site, act, critical):
    assert con._on_critical_path(act) is critical
    plan = {"activities": [{"id": "Z", **act}]}
    assert site._event_is_critical({"activity_id": "Z"}, plan) is critical
    assert site._event_is_critical({"activity_id": "Z", "critical": not critical}, plan) is (not critical)
    assert site._event_is_critical({"activity_id": "Z", "critical": "true"}, plan) is True
    assert site._event_is_critical({"activity_id": "Z", "critical": " No "}, plan) is False
    assert site._event_is_critical({"activity_id": "other"}, plan) is None
    assert site._event_is_critical({"description": "names no activity"}, {"activities": [act]}) is None


@pytest.mark.parametrize("floats, critical, average", [
    (["0", "7", None], ["A1"], 3.5), (["12", "-3", None], ["A2"], 4.5)])
def test_an_xml_schedule_reads_its_floats_as_numbers_and_a_missing_one_as_not_known(
        site, tmp_path, floats, critical, average):
    rows = []
    for n, f in enumerate(floats, start=1):
        row = {"ID": f"A{n}", "Name": f"Work {n}", "Start": f"2026-05-0{n}", "Finish": f"2026-05-1{n}",
               "Duration": "80", "PercentComplete": "40"}
        rows.append(row if f is None else {**row, "TotalFloat": f})
    data = site._parse_xml_schedule(_xml(tmp_path / "s.xml", rows))
    assert data["status"] == "success", data
    assert [a["total_float"] for a in data["activities"]] == [None if f is None else float(f) for f in floats]
    assert data["project_duration"] == 13  # 1 to 13 May
    out = site._calculate_cpm(data)
    assert out["critical_path"] == critical
    assert out["average_float"] == pytest.approx(average)
    # The delay comparison compares the percent as a number too.
    assert site._analyze_delays(data, data)["total_delay_days"] == 0


@pytest.mark.parametrize("last, days", [("2026-06-30", 30), ("2026-07-10", 40)])
def test_a_schedule_with_no_float_calls_nothing_critical_and_keeps_its_span(site, tmp_path, last, days):
    data = site._parse_xml_schedule(_xml(tmp_path / "s.xml", [
        {"ID": "A", "Name": "First", "Start": "2026-06-01", "Finish": "2026-06-05"},
        {"ID": "B", "Name": "Last", "Start": "2026-06-06", "Finish": last}]))
    out = site._calculate_cpm(data)
    assert out["critical_path"] == [] and out["project_duration_days"] == days
    assert con._programme_days(data["activities"]) == days
    assert con._programme_days([{"start": "", "finish": last}]) is None
    assert con._programme_days([{"start": "soon", "finish": last}]) is None
    assert con._day_of("") is None and con._day_of(f"{last}T10:00:00Z") == date.fromisoformat(last)


@pytest.mark.parametrize("text", ["n/a", "12 d"])
def test_a_float_that_is_not_a_number_is_said_not_read_as_zero(site, tmp_path, text):
    out = site._parse_xml_schedule(_xml(tmp_path / "s.xml", [{"ID": "A", "Name": "x", "TotalFloat": text}]))
    assert out["status"] == "error" and text in out["error"]
    assert con._stated_number(" ") is None and con._stated_number("4.5") == 4.5


@pytest.mark.parametrize("act, is_one", [
    ({"type": "TT_FinMile", "name": "Energisation"}, True),
    ({"type": "Start Milestone", "name": "Notice"}, True),
    ({"type": "TT_Task", "name": "Handover documents", "duration": 40}, False),
    ({"name": "Finishes to lobby", "duration": 80}, False),
    ({"name": "Generator start-up tests", "duration": 16}, False),
    ({"name": "Access to block 2", "duration": 0}, True),
    ({"name": "Restart of milestoned works"}, False),
    ({"name": "Hand over of tower"}, True),
    ({"name": "Practical completions, all sections"}, True)])
def test_a_milestone_is_what_the_file_says_is_one(site, act, is_one):
    assert con._is_milestone(act) is is_one
    # past the hundredth activity too
    many = [{"id": n, "name": "Work", "duration": 8} for n in range(140)] + [{"id": "last", **act}]
    assert [m["id"] for m in site._extract_milestones({"activities": many})] == (["last"] if is_one else [])


# ── delay, recovery and progress figures with no basis ─────────────────────

@pytest.mark.parametrize("planned, actual, days, want", [(50, 42, 500, 40.0), (30, 24, 240, 14.4)])
@pytest.mark.asyncio
async def test_days_behind_need_the_programmes_length(site, planned, actual, days, want):
    given = {"planned_percent": planned, "actual_percent": actual}
    out = (await site.progress_tracker({}, given))["overall_progress"]
    assert out["estimated_delay_days"] is None and "project_duration_days" in out["estimated_delay_basis"]
    out = (await site.progress_tracker({}, {**given, "project_duration_days": days}))["overall_progress"]
    assert out["estimated_delay_days"] == pytest.approx(want)
    assert str(days) in out["estimated_delay_basis"]


@pytest.mark.parametrize("delay", [10, 45])
@pytest.mark.asyncio
async def test_no_saving_is_stated_for_a_recovery_strategy_nobody_worked(site, delay):
    options = site._generate_recovery_options({"total_delay_days": delay}, {})
    assert len(options) == 3 and site._generate_recovery_options({"total_delay_days": 0}, {}) == []
    assert site._generate_recovery_options(None, {}) == []
    assert [o["potential_savings_days"] for o in options] == [None] * 3
    assert all("not worked" in o["savings_basis"] for o in options)
    net = {"activities": [{"id": "A", "duration": delay}], "reductions": {"A": 3}, "total_delay_days": delay}
    out = await FastTrackAnalyzerBlock().process(net)
    assert out["days_saved"] == 3
    assert [s["potential_savings_days"] for s in out["scenarios"]] == [None] * 3
    # A share the project itself sets is applied, to that strategy only.
    shared = FastTrackAnalyzerBlock(config={"fast_track_savings_ratio": 0.2})
    out = await shared.process(net)
    assert [s["potential_savings_days"] for s in out["scenarios"]] == [None, delay * 0.2, None]
    assert FastTrackScenario(strategy="s", description="d", cost_impact="c", feasibility="f"
                             ).potential_savings_days is None


@pytest.mark.parametrize("slip, new, gone", [(4, ["N1"], ["G1"]), (9, ["N1", "N2"], ["G1", "G2"])])
def test_an_activity_in_one_programme_only_is_named_and_is_no_delay(site, slip, new, gone):
    def act(key, start):
        return {"id": key, "name": key, "start": start.isoformat(), "percent_complete": 100}
    day = date(2027, 3, 1)
    now = [act("A", day + timedelta(days=slip))] + [act(k, day) for k in new]
    out = site._analyze_delays({"activities": now}, {"activities": [act("A", day)] + [act(k, day) for k in gone]})
    assert [a["id"] for a in out["new_activities"]] == new
    assert [a["id"] for a in out["deleted_activities"]] == gone
    assert [(d["activity_id"], d["delay_days"]) for d in out["delayed_activities"]] == [("A", slip)]
    assert out["total_delay_days"] == slip


@pytest.mark.parametrize("missing", [pb.ROW_IDS[0], pb.ROW_IDS[-1]])
def test_a_template_row_the_knowledge_base_lost_is_named(monkeypatch, missing):
    from app.blocks import _knowledge

    real = _knowledge.shipped_entry
    monkeypatch.setattr(_knowledge, "shipped_entry", lambda rid: None if rid == missing else real(rid))
    with pytest.raises(LookupError, match=missing):
        pb._row_standing()


# ── programme built from a bill ────────────────────────────────────────────

@pytest.mark.parametrize("first, category", [
    ("Mobilization and site establishment", "Preliminaries/General"),
    ("Temporary offices and insurances", "Preliminaries/General")])
def test_what_stands_before_the_building_is_programmed_first(first, category):
    bill = [{"description": "Bulk excavation to reduced level", "quantity": 900, "unit": "m3"},
            {"description": "Reinforced concrete to raft foundation", "quantity": 300, "unit": "m3"},
            {"description": "Reinforced concrete to columns", "quantity": 80, "unit": "m3"},
            {"description": first, "quantity": 2, "unit": "item"}]
    norms = {"Earthworks/Excavation": 0.1, "Concrete": 1.5, category: 40}
    acts = bs.activities_from_boq(bill, manhours_per_unit=norms, category_overrides={first: category})
    assert acts[0]["name"] == first and acts[0]["predecessors"] == []
    assert acts[-1]["name"] == "Reinforced concrete to columns"


@pytest.mark.parametrize("a, b", [((5, "m2"), (7, "m")), ((12, "nr"), (3, "m3"))])
def test_the_same_words_in_another_unit_are_not_added(a, b):
    lines = [{"description": "Paint", "quantity": q, "unit": u} for q, u in (a, b)]
    assert [i["quantity"] for i in bs.aggregate_lines(lines)] == [a[0], b[0]]
    twice = bs.aggregate_lines(lines + lines)
    assert [(i["quantity"], i["line_count"]) for i in twice] == [(2 * a[0], 2), (2 * b[0], 2)]


@pytest.mark.parametrize("one, other", [
    ("m2", "m²"), ("M3", "m3"), ("Item", "item."), ("m", "lm"), ("rm", "m"), ("L.M.", "m"), ("no", "nos"),
    ("each", "Nr."), ("ea", "No."), ("t", "ton"), ("MT", "tonnes"), ("L.S.", "item"), ("pc", "pcs"), ("sets", "set"),
    ("sq m", "square metres"), ("cu.m", "Cubic Meter"), ("hr", "hours"), ("m", "mtr"), ("lin m", "Mtrs"),
    ("m run", "linear m"), ("m2", "sq mtr"), ("sqmt", "Sq. Mtrs"), ("m3", "cbm"), ("cu. metre", "cum"), ("nr", "unit"),
    ("Units", "No's"), ("t", "M.T."), ("metric tons", "tonne"), ("kg", "kgs"), ("Kgs.", "Kilogram"), ("l", "ltr"),
    ("sum", "L/S"), ("lump-sum", "Item")])
def test_one_unit_written_two_ways_is_still_one_line(one, other):
    assert bs._unit_key(one) == bs._unit_key(other)
    lines = [{"description": "Screed", "quantity": 4, "unit": one}, {"description": "screed", "quantity": 6, "unit": other}]
    assert [i["quantity"] for i in bs.aggregate_lines(lines)] == [10]


@pytest.mark.parametrize("crew", [2.5, 3.2])
def test_a_part_of_a_head_in_a_bill_crew_is_refused(crew):
    with pytest.raises(ValueError, match="whole heads"):
        bs.activities_from_boq([{"description": "Concrete to slabs", "quantity": 9, "unit": "m3"}],
                               manhours_per_unit={"Concrete": 1.5}, crew_size={"Concrete": crew})


# ── typed programmes and rows ──────────────────────────────────────────────

@pytest.mark.parametrize("text, days", [
    ("Excavation 05 Jan 2026 to 15 Jan 2026", 11), ("Blinding 03 Feb 2026 to 03 Feb 2026", 1),
    ("Roofing 28 Feb 2026 to 09 Mar 2026", 10)])
def test_a_typed_programme_counts_both_end_days(text, days):
    assert _typed_programme_activities("") == []
    assert [a["duration_days"] for a in _typed_programme_activities(text)] == [days]


def _row(rid, qty, crew, after=()):
    def fig(v, **kw):
        return {"value": v, "basis": {"label": "site record"}, **kw}
    return {"id": rid, "name": rid, "quantity": fig(qty), "norm": fig(1, unit="mh_per_unit"),
            "crew": fig(crew), "shift_hours": fig(8), "predecessors": [{"id": p} for p in after]}


@pytest.mark.parametrize("qty, crew, days", [(200, 2.5, 10), (360, 4.5, 10)])
def test_one_crew_figure_gives_the_duration_the_peak_and_the_workbook(qty, crew, days):
    assert row_duration({})[2] and row_duration(_row("a", qty, crew))[0] == days  # 200 / (2.5 x 8)
    acts = build_from_rows([_row("a", qty, crew)])["activities"]
    assert run_network(acts)["peak_crew"] == crew
    mapped = bridge_activity(acts[0])
    assert mapped["manpower"] == crew
    assert time_phased_man_days([mapped])["rows"][-1]["cumulative_man_days"] == pytest.approx(crew * days)


@pytest.mark.parametrize("given, heads", [(2.5, 2.5), (4.0, 4)])
def test_a_headcount_is_written_as_given(given, heads):
    assert _heads(given) == heads and isinstance(_heads(4.0), int)
    assert _manpower({"manpower": given}, None) == heads
    assert _manpower({"crew_size": given}, None) == heads
    assert _manpower({"manpower": 0, "crew_size": 3}, None) == 0


# ── the last day worked ────────────────────────────────────────────────────

@pytest.mark.parametrize("week, start, days, last, after", [
    (SUN_THU, "2027-01-03", 5, "2027-01-07", "2027-01-10"),
    (MON_FRI, "2027-01-04", 8, "2027-01-13", "2027-01-14")])
@pytest.mark.asyncio
async def test_the_last_day_worked_comes_back_beside_the_finish(site, week, start, days, last, after):
    out = cpm_network([{"id": "A", "duration": days}], project_start=start, calendar={"work_weekdays": week})
    assert (out["project_last_worked_day"], out["project_finish"]) == (last, after)
    assert out["activities"][0]["last_worked_day"] == last and last in out["note"]
    undated = cpm_network([{"id": "A", "duration": days}])
    assert "project_last_worked_day" not in undated and "last_worked_day" not in undated["activities"][0]
    assert "error" in cpm_network([])
    net = CPMInput(activities=[Activity(id="A", duration=days)], project_start=date.fromisoformat(start),
                   calendar=WorkCalendar(work_weekdays=week))
    for run in (compute_cpm, run_cpm):
        assert run(net).project_last_worked_day == date.fromisoformat(last)
        assert run(CPMInput(activities=[])).project_last_worked_day is None
    block = await CPMEngineBlock().process({"activities": [{"id": "A", "duration": days}], "project_start": start},
                                           {"work_weekdays": week})
    assert block["project_last_worked_day"] == last
    acts, summary, err = site._attach_cpm_to_activities(
        [{"id": "A", "name": "A", "duration_days": days, "predecessors": [], "resources": []}], start, net.calendar)
    assert err is None and (acts[0]["last_worked_day"], summary["project_last_worked_day"]) == (last, last)


@pytest.mark.parametrize("days, last, longer, then", [(5, "2027-01-07", 6, "2027-01-10"), (3, "2027-01-05", 4, "2027-01-06")])
def test_the_rows_door_gives_the_last_day_worked_and_how_it_moved(monkeypatch, tmp_path, days, last, longer, then):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    row = {"id": "a", "name": "a", "duration_days": {"value": days, "basis": {"label": "programme"}}}
    conv = f"ws-plan{days}-1700000000099"
    first = schedule_from_rows({"rows": [row], "mode": "new", "start_date": "2027-01-03", "work_weekdays": SUN_THU}, conv)
    assert first["summary"]["project_last_worked_day"] == last == first["activities"][0]["last_worked_day"]
    moved = schedule_from_rows({"changes": [{"rows": ["a"], "figure": "duration_days", "value": longer}]}, conv)
    assert moved["change"]["project_last_worked_day"] == {"old": last, "new": then}


# ── workbooks ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("crews, busiest", [((6, 4, 9), 9), ((12, 5, 3), 12)])
def test_the_workbooks_peak_is_the_busiest_day(crews, busiest):
    """Three crews of 2, 2 and 3 days, one after the other: never on site together."""
    acts = [{"id": i, "name": i, "duration": d, "manpower": m, "predecessors": p}
            for (i, d, p), m in zip((("A", 2, []), ("B", 2, ["A"]), ("C", 3, ["B"])), crews)]
    wb = generate_cost_loaded_schedule({"project": "P", "working_week": {"work_weekdays": SUN_THU}}, acts)
    ws = wb["Manpower Histogram"]
    head = next(r for r in range(1, ws.max_row + 1) if ws.cell(r, 3).value == "Manpower" and ws.cell(r, 1).value == "Week")
    weeks = [ws.cell(head + 1, 3).value, ws.cell(head + 2, 3).value]
    net = CPMInput(activities=[Activity(
        id=a["id"], duration=a["duration"], predecessors=[Dependency(predecessor_id=p) for p in a["predecessors"]],
        resources=[ResourceAssignment(trade="t", count=a["manpower"])]) for a in acts])
    assert max(weeks) == busiest == peak_crew(compute_cpm(net).results, net.activities)
    assert weeks == [max(crews), crews[2]]


@pytest.mark.parametrize("period", [{"pv": 0, "ev": 0, "ac": 0}, {"pv": 500, "ev": 0, "ac": 90}])
def test_the_earned_value_sheet_is_blank_where_it_would_divide_by_zero(period):
    ws = generate_evm_workbook({"project": "P", "bac": 9000}, [{"period": "M1", **period}])["EVM"]
    assert [ws.cell(5, c).value for c in range(7, 12)] == [
        '=IF(N(D5)=0,"",C5/D5)', '=IF(N(B5)=0,"",C5/B5)', '=IF(N(G5)=0,"",$B$2/G5)',
        '=IF(I5="","",I5-D5)', '=IF(I5="","",$B$2-I5)']


@pytest.mark.parametrize("dates", [("2030-01-01", "2030-01-02"), (None, None)])
def test_p6_hours_are_spread_on_the_activitys_early_dates_as_the_note_says(dates):
    net = CPMInput(activities=[Activity(id="A", duration=10)])
    out = histogram_from_taskrsrc(
        [{"task_id": "1", "task_code": "A", "rsrc_id": "R", "target_qty": 160.0, "hours_per_day": 8,
          "start_date": dates[0], "end_date": dates[1]}],
        results=compute_cpm(net).results, calendar=WorkCalendar(work_weekdays=SUN_THU))
    assert [p.total for p in out.periods] == [80.0, 80.0] and out.peak_total == 2.0
    assert "early dates" in histogram_from_taskrsrc.__doc__ and "are not used" in histogram_from_taskrsrc.__doc__


# ── calculators ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("q, d, r, placed, spare", [(640, 10, 35, 700, 60), (700, 10, 35, 700, 0)])
def test_crew_sizing_says_what_the_whole_crews_place_above_the_quantity(q, d, r, placed, spare):
    out = crew_sizing(q, d, r)
    assert (out["identity_check"], out["spare_quantity"]) == (placed, spare)
    assert ("because the crews are rounded up" in out["note"]) is (spare > 0)
    assert "error" in crew_sizing(0, d, r)


@pytest.mark.parametrize("advance, retention, adv, held, flag, other", [
    (0.5, 5, 5_000, 50_000, "advance_under_one_is_meant", "retention_under_one_is_meant"),
    (10, 0.25, 100_000, 2_500, "retention_under_one_is_meant", "advance_under_one_is_meant")])
def test_cash_flow_takes_a_percent_below_one_when_told_it_is_one(advance, retention, adv, held, flag, other):
    given = dict(monthly_value=[400_000, 600_000], monthly_cost=[300_000, 500_000],
                 advance_percent=advance, retention_percent=retention, payment_lag_days=30)
    refused = cash_flow(**given)
    assert "reads as a fraction" in refused["error"] and flag in refused["error"]
    # the word said of one percent is not taken for the other
    assert "reads as a fraction" in cash_flow(**given, **{other: True})["error"]
    out = run_calculation("cash_flow", {**given, flag: True})
    assert out["status"] == "success", out
    assert (out["result"]["advance_payment"], out["result"]["retention_total"]) == (adv, held)
    assert "error" in cash_flow(**{**given, "monthly_value": []})


@pytest.mark.parametrize("item", ["blockwork walls", "ceramic tiles walls"])
def test_a_template_rate_says_its_day_its_doubt_and_its_standing(item):
    from app.blocks import _knowledge
    entry = _knowledge.shipped_entry("productivity." + item.replace(" ", "_"))
    out = pb.productivity_benchmark(item)
    assert (out["crew_day_hours"], out["confidence"], out["needs_review"]) == (
        entry["thresholds"]["crew_day_hours"], entry["provenance"]["confidence"], entry["needs_review"])
    assert f"crew-day of {entry['thresholds']['crew_day_hours']} hours" in out["note"]
    assert pb._row_standing()[item]["confidence"] == entry["provenance"]["confidence"]
    row = pb.crew_days_from_rate_row(item, 120, "m2")
    assert row["crew_day_hours"] == entry["thresholds"]["crew_day_hours"]
    assert row["flag"] == (entry["thresholds"]["flag"] or "none stated by the planner template")
    assert pb.productivity_benchmark("no such work")["confidence"] is None
    with pytest.raises(ValueError):
        pb.crew_days_from_rate_row(None, 1, "m2")


@pytest.mark.parametrize("supervisors, per, controllers", [(12, 10, 2), (9, 3, 3)])
def test_document_controllers_are_counted_on_supervisors_and_named_so(supervisors, per, controllers):
    given = {"concrete_m3": supervisors * 1000, "concrete_m3_per_supervisor": 1000, "supervisors_per_hse_officer": 1}
    out = supervision_ratio(**given, supervisors_per_document_controller=per)
    assert (out["total_supervisors"], out["document_controllers"]) == (supervisors, controllers)
    assert supervision_ratio(**given)["needs_input"] == ["supervisors_per_document_controller"]
    assert "needs_input" in supervision_ratio()
    old = run_calculation("supervision_ratio", {**given, "staff_per_document_controller": per})
    assert old["status"] != "success" and "supervisors_per_document_controller" in str(old)


@pytest.mark.parametrize("qty, rate, hours", [(100, 0.5, 200), (90, 0.2, 450)])
def test_man_hours_required_are_declared_in_man_hours(qty, rate, hours):
    assert productivity_manpower_duration(quantity=qty, productivity=rate)["manhours_required"] == hours
    assert formula_registry.get("productivity_manpower_duration").outputs["manhours_required"] == "man-hour"


@pytest.mark.parametrize("planned, actual, index", [([100, 200, 700], [90, 150], 1.25), ([50, 50], [80, 45], 0.8)])
def test_the_scurve_index_is_described_as_hours_against_hours(planned, actual, index):
    assert manhours_scurve(planned, actual)["productivity_index"] == index
    said = formula_registry.get("manhours_scurve").description
    assert "planned over the actual manhours" in said and "progress earned" not in said
    assert "error" in manhours_scurve([0], [1])


@pytest.mark.parametrize("now, before, hours", [(40, 0, 25), (75, 30, 60)])
def test_a_zero_budget_gives_a_reason_not_a_crash(now, before, hours):
    given = dict(quantity_to_date=now, quantity_to_date_previous=before, hours_this_period=hours, forecast_quantity=100)
    out = labour_productivity_report_line(**given, budget_hours=0, budget_quantity=100)
    assert out["productivity_factor_this_period"] is None and out["productivity_factor_to_date"] is None
    assert out["variance_this_period"] == -hours and "no hours are allowed" in out["not_worked"]
    worked = labour_productivity_report_line(**given, budget_manhours_per_unit=2)
    assert worked["productivity_factor_this_period"] == pytest.approx(hours / (2 * (now - before)))
    assert "error" in labour_productivity_report_line(**given)


@pytest.mark.parametrize("given", ["hospital", None])
def test_a_scope_with_no_project_type_has_none(given):
    assert ScheduleScope(project_type=given).project_type == given
    assert ScheduleScope().project_type is None


@pytest.mark.parametrize("word", ["template-based", "rule-of-thumb"])
def test_the_wbs_builder_does_not_claim_a_template(word):
    assert word not in ConstructionContainer.generate_wbs.__doc__


# ── the review of 26 December: the same faults in their other forms ────────

def _paint(*lines):
    return [{"description": "Lay kerb to edge", "quantity": q, "unit": u} for q, u in lines]


@pytest.mark.parametrize("lines, want", [
    ([(5, "m"), (7, "")], [(12, "m")]), ([(7, None), (5, "lm"), (3, "m")], [(15, "lm")]),
    ([(4, "-"), (6, "nr"), (2, "nan")], [(12, "nr")]), ([(4, ""), (6, None)], [(10, "")])])
def test_a_line_with_no_unit_joins_the_one_unit_stated_for_its_work(lines, want):
    out = bs.aggregate_lines(_paint(*lines))
    assert [(i["quantity"], i["unit"]) for i in out] == want and not any("unit_note" in i for i in out)
    assert bs._unit_key("") is None and bs._unit_key("%") is not None and bs.aggregate_lines([]) == []


@pytest.mark.parametrize("lines, apart", [
    ([(5, "m2"), (7, "m"), (4, "")], 4), ([(9, None), (3, "nr"), (2, "m3"), (1, " ")], 10)])
def test_a_line_with_no_unit_beside_two_units_stays_apart_and_is_reported(lines, apart):
    out = bs.aggregate_lines(_paint(*lines))
    alone = [i for i in out if i.get("unit_note")]
    assert len(out) == 3 and [i["quantity"] for i in alone] == [apart]
    acts = bs.activities_from_boq(_paint(*lines), manhours_per_unit={"Roads/Paving": 0.1},
                                  category_overrides={"Lay kerb to edge": "Roads/Paving"})
    (note,) = bs.unit_notes(acts)
    assert "Lay kerb to edge" in note and all(str(u) in note for _q, u in lines if u and u.strip())
    assert bs.unit_notes([{"boq": {}}, {}]) == []


@pytest.mark.parametrize("units, qty, days", [(("m", "lm", "rm"), 60, 1), (("t", "ton", "tonne", "MT"), 200, 3)])
def test_one_work_billed_in_one_unit_is_one_activity_however_it_is_written(units, qty, days):
    acts = bs.activities_from_boq(_paint(*[(qty, u) for u in units]), manhours_per_unit={"Roads/Paving": 0.1},
                                  crew_size={"Roads/Paving": 4}, category_overrides={"Lay kerb to edge": "Roads/Paving"})
    assert [(a["boq"]["quantity"], a["duration_days"]) for a in acts] == [(qty * len(units), days)]


@pytest.mark.parametrize("cat", ["Preliminaries/General", "Demolition"])
def test_the_printed_basis_says_what_really_runs_first(cat):
    said = " ".join(bs.schedule_basis({cat: 2, "Concrete": 1.5}))
    assert "stand before the building" in said and "run substructure first" not in said


@pytest.mark.parametrize("q, r, whole", [(8.4, 1.2, 7), (8.5, 1.2, 8), (0.3, 0.1, 3), (3.0001, 1, 4), (84_000_000, 1.2, 70_000_000)])
def test_a_whole_number_is_not_rounded_up_for_its_last_binary_digit(q, r, whole):
    assert formula_registry.whole_up(q / r) == whole
    assert bs.duration_days(q, r, 1) == whole


@pytest.mark.parametrize("q, d, r, crews", [(7.2, 3, 2.4, 1), (8.4, 1, 1.2, 7), (8.5, 1, 1.2, 8)])
def test_crews_that_come_out_whole_are_not_one_more(q, d, r, crews):
    out = crew_sizing(q, d, r)
    assert out["crews_required_rounded_up"] == crews
    assert out["spare_quantity"] == round(crews * d * r - q, 2)
    staff = supervision_ratio(concrete_m3=q, concrete_m3_per_supervisor=r, supervisors_per_hse_officer=1,
                              supervisors_per_document_controller=1)
    assert staff["civil_supervisors"] == {7.2: 3, 8.4: 7, 8.5: 8}[q]


# ── a float the file does not give ─────────────────────────────────────────

def _with_blank_floats(tmp_path, days):
    """An as-built whose finished work states no float, as a P6 export of it."""
    end = (date(2026, 3, 10) + timedelta(days=days)).isoformat()
    base = _xer(tmp_path / "base.xer", [
        ("A", "Raft", "TT_Task", 10, 0, "2026-03-01", "2026-03-10"),
        ("B", "Walls", "TT_Task", 5, 0, "2026-03-11", "2026-03-15"),
        ("F", "Fence", "TT_Task", 4, 9, "2026-03-01", "2026-03-04")])
    late = (date(2026, 3, 15) + timedelta(days=days)).isoformat()
    built = _xer(tmp_path / "built.xer", [
        ("A", "Raft", "TT_Task", 10 + days, None, "2026-03-01", end),
        ("B", "Walls", "TT_Task", 5, 0, (date.fromisoformat(end) + timedelta(days=1)).isoformat(), late),
        ("F", "Fence", "TT_Task", 4, None, "2026-03-01", "2026-03-04")])
    return base, built


METHODS = ("time_impact", "windows", "impacted_as_planned", "collapsed_as_built")


@pytest.mark.parametrize("days", [12, 5])
@pytest.mark.asyncio
async def test_finished_work_with_no_float_is_not_known_never_not_critical(site, tmp_path, days):
    base, built = _with_blank_floats(tmp_path, days)
    events = [{"id": "e1", "activity_id": "A", "delay_days": days, "date": "2026-03-05"}]
    for method in METHODS:
        out = await site.forensic_delay_analysis(
            {"baseline_file": base, "updated_file": built, "delay_events": events}, {"method": method})
        assert out["delay_calculation"]["total_delay_days"] == days, method
        path = out["critical_path_analysis"]
        assert path["no_longer_critical"] == [] == path["newly_critical"]
        assert path["critical_path_unchanged"] is None and path["critical_not_known_count"] == 2
        assert path["critical_not_known"][0] == {"activity": "A", "baseline": "critical", "updated": "not known"}
    # the last method judges on the as-built: the event is named with its days, and nobody's share is worked
    calc = out["delay_calculation"]
    assert calc["critical_path_impacts"] == [] and str(days) in calc["critical_not_known_note"]
    assert calc["critical_not_known"] == [
        {"event": "e1", "activity": "A", "delay_days": days, "in_the_other_programme": "critical"}]
    # said to be critical by the caller, it takes the delay
    settled = await site.forensic_delay_analysis(
        {"baseline_file": base, "updated_file": built, "delay_events": [{**events[0], "critical": True}]},
        {"method": "collapsed_as_built"})
    assert settled["delay_calculation"]["critical_path_impacts"][0]["apportioned_days"] == days


@pytest.mark.parametrize("known, unknown", [(4, 6), (2.5, 3)])
@pytest.mark.asyncio
async def test_no_method_leaves_an_event_that_is_not_known_out_of_its_total(site, known, unknown):
    plan = {"project_duration": 30, "activities": [
        {"id": "A", "total_float": 0, "duration": 5}, {"id": "Q", "total_float": None, "duration": 5}]}
    events = [{"id": "e1", "activity_id": "A", "delay_days": known, "date": "2026-02-03"},
              {"id": "e2", "activity_id": "Q", "delay_days": unknown, "date": "2026-02-09"}]
    longer = {**plan, "project_duration": 40}
    for run in (site._run_time_impact_analysis, site._run_windows_analysis, site._run_impacted_as_planned):
        out = run(plan, longer, events)
        assert out["total_delay_days"] is None
        assert [e["event"] for e in out["critical_not_known"]] == ["e2"]
        assert f"come to {known} days" in out["critical_not_known_note"]
        assert run(plan, longer, events[:1])["total_delay_days"] == known
        # false said of it settles it too
        assert run(plan, longer, [events[0], {**events[1], "critical": False}])["total_delay_days"] == known
    built = site._run_collapsed_as_built(plan, longer, events)
    assert built["total_delay_days"] == 10 and built["critical_path_impacts"][0]["apportioned_days"] is None
    groups = site._sort_events_by_critical([{"id": "e3", "delay_days": 9}], plan, longer)
    assert (groups["total"], groups["open_days"]) == (0, 0)
    assert [e["event"] for e in groups["said"]["events_on_no_activity"]] == ["e3"]
    assert "their 9 days are not in the total" in groups["said"]["events_on_no_activity_note"]
    assert con._event_days({}) == 0 and con._event_days({"delay_days": 2.5}) == 2.5


@pytest.mark.parametrize("was, now, newly, gone, unknown", [
    ({"A": True, "B": None}, {"A": None, "B": True}, [], [], ["A", "B"]),
    ({"A": True, "B": False}, {"A": False, "C": None}, [], ["A"], ["C"]),
    ({"A": False}, {"A": True, "C": True}, ["A", "C"], [], [])])
def test_only_marks_that_are_stated_move_an_activity_on_or_off_the_path(site, was, now, newly, gone, unknown):
    def data(marks):
        return {"activities": [{"id": k, "is_critical": v} for k, v in marks.items()]}
    out = site._analyze_critical_path_changes(data(was), data(now))
    assert (out["newly_critical"], out["no_longer_critical"]) == (newly, gone)
    assert [a["activity"] for a in out["critical_not_known"]] == unknown
    assert out["critical_path_unchanged"] is (False if newly or gone else None)


@pytest.mark.parametrize("dates, windows", [
    (["2026-01-05", None], [("2026-01", 3), ("no date given", 7)]),
    ([None, None], [("no date given", 7)])])
def test_an_event_with_no_date_keeps_its_days_in_the_windows(site, dates, windows):
    events = [{"id": n, "delay_days": d, "critical": True, **({"date": when} if when else {})}
              for n, (d, when) in enumerate(zip((3, 4), dates))]
    out = site._run_windows_analysis({"activities": []}, {}, events)
    assert [(w["period"], w["cumulative_delay"]) for w in out["window_details"]] == windows
    assert out["total_delay_days"] == 7


# ── one way to count a programme's days ────────────────────────────────────

@pytest.mark.parametrize("last, days", [("2026-03-02", 30), ("2026-04-20", 79)])
@pytest.mark.asyncio
async def test_every_reader_gives_one_programme_one_length(site, tmp_path, last, days):
    path = _xer(tmp_path / "one.xer", [
        ("A", "Dig", "TT_Task", 5, None, "2026-02-01", "2026-02-05"),
        ("B", "Raft", "TT_Task", 9, 0, "2026-02-06", last), ("C", "Fence", "TT_Task", 2, 7, "2026-02-06", "2026-02-07")])
    read = await site.parse_primavera_schedule({"file_path": path}, {})
    delay = await site.forensic_delay_analysis({"baseline_file": path, "updated_file": path}, {})
    assert read["summary"]["project_duration"] == days == delay["project_duration"]["baseline"]
    cpm = site._calculate_cpm(await site._parse_xer_file(path))
    # the critical work alone starts five days in, and the work with no float is counted as not known
    assert cpm["critical_path_duration"] == days - 5 and cpm["critical_not_known_count"] == 1
    assert site._calculate_duration_days("2026-02-01", last) == days
    assert _typed_programme_activities(f"Works 2026-02-01 to {last}")[0]["duration_days"] == days


# ── a programme with a row of unknown length ───────────────────────────────

@pytest.mark.parametrize("text, bad, count, days, waiting", [
    ("Piling 1 Mar 2026 to 20 Mar 2026; Capping 25 Mar 2026 to 22 Mar 2026; Raft 23 Mar 2026 to 10 Apr 2026",
     "Capping", 1, 20, ["Raft"]),
    ("Piling 1 Mar 2026 to 20 Mar 2026; Raft 23 Mar 2026 to 10 Apr 2026; Walls 9 May 2026 to 2 May 2026",
     "Walls", 2, 39, [])])
@pytest.mark.asyncio
async def test_a_programme_with_a_row_of_unknown_length_has_no_total(site, text, bad, count, days, waiting):
    out = await site.generate_wbs({"brief": text}, {})
    s = out["summary"]
    assert s["total_duration_days"] is None and "cpm_error" not in out
    assert bad in s["total_not_known_because"] and "is before its start" in s["total_not_known_because"]
    rest = s["scheduled_rows"]
    assert (rest["count"], rest["duration_days"], rest["waiting_activities"]) == (count, days, waiting)
    assert len(out["activities"]) == 3 and out["unscheduled_activities"] == [bad]
    whole = await site.generate_wbs({"brief": "; ".join(p for p in text.split("; ") if bad not in p)}, {})
    assert whole["summary"]["total_duration_days"] == 39 and "scheduled_rows" not in whole["summary"]


@pytest.mark.parametrize("links", [{"A": ["B"], "B": ["A"]}, {"A": ["B"], "B": ["gone"]}])
def test_a_network_that_cannot_be_worked_has_no_length(site, links):
    acts = [{"id": k, "name": k, "duration_days": 3, "predecessors": v, "resources": []} for k, v in links.items()]
    _acts, summary, err = site._attach_cpm_to_activities(acts, None)
    assert err and summary["total_duration_days"] is None


# ── the schedule's written answer ──────────────────────────────────────────

def _cost_loaded(acts, summary=None, **wbs):
    import asyncio
    from types import SimpleNamespace

    from app.core.plan_executor import PlanExecutor
    from app.core.predefined_reasoning import deliver_schedule

    session = SimpleNamespace(data={"wbs": {"activities": acts, "summary": summary or {}, **wbs}}, artifacts=[])
    step = SimpleNamespace(args={}, output_key=None)
    figures = asyncio.run(PlanExecutor._step_cost_load(PlanExecutor.__new__(PlanExecutor), step, session))
    return figures, deliver_schedule(session, False)


@pytest.mark.parametrize("rows, total", [
    ([(13, 1.5), (25, 3.5)], 107), ([(6, 2.5), (20, 0.5)], 25), ([(3, 3.3)], 9.9), ([(4, 2), (5, 0)], 8)])
def test_the_total_man_days_are_the_last_figure_of_the_s_curve_beside_them(rows, total):
    acts = [{"id": str(n), "name": f"Work {n}", "duration_days": d, "manpower": m,
             "predecessors": [str(n - 1)] if n else []} for n, (d, m) in enumerate(rows)]
    figures, said = _cost_loaded(acts, {"total_duration_days": sum(d for d, _m in rows), "critical_count": len(rows)})
    assert figures["total_man_days"] == total == figures["s_curve"]["rows"][-1]["cumulative_man_days"]
    assert f"about {total} man-days" in said and said.rstrip(".").endswith(f"cumulative {total}")
    # one activity with no days, or no heads, and there is no total and no curve over the rest
    for gap in ({"duration_days": None, "manpower": 2}, {"duration_days": 4}):
        part, _said = _cost_loaded(acts + [{"id": "x", "name": "Open", "predecessors": [], **gap}])
        assert part["total_man_days"] is None and part["s_curve"] is None


@pytest.mark.parametrize("heads", [2.5, 3.2])
def test_the_workbook_prints_a_part_head_as_given(heads):
    known = {"id": "A", "name": "Dig", "duration": 4, "manpower": heads}
    book = generate_cost_loaded_schedule({"project": "P"}, [known])
    assert book["Manpower Histogram"].cell(4, 4).value == heads
    assert str(book["Summary"]["C4"].value).startswith("='Manpower Histogram'")
    open_row = generate_cost_loaded_schedule({"project": "P"}, [known, {"id": "B", "duration": None, "manpower": 1}])
    assert open_row["Summary"]["C4"].value == "not known"


@pytest.mark.parametrize("name, days", [("Capping", 20), ("Tiling", 31)])
def test_the_answer_names_the_open_row_and_gives_no_whole_length(name, days):
    summary = {"total_duration_days": None, "critical_count": None, "scheduled_rows": {
        "count": 1, "duration_days": days, "critical_count": 1, "waiting_activities": ["Raft"]}}
    acts = [{"id": "1", "name": "Piling", "duration_days": days, "predecessors": []},
            {"id": "2", "name": name, "duration_days": None, "predecessors": ["1"]}]
    _figures, said = _cost_loaded(acts, summary, actual_count=3, unscheduled_activities=[name],
                                  unscheduled_reasons={name: "its finish is before its start"})
    assert f"{name} (its finish is before its start)" in said and "until then: Raft" in said
    assert f"The other 1 run over {days} working days" in said and "whole length is not known" in said
    _figures, broken = _cost_loaded(acts[:1], {"total_duration_days": None}, cpm_error="a loop in the network")
    assert "a loop in the network" in broken and "None" not in broken


@pytest.mark.parametrize("old, new", [(None, "2027-01-10"), ("2027-01-07", "2027-01-12")])
def test_a_figure_the_older_programme_did_not_keep_is_not_printed_as_none(old, new):
    from types import SimpleNamespace

    from app.core.predefined_reasoning import deliver_schedule
    change = {"project_last_worked_day": {"old": old, "new": new}, "peak_crew": {"old": 4, "new": 4}}
    said = deliver_schedule(SimpleNamespace(data={"schedule_summary": {"activities": 1, "duration_days": 5},
                                                  "wbs": {"change": change}}), False)
    assert f"Project last worked day: {old or 'not known'} before, {new} now." in said
    assert "None before" not in said and "Peak crew" not in said


# ── the progress route and the words the model reads ───────────────────────

@pytest.mark.parametrize("planned, actual, length, delay", [(60, 45, 400, 60.0), (30, 24, 240, 14.4)])
def test_the_progress_route_takes_the_programmes_length(monkeypatch, planned, actual, length, delay):
    import asyncio

    from app.routers import projects as pr
    monkeypatch.setattr(pr, "_owned_or_404", lambda *_a, **_k: {"readiness": {"ready": True}})
    monkeypatch.setitem(pr.block_instances, "construction", ConstructionContainer())

    def ask(**more):
        req = pr.ProgressRequest(planned_percent=planned, actual_percent=actual, **more)
        out = asyncio.run(pr.project_progress("p1", req, {"user_id": "u1"}))
        return out["tracker"]["overall_progress"]
    assert ask(project_duration_days=length)["estimated_delay_days"] == pytest.approx(delay)
    assert ask()["estimated_delay_days"] is None
    with pytest.raises(ValueError):
        pr.ProgressRequest(project_duration_days=0)


@pytest.mark.parametrize("length", ["soon", -200, float("nan")])
@pytest.mark.asyncio
async def test_a_length_that_is_no_length_is_asked_for_again(site, length):
    out = await site.progress_tracker({}, {"planned_percent": 50, "actual_percent": 30, "project_duration_days": length})
    said = out["overall_progress"]
    assert said["estimated_delay_days"] is None and "project_duration_days" in said["estimated_delay_basis"]
    assert "project_duration_days" in ConstructionContainer.progress_tracker.__doc__


@pytest.mark.parametrize("field, false_word", [("project_type", "determines"), ("target_count", "default 200")])
def test_the_tool_text_claims_no_template(field, false_word):
    from types import SimpleNamespace

    from app.agents.core.tools import tool_definitions
    tools = tool_definitions(SimpleNamespace(allowed_blocks=["construction"], can_delegate=False))
    wbs = next(t["function"] for t in tools if t["function"]["name"] == "generate_wbs")
    assert false_word not in wbs["parameters"]["properties"][field]["description"]


@pytest.mark.parametrize("lines, noted", [
    ([(5, "m"), (7, "mts")], "mts"), ([(5, "m2"), (3, "m2"), (4, "frames")], "frames"),
    ([(5, "m2"), (7, "m")], ""), ([(5, "frames"), (7, "frames")], "")])
def test_a_unit_word_nobody_knows_beside_another_is_never_split_silently(lines, noted):
    out = bs.aggregate_lines(_paint(*lines))
    notes = [i["unit_note"] for i in out if i.get("unit_note")]
    assert len(notes) == bool(noted) and all(f"'{noted}'" in n and lines[0][1] in n for n in notes)


@pytest.mark.parametrize("unit, rows, prose, total", [
    ("No", (18, 26), "The sum of the 2 pieces above is 44 Nos.", 44),
    ("lm", (633, 488), "The total of the rows, laid 2 metres deep, is 1,121 m.", 1121)])
def test_a_word_of_the_sentence_is_not_read_as_the_columns_unit(unit, rows, prose, total):
    """The spellings a bill cell uses are not read in an answer's sentences:
    a right total was rewritten where "2 pieces" stood before it."""
    from app.agents.answer_row_totals import reconcile

    table = f"| Item | Qty ({unit}) |\n|---|---|\n| A | {rows[0]} |\n| B | {rows[1]} |\n\n{prose}\n"
    assert sum(rows) == total
    out = reconcile(table)
    assert prose in (out if isinstance(out, str) else out[0])


@pytest.mark.parametrize("token, unit", [("Nos.", "nr"), ("sq.m", "m2"), ("l.m.", "m"), ("tonne", "t"),
                                         ("pieces", "pieces"), ("metres", "metres")])
def test_a_token_in_a_sentence_is_a_unit_or_stays_a_word(token, unit):
    from app.lib.boq_units import sentence_unit
    assert sentence_unit(token) == unit


@pytest.mark.parametrize("calculation, measured, unit", [("cash_flow", "advance_percent", "%"),
                                                         ("mobilization_cost_estimate", "duration_months", "month")])
def test_a_yes_or_no_input_is_shown_with_no_unit(calculation, measured, unit):
    from app.lib import formula_registry
    from app.lib.construction_formulas import describe_calculation_params

    rows = describe_calculation_params(formula_registry.get(calculation).fn, name=calculation)
    flags = [r for r in rows if isinstance(r.get("default"), bool)]
    assert len(flags) >= 2 and all(r["unit"] == "" for r in flags)
    assert next(r for r in rows if r["name"] == measured)["unit"] == unit


@pytest.mark.asyncio
@pytest.mark.parametrize("given, shown", [({}, None), ({"target_count": "30"}, 30), ({"target_count": 7}, 7),
                                          ({"target_count": "many"}, None)])
@pytest.mark.parametrize("leads", [{"Chiller": 150, "Switchgear": 120}, {"Generator": 200}])
async def test_an_activity_count_nobody_gave_is_not_stated(site, given, shown, leads):
    """200 stood in for a count nobody gave, and 7 became 20."""
    out = await site.generate_wbs({}, {
        "start_date": "2026-01-05", "project_type": "data_center",
        "procurement_lead_times": [{"equipment": k, "lead_time_days": v} for k, v in leads.items()], **given})
    assert out["status"] == "success" and out["actual_count"] >= len(leads)
    assert out.get("target_count") == shown and ("target_count" in out) == (shown is not None)


@pytest.mark.parametrize("link", [{"type": "SS"}, {"id": None, "lag": 2}, {"id": ""}])
@pytest.mark.parametrize("other", ["None", "A"])
def test_a_link_that_names_no_activity_is_refused_by_the_activity_it_stands_on(link, other):
    """It was joined to the activity whose id is the word None."""
    out = cpm_network([{"id": other, "duration": 5}, {"id": "B", "duration": 3, "predecessors": [link]}])
    assert "activity B has a predecessor with no id" in out["error"]


@pytest.mark.parametrize("a, b", [(5, 3), (12, 7)])
def test_a_typed_link_that_says_predecessor_id_is_kept(a, b):
    from app.lib.pm_excel import activity_links

    typed = {"links": [{"predecessor_id": "A", "type": "FS", "lag_days": 2}], "predecessors": ["A"]}
    out = cpm_network([{"id": "A", "duration": a},
                       {"id": "B", "duration": b, "predecessors": activity_links(typed)}])
    assert out["project_duration"] == a + 2 + b


# A cell of a programme file that is no number ----------------------------------
def _xer_file(tmp_path, name, cells):
    """One calendar of 10 h; activities A and B; B after A. ``cells`` replaces any written cell."""
    c = {"hours": "10", "a_dur": "100", "b_dur": "50", "lag": "0", "a_pct": "20", "b_rem": "50", **cells}
    path = tmp_path / f"{name}.xer"
    path.write_text("\n".join([
        "%T\tCALENDAR", "%F\tclndr_id\tclndr_name\tday_hr_cnt", f"%R\t1\tSite\t{c['hours']}",
        "%T\tTASK", "%F\ttask_id\ttask_code\ttask_name\tclndr_id\ttarget_drtn_hr_cnt\tremain_drtn_hr_cnt\tphys_complete_pct"
        "\ttotal_float_hr_cnt",
        f"%R\t11\tA\tDig\t1\t{c['a_dur']}\t80\t{c['a_pct']}\t0", f"%R\t12\tB\tPour\t1\t{c['b_dur']}\t{c['b_rem']}\t0\t0",
        "%T\tTASKPRED", "%F\ttask_id\tpred_task_id\tpred_type\tlag_hr_cnt", f"%R\t12\t11\tPR_FS\t{c['lag']}", "%E", ""]),
        encoding="cp1252")
    return str(path)


def _read_xer(path):
    from app.blocks.primavera_parser import PrimaveraParserBlock

    out = asyncio.run(PrimaveraParserBlock().process({"file_path": path}, {}))
    return out, {a["code"]: a for a in out["activities"]}


@pytest.mark.parametrize("cell, written, code, key", [
    ("a_dur", "ten", "A", "original_duration_days"), ("b_dur", "n/a", "B", "original_duration_days"),
    ("b_rem", "tbc", "B", "remaining_duration_days"), ("a_pct", "half", "A", "percent_complete")])
def test_a_programme_cell_that_is_no_number_is_named_and_not_known(tmp_path, cell, written, code, key):
    out, by = _read_xer(_xer_file(tmp_path, "p", {cell: written}))
    assert by[code][key] is None
    assert out["cells_not_read_count"] == 1 and out["cells_not_read"][0]["reads"] == written
    assert f"activity {code}" in out["cells_note"] and repr(written) in out["cells_note"]
    # a network is never worked on 0 days in place of a duration that cannot be read
    if cell.endswith("dur"):
        assert "cpm" not in out and written in out["cpm_error"]
    else:
        assert out["cpm"]["total_duration_days"] == 15


@pytest.mark.parametrize("lag, days, whole", [("20", 2.0, 17), ("", 0.0, 15), ("two days", None, None)])
def test_a_lag_is_read_or_named(tmp_path, lag, days, whole):
    out, by = _read_xer(_xer_file(tmp_path, "p", {"lag": lag}))
    assert by["B"]["predecessors"][0]["lag_days"] == days
    assert (out.get("cpm") or {}).get("total_duration_days") == whole
    if whole is None:
        assert "the link from A to B" in out["cells_note"] and "the link from A to B" in out["cpm_error"]
    else:
        assert "cells_note" not in out and "cells_not_read" not in out


@pytest.mark.parametrize("written, days", [("8,5", 0.85), ("12,5", 1.25), ("1,250", 125.0), ("2,000.0", 200.0), ("", None)])
def test_a_decimal_comma_of_the_machine_that_wrote_the_file_is_a_decimal(tmp_path, written, days):
    _, by = _read_xer(_xer_file(tmp_path, "p", {"a_dur": written}))
    got = by["A"]["original_duration_days"]
    assert got == days if days is None else got == pytest.approx(days)


@pytest.mark.parametrize("hours, given", [("10", 10.0), ("ten", None)])
def test_a_calendar_whose_hours_are_no_number_is_named(tmp_path, hours, given):
    out, by = _read_xer(_xer_file(tmp_path, "p", {"hours": hours}))
    assert by["A"]["hours_per_day"] == given
    assert ("calendar Site" in out.get("cells_note", "")) is (given is None)
    if given is None:
        assert out["cells_not_read_count"] == 1  # one cell, read for two activities


@pytest.mark.parametrize("value", ["inf", "nan", "3 d", "1,2,3"])
def test_xer_number_refuses_what_is_no_number(value):
    from app.lib.pm_computations import xer_number

    with pytest.raises(ValueError):
        xer_number(value)


@pytest.mark.parametrize("cell, shown", [("a_dur", None), ("a_pct", None)])
def test_the_delay_reader_carries_what_was_not_read(tmp_path, monkeypatch, cell, shown):
    # the parser itself, whichever profile the platform was started with
    monkeypatch.setattr(ConstructionContainer, "_get_primavera_parser_block", lambda self: PrimaveraParserBlock())
    got = asyncio.run(ConstructionContainer()._parse_xer_file(_xer_file(tmp_path, "p", {cell: "??"})))
    a = next(x for x in got["activities"] if x["id"] == "A")
    assert a["duration" if cell == "a_dur" else "percent_complete"] is shown
    assert "activity A" in got["cells_note"] and len(got["cells_not_read"]) == 1


@pytest.mark.parametrize("cell, written, named", [("a_dur", "ten", "activity A"), ("lag", "bad", "the link from A to B")])
def test_a_histogram_is_not_worked_from_a_cell_that_is_no_number(tmp_path, cell, written, named):
    from app.containers.construction import ConstructionContainer

    box = ConstructionContainer()
    got = asyncio.run(box.resource_histogram({"schedule_file": _xer_file(tmp_path, "p", {cell: written})}, {}))
    assert got["status"] == "error" and named in got["error"] and repr(written) in got["error"]
    whole = asyncio.run(box.resource_histogram({"schedule_file": _xer_file(tmp_path, "q", {})}, {}))
    assert "not numbers" not in str(whole.get("error"))


@pytest.mark.parametrize("cell, unit", [
    ("Sq. Mtrs", "m2"), ("m\u00b2", "m2"), ("Cu.M", "m3"), ("No's", "nr"), ("Lin. M", "m"), ("Kg.", "kg"), ("Lump Sum", "sum"),
    ("bags", "bag"), ("%", "%"), ("-", ""), ("  ", ""), (None, ""), ("nan", ""),
])
def test_a_bills_unit_cell_is_read_in_every_way_it_is_written(cell, unit):
    from app.lib.boq_units import bill_unit

    assert bill_unit(cell) == unit
