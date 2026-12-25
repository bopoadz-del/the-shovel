"""A programme file is read as it is: its own working hours, its links, and what it
does not state left out (25 Dec 2026: a blank float came back as 999 days, the
planned start as the status date, a 10 hour day as 8, and no link at all)."""
import asyncio

import pytest


def _xer(tasks, links=(), hours="10", recalc="", labour=()):
    """``tasks``: code, hours, float hours or "". One calendar of ``hours``."""
    lines = ["ERMHDR\t20.12", "%T\tPROJECT", "%F\tproj_id\tproj_short_name\tplan_start_date\tlast_recalc_date",
             f"%R\t1\tP\t2041-02-01 08:00\t{recalc}",
             "%T\tCALENDAR", "%F\tclndr_id\tclndr_name\tday_hr_cnt", f"%R\tC1\tSite\t{hours}",
             "%T\tTASK", "%F\ttask_id\ttask_code\ttask_name\tclndr_id\ttarget_drtn_hr_cnt\ttotal_float_hr_cnt"
             "\tearly_start_date\tearly_end_date"]
    ids = {}
    for n, (code, hrs, tf) in enumerate(tasks):
        ids[code] = str(100 + n)
        lines.append(f"%R\t{100 + n}\t{code}\tWork {code}\tC1\t{hrs}\t{tf}\t2041-02-0{n + 1} 08:00\t2041-02-0{n + 2} 17:00")
    lines += ["%T\tTASKPRED", "%F\ttask_id\tpred_task_id\tpred_type\tlag_hr_cnt"]
    lines += [f"%R\t{ids[after]}\t{ids[before]}\t{kind}\t{lag}" for after, before, kind, lag in links]
    if labour:
        lines += ["%T\tRSRC", "%F\trsrc_id\trsrc_name\trsrc_short_name\trsrc_type", "%R\tL\tLabour\tLab\tRT_Labor",
                  "%T\tTASKRSRC", "%F\ttask_id\trsrc_id\ttarget_qty"]
        lines += [f"%R\t{ids[code]}\tL\t{qty}" for code, qty in labour]
    return "\n".join(lines + ["%E", ""])


TASKS = [("A", 100, ""), ("B", 50, ""), ("C", 20, "")]
LINKS = [("B", "A", "PR_FS", 20), ("C", "A", "PR_SS", 0)]


def _run(tmp_path, text, **params):
    from app.blocks.primavera_parser import PrimaveraParserBlock

    path = tmp_path / "p.xer"
    path.write_text(text, encoding="cp1252")
    return asyncio.run(PrimaveraParserBlock().process({"file_path": str(path)}, params))


def _by_code(out):
    return {a["code"]: a for a in out["activities"]}


@pytest.mark.parametrize("hours, days", [("10", 10.0), ("8", 12.5), ("12.5", 8.0)])
def test_days_are_the_files_own_working_days(tmp_path, hours, days):
    a = _by_code(_run(tmp_path, _xer([("A", 100, 50)], hours=hours)))["A"]
    assert a["original_duration_days"] == days and a["total_float_days"] == pytest.approx(days / 2, abs=0.06)
    assert a["hours_per_day"] == float(hours) and a["calendar"] == "Site"


def test_a_calendar_with_no_hours_is_not_given_any(tmp_path):
    a = _by_code(_run(tmp_path, _xer([("A", 80, 8)], hours="")))["A"]
    assert a["hours_per_day"] is None and a["original_duration_days"] == 10 and a["total_float_days"] == 1


@pytest.mark.parametrize("hours, days", [(30, 3), (45, 4.5)])
def test_a_blank_float_is_not_known_and_never_low(tmp_path, hours, days):
    out = _run(tmp_path, _xer([("A", 100, ""), ("B", 50, 0), ("C", 50, hours)]))
    assert [_by_code(out)[c]["total_float_days"] for c in "ABC"] == [None, 0, days]
    assert [a["code"] for a in out["low_float_activities"]] == ["B"]


@pytest.mark.parametrize("kind, lag, days", [("FS", 20, 2.0), ("FF", 35, 3.5)])
def test_each_link_comes_with_its_type_and_lag(tmp_path, kind, lag, days):
    rows = _by_code(_run(tmp_path, _xer(TASKS, [("B", "A", f"PR_{kind}", lag), LINKS[1]])))
    assert rows["A"]["predecessors"] == []
    assert rows["B"]["predecessors"] == [{"code": "A", "type": kind, "lag_days": days}]
    assert rows["C"]["predecessors"] == [{"code": "A", "type": "SS", "lag_days": 0.0}]


def test_the_network_counts_the_lag_on_the_same_day(tmp_path):
    cpm = _run(tmp_path, _xer(TASKS, LINKS))["cpm"]
    assert cpm["total_duration_days"] == 10 + 2 + 5 and cpm["critical_path_activity_ids"] == ["A", "B"]


@pytest.mark.parametrize("recalc, stated", [("", None), ("2041-03-01 00:00", "2041-03-01")])
def test_the_status_date_is_the_files_or_nothing(tmp_path, recalc, stated):
    project = _run(tmp_path, _xer(TASKS, recalc=recalc))["schedule_data"]["project"]
    assert project["data_date"] == stated and project["planned_start"] == "2041-02-01"


def _box():
    """The container with the real programme reader in hand, so it is there
    whether or not the kit that registers it is switched on."""
    from app.blocks.primavera_parser import PrimaveraParserBlock
    from app.containers.construction import ConstructionContainer

    box = ConstructionContainer()
    box._get_primavera_parser_block = PrimaveraParserBlock
    return box


def _container(tmp_path, text, action, **params):
    path = tmp_path / "p.xer"
    path.write_text(text, encoding="cp1252")
    box = _box()
    return asyncio.run(getattr(box, action)({"schedule_file": str(path)}, params))


def test_a_look_ahead_says_not_known_and_counts_from_today_out_loud(tmp_path):
    mixed = _container(tmp_path, _xer([("A", 100, ""), ("B", 50, 0)]), "look_ahead", as_of="2041-02-01")
    got = {a["code"]: (a["total_float_days"], a["is_critical"]) for a in mixed["activities"]}
    assert got == {"A": (None, None), "B": (0, True)} and "today" not in mixed["note"]
    assert "counted from today" in _container(tmp_path, _xer(TASKS), "look_ahead")["note"]


@pytest.mark.parametrize("last, critical", [(20, {"A": True, "B": True, "C": False}),
                                            (200, {"A": True, "B": False, "C": True})])
def test_a_file_with_links_and_no_float_has_the_float_of_its_links(tmp_path, last, critical):
    text = _xer([*TASKS[:2], ("C", last, "")], LINKS)     # C starts with A: 2 days ends early, 20 days ends last
    got = _container(tmp_path, text, "look_ahead", as_of="2041-02-01")["activities"]
    assert {a["code"]: a["is_critical"] for a in got} == critical


@pytest.mark.parametrize("hours, people, said", [("10", 2, "Site 10 h a day"), ("", 2.5, "8 hours a day where the file")])
def test_people_are_the_hours_over_the_activitys_own_day(tmp_path, hours, people, said):
    # 200 man-hours on 100 hours of work: 10 days of 10 h, or 12 (rounded) of 8 h.
    out = _container(tmp_path, _xer([("A", 100, "")], hours=hours, labour=[("A", 200)]), "resource_histogram",
                     work_weekdays=[0, 1, 2, 3, 4])
    assert out["total_manhours"] == 200 and said in out["note"]
    days = {"10": 10, "": 12}[hours]
    assert out["peak_total"] == pytest.approx(200 / days / (float(hours) if hours else 8), abs=0.01)


@pytest.mark.parametrize("given, kept", [({"critical": True}, True), ({"critical": False}, False), ({}, None),
                                         ({"total_float": 4}, False), ({"total_float": 0}, True)])
def test_critical_as_given_in_the_message_is_kept(given, kept):
    from app.containers.construction import ConstructionContainer

    out = asyncio.run(ConstructionContainer().look_ahead({"activities": [
        {"start": "2041-02-01", "finish": "2041-02-05", "name": "Pour", **given}]}, {"as_of": "2041-02-01"}))
    assert [a["is_critical"] for a in out["activities"]] == [kept]


@pytest.mark.parametrize("stated", [3, 4])
def test_no_stated_float_is_no_critical_path_and_no_risk(stated):
    from app.containers.construction import ConstructionContainer

    box = ConstructionContainer()
    got = box._calculate_cpm({"activities": [{"id": "A", "total_float": None}, {"id": "B"}]})
    assert got["critical_path"] == [] and got["average_float"] is None
    assert box._analyze_schedule_risks(got) == [] and box._generate_schedule_recommendations(got, None) == []
    one = box._calculate_cpm({"activities": [{"id": "A", "total_float": None}, {"id": "B", "total_float": stated}]}, 5)
    assert one["critical_path"] == ["B"] and one["average_float"] == stated
    assert [a["id"] for a in one["near_critical_activities"]] == ["B"]


@pytest.mark.parametrize("written,days,warned", [
    ("40", 4.0, False), ("1,000", 100.0, False), ("-15", -1.5, False),
    ("", None, False), (None, None, False), ("ten", None, True), ("n/a", None, True)])
def test_hours_that_are_no_number_are_not_stated_and_the_log_says_so(written, days, warned, caplog):
    from app.blocks.primavera_parser import _stated_days
    with caplog.at_level("WARNING", logger="app.blocks.primavera_parser"):
        assert _stated_days(written, 10.0) == days
    assert [str(written) in r.getMessage() for r in caplog.records] == ([True] if warned else [])


@pytest.mark.parametrize("hours", ["10", "12.5"])
def test_a_file_with_calendars_and_no_activity_gives_its_calendars_and_no_rows(hours):
    from app.lib.pm_computations import parse_xer_full

    # An assignment of work the file does not hold is no row of it.
    left_over = "%T\tTASKRSRC\n%F\ttask_id\trsrc_id\ttarget_qty\n%R\t100\tL\t40\n%E\n"
    out = parse_xer_full(_xer([], hours=hours).replace("%E\n", left_over))
    assert out["calendars_parsed"]["C1"]["hours_per_day"] == float(hours)
    assert {k: v for k, v in out.items() if k != "calendars_parsed"} == {
        "activities": [], "task_resources": [], "resources": {}, "network_not_known": [], "work_not_known": []}


@pytest.mark.parametrize("calendars, said", [
    ({"C1": {"name": "Site", "hours_per_day": 10.0, "hours_given": True}},
     "People are the man-hours over each activity's own calendar day (Site 10 h a day)."),
    ({"C1": {"name": "Site", "hours_per_day": 10.0, "hours_given": True},
      "C2": {"name": "Yard", "hours_per_day": 8.0, "hours_given": False}},
     "People are worked on 8 hours a day where the file states no working day; the file states Site 10 h a day."),
    ({}, "People are worked on 8 hours a day where the file states no working day.")])
def test_the_working_day_of_a_head_count_is_the_files_or_is_said_to_be_assumed(calendars, said):
    from app.containers.construction.schedule import _hours_said

    assert _hours_said(calendars) == said


@pytest.mark.parametrize("average, risks", [(1.5, 1), (0.0, 1), (2.0, 0), (None, 0)])
def test_only_a_low_float_that_is_known_is_a_risk(average, risks):
    from app.containers.construction import ConstructionContainer

    assert len(ConstructionContainer()._analyze_schedule_risks({"average_float": average})) == risks


@pytest.mark.parametrize("floats, given", [((30, 0), [3.0, 0.0]), (("", 45), [None, 4.5])])
def test_the_programme_reader_hands_on_the_floats_the_file_states(tmp_path, monkeypatch, floats, given):
    box = _box()
    path = tmp_path / "p.xer"
    path.write_text(_xer([("A", 100, floats[0]), ("B", 50, floats[1])]), encoding="cp1252")
    out = asyncio.run(box._parse_xer_file(str(path)))
    assert [a["total_float"] for a in out["activities"]] == given
    assert [a["is_critical"] for a in out["activities"]] == [None if g is None else g <= 0 for g in given]
    monkeypatch.setattr(box, "_get_primavera_parser_block", lambda: None)
    refused = asyncio.run(box._parse_xer_file(str(path)))
    assert refused["status"] == "error" and refused["error"].startswith("primavera_parser block unavailable")


@pytest.mark.parametrize("row, hours, days", [
    ({"target_drtn_hr_cnt": "100"}, 10, 10), ({"orig_dur": "40"}, 10, 4), ({"target_drtn_hr_cnt": " ", "orig_dur": "60"}, 12, 5),
    ({}, 10, None), ({"target_drtn_hr_cnt": "long"}, 10, None), ({"target_drtn_hr_cnt": "0"}, 10, 0)])
def test_a_duration_is_read_from_the_older_column_when_the_newer_is_blank(row, hours, days):
    from app.blocks.primavera_parser import _orig_dur_days

    assert _orig_dur_days(row, hours) == days


@pytest.mark.parametrize("rows, name, status_date", [
    ([], None, None), ([{"proj_short_name": "Quay", "last_recalc_date": "2041-03-01 00:00"}], "Quay", "2041-03-01"),
    ([{"proj_short_name": "Pier", "plan_start_date": "2041-02-01 08:00"}], "Pier", None)])
def test_a_file_with_no_project_states_none(rows, name, status_date):
    from app.blocks.primavera_parser import PrimaveraParserBlock

    out = PrimaveraParserBlock()._extract_project({"PROJECT": rows})
    assert (out == {}) is (not rows)
    assert (out.get("name"), out.get("data_date")) == (name, status_date)


@pytest.mark.parametrize("average, late, said", [
    (1.5, 0, ["Schedule is tightly constrained"]), (0.0, 9, ["Schedule is tightly constrained", "Significant delays detected"]),
    (3.0, 8, ["Significant delays detected"]), (None, 7, [])])
def test_advice_on_float_needs_a_float_that_is_known(average, late, said):
    from app.containers.construction import ConstructionContainer

    got = ConstructionContainer()._generate_schedule_recommendations({"average_float": average}, {"total_delay_days": late})
    assert [g.split(" - ")[0] for g in got] == said
