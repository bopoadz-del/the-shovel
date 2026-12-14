"""Tests for pm_computations I/O — Reasoning Engine Plan 6."""

import pytest

from app.lib.pm_computations import parse_xer


_MINIMAL_XER = "\t".join(["%T", "TASK"]) + "\n" + \
    "\t".join(["%F", "task_id", "task_code", "task_name", "target_drtn_hr_cnt"]) + "\n" + \
    "\t".join(["%R", "1001", "A", "Mobilise", "40"]) + "\n" + \
    "\t".join(["%R", "1002", "B", "Excavate", "80"]) + "\n" + \
    "\t".join(["%T", "TASKPRED"]) + "\n" + \
    "\t".join(["%F", "task_id", "pred_task_id", "pred_type", "lag_hr_cnt"]) + "\n" + \
    "\t".join(["%R", "1002", "1001", "PR_FS", "0"]) + "\n" + \
    "%E\n"


def test_parse_xer_reads_activities():
    acts = parse_xer(_MINIMAL_XER)
    assert {a.id for a in acts} == {"A", "B"}
    mob = next(a for a in acts if a.id == "A")
    assert mob.name == "Mobilise"
    assert mob.duration == 5            # 40 hr / 8 hr-per-day


def test_parse_xer_reads_predecessors():
    acts = parse_xer(_MINIMAL_XER)
    exc = next(a for a in acts if a.id == "B")
    assert len(exc.predecessors) == 1
    assert exc.predecessors[0].predecessor_id == "A"


def test_parse_xer_maps_relationship_types():
    xer = _MINIMAL_XER.replace("PR_FS", "PR_SS")
    exc = next(a for a in parse_xer(xer) if a.id == "B")
    from app.schemas.cpm import DependencyType
    assert exc.predecessors[0].type == DependencyType.SS


def test_parse_xer_empty_input_returns_empty_list():
    assert parse_xer("%E\n") == []


def test_parse_xer_survives_non_numeric_duration():
    # A malformed target_drtn_hr_cnt cell must default to 0, not abort parse.
    xer = _MINIMAL_XER.replace(
        "\t".join(["%R", "1001", "A", "Mobilise", "40"]),
        "\t".join(["%R", "1001", "A", "Mobilise", "N/A"]),
    )
    acts = parse_xer(xer)
    assert {a.id for a in acts} == {"A", "B"}
    mob = next(a for a in acts if a.id == "A")
    assert mob.duration == 0            # malformed cell -> 0


def test_parse_xer_survives_non_numeric_lag():
    # A malformed lag_hr_cnt cell must default to 0, not abort parse.
    xer = _MINIMAL_XER.replace(
        "\t".join(["%R", "1002", "1001", "PR_FS", "0"]),
        "\t".join(["%R", "1002", "1001", "PR_FS", "bad"]),
    )
    acts = parse_xer(xer)
    exc = next(a for a in acts if a.id == "B")
    assert exc.predecessors[0].lag == 0


from openpyxl import Workbook

from app.lib.excel_templates import (
    header_row, paint_gantt_row, write_histogram_block,
)


def test_header_row_writes_bold_titles():
    wb = Workbook(); ws = wb.active
    header_row(ws, 1, ["ID", "Name", "Duration"])
    assert ws["A1"].value == "ID"
    assert ws["C1"].value == "Duration"
    assert ws["A1"].font.bold is True


def test_paint_gantt_row_fills_only_the_bar_span():
    wb = Workbook(); ws = wb.active
    # bar from day 2..5 across a 0..9 day grid, starting at column 3
    paint_gantt_row(ws, row=2, first_col=3, start_day=2, end_day=5,
                    total_days=10, is_critical=False)
    # day 0,1 empty; day 2 (col 5) filled; day 5 (col 8) empty (end exclusive)
    assert ws.cell(row=2, column=3).fill.start_color.rgb in (None, "00000000")
    assert ws.cell(row=2, column=5).fill.start_color.rgb is not None
    assert ws.cell(row=2, column=5).fill.start_color.rgb != "00000000"


def test_write_histogram_block_writes_period_totals():
    wb = Workbook(); ws = wb.active
    next_row = write_histogram_block(
        ws, start_row=1,
        periods=[{"label": "W1", "total": 12}, {"label": "W2", "total": 8}],
    )
    assert ws["A2"].value == "W1" and ws["B2"].value == 12
    assert ws["A3"].value == "W2" and ws["B3"].value == 8
    assert next_row == 4            # row after the block


from openpyxl import load_workbook

from app.lib.pm_computations import compute_cpm, write_schedule_excel
from app.schemas.cpm import Activity, CPMInput, Dependency, WorkCalendar


def _chain():
    return [
        Activity(id="A", name="Mob", duration=3),
        Activity(id="B", name="Exc", duration=5,
                 predecessors=[Dependency(predecessor_id="A")]),
        Activity(id="C", name="Fnd", duration=2,
                 predecessors=[Dependency(predecessor_id="B")]),
    ]


def test_write_schedule_excel_creates_a_file(tmp_path):
    out = compute_cpm(CPMInput(activities=_chain()))
    path = tmp_path / "schedule.xlsx"
    written = write_schedule_excel(out, str(path))
    assert written == str(path)
    assert path.exists()


def test_write_schedule_excel_lists_every_activity(tmp_path):
    out = compute_cpm(CPMInput(activities=_chain()))
    path = tmp_path / "schedule.xlsx"
    write_schedule_excel(out, str(path))
    wb = load_workbook(path)
    ws = wb["Schedule"]
    ids = [ws.cell(row=r, column=1).value for r in range(2, 5)]
    assert ids == ["A", "B", "C"]


def test_write_schedule_excel_finish_date_subtracts_one_working_day(tmp_path):
    from datetime import date
    # A: duration 3, start Mon 2026-05-18 -> last working day is Wed 2026-05-20.
    out = compute_cpm(CPMInput(activities=[Activity(id="A", name="X", duration=3)],
                               project_start=date(2026, 5, 18),
                               calendar=WorkCalendar(work_weekdays=[0, 1, 2, 3, 4])))
    path = tmp_path / "s.xlsx"
    write_schedule_excel(out, str(path), calendar=WorkCalendar(work_weekdays=[0, 1, 2, 3, 4]))
    wb = load_workbook(path)
    ws = wb["Schedule"]
    # finish-date column shows the actual last working day, not EF+1.
    finish_cells = [ws.cell(row=2, column=c).value for c in range(1, 12)]
    assert "2026-05-20" in [str(v) for v in finish_cells]



def _last_worked_day(start, work_weekdays, holidays, duration):
    """The date of the ``duration``-th worked day from ``start``, counted on
    the calendar by hand: no call into the code under test."""
    from datetime import timedelta
    day, worked, last = start, 0, None
    while worked < duration:
        if day.weekday() in work_weekdays and day not in holidays:
            worked, last = worked + 1, day
        day += timedelta(days=1)
    return last


_FINISH_WEEKS = [
    # the work ends on the last day of the week: the calendar day before the
    # engine's EF+1 date is a rest day, and in the third case a holiday
    ("sun-thu", [6, 0, 1, 2, 3], [], "2027-01-03", 5),
    ("mon-fri", [0, 1, 2, 3, 4], [], "2027-01-04", 5),
    ("mon-fri-holiday", [0, 1, 2, 3, 4], ["2027-01-07"], "2027-01-04", 3),
    ("six-day", [5, 6, 0, 1, 2, 3], [], "2027-01-02", 6),
]


@pytest.mark.parametrize("label, weekdays, holidays, start, duration", _FINISH_WEEKS,
                         ids=[w[0] for w in _FINISH_WEEKS])
def test_the_early_finish_shown_is_the_last_worked_day_of_the_projects_week(
        tmp_path, label, weekdays, holidays, start, duration):
    """compute_cpm -> write_schedule_excel -> the Early Finish cell. One
    calendar day back from the engine's date lands on a rest day or a holiday
    in every one of these weeks; the sheet must show a worked day."""
    from datetime import date
    calendar = WorkCalendar(work_weekdays=weekdays, holidays=[date.fromisoformat(h) for h in holidays])
    out = compute_cpm(CPMInput(activities=[Activity(id="A", name="X", duration=duration)],
                               project_start=date.fromisoformat(start), calendar=calendar))
    path = tmp_path / f"{label}.xlsx"
    write_schedule_excel(out, str(path), calendar=calendar)
    shown = date.fromisoformat(load_workbook(path)["Schedule"].cell(row=2, column=5).value)
    assert calendar.is_working(shown), shown
    assert shown == _last_worked_day(date.fromisoformat(start), weekdays, calendar.holidays, duration)


@pytest.mark.parametrize("weekdays, start", [([6, 0, 1, 2, 3], "2027-01-03"), ([0, 1, 2, 3, 4], "2027-01-04")])
def test_without_the_week_the_sheet_shows_no_finish_date_and_says_why(tmp_path, weekdays, start):
    from datetime import date
    out = compute_cpm(CPMInput(activities=[Activity(id="A", name="X", duration=5)],
                               project_start=date.fromisoformat(start),
                               calendar=WorkCalendar(work_weekdays=weekdays)))
    path = tmp_path / "s.xlsx"
    write_schedule_excel(out, str(path))
    ws = load_workbook(path)["Schedule"]
    assert not ws.cell(row=2, column=5).value
    assert "working week" in str(ws.cell(row=4, column=1).value)


@pytest.mark.asyncio
@pytest.mark.parametrize("label, weekdays, holidays, start, duration", _FINISH_WEEKS,
                         ids=[w[0] for w in _FINISH_WEEKS])
async def test_the_writer_block_dates_the_finish_on_the_week_the_call_declares(
        label, weekdays, holidays, start, duration):
    """The same chain through the block the platform calls: the declared week
    rides in on the call and reaches the Early Finish cell."""
    from datetime import date

    import app.blocks.schedule_excel_writer as sew
    calendar = WorkCalendar(work_weekdays=weekdays, holidays=[date.fromisoformat(h) for h in holidays])
    out = compute_cpm(CPMInput(activities=[Activity(id="A", name="X", duration=duration)],
                               project_start=date.fromisoformat(start), calendar=calendar))
    res = await sew.ScheduleExcelWriterBlock().process({
        "cpm_output": out.model_dump(mode="json"),
        "meta": {"project": label, "work_weekdays": weekdays, "holidays": holidays},
    })
    assert res.get("status") == "success", res
    shown = date.fromisoformat(load_workbook(res["file_path"])["Schedule"].cell(row=2, column=5).value)
    assert shown == _last_worked_day(date.fromisoformat(start), weekdays, calendar.holidays, duration)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [5, {"mon": True}])
async def test_the_writer_block_refuses_a_week_it_cannot_read(bad):
    import app.blocks.schedule_excel_writer as sew
    out = compute_cpm(CPMInput(activities=[Activity(id="A", name="X", duration=2)]))
    res = await sew.ScheduleExcelWriterBlock().process({
        "cpm_output": out.model_dump(mode="json"), "meta": {"work_weekdays": bad}})
    assert res.get("status") == "error" and "work_weekdays" in str(res.get("error")), res



_DAY_BEFORE = [
    # (week, holidays, a day, the last worked day strictly before it), read off a wall calendar
    ("sun-thu, from a Sunday", [6, 0, 1, 2, 3], [], "2026-03-08", "2026-03-05"),
    ("sun-thu, from a Tuesday", [6, 0, 1, 2, 3], [], "2026-03-10", "2026-03-09"),
    ("mon-fri, from a Monday", [0, 1, 2, 3, 4], [], "2026-03-09", "2026-03-06"),
    ("mon-fri, a holiday on the Friday", [0, 1, 2, 3, 4], ["2026-03-06"], "2026-03-09", "2026-03-05"),
    ("six-day, from a Saturday", [5, 6, 0, 1, 2, 3], [], "2026-03-07", "2026-03-05"),
]


@pytest.mark.parametrize("label, weekdays, holidays, day, expected", _DAY_BEFORE,
                         ids=[c[0] for c in _DAY_BEFORE])
def test_working_day_before_steps_back_over_the_weeks_own_rest_days(label, weekdays, holidays, day, expected):
    """The same Monday gives a Friday on one week and a Thursday on another: the
    answer follows the declared week and its holidays, never a calendar day."""
    from datetime import date
    calendar = WorkCalendar(work_weekdays=weekdays, holidays=[date.fromisoformat(h) for h in holidays])
    before = calendar.working_day_before(date.fromisoformat(day))
    assert before == date.fromisoformat(expected)
    assert calendar.is_working(before) and before < date.fromisoformat(day)
