"""A number of working days is stepped from a date, forward or back, over the
weekly days off the caller names. Dates are invented."""
from __future__ import annotations

import calendar
from datetime import date, timedelta

import pytest

from app.agents.base.formulas.calendar import calendar_date_step
from app.agents.driver import catalogue_files, kernel_packs
from app.agents.driver import sheet as ws
from app.agents.driver.render import render_calculation
from app.lib.construction_formulas import run_calculation
from app.lib.formula_registry import get


def _by_hand(start: str, amount: int, off: set) -> str:
    """The same step taken one day at a time."""
    day, way, left = date.fromisoformat(start), 1 if amount > 0 else -1, abs(amount)
    while left:
        day += timedelta(days=way)
        left -= calendar.day_name[day.weekday()].lower() not in off
    return day.isoformat()


@pytest.mark.parametrize("start,amount,rest,expect", [
    ("2041-03-10", 7, "sunday", "2041-03-18"),            # one day off on the way
    ("2044-02-25", 2, "Friday, Saturday", "2044-02-29"),  # a leap day after two days off
    ("2041-03-15", 1, ["friday"], "2041-03-16"),          # the start is itself a day off
    ("2041-03-18", -7, "sunday", "2041-03-09"),
    ("2045-01-02", -3, ["Saturday", "Sunday"], "2044-12-28"),
])
def test_working_days_step_from_a_date(start, amount, rest, expect):
    out = run_calculation("calendar_date_step", {
        "start_date": start, "amount": amount, "period_unit": "day", "weekdays_off": rest})
    assert out["status"] == "success", out
    assert out["result"]["result_date"] == expect


@pytest.mark.parametrize("start,amount,unit,period,rest,expect", [
    ("2041-03-10", 30, "working days", "working day", "sunday", "2041-04-13"),
    ("2044-02-25", -4, "days", "day", ["friday", "saturday"], "2044-02-21"),
])
def test_a_planned_step_holds_the_date_and_the_next_step_counts_from_it(start, amount, unit, period, rest, expect):
    """The count is written with its unit, as a contract or a user states it."""
    givens = [{"id": "g1", "value": start, "unit": "date"}, {"id": "g2", "value": amount, "unit": unit}]
    entry = "formula:calendar_date_step"
    plan = [{"id": "s1", "entry": entry,
             "inputs": {"start_date": "g1", "amount": "g2", "period_unit": period, "weekdays_off": rest}},
            {"id": "s2", "entry": entry, "inputs": {"start_date": "g1", "end_date": "s1"}}]
    sheet, problems = ws.apply_update(ws.new_sheet("t", "q"), {"givens": givens, "plan": plan})
    assert not problems
    sheet = ws.run_step(ws.run_step(sheet, "s1"), "s2")
    assert ws._step(sheet, "s1")["result"] == {"name": "result_date", "kind": "date", "value": expect, "unit": "date"}
    between = (date.fromisoformat(expect) - date.fromisoformat(start)).days
    assert ws._step(sheet, "s2")["result"] == {"name": "elapsed_days", "value": float(between), "unit": "d"}


@pytest.mark.parametrize("off", [{"sunday"}, {"friday", "saturday"}, {"monday", "wednesday", "thursday"},
                                 {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday"}])
@pytest.mark.parametrize("start", ["2041-03-10", "2044-02-26"])
def test_every_step_is_the_one_taken_a_day_at_a_time(start, off):
    for amount in [n for n in range(-20, 21) if n] + [365, -365]:
        out = calendar_date_step(start, amount=amount, period_unit="day", weekdays_off=sorted(off))
        assert out["result_date"] == _by_hand(start, amount, off), amount


@pytest.mark.parametrize("start,amount,rest", [
    ("2041-03-11", 8, "sunday"), ("2044-02-28", 45, "friday, saturday")])
def test_a_step_and_the_count_of_working_days_agree(start, amount, rest):
    """Both dates counted, from a worked start: the start is the one day more."""
    end = calendar_date_step(start, amount=amount, period_unit="day", weekdays_off=rest)["result_date"]
    assert calendar_date_step(start, end, weekdays_off=rest)["working_days"] == amount + 1


@pytest.mark.parametrize("amount,rest,named", [(60, "fri", "Friday"), (-9, ["sunday", "sat"], "Saturday, Sunday")])
def test_the_model_reads_how_the_first_day_is_counted_and_what_is_left_out(amount, rest, named):
    given = {"start_date": "2041-03-12", "amount": amount, "period_unit": "day", "weekdays_off": rest}
    text = render_calculation(run_calculation("calendar_date_step", given), given, limit=4000)
    assert "the start day is not counted, so working day 1 is the first working day after it" in text
    assert f"Only the weekly days off given ({named}) are left out, never a public holiday." in text


@pytest.mark.parametrize("start,amount,unit,expect", [
    ("2041-03-10", 7, "day", "2041-03-17"), ("2044-02-26", -3, "day", "2044-02-23"),
    ("2044-02-26", 2, "week", "2044-03-11")])
def test_no_day_off_is_assumed(start, amount, unit, expect):
    out = calendar_date_step(start, amount=amount, period_unit=unit)
    assert out["result_date"] == expect
    assert "working" not in out["rule"] and "note" not in out


@pytest.mark.parametrize("start,rest", [("2041-03-10", "sunday"), ("2044-02-29", "friday")])
def test_a_step_of_no_days_is_the_start_date(start, rest):
    for period in ("day", "working day"):
        out = calendar_date_step(start, amount=0, period_unit=period, weekdays_off=rest)
        assert out["result_date"] == start
        assert "working" not in out["rule"]


@pytest.mark.parametrize("start,amount", [("2041-03-10", 3652058), ("0001-01-08", -30)])
def test_a_step_past_the_calendar_is_refused(start, amount):
    out = calendar_date_step(start, amount=amount, period_unit="day", weekdays_off="sunday")
    assert out["error"] == "not_a_date"
    assert "result_date" not in out


@pytest.mark.parametrize("entry", [
    lambda: next(x for x in kernel_packs.load()["kernel:base"]["formulas"] if x["id"] == "formula:calendar_date_step")["purpose"],
    lambda: catalogue_files.load()["formula:calendar_date_step"]["hints"]["purpose"]])
def test_the_words_the_model_reads_offer_the_step_and_do_not_forbid_it(entry):
    words = entry()
    assert "a whole number of days, working days, weeks" in words and "(working days need weekdays_off)" in words
    assert "not passed to this calculator" not in words


@pytest.mark.parametrize("shown,amount,expect", [
    ("7 with weekdays_off sunday is result_date 2041-03-18", 7, "2041-03-18"),
    ("a negative amount steps back", -7, "2041-03-02")])
def test_the_example_the_model_is_shown_runs(shown, amount, expect):
    use = get("calendar_date_step").when_to_use
    assert shown in use and "period_unit=working day and weekdays_off" in use
    out = calendar_date_step("2041-03-10", amount=amount, period_unit="working day", weekdays_off="sunday")
    assert out["result_date"] == expect
