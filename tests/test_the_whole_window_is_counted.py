"""A task's dates give every day it has, and a cash flow runs on to the last
payment received. Figures are invented."""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.agents.base.formulas.calendar import _days_off, _worked, calendar_date_step
from app.agents.hats.planning.formulas.project_control import cash_flow
from tests.conftest import requires_construction_kit


def _by_hand(start: str, days: int, off: set) -> int:
    first = date.fromisoformat(start)
    return sum((first + timedelta(days=i)).strftime("%A").lower() not in off for i in range(days))


@pytest.mark.parametrize("start,end,both", [
    ("2041-03-10", "2041-03-19", 10),
    ("2044-02-27", "2044-03-01", 4),
    ("2041-07-05", "2041-07-05", 1),
])
def test_both_dates_are_counted_beside_the_elapsed_days(start, end, both):
    out = calendar_date_step(start, end)
    assert out["days_counting_both_dates"] == both
    assert out["elapsed_days"] == both - 1
    assert "working_days" not in out  # no day off is assumed


@pytest.mark.parametrize("start,end,rest,off", [
    ("2041-03-10", "2041-03-19", "sunday", {"sunday"}),
    ("2041-03-11", "2041-04-25", ["Friday"], {"friday"}),
    ("2044-02-27", "2044-03-12", "Friday, Saturday", {"friday", "saturday"}),
])
def test_the_named_days_off_are_left_out(start, end, rest, off):
    out = calendar_date_step(start, end, weekdays_off=rest)
    assert out["working_days"] == _by_hand(start, out["days_counting_both_dates"], off)
    assert out["working_days"] < out["days_counting_both_dates"]


@pytest.mark.parametrize("start,end", [("2041-03-19", "2041-03-10"), ("2044-03-01", "2044-02-29")])
def test_a_finish_before_the_start_gives_no_window(start, end):
    out = calendar_date_step(start, end, weekdays_off="friday")
    assert out["elapsed_days"] < 0
    assert "days_counting_both_dates" not in out and "working_days" not in out


@pytest.mark.parametrize("arguments,asked", [
    ({"end_date": "2041-03-19", "weekdays_off": "weekend"}, "weekdays_off"),
    ({"amount": 3, "period_unit": "day", "weekdays_off": "weekend"}, "weekdays_off"),
    ({"amount": 3, "period_unit": "week", "weekdays_off": "friday"}, "period_unit"),
    ({"amount": -2, "period_unit": "month", "weekdays_off": "sunday"}, "period_unit"),
    ({"amount": 3, "period_unit": "day", "weekdays_off": "mon tue wed thu fri sat sun"}, "weekdays_off"),
    ({"amount": 3, "period_unit": "working day"}, "weekdays_off"),
    ({"amount": -8, "period_unit": "Working day", "weekdays_off": []}, "weekdays_off"),
])
def test_days_off_that_cannot_be_used_are_asked_about(arguments, asked):
    out = calendar_date_step("2041-03-10", **arguments)
    assert out["needs_input"] == [asked]


@pytest.mark.parametrize("given,numbers", [
    ("Friday, saturday", [4, 5]), (["Sunday", "sunday"], [6]), ("fri sat", [4, 5]), ("", []), (None, []), ([], []),
])
def test_days_off_are_read_by_name_once_each(given, numbers):
    assert _days_off(given) == (numbers, None)


@pytest.mark.parametrize("days,off,worked", [(14, [4], 12), (9, [6], 7), (3, [], 3)])
def test_worked_days_from_a_sunday(days, off, worked):
    assert _worked(date(2041, 3, 10), days, off) == worked


CASES = [
    # value, cost, advance, retention, lag days, months, last cumulative
    ([100.0, 200.0, 200.0], [80.0, 150.0, 150.0], 10, 5, 45, 5, 120.0),
    ([300.0, 500.0], [270.0, 450.0], 0, 10, 90, 5, 80.0),
    ([400.0, 400.0], [300.0, 300.0], 20, 0, 0, 2, 200.0),
]


@pytest.mark.parametrize("value,cost,advance,retention,lag,months,last", CASES)
def test_the_cash_rows_run_on_until_every_payment_is_in(value, cost, advance, retention, lag, months, last):
    out = cash_flow(value, cost, advance, retention, lag)
    rows = out["monthly_cash"]
    assert [row["month"] for row in rows] == list(range(1, months + 1))
    assert sum(row["work_value"] for row in rows) == pytest.approx(sum(value))
    assert sum(row["cost"] for row in rows) == pytest.approx(sum(cost))
    assert sum(row["certified"] for row in rows) == pytest.approx(out["check_valuation"])
    assert sum(row["cash_in"] for row in rows) == pytest.approx(out["check_valuation"])
    running = out["advance_payment"]
    for row in rows:
        assert row["net_cash"] == pytest.approx(row["cash_in"] - row["cost"])
        running += row["net_cash"]
        assert row["cumulative_cash"] == pytest.approx(running)
    assert rows[-1]["cumulative_cash"] == pytest.approx(last)


@pytest.mark.parametrize("value,cost,advance,retention,lag,months,last", CASES)
def test_the_peak_is_the_lowest_row(value, cost, advance, retention, lag, months, last):
    out = cash_flow(value, cost, advance, retention, lag)
    lowest = min(row["cumulative_cash"] for row in out["monthly_cash"])
    assert out["peak_funding_requirement"] == pytest.approx(max(0.0, -lowest))


@pytest.mark.parametrize("given", ["", None, []])
def test_no_days_off_given_does_not_stop_a_period_being_added(given):
    assert calendar_date_step("2041-03-10", amount=3, period_unit="day", weekdays_off=given)["result_date"] == "2041-03-13"


@pytest.mark.parametrize("value,cost,advance,retention,lag", [
    ([100, 100], [100, 100], 60, 50, 60),
    ([40, 80, 120], [70, 90, 60], 55, 48, 90),
])
def test_the_peak_holds_when_money_goes_back_after_the_work(value, cost, advance, retention, lag):
    out = cash_flow(value, cost, advance, retention, lag)
    assert out["peak_funding_requirement"] == max(0, -min(row["cumulative_cash"] for row in out["monthly_cash"]))


@requires_construction_kit
@pytest.mark.parametrize("months,lag,rows", [(12, 60, 14), (24, 45, 26), (36, 60, 38)])
def test_every_cash_row_reaches_the_model(months, lag, rows):
    """The table as the model reads it, not only as the calculator returns it."""
    from app.agents.driver import loop
    from app.agents.driver.render import render_calculation
    from app.lib.construction_formulas import run_calculation

    given = {"monthly_value": [100 + m for m in range(months)], "monthly_cost": [95] * months,
             "advance_percent": 5, "retention_percent": 10, "payment_lag_days": lag}
    envelope = run_calculation("cash_flow", given)
    text = render_calculation(envelope, given, limit=loop._TOOL_RESULT_CHARS)
    table = [line for line in text.splitlines() if line.startswith("| ") and line.split("|")[1].strip().isdigit()]
    assert [int(line.split("|")[1]) for line in table] == list(range(1, rows + 1))
    assert "left out" not in text
