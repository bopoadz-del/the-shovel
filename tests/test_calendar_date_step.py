"""calendar_date_step, registered in app.agents.base.formulas.calendar.

The public path is run_calculation, the same entry construction_calc uses.
Figures are invented. On a tree with no date formula every case fails as an
unknown calculation.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation

_RULE = (
    "elapsed difference: the start day is not counted and the end day is; "
    "a month or a year keeps the same day of the month, or the last day of "
    "a shorter month"
)


def _run(params):
    return run_calculation("calendar_date_step", params)


@pytest.mark.parametrize("start,end,days", [
    ("2041-03-10", "2041-04-09", 30),
    ("2044-02-01", "2044-03-01", 29),
])
def test_days_between_two_dates_are_the_elapsed_difference(start, end, days):
    out = _run({"start_date": start, "end_date": end})
    assert out["status"] == "success", out
    assert out["result"]["elapsed_days"] == days
    assert out["result"]["rule"] == _RULE
    assert "result_date" not in out["result"]


@pytest.mark.parametrize("start,end,days", [
    ("2041-04-09", "2041-03-10", -30),
    ("2044-03-01", "2044-02-01", -29),
])
def test_an_end_before_the_start_is_a_negative_difference(start, end, days):
    out = _run({"start_date": start, "end_date": end})
    assert out["status"] == "success", out
    assert out["result"]["elapsed_days"] == days
    assert out["result"]["rule"] == _RULE


@pytest.mark.parametrize("start,amount,unit,expect", [
    ("2041-03-10", 45, "day", "2041-04-24"),
    ("2043-12-20", 20, "day", "2044-01-09"),
])
def test_a_date_plus_whole_days_crosses_a_month_or_a_year(start, amount, unit, expect):
    out = _run({"start_date": start, "amount": amount, "period_unit": unit})
    assert out["status"] == "success", out
    assert out["result"]["result_date"] == expect
    assert out["result"]["rule"] == _RULE
    assert "elapsed_days" not in out["result"]


@pytest.mark.parametrize("start,amount,unit,expect", [
    ("2041-03-10", 2, "week", "2041-03-24"),
    ("2041-03-10", -1, "week", "2041-03-03"),
])
def test_a_date_plus_or_minus_whole_weeks(start, amount, unit, expect):
    out = _run({"start_date": start, "amount": amount, "period_unit": unit})
    assert out["status"] == "success", out
    assert out["result"]["result_date"] == expect


@pytest.mark.parametrize("start,amount,unit,expect", [
    ("2041-01-31", 1, "month", "2041-02-28"),
    ("2044-01-31", 1, "month", "2044-02-29"),
    ("2044-02-29", 1, "year", "2045-02-28"),
    ("2041-03-31", -1, "month", "2041-02-28"),
])
def test_a_month_or_a_year_keeps_the_day_or_the_last_day(start, amount, unit, expect):
    out = _run({"start_date": start, "amount": amount, "period_unit": unit})
    assert out["status"] == "success", out
    assert out["result"]["result_date"] == expect
    assert out["result"]["rule"] == _RULE


@pytest.mark.parametrize("start,amount,unit,expect", [
    ("2041-05-01", -10, "day", "2041-04-21"),
    ("2044-03-01", -1, "year", "2043-03-01"),
])
def test_a_negative_period_steps_backward(start, amount, unit, expect):
    out = _run({"start_date": start, "amount": amount, "period_unit": unit})
    assert out["status"] == "success", out
    assert out["result"]["result_date"] == expect


@pytest.mark.parametrize("unit,amount,expect", [
    (" day ", 45, "2041-04-24"),
    ("Week", 1, "2041-03-17"),
])
def test_a_known_period_in_either_case_is_not_refused(unit, amount, expect):
    out = _run({"start_date": "2041-03-10", "amount": amount, "period_unit": unit})
    assert out["status"] == "success", out
    assert out["result"]["result_date"] == expect
    assert "unknown_unit" not in str(out.get("error") or "")


@pytest.mark.parametrize("amount,unit", [
    (3000000, "day"),
    (-3000000, "week"),
    (120000, "month"),
    (-12000, "year"),
])
def test_a_shift_that_leaves_the_calendar_is_refused(amount, unit):
    out = _run({"start_date": "2041-03-10", "amount": amount, "period_unit": unit})
    found = "not_a_date" if "not_a_date" in str(out.get("error") or "") else ""
    assert out.get("needs_input") is True, out
    assert out.get("status") != "success", out
    assert out.get("raised") is not True, out
    assert found == "not_a_date", out


@pytest.mark.parametrize("params,reason", [
    ({"start_date": "2041-02-30", "end_date": "2041-03-10"}, "not_a_date"),
    ({"start_date": "2044-01-31", "end_date": "2044-02-30"}, "not_a_date"),
    ({"start_date": "20410210", "amount": 1, "period_unit": "day"}, "not_a_date"),
    ({"start_date": "2041-W10-1", "amount": 1, "period_unit": "day"}, "not_a_date"),
    ({"start_date": "2041-03-10", "amount": 1.25, "period_unit": "day"}, "not_whole"),
    ({"start_date": "2044-02-01", "amount": -2.5, "period_unit": "month"}, "not_whole"),
    ({"start_date": "2041-03-10", "amount": 1, "period_unit": "fortnightly"}, "unknown_unit"),
    ({"start_date": "2043-12-20", "amount": 2, "period_unit": "quarter"}, "unknown_unit"),
    ({"start_date": "2041-03-10", "end_date": "2041-04-09", "amount": 45, "period_unit": "day"}, "both_given"),
    ({"start_date": "2044-02-01", "end_date": "2044-03-01", "amount": 1}, "both_given"),
    ({"start_date": "2041-03-10"}, "neither_given"),
    ({"start_date": "2044-02-29"}, "neither_given"),
])
def test_a_date_step_refuses_instead_of_guessing(params, reason):
    out = _run(params)
    named = [row.get("reason") for row in out.get("rejected") or [] if isinstance(row, dict)]
    found = reason if reason in str(out.get("error") or "") or reason in named else ""
    assert out.get("needs_input") is True, out
    assert out.get("status") != "success", out
    assert out.get("raised") is not True, out
    assert found == reason, out


@pytest.mark.parametrize("start,end,unit", [
    ("2041-03-10", "2041-03-11", "day"),
    ("2044-02-01", "2044-03-01", "week"),
])
def test_an_end_date_with_a_period_and_no_amount_is_refused(start, end, unit):
    out = _run({"start_date": start, "end_date": end, "period_unit": unit})
    said = "period_unit only applies with amount"
    found = said if said in str(out.get("error") or "") else ""
    assert out.get("needs_input") is True, out
    assert out.get("status") != "success", out
    assert out.get("result") is None, out
    assert out.get("raised") is not True, out
    assert found == said, out
    # The period unit was supplied; the refusal asks for the missing amount,
    # never for an input the caller already gave.
    assert out.get("missing") == ["amount"], out
    question = str(out.get("question") or "")
    assert "period count" in question, out
    assert "What period unit should I use" not in question, out


@pytest.mark.parametrize("start,end,days", [
    ("2041-03-10", "2041-04-09", 30),
    ("2044-02-01", "2044-03-01", 29),
])
def test_an_end_date_alone_still_counts_the_days(start, end, days):
    out = _run({"start_date": start, "end_date": end})
    assert out["status"] == "success", out
    assert out["result"]["elapsed_days"] == days


@pytest.mark.parametrize("start,amount,unit,expect_date,end,days", [
    ("2041-03-10", 30, "day", "2041-04-09", "2041-04-09", 30),
    ("2044-12-20", 2, "week", "2045-01-03", "2045-01-03", 14),
])
def test_the_declared_when_to_use_covers_period_counting_and_its_example_runs(
        start, amount, unit, expect_date, end, days):
    from app.lib.formula_registry import get

    spec = get("calendar_date_step")
    assert spec is not None
    use = spec.when_to_use
    # The hint says any date derived by adding or counting a period goes
    # through the formula, never through prose arithmetic.
    assert "adding or counting a period" in use
    assert "never by prose arithmetic" in use
    # The worked example the hint shows is the one that is run first below.
    for token in ("2041-03-10", "2041-04-09", "amount=30", "period_unit=day",
                  "result_date 2041-04-09", "elapsed_days 30"):
        assert token in use, token
    stepped = _run({"start_date": start, "amount": amount, "period_unit": unit})
    assert stepped["status"] == "success", stepped
    assert stepped["result"]["result_date"] == expect_date
    counted = _run({"start_date": start, "end_date": end})
    assert counted["status"] == "success", counted
    assert counted["result"]["elapsed_days"] == days
