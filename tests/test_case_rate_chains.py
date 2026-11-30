"""Incident rate in chains: timesheet hours into the rate into a comparison.

``case_rate_per_hours_worked`` is cases x base / hours worked, with the base
(the hours the rate is stated per) a required input. Every test here is a
chain (owner rule: no test of one formula alone): the hours worked are the
total of timesheet figures summed with ``arithmetic_step``, the rate is taken
on that total, and the rates are then compared with ``arithmetic_step``. Each
step runs through ``run_calculation`` (the entry ``construction_calc`` uses)
and the named output of one step is typed into the named input of the next.

Every expected value is a hand calculation written beside its row; none was
copied from the product's output. All inputs are invented numbers; no
project, person or document is named. Each decision has one input each way.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation
from app.agents.hats.safety.formulas import construction_formulas_safety as safety_formulas

_RATE = "case_rate_per_hours_worked"


def _env(name: str, params: dict) -> dict:
    return run_calculation(name, params)


def _ok(name: str, params: dict) -> dict:
    env = _env(name, params)
    assert env.get("status") == "success", (name, env)
    return env["result"]


def _timesheet_total(hours: list) -> float:
    """The hours worked: the timesheet figures summed one step at a time."""
    total = hours[0]
    for h in hours[1:]:
        total = _ok("arithmetic_step", {"operator": "add", "a": total, "b": h,
                                        "a_unit": "man-hour", "b_unit": "man-hour"})["result"]
    return total


# --------------------------------------- two periods -> two rates -> the change
# rate = cases x base / total hours; change = this period's rate - last period's.

@pytest.mark.parametrize(
    "last_hours, last_cases, this_hours, this_cases, base, last_rate, this_rate, change", [
        # last: 150,000 + 90,000 = 240,000 h; 3 x 200,000 / 240,000 = 2.5
        # this: 200,000 + 120,000 + 80,000 = 400,000 h; 4 x 200,000 / 400,000 = 2.0
        # change = 2.0 - 2.5 = -0.5 (fewer cases per base hours: better)
        ([150_000, 90_000], 3, [200_000, 120_000, 80_000], 4, 200_000, 2.5, 2.0, -0.5),
        # last: 500,000 + 300,000 = 800,000 h; 2 x 1,000,000 / 800,000 = 2.5
        # this: 250,000 + 250,000 = 500,000 h; 3 x 1,000,000 / 500,000 = 6.0
        # change = 6.0 - 2.5 = +3.5 (worse)
        ([500_000, 300_000], 2, [250_000, 250_000], 3, 1_000_000, 2.5, 6.0, 3.5),
    ])
def test_timesheet_totals_then_two_rates_then_the_change(last_hours, last_cases, this_hours,
                                                         this_cases, base, last_rate,
                                                         this_rate, change):
    last = _ok(_RATE, {"cases": last_cases, "hours_worked": _timesheet_total(last_hours),
                       "base_hours": base})
    this = _ok(_RATE, {"cases": this_cases, "hours_worked": _timesheet_total(this_hours),
                       "base_hours": base})
    assert last["rate"] == pytest.approx(last_rate, abs=1e-9)
    assert this["rate"] == pytest.approx(this_rate, abs=1e-9)
    assert this["hours_worked"] == pytest.approx(sum(this_hours))
    assert this["base_hours"] == base
    assert this["cases"] == this_cases
    diff = _ok("arithmetic_step", {"operator": "subtract", "a": this["rate"],
                                   "b": last["rate"]})["result"]
    assert diff == pytest.approx(change, abs=1e-9)


# ------------------------------------- one total, two bases -> the ratio of rates
# The base is an input, never assumed: the same cases and hours stated per two
# bases give rates whose ratio is the ratio of the bases.

@pytest.mark.parametrize(
    "hours, cases, base_a, base_b, rate_a, rate_b, ratio", [
        # 300,000 + 300,000 = 600,000 h; 3 x 200,000 / 600,000 = 1.0;
        # 3 x 1,000,000 / 600,000 = 5.0; 5.0 / 1.0 = 5
        ([300_000, 300_000], 3, 200_000, 1_000_000, 1.0, 5.0, 5.0),
        # 40,000 + 40,000 = 80,000 h; 2 x 100,000 / 80,000 = 2.5;
        # 2 x 200,000 / 80,000 = 5.0; 5.0 / 2.5 = 2
        ([40_000, 40_000], 2, 100_000, 200_000, 2.5, 5.0, 2.0),
    ])
def test_one_timesheet_total_stated_per_two_bases(hours, cases, base_a, base_b, rate_a,
                                                  rate_b, ratio):
    total = _timesheet_total(hours)
    a = _ok(_RATE, {"cases": cases, "hours_worked": total, "base_hours": base_a})
    b = _ok(_RATE, {"cases": cases, "hours_worked": total, "base_hours": base_b})
    assert (a["rate"], b["rate"]) == (pytest.approx(rate_a), pytest.approx(rate_b))
    got = _ok("arithmetic_step", {"operator": "divide", "a": b["rate"], "b": a["rate"]})
    assert got["result"] == pytest.approx(ratio)


# ------------------------------------------------ the shown working adds up
# The note names the figures the rate was taken on, each as it was used:
# hours with decimals keep them, whole figures show none. The rate keeps three
# decimals, and at least four significant figures when it is small.

@pytest.mark.parametrize(
    "hours, cases, base, rate, note", [
        # 98,000 + 765.5 = 98,765.5 h; 4 x 200,000 / 98,765.5 = 8.09998... -> 8.1
        ([98_000, 765.5], 4, 200_000, 8.1,
         "Rate = 4 x 200,000 / 98,765.5 = 8.1 cases per 200,000 hours worked."),
        # 200,000 + 250,000 = 450,000 h; 3 x 200,000 / 450,000 = 1.3333... -> 1.333
        ([200_000, 250_000], 3, 200_000, 1.333,
         "Rate = 3 x 200,000 / 450,000 = 1.333 cases per 200,000 hours worked."),
        # 20,000 + 10,000 = 30,000 h; 2 x 200,000 / 30,000 = 13.3333... -> 13.333
        # (three decimals kept above 10, not cut to two)
        ([20_000, 10_000], 2, 200_000, 13.333,
         "Rate = 2 x 200,000 / 30,000 = 13.333 cases per 200,000 hours worked."),
        # 1,000 + 0.25 = 1,000.25 h; 2 x 200,000 / 1,000.25 = 399.900025 -> 399.9
        ([1_000, 0.25], 2, 200_000, 399.9,
         "Rate = 2 x 200,000 / 1,000.25 = 399.9 cases per 200,000 hours worked."),
        # 2,000,000 + 1,000,000 = 3,000,000 h; 1 x 1,000 / 3,000,000 = 0.000333...
        # -> four significant figures 0.0003333, not 0.000
        ([2_000_000, 1_000_000], 1, 1_000, 0.0003333,
         "Rate = 1 x 1,000 / 3,000,000 = 0.0003333 cases per 1,000 hours worked."),
    ])
def test_the_rate_note_shows_the_timesheet_total_it_used(hours, cases, base, rate, note):
    got = _ok(_RATE, {"cases": cases, "hours_worked": _timesheet_total(hours),
                      "base_hours": base})
    assert got["rate"] == rate
    assert got["note"] == note
    # the kernel the envelope calls is the one the safety hat defines
    direct = safety_formulas.case_rate_per_hours_worked(cases, sum(hours), base)
    assert direct["rate"] == rate


# ----------------------------------- refusals: the chain stops in words
# A timesheet that nets to no hours, a missing base, a count that is not a
# whole number or is below 0: refused, and the rate is never computed.

@pytest.mark.parametrize(
    "hours, params, status, words", [
        # 120 - 120 = 0 h: no hours to take a rate over
        ([120, -120], {"cases": 1, "base_hours": 200_000}, "error", "hours worked"),
        # 50 - 50 = 0 h, another base
        ([50, -50], {"cases": 2, "base_hours": 1_000_000}, "error", "hours worked"),
        # the base is missing: asked for, never defaulted
        ([1_000, 2_000], {"cases": 1}, "needs_input", "base_hours"),
        ([4_000, 6_000], {"cases": 5}, "needs_input", "base_hours"),
        # a base of 0
        ([1_000, 2_000], {"cases": 1, "base_hours": 0}, "error", "base hours"),
        # cases not a whole number
        ([1_000, 2_000], {"cases": 2.5, "base_hours": 200_000}, "error", "whole number"),
        ([5_000, 5_000], {"cases": 0.4, "base_hours": 1_000_000}, "error", "whole number"),
        # cases below 0
        ([1_000, 2_000], {"cases": -1, "base_hours": 200_000}, "error", "number of cases"),
        # hours so small the rate overflows a float: refused in words, not a
        # raised error. 1e9 / 1e-323 and 1 x 1e9 / 3e-300 = 3.3e308 > float max
        ([1e-323, 0], {"cases": 1, "base_hours": 1e9}, "error", "too large to state"),
        ([2e-300, 1e-300], {"cases": 1, "base_hours": 1e9}, "error", "too large to state"),
    ])
def test_a_rate_that_cannot_be_taken_is_refused_in_words(hours, params, status, words):
    total = hours[0] + hours[1]  # hand: the timesheet figures summed
    env = _env(_RATE, {**params, "hours_worked": total})
    assert env.get("status") == status, env
    assert "result" not in env or "rate" not in (env.get("result") or {})
    assert words in (env.get("error") or "")


@pytest.mark.parametrize(
    "hours, cases, base, rate", [
        # the edges that must NOT refuse: no cases is a rate of 0;
        # 0 x 200,000 / 300 = 0
        ([100, 200], 0, 200_000, 0.0),
        # a whole number written with a decimal point is a whole number;
        # 3.0 x 1,000 / 1.5 = 2,000 (1 + 0.5 = 1.5 h, just above 0)
        ([1, 0.5], 3.0, 1_000, 2_000.0),
    ])
def test_no_cases_or_a_whole_count_written_as_decimal_still_gives_a_rate(hours, cases,
                                                                         base, rate):
    got = _ok(_RATE, {"cases": cases, "hours_worked": _timesheet_total(hours),
                      "base_hours": base})
    assert got["rate"] == rate
    assert got["cases"] == int(cases)
    assert str(got["cases"]) == str(int(cases))  # shown as a count: "3", not "3.0"


@pytest.mark.parametrize("hours, cases, base, want", [
    # just below the overflow the rate is still a figure, not refused:
    # 1 x 1e9 / (5e-291 + 5e-291) = 1e299; 2 x 1e9 / (1e-280 + 1e-280) = 1e289
    ([5e-291, 5e-291], 1, 1e9, 1e299),
    ([1e-280, 1e-280], 2, 1e9, 1e289),
])
def test_a_very_large_but_finite_rate_is_still_given(hours, cases, base, want):
    # hand sum: the arithmetic step rounds figures this small to 0
    got = _ok(_RATE, {"cases": cases, "hours_worked": hours[0] + hours[1],
                      "base_hours": base})
    assert got["rate"] == pytest.approx(want, rel=1e-9)
