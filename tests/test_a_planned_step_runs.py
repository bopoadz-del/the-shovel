"""A planned step that can be worked out is worked out (the fixed 20, 24 and 25 Dec:
14 steps refused in one answer because the step they rest on had not run yet, a
date refused for "days", a percentage that would not become a plain number)."""
import pytest

from app.agents.base.formulas.arithmetic import arithmetic_step
from app.agents.base.formulas.calendar import calendar_date_step
from app.agents.base.formulas.construction_formulas_planning import pe_unit_convert
from app.agents.driver import sheet


def _step(sid, **inputs):
    return {"id": sid, "entry": "formula:arithmetic_step", "inputs": inputs, "output": "result"}


def _sheet(*plan, year=1200):
    out, problems = sheet.apply_update(sheet.new_sheet("t1", "how much a year"), {
        "givens": [{"id": "g1", "value": year, "unit": "SAR"}, {"id": "g2", "value": 4, "unit": "nr"}],
        "plan": list(plan)})
    assert not problems
    return out


def _of(work, sid):
    return next(s for s in work["steps"] if s["id"] == sid)


RATE = _step("s1", operator="divide", a="g1", a_unit="SAR", b="g2")
YEAR = _step("s2", operator="multiply", a="s1", b=12)
TOTAL = _step("s3", operator="add", a="s1", b="s2")


@pytest.mark.parametrize("year, results", [(1200, [300, 3600, 3900]), (90, [22.5, 270, 292.5])])
def test_the_steps_it_rests_on_run_first(year, results):
    work = sheet.run_step(_sheet(RATE, YEAR, TOTAL, year=year), "s3", "call-9")
    assert [s["id"] for s in work["steps"]] == ["s1", "s2", "s3"]
    assert [_of(work, s)["result"]["value"] for s in ("s1", "s2", "s3")] == results
    assert work["done"]


def test_a_step_it_does_not_rest_on_is_left_to_the_model():
    work = sheet.run_step(_sheet(RATE, YEAR, TOTAL), "s2")
    assert {s["id"] for s in work["steps"]} == {"s1", "s2"} and not work["done"]


@pytest.mark.parametrize("year, rate", [(1200, 300), (90, 22.5)])
def test_a_step_that_already_ran_is_not_run_again(year, rate):
    work = sheet.run_step(_sheet(RATE, YEAR, year=year), "s1", "first")
    again = _of(sheet.run_step(work, "s2", "second"), "s1")
    assert again["call_id"] == "first" and again["result"]["value"] == rate


@pytest.mark.parametrize("wrong, error", [(dict(operator="divide", a="g1", b=0), "division by zero"),
                                          (dict(operator="add", a="g1", b="g2"), None)])
def test_a_step_that_failed_is_not_run_again_and_the_next_one_says_so(wrong, error):
    work = sheet.run_step(_sheet(_step("s1", **wrong), YEAR), "s2", "one")
    assert _of(work, "s1")["status"] == "failed" and error in (None, _of(work, "s1")["error"])
    assert _of(work, "s2")["error"] == "a: step s1 has no result yet"
    assert _of(sheet.run_step(work, "s2", "two"), "s1")["call_id"] == "one"


@pytest.mark.parametrize("length", [2, 3, 5])
def test_a_plan_that_goes_round_in_a_circle_ends(length):
    ring = [_step(f"s{n + 1}", operator="add", a=f"s{(n + 1) % length + 1}", b=1) for n in range(length)]
    work = sheet.run_step(_sheet(*ring), "s1")
    assert {s["id"]: s["status"] for s in work["steps"]} == {f"s{n + 1}": "failed" for n in range(length)}


@pytest.mark.parametrize("one, many", [("day", "days"), ("week", "Weeks"), ("month", "months"), ("year", "years")])
def test_a_period_is_read_in_the_plural(one, many):
    assert (calendar_date_step(start_date="2041-03-10", amount=2, period_unit=many)
            == calendar_date_step(start_date="2041-03-10", amount=2, period_unit=one))


@pytest.mark.parametrize("unit", ["s", "dayss", "quarters", "days s"])
def test_a_period_it_does_not_know_is_still_refused(unit):
    assert calendar_date_step(start_date="2041-03-10", amount=2, period_unit=unit)["error"] == "unknown_unit"


@pytest.mark.parametrize("value, src, dst, out", [
    (0.41, "%", "-", 0.0041), (0.41, "%", "ratio", 0.0041), (0.0041, "-", "%", 0.41), (0.0041, "Ratio", "%", 0.41)])
def test_a_percentage_and_a_plain_number_convert(value, src, dst, out):
    got = pe_unit_convert(value=value, from_unit=src, to_unit=dst)
    assert got["value_out"] == pytest.approx(out) and got["to_unit"] == dst.lower()


@pytest.mark.parametrize("src, dst", [("m", "-"), ("-", "kg"), ("ratio", "m2")])
def test_a_length_is_not_a_plain_number(src, dst):
    assert "error" in pe_unit_convert(value=1, from_unit=src, to_unit=dst)


@pytest.mark.parametrize("a_unit, b_unit", [("-", "fraction"), ("Fraction", "-"), ("ratio", "-"), ("fraction", "ratio")])
def test_two_plain_numbers_are_taken_from_each_other(a_unit, b_unit):
    got = arithmetic_step("subtract", 0.0043, 0.0041, a_unit, b_unit)
    assert got["result"] == pytest.approx(0.0002) and got["result_unit"] == a_unit


@pytest.mark.parametrize("a_unit, b_unit", [("days", "-"), ("-", "%"), ("m", "fraction")])
def test_what_is_not_two_plain_numbers_is_still_refused(a_unit, b_unit):
    assert "error" in arithmetic_step("subtract", 5, 2, a_unit, b_unit)
