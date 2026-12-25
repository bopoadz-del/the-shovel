"""A planned step whose earlier steps have not run yet runs them first (the
fixed 20, 24 and 25 Dec: steps refused in one answer only for the order they were
called in)."""
import pytest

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
