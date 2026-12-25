"""An assumption is said once, and only when one was made. Every figure below
is invented for the test."""
import pytest

from app.agents.driver import sheet as ws
from app.lib import construction_formulas as cf


def _run(givens, plan):
    """The sheet with ``givens`` ((value, unit), ...) as g1, g2, ... and
    ``plan`` ((entry, inputs[, output]), ...) as s1, s2, ..., every step run."""
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {
        "givens": [{"id": f"g{i}", "value": v, "unit": u} for i, (v, u) in enumerate(givens, 1)],
        "plan": [{"id": f"s{i}", "entry": f"formula:{name}", "inputs": inputs,
                  **({"output": output[0]} if output else {})}
                 for i, (name, inputs, *output) in enumerate(plan, 1)]})
    assert problems == []
    for step in list(s["plan"]):
        s = ws.run_step(s, step["id"], "c")
    return s


def _step(s, sid):
    return next(st for st in s["steps"] if st["id"] == sid)


# -- an assumption is said once, and only when one was made --------------------

@pytest.mark.parametrize("rate,amount,days", [(0.1, 2_000_000, (30, 60, 120)), (0.05, 750_000, (10, 20, 45))])
def test_a_rate_that_was_given_leaves_no_flat_amount_assumed(rate, amount, days):
    """The recorded turn: three damages steps on the contract's rate, a range
    worked on them. The flat amount is the other way to state the rate."""
    damages = [("delay_damages_daily", {"rate_percent": "g1", "contract_amount": "g2", "days": d}, "total_amount")
               for d in days]
    s = _run([(rate, "%"), (amount, "SAR")], damages + [
        ("monte_carlo_cost_percentiles", {"low": "s1", "most_likely": "s2", "high": "s3"}, "p80")])
    assert [st["status"] for st in s["steps"]] == ["done"] * 4
    assert _step(s, "s1")["result"]["value"] == pytest.approx(rate / 100 * amount * days[0])
    assert not any(st.get("defaults_used") for st in s["steps"][:3])
    assert ws.assumed_lines(s) == ["Assumed, not given, for the p80: number of trials 10,000; random seed 1."]


@pytest.mark.parametrize("name,inputs,output", [
    ("delay_damages_daily", {"amount_per_day": 5000}, "daily_amount"),
    ("delay_damages_daily", {"rate_percent": 0.2, "contract_amount": 90000}, "daily_amount"),
    ("composite_column_design", {"axial_load_kn": 900, "column_diameter_mm": 500, "rebar_area_mm2": 4000,
                                 "concrete_grade_n_mm2": 40, "rebar_fy_mpa": 500}, "sections_carrying_the_load"),
    ("composite_column_design", {"axial_load_kn": 900, "column_diameter_mm": 600, "steel_area_mm2": 9000,
                                 "concrete_grade_n_mm2": 40, "steel_fy_mpa": 355}, "sections_carrying_the_load"),
    ("wind_load_on_formwork", {"wind_velocity_m_s": 20, "formwork_area_m2": 6}, "wind_force_kn"),
    ("wind_load_on_formwork", {"wind_velocity_m_s": 30, "formwork_area_m2": 9, "formwork_height_m": 3}, "wind_force_kn"),
    ("calculate_payment", {"claimed_amount": 900, "certified_amount": 800, "retention_rate": 0.1}, "net_payment_due"),
    ("calculate_payment", {"claimed_amount": 70, "certified_amount": 70, "retention_rate": 0.05}, "net_payment_due"),
])
def test_an_input_nobody_gave_and_the_run_did_not_use_is_not_assumed(name, inputs, output):
    s = _run([], [(name, inputs, output)])
    assert _step(s, "s1")["status"] == "done", _step(s, "s1")
    taken = {r["parameter"] for r in _step(s, "s1").get("defaults_used") or []}
    assert not taken & {"rate_percent", "contract_amount", "amount_per_day", "days", "i_beam_weight_t",
                        "steel_area_mm2", "rebar_area_mm2", "formwork_height_m", "formwork_width_m", "contract_value"}


@pytest.mark.parametrize("name,inputs,output,assumed", [
    ("beam_shear_simple", {"udl_w_kn_m": 12, "span_m": 6}, "max_shear_kn", "central point load 0"),
    ("fall_arrest_force", {"worker_mass_kg": 90, "free_fall_m": 1.2, "deceleration_distance_m": 1},
     "max_arrest_force_kn", "gravitational acceleration 9.81"),
    ("calculate_payment", {"claimed_amount": 900, "certified_amount": 800, "retention_rate": 0.1},
     "net_payment_due", "previously certified amount 0"),
])
def test_a_real_assumption_is_still_said(name, inputs, output, assumed):
    line, = ws.assumed_lines(_run([], [(name, inputs, output)]))
    assert assumed in line


@pytest.mark.parametrize("grade,strength", [("10.9", 1000), ("4.6", 400)])
def test_a_bolt_class_that_was_given_stands_for_the_strength(grade, strength):
    inputs = {"bolt_area_mm2": 245, "code": "eurocode", "grade": grade}
    step = _step(_run([], [("bolt_shear_capacity", inputs, "capacity_kn")]), "s1")
    assert step["status"] == "done", step
    assert "shear_strength_mpa" not in {r["parameter"] for r in step["defaults_used"]}
    direct = cf.run_calculation("bolt_shear_capacity", dict(inputs))["result"]
    assert direct["shear_strength_mpa"] == strength
    assert "shear_strength_mpa" not in {r["parameter"] for r in direct["defaults_used"]}
    del inputs["grade"]  # no class either: a Eurocode run asks for one, a US run assumes a strength and says so
    step = _step(_run([], [("bolt_shear_capacity", inputs, "capacity_kn")]), "s1")
    assert step["status"] == "failed" and "grade" in step["error"]
    step = _step(_run([], [("bolt_shear_capacity", dict(inputs, code="aci"), "capacity_kn")]), "s1")
    assert "shear_strength_mpa" in {r["parameter"] for r in step["defaults_used"]}


@pytest.mark.parametrize("sides,times", [((5, 2), 3), ((4, 3), 7)])
def test_one_assumption_taken_by_several_steps_is_said_once_with_each_figure_once(sides, times):
    volume = ("concrete_volume", {"length_m": sides[0], "width_m": sides[1], "thickness_m": 0.5}, "volume_m3")
    s = _run([], [volume, volume, ("arithmetic_step", {"operator": "multiply", "a": "s1", "b": times})])
    line, = ws.assumed_lines(s)
    assert line.count("number of elements 1") == 1 and line.count("the volume") == 1
    assert line.endswith("; carried into the result.")


@pytest.mark.parametrize("params", [{"contract_amount": 500000}, {"contract_amount": 80000, "days": 4}])
def test_damages_with_neither_a_rate_nor_a_flat_amount_are_refused(params):
    step = _step(_run([], [("delay_damages_daily", params, "daily_amount")]), "s1")
    assert step["status"] == "failed" and "delay damages rate" in step["error"]
