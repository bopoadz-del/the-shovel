"""Design calculators, "points to check" part B: each fault on two or more sets of figures.

Every figure is invented and worked by hand in the comment beside it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.hats.design.formulas.construction_formulas import (
    concrete_mix_slip_form,
    dewatering_uplift_check,
    dewatering_well_point_spacing,
    foundation_bearing_pressure,
    modulus_of_elasticity_concrete,
    post_tensioning_force,
    precast_beam_erection_check,
    thermal_shrinkage_equivalence,
    unit_weight_concrete,
)
from app.agents.hats.design.formulas.construction_formulas_earthwork import slope_fos_simple
from app.agents.base.tools import calculation_statement
from app.agents.core.computed_answer import Call, answer_turn
from app.agents.driver.sheet import _held_output, result_unit
from app.agents.figure_sources import _calculator_quantities
from app.agents.base.formulas.design_code import read_design_code
from app.lib import formula_registry
from app.lib.construction_formulas import format_user_calculation_answer, run_calculation


def _ok(name, params):
    env = run_calculation(name, params)
    assert env["status"] == "success", env
    return env["result"]


def _asked(name, params, words):
    """Not run, not a break: the input is asked for in its own words."""
    env = run_calculation(name, params)
    assert env["status"] in ("error", "needs_input"), env
    assert env.get("needs_input") is True and not env.get("raised"), env
    assert words in env["question"], env


# --- an accepted figure that ended in a division by zero ----------------------

@pytest.mark.parametrize("name,params,words", [
    ("dewatering_uplift_check",
     {"water_depth": 8, "raft_thickness": 1.5, "floor_count": 5, "floor_thickness": 0}, "floor thickness"),
    ("dewatering_uplift_check",
     {"water_depth": 3, "raft_thickness": 4, "floor_count": 0, "floor_thickness": 0}, "floor thickness"),
    ("precast_beam_erection_check", {"beam_weight_t": 20, "crane_capacity_t": 0}, "allowable pick weight"),
    ("precast_beam_erection_check", {"beam_weight_t": 7, "crane_capacity_t": 0}, "allowable pick weight"),
    ("thermal_shrinkage_equivalence", {"shrinkage_strain": 0.0003, "alpha_c": 0}, "thermal expansion"),
    ("thermal_shrinkage_equivalence", {"shrinkage_strain": 0.0005, "alpha_c": 0}, "thermal expansion"),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 0}, "slope angle"),
    ("slope_fos_simple", {"friction_angle_deg": 25, "slope_angle_deg": 0}, "slope angle"),
    ("post_tensioning_force",
     {"span_m": 8, "slab_thickness_m": 0.25, "live_load_kn_m2": 3, "eccentricity_ratio": 0}, "eccentricity ratio"),
    ("post_tensioning_force",
     {"span_m": 11, "slab_thickness_m": 0.3, "live_load_kn_m2": 4, "eccentricity_ratio": 0}, "eccentricity ratio"),
    ("post_tensioning_force", {"span_m": 9, "slab_thickness_m": 0, "live_load_kn_m2": 2.5}, "slab thickness"),
    ("post_tensioning_force",
     {"span_m": 7, "slab_thickness_m": 0, "live_load_kn_m2": 4, "dead_load_kn_m2": 6}, "slab thickness"),
    ("post_tensioning_force", {"span_m": 0, "slab_thickness_m": 0.2, "live_load_kn_m2": 2.5}, "span"),
    ("post_tensioning_force",
     {"span_m": 0, "slab_thickness_m": 0.3, "live_load_kn_m2": 4, "dead_load_kn_m2": 6}, "span"),
])
def test_a_zero_that_would_divide_is_asked_about(name, params, words):
    _asked(name, params, words)


@pytest.mark.parametrize("call,figure", [
    (lambda: dewatering_uplift_check(8, 1.5, 5, floor_thickness=0), "floor_thickness"),
    (lambda: dewatering_uplift_check(12, 2.0, 0, floor_thickness=-0.2), "floor_thickness"),
    (lambda: dewatering_uplift_check(-1, 1.5, 5), "water_depth"),
    (lambda: dewatering_well_point_spacing(0, 6), "soil_permeability_m_s"),
    (lambda: precast_beam_erection_check(20, crane_capacity_t=0), "crane_capacity_t"),
    (lambda: precast_beam_erection_check(9, crane_capacity_t=-1), "crane_capacity_t"),
    (lambda: thermal_shrinkage_equivalence(0.0003, 0), "alpha_c"),
    (lambda: thermal_shrinkage_equivalence(0.0004, -1e-5), "alpha_c"),
    (lambda: slope_fos_simple(30, 0), "slope_angle_deg"),
    (lambda: slope_fos_simple(20, -5), "slope_angle_deg"),
    (lambda: post_tensioning_force(8, 0.25, 3, strip_width_m=0), "strip_width_m"),
    (lambda: post_tensioning_force(8, 0, 3), "slab_thickness_m"),
    (lambda: post_tensioning_force(0, 0.25, 3, dead_load_kn_m2=6), "span_m"),
])
def test_a_direct_call_names_the_figure_it_refuses(call, figure):
    with pytest.raises(ValueError, match=figure):
        call()


@pytest.mark.parametrize("head,raft,floors,thick,least", [
    (8, 1.5, 5, 0.3, 8),    # (1.2 x 8 - 3.75) / 0.75 = 7.8 -> 8
    (10, 2.0, 4, 0.25, 12),  # (1.2 x 10 - 5) / 0.625 = 11.2 -> 12
])
def test_a_floor_with_a_thickness_still_gives_the_least_floors(head, raft, floors, thick, least):
    assert dewatering_uplift_check(head, raft, floors, floor_thickness=thick).min_floors_for_stop == least


# --- the slip-form mix says what it is ----------------------------------------

@pytest.mark.parametrize("given", [{"slump_mm": 100}, {"w_c_ratio": 0.5, "slump_mm": 90}])
def test_the_slip_form_mix_names_what_it_did_not_apply(given):
    r = _ok("concrete_mix_slip_form", given)
    assert r["not_applied"] == sorted(given)
    assert all(key in r["note"] for key in given)
    assert r["indicative"] is True and "ndicative" in r["note"]
    assert (r["w_c_ratio"], r["slump_mm"], r["cube_strength_n_mm2"]) == (0.42, "150 +/- 30", "50-55 @ 28 days")


@pytest.mark.parametrize("given", [{}, {"slump_mm": None}])
def test_the_slip_form_mix_with_nothing_given_names_nothing(given):
    r = concrete_mix_slip_form(**given)
    assert "not_applied" not in r and r["indicative"] is True


@pytest.mark.parametrize("name,params,constant,value", [
    ("concrete_mix_slip_form", {}, "slump_mm", 150),
    ("concrete_mix_slip_form", {}, "cube_strength_low_n_mm2", 50),
    ("concrete_mix_slip_form", {}, "max_concrete_temp_c", 32),
    ("concrete_mix_slip_form", {}, "retarder_20c_lit_m3", 3.8),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 5e-4, "required_drawdown_m": 6},
     "spacing_medium_m", 1.2),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 5e-5, "required_drawdown_m": 6},
     "spacing_fine_m", 0.9),
    ("unit_weight_concrete", {"reinforced": False}, "plain", 2400),
])
def test_a_built_in_figure_with_no_source_says_it_needs_one(name, params, constant, value):
    row = {c["name"]: c for c in _ok(name, params)["constants_used"]}[constant]
    assert row["value"] == value and row["needs_source"] is True


@pytest.mark.parametrize("name,params,constant,entry", [
    ("unit_weight_concrete", {}, "reinforced", "foundation.floor_counterweight"),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 5e-4, "required_drawdown_m": 6},
     "stage_lift_m", "dewatering.method_selection"),
])
def test_a_source_named_for_a_figure_is_a_knowledge_entry_that_exists(name, params, constant, entry):
    from app.blocks import _knowledge

    row = {c["name"]: c for c in _ok(name, params)["constants_used"]}[constant]
    assert entry in row["source"] and _knowledge.shipped_entry(entry) is not None


@pytest.mark.parametrize("reinforced,weight", [(True, 2500), (False, 2400)])
def test_the_unit_weight_is_flagged_as_indicative(reinforced, weight):
    r = unit_weight_concrete(reinforced)
    assert r["unit_weight_kg_m3"] == weight
    assert r["indicative"] is True and "ndicative" in r["note"]


# --- well points stop at the stages they allow --------------------------------

@pytest.mark.parametrize("drawdown,stages,capacity,within", [
    (12, 3, 15.0, True),
    (15, 3, 15.0, True),
    (18, 4, 15.0, False),
    (27.5, 6, 15.0, False),
])
def test_well_points_never_claim_a_depth_past_their_last_stage(drawdown, stages, capacity, within):
    r = _ok("dewatering_well_point_spacing", {"soil_permeability_m_s": 5e-4, "required_drawdown_m": drawdown})
    assert (r["stages_needed"], r["max_depth_capacity_m"], r["within_well_point_limit"]) == (stages, capacity, within)
    assert any("deep well" in n for n in r["notes"]) is not within


# --- post-tensioning: the live load is used, the line loads are for the strip --

@pytest.mark.parametrize("live,width,balanced,unbalanced,force", [
    # DL 25 x 0.2 = 5; balanced 3.75 x width; left (5 + LL) x width - balanced; P = balanced x 64 / (8 x 0.03)
    (3, 1, 3.75, 4.25, 1000.0),
    (5, 1, 3.75, 6.25, 1000.0),
    (3, 2, 7.5, 8.5, 2000.0),
    (4, 3.5, 13.12, 18.38, 3500.0),
])
def test_the_live_load_and_the_strip_width_enter_the_result(live, width, balanced, unbalanced, force):
    r = _ok("post_tensioning_force", {"span_m": 8, "slab_thickness_m": 0.2, "live_load_kn_m2": live,
                                      "strip_width_m": width})
    assert r["balanced_load_kn_m"] == pytest.approx(balanced, abs=0.011)
    assert r["unbalanced_load_kn_m"] == pytest.approx(unbalanced, abs=0.011)
    assert r["tendon_force_kn"] == pytest.approx(force, abs=0.1)
    assert r["strip_width_m"] == width


@pytest.mark.parametrize("span,thick", [(8, 0.2), (10, 0.3)])
def test_a_strip_width_nobody_gave_is_said(span, thick):
    r = _ok("post_tensioning_force", {"span_m": span, "slab_thickness_m": thick, "live_load_kn_m2": 3})
    assert {"parameter": "strip_width_m", "value": 1.0, "label": "strip width"} in r["defaults_used"]


@pytest.mark.parametrize("span,dead", [(8, 6), (10, 4)])
def test_a_tendon_with_no_eccentricity_balances_no_load(span, dead):
    for given in ({}, {"dead_load_kn_m2": dead}):
        assert "eccentricity" in post_tensioning_force(span, 0.25, 3, eccentricity_ratio=0, **given)["error"]


# --- precast erection: the unused figures are not asked for ---------------------

@pytest.mark.parametrize("weight,allowable,effective,share", [
    (20, 50, 25.62, 51.2),   # (20 + 0.5) x 1.25 = 25.625; / 50
    (9.5, 10, 12.5, 125.0),  # (9.5 + 0.5) x 1.25 = 12.5; / 10
])
def test_the_erection_check_runs_without_length_or_radius(weight, allowable, effective, share):
    r = _ok("precast_beam_erection_check", {"beam_weight_t": weight, "crane_capacity_t": allowable})
    assert (r["effective_lift_weight_t"], r["utilization_pct"]) == (effective, share)
    assert r["is_safe"] is (share <= 100)


@pytest.mark.parametrize("length,radius", [(12, 18), (7.5, 9.25)])
def test_a_length_or_radius_given_is_said_to_change_nothing(length, radius):
    bare = precast_beam_erection_check(20, crane_capacity_t=50)
    r = precast_beam_erection_check(20, crane_capacity_t=50, beam_length_m=length, lift_radius_m=radius)
    assert r["utilization_pct"] == bare["utilization_pct"]
    assert f"radius of {radius} m" in r["note"] and f"length of {length} m does not enter" in r["note"]
    assert "length" not in bare["note"]


@pytest.mark.parametrize("weight,allowable,share", [(14, 22, 82.4), (9.5, 10, 125.0)])
def test_the_short_names_of_the_length_and_radius_still_bind(weight, allowable, share):
    for names in (("length", "radius"), ("length_m", "radius_m"), ("beam_length", "lift_radius"),
                  ("beam_length_m", "lift_radius_m")):
        for lift in ("crane_capacity_t", "capacity"):
            r = _ok("precast_beam_erection_check",
                    {"beam_weight_t": weight, lift: allowable, names[0]: 9, names[1]: 11})
            assert r["utilization_pct"] == share
            assert "radius of 11 m" in r["note"] and "length of 9 m" in r["note"]


@pytest.mark.parametrize("missing", ["beam_length_m", "lift_radius_m"])
def test_the_erection_check_does_not_require_what_it_does_not_use(missing):
    params = formula_registry.parameters(formula_registry.get("precast_beam_erection_check"))
    assert params[missing].required is False and params["crane_capacity_t"].required is True


# --- the modulus of elasticity: its unit, and a code it holds no form for -------

@pytest.mark.parametrize("code,unit", [("metric_technical", "kg/cm2"), ("ACI 318-19", "MPa")])
def test_the_modulus_is_never_declared_as_money(code, unit):
    # declared in MPa, its default unit (owner, 26 Dec 2026); the unit output names each answer's
    assert formula_registry.get("modulus_of_elasticity_concrete").outputs["value"] == "MPa"
    assert modulus_of_elasticity_concrete(30, code)["unit"] == unit


@pytest.mark.parametrize("fck", [30, 42])
@pytest.mark.parametrize("code", ["BS 8110", "IS 456", "SBC 304", "ACI 318 and EC2",
                                  "BS 8110 and ACI 318", "a house rule"])
def test_a_code_with_no_form_is_refused_by_name(fck, code):
    env = run_calculation("modulus_of_elasticity_concrete", {"fck_n_mm2": fck, "code": code})
    assert env["status"] == "error" and not env.get("raised"), env
    assert repr(code) in env["error"] and "ACI 318" in env["error"] and "metric_technical" in env["error"]


@pytest.mark.parametrize("fck,ecm", [(30, 32837), (42, 35654)])
@pytest.mark.parametrize("code", ["EC2", "Eurocodes", "EN 1992-1-1"])
def test_a_name_of_eurocode_2_is_worked_to_its_table(fck, ecm, code):
    # EN 1992-1-1 Table 3.1, Ecm = 22 ((fck + 8) / 10)^0.3 GPa (owner, 26 Dec 2026)
    env = run_calculation("modulus_of_elasticity_concrete", {"fck_n_mm2": fck, "code": code})
    assert env["status"] == "success", env
    assert (env["result"]["value"], env["result"]["unit"]) == (ecm, "MPa")


@pytest.mark.parametrize("line,words", [
    ("formula:modulus_of_elasticity_concrete", "eurocode and EC2 give the metric-technical 262354"),
    ("formula:post_tensioning_force", "An eccentricity ratio of 0 gives 0 kN and 0 strands, not a refusal"),
])
def test_a_line_that_still_teaches_the_old_answer_is_off(line, words):
    pack = json.loads((Path(__file__).resolve().parents[1] / "catalogue_packs" / "design.json").read_text(encoding="utf-8"))
    held = next(x for x in pack["formulas"] if x["id"] == line)
    assert words not in held["purpose"] or held["approved"] is False


@pytest.mark.parametrize("fck,technical,aci", [(30, 262354, 25743), (28, 253458, 24870)])
def test_every_way_of_writing_a_held_form_gives_it(fck, technical, aci):
    for code in ("metric_technical", "Metric Technical", "metric", "metric-technical form", "kg/cm2"):
        r = modulus_of_elasticity_concrete(fck, code)
        assert (r["value"], r["unit"]) == (technical, "kg/cm2") and "note" not in r
    # no code is the SI figure, the ACI form (owner, 26 Dec 2026)
    for code in ("ACI", "per ACI 318-19", "aci318", "ACI 318-19 (SI)", "American Concrete Institute", "", None):
        r = modulus_of_elasticity_concrete(fck, code)
        assert (r["value"], r["unit"]) == (aci, "MPa") and "note" not in r


# --- a unit that depends on the code comes with the figure on every path -------

@pytest.mark.parametrize("fck,code,figure,unit,printed", [
    (28, "ACI 318-19", 24870, "MPa", "24,870 MPa"), (35, "aci", 27806, "MPa", "27,806 MPa"),
    (28, "metric_technical", 253458, "kg/cm2", "253,458 kg/cm"), (35, None, 27806, "MPa", "27,806 MPa"),
    (30, "EC2", 32837, "MPa", "32,837 MPa"),
])
def test_the_modulus_is_printed_in_the_unit_it_was_worked_in(fck, code, figure, unit, printed):
    name = "modulus_of_elasticity_concrete"
    given = {"fck_n_mm2": fck, "code": code} if code else {"fck_n_mm2": fck}
    env = run_calculation(name, given)
    statements = calculation_statement(env)
    assert (statements[0].figure, statements[0].unit) == (figure, unit)
    turn = answer_turn([Call(tool="construction_calc", heading="Modulus", statements=tuple(statements))], "en")
    assert printed in turn.replace("**", "")
    assert printed in format_user_calculation_answer(name, given, env)
    assert _calculator_quantities(name, env["result"], str(given))[0] == (figure, unit)
    assert _held_output(formula_registry.get(name), env["result"], "value")["unit"] == unit


@pytest.mark.parametrize("a,b,unit", [(5, 3, "m2"), (4, 2.5, "m2")])
def test_another_formula_whose_unit_follows_its_inputs_is_printed_with_it(a, b, unit):
    given = {"operator": "multiply", "a": a, "b": b, "a_unit": "m", "b_unit": "m"}
    env = run_calculation("arithmetic_step", given)
    assert [(s.figure, s.unit) for s in calculation_statement(env)] == [(a * b, unit)]
    assert "m\u00b2" in format_user_calculation_answer("arithmetic_step", given, env)


@pytest.mark.parametrize("result,output,declared,unit", [
    ({"value": 1, "unit": "MPa"}, "value", "kg/cm2", "MPa"), ({"value": 1}, "value", "kg/cm2", "kg/cm2"),
    ({"rate": 1, "rate_unit": "SAR/m3"}, "rate", "currency/m3", "SAR/m3"),
    ({"rate": 1, "rate_unit": "/hr"}, "rate", "output/hour", "output/hour"), ({"rate": 1, "rate_unit": "/hr"}, "rate", "-", "/hr"),
    ({"load": 1, "unit": "MPa"}, "load", "kN", "kN"),
])
def test_result_unit(result, output, declared, unit):
    assert result_unit(result, output, declared) == unit


@pytest.mark.parametrize("name", ["ACI 318-19", "EC2", "BS 8110", "Eurocode", "metric technical"])
def test_the_modulus_reads_a_code_with_the_departments_one_reader(name):
    from app.agents.hats.design.formulas.construction_formulas import _MODULUS_CODES
    form, refusal = read_design_code(name, _MODULUS_CODES)
    out = modulus_of_elasticity_concrete(30, name)
    assert out == refusal if refusal else out == modulus_of_elasticity_concrete(30, form)


# --- soil: a depth or a cohesion needs the soil's own figures -------------------

@pytest.mark.parametrize("given,words", [
    ({"cohesion_kpa": 10}, "depth"),
    ({"cohesion_kpa": 10}, "soil unit weight"),
    ({"cohesion_kpa": 5, "unit_weight_kn_m3": 19}, "depth"),
    ({"cohesion_kpa": 5, "depth_m": 3}, "soil unit weight"),
    ({"cohesion_kpa": 5, "unit_weight_kn_m3": 19, "depth_m": 0}, "depth"),
])
def test_a_cohesion_is_never_left_out_of_the_slope(given, words):
    _asked("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20, **given}, words)


@pytest.mark.parametrize("given,fos", [
    ({}, 1.586),                                                             # tan30 / tan20
    ({"depth_m": 0}, 1.586), ({"cohesion_kpa": 0, "depth_m": 0}, 1.586),     # no cohesion: the depth is not read
    ({"cohesion_kpa": 10, "unit_weight_kn_m3": 18, "depth_m": 2}, 2.451),    # + 10 / (18 x 2 x 0.32139)
    ({"cohesion_kpa": 10, "unit_weight_kn_m3": 20, "depth_m": 2}, 2.364),    # + 10 / (20 x 2 x 0.32139)
])
def test_the_slope_uses_the_soil_it_is_given(given, fos):
    assert slope_fos_simple(30, 20, **given)["factor_of_safety"] == pytest.approx(fos, abs=0.0011)
    asked = {"friction_angle_deg": 30, "slope_angle_deg": 20, **given}
    assert _ok("slope_fos_simple", asked)["factor_of_safety"] == pytest.approx(fos, abs=0.0011)


@pytest.mark.parametrize("depth", [0.5, 1.5])
def test_a_foundation_depth_asks_for_the_soil_weight(depth):
    _asked("foundation_bearing_pressure",
           {"foundation_width_m": 2, "foundation_length_m": 2, "column_load_kn": 800,
            "soil_bearing_capacity_kn_m2": 250, "foundation_depth_m": depth}, "soil unit weight")


@pytest.mark.parametrize("depth,soil,net", [
    (1.5, 18, 173.0),  # 200 - 1.5 x 18
    (1.5, 20, 170.0),  # 200 - 1.5 x 20
    (0, None, 200.0),
])
def test_the_net_pressure_uses_the_soil_weight_given(depth, soil, net):
    r = foundation_bearing_pressure(2, 2, 800, 250, foundation_depth_m=depth, soil_unit_weight_kn_m3=soil)
    assert r["net_pressure_kn_m2"] == net


@pytest.mark.parametrize("width,length", [(0, 2), (2, 0)])
def test_a_foundation_with_no_area_is_refused(width, length):
    assert "must be > 0" in foundation_bearing_pressure(width, length, 800, 250)["error"]


@pytest.mark.parametrize("name,envelope", [
    ("no_such_calculator", {"result": {"value": 4.0}}), ("weld_capacity", {"error": "refused"}), ("weld_capacity", {"result": "249 kN"}),
])
def test_an_answer_is_written_only_from_a_calculators_own_result(name, envelope):
    assert format_user_calculation_answer(name, {}, envelope) == ""
