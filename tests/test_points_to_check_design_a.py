"""Points to check, design part A: each fault with a test on two sets of figures.

The calculators are run through ``run_calculation``, the door the product uses,
so what is asserted is what an answer is written from. Expected figures are
worked in the test from the standard's expression or from statics.
"""
from __future__ import annotations

import asyncio
import json
import math

import pytest
import sympy as sp

from app.agents.base.tools import handle_construction_calc
from app.agents.core.tool_registry import ToolCall
from app.agents.driver import catalogue, render, sheet, tools
from app.agents.hats.design.formulas import HeldCodes, beam_solver, read_design_code
from app.agents.hats.design.formulas.beam_solver import (
    _before_beam, _candidate_moments, _just_left_of, _load_figures, _load_list, _loads_not_given, _past_beam, _solve,
    _support_positions, governing_moment, moment_field, reactions,
)
from app.agents.hats.design.formulas.construction_formulas import composite_column_design, modulus_of_elasticity_concrete
from app.agents.hats.design.formulas.construction_formulas_columns import column_axial_capacity
from app.agents.hats.design.formulas.construction_formulas_loads import (
    live_load_reduction, seismic_base_shear, wind_pressure,
)
from app.agents.hats.design.formulas.construction_formulas_masonry import masonry_wall_capacity
from app.agents.hats.design.formulas.construction_formulas_structural_rc import (
    rc_beam_moment_capacity, rc_beam_shear_capacity, rebar_lap_length, slab_thickness_min,
)
from app.agents.hats.design.formulas.construction_formulas_structural_steel import (
    _strengths_refusal, bolt_shear_capacity, steel_tension_capacity, weld_capacity,
)
from app.agents.base.formulas.design_code import (
    _US_NAMES, _annex_span, _code_words, _eurocode_at, _phrase_at, _what_is_named,
)
from app.agents.hats.design.formulas.support_condition import read_support, support_param
from app.agents.hats.qaqc.formulas.construction_formulas import modulus_of_rupture
from app.lib import formula_registry
from app.agents.driver.sheet import defaults_taken
from app.lib.construction_formulas import _call_inputs, _defaults_taken, run_calculation
from app.lib.source_labels import _choices_offered, choice_default_sentence, default_sentence, input_question


def _ok(name, **inputs):
    env = run_calculation(name, inputs)
    assert env["status"] == "success", env
    return env["result"]


def _refused(name, **inputs):
    env = run_calculation(name, inputs)
    assert env["status"] != "success" and not env.get("raised"), env
    return env["error"]


def _assumed(result):
    return {row["parameter"]: row["value"] for row in result.get("defaults_used") or []}


# -- the design code name ----------------------------------------------------

@pytest.mark.parametrize("text,words", [
    ("EN1992-1-1", ["en", "1992", "1", "1"]), ("U.S.", ["us"]), ("Euro-code 6", ["eurocode", "6"]), ("EC2 & IS", ["ec", "2", "and", "is"]), ("", []),
])
def test_code_words(text, words):
    assert [w.text for w in _code_words(text)] == words


@pytest.mark.parametrize("text,at,phrase,euro", [
    ("the masonry society 402", 1, 2, (0, None)), ("building code", 0, 0, (0, None)), ("bsen 1996", 0, 0, (2, 6)),
    ("eurocodes", 0, 0, (1, None)), ("eurocode part 2", 0, 0, (3, 2)), ("ec 12", 0, 0, (0, None)), ("en iso 898", 0, 0, (0, None)),
])
def test_a_held_name_at_a_place(text, at, phrase, euro):
    words = _code_words(text)
    assert _phrase_at(words, at, _US_NAMES) == phrase and _eurocode_at(words, at) == euro


@pytest.mark.parametrize("text,at,covered", [("EC2 German National Annex", 4, [2, 3, 4]), ("NA for Italy, EC2", 0, [0, 1, 2]), ("EC2 UK NA", 3, [2, 3])])
def test_annex_span(text, at, covered):
    assert list(_annex_span(_code_words(text), at)) == covered


@pytest.mark.parametrize("text,us,euro,others", [
    ("ACI 318 and BS 8110", True, None, ["BS 8110"]), ("EN 1993-1-8, bolts to DIN 7990", False, {3}, ["bolts", "DIN 7990"]),
    ("ACI 318; AS 3600", True, None, ["AS 3600"]), ("EC2/EC3", False, {2, 3}, []), ("norme en vigueur", False, None, ["norme en vigueur"]),
    ("EC2 German National Annex", False, {2}, []), ("NA for Italy, EC2", False, {2}, []),
])
def test_what_is_named(text, us, euro, others):
    named = _what_is_named(text, HeldCodes("ACI 318", (2,)))
    assert (named.us, named.eurocode, named.others) == (us, None if euro is None else frozenset(euro), others)


@pytest.mark.parametrize("held,values", [
    (HeldCodes("ACI 318", (2,)), ["aci", "eurocode"]), (HeldCodes("ASCE 7"), ["aci"]), (HeldCodes("ACI 318-19", metric_technical=True), ["metric_technical", "aci"]),
])
def test_the_input_a_calculator_declares_for_its_codes(held, values):
    declared = held.param
    assert declared.label == "design code" and [value for value, _ in declared.choices] == values
    assert any(held.us_code in meaning for _, meaning in declared.choices)


@pytest.mark.parametrize("code,held,value", [
    ("", HeldCodes("ACI 318", (2,)), "aci"), (None, HeldCodes("AISC 360", (3,)), "aci"), ("EN1992-1-1", HeldCodes("ACI 318", (2,)), "eurocode"),
    ("EC2", HeldCodes("AISC 360", (3,)), None), ("a house rule", HeldCodes("ACI 318", (2,)), None), ("EC2", HeldCodes("ACI 318"), None),
    ("ACI 318", HeldCodes("ACI 318"), "aci"), ("ACI 318 and EC2", HeldCodes("ACI 318", (2,)), None),
    (None, HeldCodes("ACI 318", metric_technical=True), "metric_technical"), ("kgf/cm\u00b2", HeldCodes("ACI 318", metric_technical=True), "metric_technical"),
    ("metric-technical form", HeldCodes("ACI 318", metric_technical=True), "metric_technical"), ("metric ACI 318", HeldCodes("ACI 318", metric_technical=True), "aci"),
    ("318-19", HeldCodes("ACI 318", (2,)), "aci"), ("8110", HeldCodes("ACI 318", (2,)), None),
    ("AISC 360", HeldCodes("ACI 318", metric_technical=True), None), ("Eurocode", HeldCodes("ACI 318", metric_technical=True), None),
])
def test_read_design_code(code, held, value):
    got, refusal = read_design_code(code, held)
    assert got == value and (refusal is None) is (value is not None)
    if refusal:
        assert repr(code) in refusal["error"] and all(f"code {v}" in refusal["error"] for v, _ in held.choices)


@pytest.mark.parametrize("code,also", [("EC2 & BS 8110", "BS 8110"), ("ACI 318, bars to BS 4449", "BS 4449"), ("SBC 304 (ACI 318)", "SBC 304")])
def test_a_held_code_beside_something_not_held_is_refused_with_both_named(code, also):
    said = read_design_code(code, HeldCodes("ACI 318", (2,)))[1]["error"]
    assert f"and also {also}" in said or f"and {also}," in said
    assert "names the Eurocode" in said or "names the US code" in said


def _tool(calculation, params, message):
    """The new engine's own calculator tool, with the user's message beside the call."""
    call = ToolCall(agent=None, name="construction_calc", args={"calculation": calculation, "params": dict(params)}, user_message=message)
    return asyncio.run(handle_construction_calc(call))["result"]


_BEAM = {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300, "eff_depth_mm": 500, "fc_mpa": 30}
_MESSAGES = ("{0} to BS 8110?", "To EC2: {0}", "{0} for ground beam GB-12, pile cap CP-10, column SP-10, tower EC-1", "WIDTH IS 1000 AND FY IS 420. {0}",
             "The project is under SBC 304. {0} to ACI 318, cement to BS 12", "{0} as per Eurocode, soil of SBC 150 kPa")


@pytest.mark.parametrize("name,given,output", [
    ("rc_beam_moment_capacity", _BEAM, "moment_capacity_kn_m"), ("wind_pressure", {"wind_speed_m_s": 45}, "velocity_pressure_pa"),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50}, "reduced_live_load_kn_m2"),
    ("modulus_of_rupture", {"fck_n_mm2": 30}, "value"), ("modulus_of_elasticity_concrete", {"fck_n_mm2": 45}, "value"),
    ("slab_thickness_min", {"span_mm": 5400, "support_condition": "cantilever"}, "min_thickness_mm"),
])
@pytest.mark.parametrize("message", _MESSAGES)
def test_a_code_in_the_message_never_refuses_switches_or_changes_a_run(name, given, output, message):
    alone = _ok(name, **given)
    said = _tool(name, given, message.format("What does it come to"))
    assert said["status"] == "success" and said["result"] == alone, said
    # what was assumed is listed, and the plain line says what it is and what else it can be
    held = dict(formula_registry.parameters(formula_registry.get(name))["code"].choices)
    default = _assumed(alone)["code"]
    line = alone.get("note") or alone["defaults_note"]
    assert f"The design code used, {held.pop(default)}, is an assumed default" in line
    assert held and all(meaning in line for meaning in held.values())
    # the code the call gives is the one worked to, whatever the message says
    for value in held:
        other = _tool(name, {**given, "code": value}, message.format("What does it come to"))["result"]
        assert other[output] != alone[output] and "code" not in _assumed(other)
        assert "The design code used" not in json.dumps(other)


@pytest.mark.parametrize("fck", [30, 45])
def test_the_rupture_takes_its_code_from_the_one_reader(fck):
    assert modulus_of_rupture(fck, code="American Concrete Institute")["value"] == pytest.approx(0.62 * math.sqrt(fck), abs=1e-3)
    for code in ("GB-14 and ACI 318", "SBC 304", "EC2", "Acidic", "AISC 360"):
        assert repr(code) in modulus_of_rupture(fck, code=code)["error"]
        if code == "EC2":
            # the modulus is worked to EN 1992-1-1 Table 3.1 (owner, 26 Dec 2026); the rupture is not
            assert modulus_of_elasticity_concrete(fck, code=code)["value"] == round(22000 * ((fck + 8) / 10) ** 0.3)
        else:
            assert repr(code) in modulus_of_elasticity_concrete(fck, code=code)["error"]
    # 1 N/mm2 is 1 / 0.0980665 kg/cm2, exactly, both ways
    default = modulus_of_rupture(fck)
    root = math.sqrt(fck / 0.0980665) * 0.0980665
    assert default["value"] == pytest.approx(2.4 * root, abs=5e-4)
    assert default["split_cylinder_aci_n_mm2"] == pytest.approx(1.78 * root, abs=5e-4)


@pytest.mark.parametrize("name,key,values", [
    ("bolt_shear_capacity", "code", ["aci", "eurocode"]), ("modulus_of_rupture", "code", ["metric_technical", "aci"]),
    ("slab_thickness_min", "support_condition", ["simply_supported", "one_end_continuous", "both_ends_continuous", "cantilever"]),
    ("beam_reactions", "support", list(beam_solver.SUPPORT_CONDITIONS)),
])
def test_the_model_is_told_what_a_closed_input_takes(name, key, values):
    spec = formula_registry.get(name)
    declared = formula_registry.parameters(spec)[key]
    assert [v for v, _ in declared.choices] == values and key in _call_inputs(name)
    assert name in tools.calculator_schema("design")["function"]["parameters"]["properties"]["calculation"]["enum"]
    told = next(i for i in catalogue.lookup([f"{catalogue.FORMULA}:{name}"])["entries"][0]["inputs"] if i["name"] == key)
    assert [(c["value"], c["means"]) for c in told["choices"]] == list(declared.choices)
    assert told["required"] is declared.required
    assert (told.get(catalogue.WHEN_NOT_GIVEN) == declared.default) if not declared.required else (catalogue.WHEN_NOT_GIVEN not in told)
    assert all(f"{value}: {meaning}" in tools._input_line(key, declared) for value, meaning in declared.choices)
    assert ("optional, " + str(declared.default) + " when not given" in tools._input_line(key, declared)) is (not declared.required)
    assert [row["value"] for row in catalogue._input(key, declared)["choices"]] == values
    assert "choices" not in catalogue._input("span_m", formula_registry.Param("m", 0, 5))
    asked = _choices_offered(name, [key, "nothing"])
    assert len(asked) == 1 and declared.label in asked[0] and "_" not in asked[0]
    assert all(meaning in asked[0] for _, meaning in declared.choices)
    assert asked[0] in input_question(name, [], [key])


@pytest.mark.parametrize("name,other", [("wind_pressure", "eurocode"), ("modulus_of_rupture", "aci")])
def test_the_assumed_code_is_said_with_the_others_on_every_path(name, other):
    declared = formula_registry.parameters(formula_registry.get(name))["code"]
    means = dict(declared.choices)
    line = choice_default_sentence(declared, declared.default)
    assert line == default_sentence(name, "code", declared.default)
    assert means[declared.default] in line and means[other] in line and "_" not in line
    shown = render.assumed_defaults(name, [{"parameter": "code", "value": declared.default}])[0]["shown"]
    assert shown == means[declared.default] + "; it can also be " + means[other]
    rows = defaults_taken(formula_registry.get(name), name, {})
    assert next(row["said"] for row in rows if row["parameter"] == "code") == line


@pytest.mark.parametrize("span,asked", [(5, {"slab_thickness_min": "support_condition"}), (7, {"beam_reactions": "support"})])
def test_a_sheet_step_asks_for_the_support_with_its_values(span, asked):
    (name, key), = asked.items()
    span_key = "span_mm" if name == "slab_thickness_min" else "span_m"
    book = {"givens": [{"id": "g1", "what": "span", "value": span, "unit": "m", "source": "user"}], "missing": [], "steps": [],
            "plan": [{"id": "s1", "entry": f"formula:{name}", "inputs": {span_key: "g1"}, "why": "the size"}]}
    step = sheet.run_step(book, "s1")["steps"][0]
    assert step["status"] == "waiting_input" and any(key in need and "cantilever" in need for need in step["needs"]), step


@pytest.mark.parametrize("code", ["BS 8110", "EC5"])
@pytest.mark.parametrize("fn,figures", [
    (column_axial_capacity, (160000, 3200, 30, 420)), (masonry_wall_capacity, (10, 200000, 3000, 200)),
    (wind_pressure, (40,)), (seismic_base_shear, (10000,)), (live_load_reduction, (4.8, 50)),
    (rc_beam_moment_capacity, (1500, 420, 300, 450, 30)), (rc_beam_shear_capacity, (300, 450, 30)),
    (slab_thickness_min, (4800, "cantilever")), (rebar_lap_length, (16, 420, 30)), (steel_tension_capacity, (2000,)),
    (bolt_shear_capacity, ("M20",)), (weld_capacity, (8, 200, 490)),
], ids=lambda v: getattr(v, "__name__", ""))
def test_every_design_calculator_refuses_a_code_it_is_not_worked_to(fn, figures, code):
    out = fn(*figures, code=code)
    assert set(out) == {"error"} and code in out["error"] and "It takes the US code" in out["error"] and "code aci" in out["error"]


@pytest.mark.parametrize("area,fy", [(2000, 250), (3100, 345)])
def test_an_assumed_strength_is_listed_by_both_paths_and_a_given_one_is_not(area, fy):
    spec = formula_registry.get("steel_tension_capacity")
    given = {"gross_area_mm2": area, "fy_mpa": fy}
    raw = steel_tension_capacity(**given)
    assert raw["assumed_inputs"] == {"fu_mpa": 450}
    for rows in (_defaults_taken(spec.fn, given, spec.name, raw), defaults_taken(spec, spec.name, given, raw)):
        names = {row["parameter"]: row["value"] for row in rows}
        assert names["fu_mpa"] == 450 and "fy_mpa" not in names and "gross_area_mm2" not in names
    shown = run_calculation("steel_tension_capacity", '{"gross_area_mm2": %d, "fy_mpa": %d}' % (area, fy))["result"]
    assert _assumed(shown)["fu_mpa"] == 450 and "assumed_inputs" not in shown


# -- the beam solver ---------------------------------------------------------

_SUPPORTS = ("simply_supported", "cantilever", "propped_cantilever", "fixed_fixed")


@pytest.mark.parametrize("support", _SUPPORTS)
@pytest.mark.parametrize("span,P", [(6, 50), (4.5, 18)])
def test_a_point_load_on_the_left_support_is_carried_by_it(span, P, support):
    out = _ok("beam_reactions", span_m=span, support=support, loads=[{"kind": "point", "P": P, "a": 0}])
    assert (out["reaction_left_kn"], out["reaction_right_kn"]) == (P, 0)
    assert (out["moment_left_kn_m"], out["moment_right_kn_m"]) == (0, 0)


@pytest.mark.parametrize("support", _SUPPORTS)
@pytest.mark.parametrize("end", ["left", "right"])
@pytest.mark.parametrize("span,M", [(6, 30), (4, 22)])
def test_a_moment_on_a_beam_end_is_the_limit_of_one_just_inside_it(span, M, end, support):
    at, inside = (0, 1e-7) if end == "left" else (span, span - 1e-7)
    edge = reactions(span, [{"kind": "moment", "M": M, "a": at}], support)
    near = reactions(span, [{"kind": "moment", "M": M, "a": inside}], support)
    keys = [k for k in edge if k != "support"]
    assert [edge[k] for k in keys] == pytest.approx([near[k] for k in keys], abs=2e-3)


@pytest.mark.parametrize("span,w", [(6, 10), (4.8, 7)])
def test_a_triangular_load_with_no_start_or_end_covers_the_span(span, w):
    left_open = [{"kind": "triangular", "w_max": w}]
    stated = [{"kind": "triangular", "w_max": w, "a": 0, "b": span}]
    blank = [{"kind": "triangular", "w_max": w, "a": None, "b": None}]
    out = _ok("beam_reactions", span_m=span, support="simply_supported", loads=left_open)
    assert out["reaction_left_kn"] == pytest.approx(w * span / 3, abs=1e-3)
    assert out["reaction_right_kn"] == pytest.approx(w * span / 6, abs=1e-3)
    for support in _SUPPORTS:
        assert reactions(span, left_open, support) == reactions(span, stated, support) == reactions(span, blank, support)
        assert governing_moment(span, left_open, support) == governing_moment(span, stated, support)
    # The root of a cantilever: the load w L / 2 at a third of the span.
    root = _ok("beam_governing_moment", span_m=span, support="cantilever", loads=left_open)
    assert root["moment_kn_m"] == pytest.approx(-w * span ** 2 / 6, abs=1e-3)


@pytest.mark.parametrize("span,w,at", [(10, 10, (2, 8)), (9, 6, (0, 7))])
def test_an_overhanging_beam_is_solved_from_its_support_positions(span, w, at):
    a, b = at
    udl = [{"kind": "udl", "w": w}]
    out = _ok("beam_reactions", span_m=span, support="overhang", loads=udl, support_positions_m=list(at))
    right = w * span * (span / 2 - a) / (b - a)
    assert out["reaction_right_kn"] == pytest.approx(right, abs=1e-3)
    assert out["reaction_left_kn"] == pytest.approx(w * span - right, abs=1e-3)
    assert out["moment_left_kn_m"] == pytest.approx(-w * a ** 2 / 2, abs=1e-3)
    assert out["moment_right_kn_m"] == pytest.approx(-w * (span - b) ** 2 / 2, abs=1e-3)
    # The peak is the larger of the two hoggings and the sagging between them.
    left = w * span - right
    sagging = left * (left / w - a) - w * (left / w) ** 2 / 2
    peak = _ok("beam_governing_moment", span_m=span, support="overhang", loads=udl, support_positions_m=list(at))
    want = max((-w * a ** 2 / 2, -w * (span - b) ** 2 / 2, sagging), key=abs)
    assert peak["moment_kn_m"] == pytest.approx(want, abs=1e-3)


@pytest.mark.parametrize("name", ["beam_reactions", "beam_governing_moment"])
@pytest.mark.parametrize("span,positions", [(10, None), (8, [3]), (10, [4, 4]), (8, [2, 9])])
def test_an_overhang_without_two_positions_on_the_beam_is_refused_by_name(name, span, positions):
    given = {} if positions is None else {"support_positions_m": positions}
    said = _refused(name, span_m=span, support="overhang", loads=[{"kind": "udl", "w": 5}], **given)
    assert "support_positions_m" in said or "supports must be at different points" in said


@pytest.mark.parametrize("name", ["beam_reactions", "beam_governing_moment"])
@pytest.mark.parametrize("span,support", [(6, "hinged"), (8, "built in")])
def test_a_support_word_the_solver_does_not_know_is_refused(name, span, support):
    assert support in _refused(name, span_m=span, support=support, loads=[{"kind": "udl", "w": 5}])


@pytest.mark.parametrize("solve", [reactions, governing_moment])
@pytest.mark.parametrize("span", [0, -4])
def test_a_beam_with_no_span_is_refused(solve, span):
    with pytest.raises(ValueError, match="span must be > 0"):
        solve(span, [{"kind": "udl", "w": 5}])


@pytest.mark.parametrize("support", _SUPPORTS)
def test_support_positions_are_for_an_overhang_only(support):
    assert "overhang" in _refused("beam_reactions", span_m=6, support=support, loads=[{"kind": "udl", "w": 5}],
                                  support_positions_m=[1, 5])


@pytest.mark.parametrize("load,named", [
    ({"kind": "point", "P": 50}, "a"), ({"kind": "moment", "a": 2}, "M"), ({"kind": "udl"}, "w"),
    ({"kind": "triangular", "a": 0}, "w_max"), ({"kind": "point", "P": 50, "a": 7}, "on the beam"),
    ({"kind": "partial_udl", "w": 5, "a": 4, "b": 2}, "on the beam"), ({"kind": "wedge"}, "unknown load kind"),
])
@pytest.mark.parametrize("name", ["beam_reactions", "beam_governing_moment"])
def test_a_load_not_fully_stated_or_off_the_beam_is_refused(name, load, named):
    assert named in _refused(name, span_m=6, support="simply_supported", loads=[load])


@pytest.mark.parametrize("name,output", [("beam_reactions", "reaction_left_kn"), ("beam_governing_moment", "moment_kn_m")])
@pytest.mark.parametrize("span,w", [(8, 12), (5, 7)])
def test_loads_given_as_words_or_left_out_are_asked_for(name, output, span, w):
    for loads in (f"udl {w} kN/m", f"{w} kN/m over the span", w, [f"udl {w}"], {"udl": w}, {}, [{}]):
        assert "udl" in _refused(name, span_m=span, support="simply_supported", loads=loads)
    # what was written is said back, not called a beam with no load
    assert f"loads 'udl {w} kN/m' is not a list of loads" in _refused(name, span_m=span, support="simply_supported", loads=f"udl {w} kN/m")
    assert f"{w} is not a load" in _refused(name, span_m=span, support="simply_supported", loads=w)
    for given in ({}, {"loads": []}, {"loads": None}):
        env = run_calculation(name, dict(given, span_m=span, support="simply_supported"))
        assert env["status"] == "needs_input" and "loads" in env["error"], env
    # a load stated as 0 is a load, and a list written as text is a list
    assert _ok(name, span_m=span, support="simply_supported", loads=[{"kind": "udl", "w": 0}])[output] == 0
    assert _ok(name, span_m=span, support="simply_supported", loads=json.dumps([{"kind": "udl", "w": w}]))[output] == \
        _ok(name, span_m=span, support="simply_supported", loads={"kind": "udl", "w": w})[output] != 0


@pytest.mark.parametrize("loads,asks", [(None, True), ([], True), ({"kind": "udl", "w": 3}, False), ([{"kind": "udl", "w": 0}], False)])
def test_loads_not_given(loads, asks):
    out = _loads_not_given(loads)
    assert (out is not None) is asks and (not asks or out["needs_input"] == ["loads"])


@pytest.mark.parametrize("span", [6, 9])
def test_the_solver_helpers(span):
    X, x = beam_solver._X, beam_solver.x
    step = 4 * sp.SingularityFunction(X, 0, 0) + sp.SingularityFunction(X, span, 0)
    assert _before_beam(step) == 0 and _past_beam(step, sp.Integer(span)) == 5
    assert _just_left_of(step, sp.Integer(span)) == 4
    assert _load_list({"kind": "udl"}) == [{"kind": "udl"}] and _load_list(None) == []
    for words in ([3], "udl 12 kN/m", 12):
        with pytest.raises(ValueError):
            _load_list(words)
    assert _load_figures({"kind": "partial_udl", "w": 2, "b": 3}, sp.Integer(span)) == ("partial_udl", 2, 0, 3)
    assert _support_positions(sp.Integer(span), "cantilever", None) == (0, span)
    assert _support_positions(sp.Integer(span), "overhang", [5, 1]) == (1, 5)
    _V, M, left, right = _solve(span, [{"kind": "udl", "w": 2}], "simply_supported")
    assert left == right == span and M.subs(X, sp.Rational(span, 2)) == sp.Rational(span ** 2, 4)
    field = moment_field(span, [{"kind": "udl", "w": 2}])
    assert field.subs(x, 1) == span - 1
    assert max(m for _at, m in _candidate_moments(field, span, [])) == span ** 2 / 4
    assert (span / 2) in [at for at, _m in _candidate_moments(field, span, [], [span / 2])]


# -- live load reduction -----------------------------------------------------

@pytest.mark.parametrize("live,area", [(5, 400), (3.5, 250)])
def test_the_lower_limit_of_a_reduced_live_load_follows_the_floors_supported(live, area):
    raw = 0.25 + 4.57 / math.sqrt(4 * area)
    assert raw < 0.5
    given = {"base_live_load_kn_m2": live, "tributary_area_m2": area}
    assert _ok("live_load_reduction", **given, floors_supported=1)["reduced_live_load_kn_m2"] == pytest.approx(0.5 * live)
    for floors in (2, 7):
        assert _ok("live_load_reduction", **given, floors_supported=floors)["reduced_live_load_kn_m2"] == \
            pytest.approx(max(raw, 0.4) * live, abs=1e-3)
    assert "floors_supported" in _refused("live_load_reduction", **given)
    assert _ok("live_load_reduction", **given, min_factor=0.6)["reduction_factor"] == 0.6


@pytest.mark.parametrize("live,area", [(4.8, 50), (3, 40)])
def test_the_floors_are_not_asked_for_when_they_change_nothing(live, area):
    raw = 0.25 + 4.57 / math.sqrt(4 * area)
    out = _ok("live_load_reduction", base_live_load_kn_m2=live, tributary_area_m2=area)
    assert out["reduced_live_load_kn_m2"] == pytest.approx(raw * live, abs=1e-3)


@pytest.mark.parametrize("live,code", [(4.8, "eurocode"), (3, "aci")])
def test_a_reduction_over_no_area_is_refused(live, code):
    assert "tributary_area_m2" in live_load_reduction(live, 0, code=code)["error"]


# -- lap length --------------------------------------------------------------

@pytest.mark.parametrize("bar,fy,fc", [(16, 420, 30), (25, 500, 40)])
def test_the_lap_takes_the_top_bar_coating_and_lightweight_factors(bar, fy, fc):
    given = {"bar_diameter_mm": bar, "fy_mpa": fy, "fc_mpa": fc, "code": "aci", "confinement_ratio": 1.5}
    plain = _ok("rebar_lap_length", **given)
    factors = {"casting_position_factor": 1.3, "coating_factor": 1.2, "lightweight_factor": 0.75}
    for name, times in (("casting_position_factor", 1.3), ("coating_factor", 1.2), ("lightweight_factor", 1 / 0.75)):
        one = _ok("rebar_lap_length", **given, **{name: factors[name]})
        assert one["lap_length_mm"] == pytest.approx(plain["lap_length_mm"] * times, abs=0.2)
        assert name in _assumed(plain) and name not in _assumed(one)
    # The product of the first two is capped at 1.7 (1.3 x 1.5 = 1.95).
    both = _ok("rebar_lap_length", **given, casting_position_factor=1.3, coating_factor=1.5)
    assert both["lap_length_mm"] == pytest.approx(plain["lap_length_mm"] * 1.7, abs=0.2)


@pytest.mark.parametrize("bar,fy,fc", [(16, 500, 30), (40, 500, 35)])
def test_the_eurocode_lap_takes_the_bond_condition_and_no_aci_factor(bar, fy, fc):
    given = {"bar_diameter_mm": bar, "fy_mpa": fy, "fc_mpa": fc, "code": "EN1992-1-1"}
    good = _ok("rebar_lap_length", **given)
    poor = _ok("rebar_lap_length", **given, bond_condition_factor=0.7)
    assert poor["lap_length_mm"] == pytest.approx(good["lap_length_mm"] / 0.7, abs=0.2)
    assert _assumed(good)["bond_condition_factor"] == 1 and "coating_factor" not in _assumed(good)
    assert "coating_factor" in _refused("rebar_lap_length", **given, coating_factor=1.2)
    assert "bond_condition_factor" in rebar_lap_length(bar, fy, fc, code="aci", bond_condition_factor=0.7)["error"]


# -- slab thickness ----------------------------------------------------------

_SLAB = ("simply_supported", "one_end_continuous", "both_ends_continuous", "cantilever")


@pytest.mark.parametrize("words,support", [
    ("continuous at both ends", "both_ends_continuous"), ("both ends continuous", "both_ends_continuous"),
    ("Both-Ends Continuous", "both_ends_continuous"), ("Continuous (both ends)", "both_ends_continuous"),
    ("continuous over two supports", "both_ends_continuous"), ("one side continuous and the other discontinuous", "one_end_continuous"),
    ("continuous at one end, the other end simply supported", "one_end_continuous"), ("one end continuous", "one_end_continuous"),
    ("CANTILEVER", "cantilever"), ("cantilever_slab", "cantilever"), ("cantilever fixed at one end", "cantilever"),
    ("a one-way cantilever slab with a fixed end", "cantilever"), ("Fixed at one end, free at the other (cantilever)", "cantilever"),
    ("simply_supported_slab", "simply_supported"), ("one_way_simply_supported", "simply_supported"), ("simply supported both ends", "simply_supported"),
    ("simple supports", "simply_supported"), ("simply supported on pinned bearings", "simply_supported"),
    ("propped cantilever", None), ("cantilever, both ends fixed", None), ("fixed at both ends", None), ("pinned", None), ("continuous", None),
    ("not continuous at one end", None), ("not simply supported", None), ("two way simply supported", None),
    ("simply supported at one end and fixed at the other", None), ("simply supported or cantilever", None),
    ("fixed at one end and free at the other", "cantilever"),
    ("one end continuous, the other end continuous", None), ("one side continuous and the other side continuous", None),
])
def test_the_support_a_call_gives_is_read_against_those_held(words, support):
    got, refused = read_support(words, _SLAB, "support_condition")
    assert got == support and (refused is None) is (support is not None)
    if refused:
        assert repr(words) in refused["error"] and all(key in refused["error"] for key in _SLAB)


@pytest.mark.parametrize("words,support", [
    ("fixed at both ends", "fixed_fixed"), ("fixed-fixed", "fixed_fixed"), ("Encastr\u00e9 at both ends", "fixed_fixed"), ("built in at both ends", "fixed_fixed"),
    ("propped cantilever", "propped_cantilever"), ("cantilever", "cantilever"), ("overhanging beam", "overhang"), ("hinged", None), ("continuous at both ends", None),
])
def test_a_beam_support_is_read_by_the_same_reader(words, support):
    assert read_support(words, beam_solver.SUPPORT_CONDITIONS, "support")[0] == support
    if support in _SUPPORTS:
        loads = [{"kind": "udl", "w": 8}]
        assert _ok("beam_reactions", span_m=6, support=words, loads=loads) == _ok("beam_reactions", span_m=6, support=support, loads=loads)


@pytest.mark.parametrize("keys", [_SLAB, beam_solver.SUPPORT_CONDITIONS])
def test_no_support_is_asked_for_and_each_held_one_reads_as_itself(keys):
    declared = support_param(keys)
    assert declared.required and [value for value, _ in declared.choices] == list(keys)
    for blank in (None, "", "  "):
        got, asked = read_support(blank, keys, "the_input")
        assert got is None and asked["needs_input"] == ["the_input"] and all(key in asked["error"] for key in keys)
    assert [read_support(key, keys, "x")[0] for key in keys] == list(keys)
    # what the support is said to mean reads as that support too
    for key, meaning in declared.choices:
        assert read_support(f"{key} ({meaning})", keys, "x")[0] in (key, None)


@pytest.mark.parametrize("span,word,ratio,ec_ratio", [(4800, "both ends continuous", 28, 30), (6000, "one_end_continuous", 24, 26),
                                                      (3000, "cantilever fixed at one end", 10, 8), (5000, "simply supported", 20, 20)])
def test_a_slab_is_worked_for_the_support_given(span, word, ratio, ec_ratio):
    assert _ok("slab_thickness_min", span_mm=span, support_condition=word)["min_thickness_mm"] == pytest.approx(span / ratio, abs=0.05)
    assert slab_thickness_min(span, word, "EC2")["min_thickness_mm"] == pytest.approx(span / ec_ratio + 25, abs=0.05)


@pytest.mark.parametrize("name,given,key", [
    ("slab_thickness_min", {"span_mm": 1800}, "support_condition"), ("slab_thickness_min", {"span_mm": 5400, "code": "eurocode"}, "support_condition"),
    ("beam_reactions", {"span_m": 6, "loads": [{"kind": "udl", "w": 8}]}, "support"),
    ("beam_governing_moment", {"span_m": 4, "loads": [{"kind": "point", "P": 20, "a": 1}]}, "support"),
])
@pytest.mark.parametrize("message", ["", "the 1.8 m cantilever slab", "fixed at both ends, spanning 5.4 m", "simply supported beam"])
def test_a_support_not_given_is_asked_for_and_never_read_from_the_message(name, given, key, message):
    asked = _tool(name, given, message)
    assert asked["status"] == "needs_input" and asked["missing"] == [key], asked
    declared = formula_registry.parameters(formula_registry.get(name))[key]
    assert all(meaning in asked["question"] for _value, meaning in declared.choices)
    assert declared.label in asked["question"] and "_" not in asked["question"]
    # the support the call gives is used, whatever the message says
    for support in ("cantilever", "simply supported"):
        worked = _tool(name, {**given, key: support}, message)
        assert worked["result"] == _ok(name, **given, **{key: support})


@pytest.mark.parametrize("name,inputs", [("beam_reactions", {"support", "support_positions_m"}), ("wind_pressure", {"code"}), ("nothing", set())])
def test_call_inputs(name, inputs):
    assert _call_inputs(name) == inputs


@pytest.mark.parametrize("span,w", [(10, 10), (6, 8)])
def test_the_message_does_not_switch_the_beam_calculator_a_call_names(span, w):
    message = f"moment of a {span} m cantilever beam with {w} kN/m distributed"
    said = _tool("beam_moment_simple", {"span_m": span, "udl_w_kn_m": w}, message)
    assert said["calculation"] == "beam_moment_simple" and said["result"]["max_moment_kn_m"] == pytest.approx(w * span ** 2 / 8)


# -- concrete shear: the working shows what governed -------------------------

@pytest.mark.parametrize("b,d,fc", [(300, 450, 30), (250, 300, 50)])
def test_the_eurocode_minimum_is_shown_when_it_governs(b, d, fc):
    low, high = (_ok("rc_beam_shear_capacity", width_mm=b, eff_depth_mm=d, fc_mpa=fc, rho_l=r, code="EC2")
                 for r in (0.0005, 0.02))
    k = min(1 + math.sqrt(200 / d), 2)
    assert low["shear_capacity_kn"] == pytest.approx(0.035 * k ** 1.5 * math.sqrt(fc) * b * d / 1000, abs=0.01)
    assert "0.035*k^1.5" in low["note"] and "0.12*k" not in low["note"]
    assert "0.12*k" in high["note"] and "0.035" not in high["note"]


@pytest.mark.parametrize("b,d,fc,rho", [(300, 600, 30, 0.03), (250, 140, 40, 0.05), (300, 140, 30, 0.01)])
def test_the_eurocode_working_gives_the_printed_figure(b, d, fc, rho):
    out = _ok("rc_beam_shear_capacity", width_mm=b, eff_depth_mm=d, fc_mpa=fc, rho_l=rho, code="EC2")
    k = float(out["note"].split("=")[2 if d > 200 else 1].split(";")[0].split("=")[-1])
    used = 0.02 if "rho held at 0.02" in out["note"] else rho
    assert out["shear_capacity_kn"] == pytest.approx(0.12 * k * (100 * used * fc) ** (1 / 3) * b * d / 1000, rel=1e-3)
    assert ("rho held at 0.02" in out["note"]) is (rho > 0.02)
    assert ("k held at 2.0" in out["note"]) is (d < 200)


@pytest.mark.parametrize("area,psi0", [(20, 0.7), (25, 0.9)])
def test_a_limit_that_governs_is_said_in_the_other_workings_too(area, psi0):
    live = _ok("live_load_reduction", base_live_load_kn_m2=3, tributary_area_m2=area, psi0=psi0, code="EC1")
    assert f"= {5 / 7 * psi0 + 10 / area:.3f}, held at 1.0" in live["note"] or 5 / 7 * psi0 + 10 / area <= 1
    assert "held" not in _ok("live_load_reduction", base_live_load_kn_m2=3, tributary_area_m2=90, code="EC1")["note"]
    column = dict(gross_area_mm2=160000, steel_area_mm2=3200, fc_mpa=30, fy_mpa=420, unsupported_length_mm=3000,
                  radius_gyration_mm=120, applied_load_kn=area * 50)
    assert "held at 1.0" in _ok("column_axial_capacity", **column, cm=0.6)["note"]
    assert "held" not in _ok("column_axial_capacity", **column)["note"]
    lap = dict(bar_diameter_mm=area, fy_mpa=420, fc_mpa=30, code="aci", confinement_ratio=1.5, casting_position_factor=1.3)
    assert "held at 1.7, not 1.95" in _ok("rebar_lap_length", **lap, coating_factor=1.5)["note"]
    assert "held" not in _ok("rebar_lap_length", **lap, coating_factor=1.2)["note"]


@pytest.mark.parametrize("b,d,fc", [(300, 200, 30), (400, 180, 90)])
def test_the_aci_limits_are_shown_when_they_govern(b, d, fc):
    capped = rc_beam_shear_capacity(b, d, fc, rho_l=0.5)
    root = min(math.sqrt(fc), 8.3)
    assert capped["shear_capacity_kn"] == pytest.approx(0.75 * 0.42 * root * b * d / 1000, abs=0.01)
    assert "0.42*sqrt(fc)" in capped["note"] and "0.66" not in capped["note"]
    assert ("8.3 MPa" in capped["note"]) is (math.sqrt(fc) > 8.3)
    assert "0.66*lambda_s" in rc_beam_shear_capacity(b, d, fc, rho_l=0.01)["note"]


# -- bolts -------------------------------------------------------------------

@pytest.mark.parametrize("size,diameter", [("M20", 20), ("M16", 16)])
def test_a_eurocode_bolt_with_no_class_or_strength_is_asked_for_one(size, diameter):
    said = _refused("bolt_shear_capacity", bolt_area_mm2=size, code="Eurocode 3")
    assert "grade" in said and "shear_strength_mpa" in said
    us = _ok("bolt_shear_capacity", bolt_area_mm2=size)
    # to AISC a nominal size is its body area, pi d^2 / 4 (AISC 360-16 J3.6)
    assert us["capacity_kn"] == pytest.approx(0.75 * 372 * math.pi * diameter ** 2 / 4 / 1000, abs=0.01)
    assert _assumed(us)["shear_strength_mpa"] == 372 and "assumed" in us["note"]
    assert "AISC 360-16" in us["constants_used"][0]["source"]


@pytest.mark.parametrize("alpha,strength", [(0.5, 700), (0.55, 800)])
def test_the_working_names_the_shear_coefficient_that_was_used(alpha, strength):
    out = _ok("bolt_shear_capacity", bolt_area_mm2="M20", code="EC3", shear_strength_mpa=strength, alpha_v=alpha)
    assert out["alpha_v"] == alpha and f"the given alpha_v {alpha} is used" in out["note"]
    assert "0.6" not in out["note"]
    assert out["capacity_kn"] == pytest.approx(alpha * strength * 245 / 1.25 / 1000, abs=0.01)


@pytest.mark.parametrize("grade,table", [("10.9", 0.5), ("12.9", 0.5), ("4.8", 0.5)])
def test_a_given_coefficient_or_strength_is_not_replaced_by_the_class_table(grade, table):
    # 0.6 and 372 used to be read as "not given" because they were the defaults.
    given = {"bolt_area_mm2": "M20", "code": "EC3", "grade": grade}
    assert _ok("bolt_shear_capacity", **given)["alpha_v"] == table
    assert _ok("bolt_shear_capacity", **given, alpha_v=0.6)["alpha_v"] == 0.6
    assert _ok("bolt_shear_capacity", **given, shear_strength_mpa=372)["shear_strength_mpa"] == 372


@pytest.mark.parametrize("grade", ["8.8", "10.9"])
def test_an_input_the_us_method_does_not_read_is_said(grade):
    assert "grade was given but" in _ok("bolt_shear_capacity", bolt_area_mm2=245, grade=grade)["note"]
    said = _ok("weld_capacity", leg_size_mm=6, length_mm=100, electrode_strength_mpa=482, steel_grade="S275")["note"]
    assert "steel_grade was given but" in said


# -- welds and tension members -----------------------------------------------

@pytest.mark.parametrize("leg,length", [(8, 200), (6, 100)])
def test_a_weld_strength_is_asked_for_and_never_assumed(leg, length):
    size = {"leg_size_mm": leg, "length_mm": length}
    assert "electrode_strength_mpa" in _refused("weld_capacity", **size)
    for given in ({}, {"electrode_strength_mpa": 490}, {"beta_w": 0.9}):
        assert "steel_grade" in _refused("weld_capacity", **size, code="EC3", **given)
    graded = _ok("weld_capacity", **size, code="EC3", steel_grade="S355")
    want = 510 / (math.sqrt(3) * 0.9 * 1.25) * 0.707 * leg * length / 1000
    assert graded["capacity_kn"] == pytest.approx(want, abs=0.01)
    assert weld_capacity(leg, length, 490)["capacity_kn"] == pytest.approx(
        0.75 * 0.6 * 490 * 0.707 * leg * length / 1000, abs=0.01)


@pytest.mark.parametrize("area,net", [(2000, 1600), (3500, 2900)])
def test_a_us_steel_does_not_stand_in_for_a_eurocode_one(area, net):
    member = {"gross_area_mm2": area, "net_area_mm2": net}
    said = _refused("steel_tension_capacity", **member, code="EN 1993-1-1")
    assert "fy_mpa" in said and "fu_mpa" in said
    us = _ok("steel_tension_capacity", **member)
    assert us["capacity_kn"] == pytest.approx(min(0.9 * 345 * area, 0.75 * 450 * net) / 1000, abs=0.01)
    assert _assumed(us)["fy_mpa"] == 345 and _assumed(us)["fu_mpa"] == 450 and "ASTM A992" in us["note"]
    assert "fy_mpa" not in _assumed(_ok("steel_tension_capacity", **member, fy_mpa=250, fu_mpa=400))


@pytest.mark.parametrize("missing", [["grade"], ["fy_mpa", "fu_mpa"]])
def test_strengths_refusal(missing):
    out = _strengths_refusal("the check", missing, "another input")
    assert out["needs_input"] == missing and " and ".join(missing) + ", or another input" in out["error"]


# -- columns and units -------------------------------------------------------

@pytest.mark.parametrize("tie,area", [("hooped", 160000), ("welded", 250000)])
def test_a_tie_type_with_no_factor_is_refused(tie, area):
    said = column_axial_capacity(area, 3200, 30, 420, tie_type=tie)["error"]
    assert tie in said and "tied or spiral" in said
    tied, spiral = (column_axial_capacity(area, 3200, 30, 420, tie_type=t)["axial_capacity_kn"] for t in ("Tied", "SPIRAL"))
    assert spiral / tied == pytest.approx(0.85 * 0.75 / (0.80 * 0.65), abs=1e-3)


@pytest.mark.parametrize("code", ["aci", "EC2"])
@pytest.mark.parametrize("length", [3000, 6000])
def test_a_slender_column_says_its_capacity_was_not_lowered(code, length):
    given = dict(gross_area_mm2=160000, steel_area_mm2=3200, fc_mpa=30, fy_mpa=420, code=code)
    short = _ok("column_axial_capacity", **given)
    long = _ok("column_axial_capacity", **given, unsupported_length_mm=length, radius_gyration_mm=100)
    assert long["is_slender"] and long["axial_capacity_kn"] == short["axial_capacity_kn"]
    assert "slenderness does not lower it" in long["note"] and "does not lower" not in short["note"]


@pytest.mark.parametrize("steel,bars", [(10000, 3000), (15000, 5000)])
def test_the_composite_column_says_it_counts_the_reinforcement(steel, bars):
    given = dict(axial_load_kn=8000, column_diameter_mm=600, steel_area_mm2=steel, concrete_grade_n_mm2=60,
                 steel_fy_mpa=355)
    without = composite_column_design(**given)
    with_bars = composite_column_design(**given, rebar_area_mm2=bars, rebar_fy_mpa=500)
    gain = bars * (500 / 1.15 - 0.85 * 60 / 1.5) / 1000
    assert with_bars["option_a"]["capacity_kn"] - without["option_a"]["capacity_kn"] == pytest.approx(gain, abs=1)
    assert f"counts the {bars} mm2 of reinforcement" in with_bars["note"]
    assert "counts the" not in without["note"]
    assert "worked only from its steel section" not in " ".join(composite_column_design.__doc__.split())
    with pytest.raises(ValueError):
        composite_column_design(axial_load_kn=8000, column_diameter_mm=-600, steel_area_mm2=steel)


@pytest.mark.parametrize("given,asked", [
    ({"steel_area_mm2": 10000}, ["concrete_grade_n_mm2", "steel_fy_mpa"]),
    ({"rebar_area_mm2": 3000, "concrete_grade_n_mm2": 40}, ["rebar_fy_mpa"]),
    ({"steel_area_mm2": 9000, "rebar_area_mm2": 2500, "rebar_fy_mpa": 460}, ["concrete_grade_n_mm2", "steel_fy_mpa"]),
    # the yield of a steel that is not there is not asked for
    ({"steel_area_mm2": 9000, "use_i_beam": False, "rebar_area_mm2": 2500, "rebar_fy_mpa": 460},
     ["concrete_grade_n_mm2"]),
])
def test_the_columns_strengths_are_asked_for_and_never_assumed(given, asked):
    out = run_calculation("composite_column_design", dict(given, axial_load_kn=4000, column_diameter_mm=600))
    shown = json.dumps(out)
    assert all(name in shown for name in asked), shown
    assert "capacity_kn" not in shown and "defaults_used" not in shown
    direct = composite_column_design(axial_load_kn=4000, column_diameter_mm=600, **given)
    assert direct["status"] == "error" and direct["missing"] == asked
    whole = dict(given, concrete_grade_n_mm2=40, steel_fy_mpa=355, rebar_fy_mpa=460)
    assert "option_a" in composite_column_design(axial_load_kn=4000, column_diameter_mm=600, **whole)
    with pytest.raises(ValueError):
        composite_column_design(axial_load_kn=4000, column_diameter_mm=600, **dict(whole, rebar_fy_mpa=0))


@pytest.mark.parametrize("load,steel,bars,carries", [(6000, 9000, 2500, (True, False)), (9000, 14000, 6000, (True, False)),
                                                     (3000, 9000, 2500, (True, True))])
def test_a_section_that_carries_the_load_is_not_called_a_safe_column(load, steel, bars, carries):
    out = composite_column_design(load, 500, 40, steel_area_mm2=steel, steel_fy_mpa=355, rebar_area_mm2=bars, rebar_fy_mpa=500)
    assert (out["option_a"]["section_carries_load"], out["option_b"]["section_carries_load"]) == carries
    assert out["sections_carrying_the_load"] == ("A or B" if all(carries) else "A")
    assert "does not say that a column is safe" in out["note"]
    assert not {"recommended", "is_safe"} & {*out, *out["option_a"], *out["option_b"]}


@pytest.mark.parametrize("steel", [9000, 12500])
def test_a_steel_area_left_out_is_said_and_not_asked_for(steel):
    alone = composite_column_design(4000, 600, 40, use_i_beam=False, steel_area_mm2=steel, steel_fy_mpa=355)
    assert alone["missing"] == ["rebar_area_mm2"] and f"{steel} mm2" in alone["error"]
    beside = composite_column_design(4000, 600, 40, use_i_beam=False, steel_area_mm2=steel, steel_fy_mpa=355,
                                     rebar_area_mm2=3000, rebar_fy_mpa=500)
    assert f"{steel} mm2 of structural steel given is not counted" in beside["note"]
    assert beside["option_a"]["not_worked"] == "use_i_beam is false"
    neither = composite_column_design(4000, 600, 40, use_i_beam=False)
    assert neither["missing"] == ["steel_area_mm2", "rebar_area_mm2"]


@pytest.mark.parametrize("name,output,unit", [
    ("masonry_wall_capacity", "slenderness_lambda_c", "-"), ("weld_capacity", "capacity_per_mm_kn", "kN/mm"),
])
def test_the_declared_unit_is_the_figures_own(name, output, unit):
    assert formula_registry.get(name).outputs[output] == unit


@pytest.mark.parametrize("height,thickness", [(3000, 200), (4000, 250)])
def test_the_masonry_slenderness_is_a_plain_ratio(height, thickness):
    out = masonry_wall_capacity(10, 200000, height, thickness, code="Eurocode 6")
    assert out["slenderness_lambda_c"] == pytest.approx(height / thickness * math.sqrt(1 / 1000), abs=1e-4)


@pytest.mark.parametrize("size,planes", [("M20", 1), ("M24", 2)])
def test_direct_calls_keep_their_shape(size, planes):
    assert bolt_shear_capacity(size, n_shear_planes=planes)["n_shear_planes"] == planes
    assert steel_tension_capacity(2000 * planes)["governing_limit_state"] == "yield"


# An input the run never read is not one it assumed -----------------------------
_SLAB_ASK = {"span_mm": 4000, "support_condition": "simply_supported"}
_COLUMN_ASK = {"gross_area_mm2": 160000, "steel_area_mm2": 3200, "fc_mpa": 30, "fy_mpa": 420}
_WALL_ASK = {"masonry_strength_mpa": 10, "net_area_mm2": 190000, "height_mm": 3000, "thickness_mm": 190}
_LIVE_ASK = {"base_live_load_kn_m2": 2.5, "tributary_area_m2": 40}
_NEVER_READ = [
    ("slab_thickness_min", _SLAB_ASK, {"cover_mm": 40, "bar_diameter_mm": 12}, {"fy_mpa": 500}),
    ("wind_pressure", {"wind_speed_m_s": 40}, {"air_density_kg_m3": 1.2}, {"kz": 1.1, "kzt": 1.2, "kd": 0.85}),
    ("live_load_reduction", _LIVE_ASK, {"psi0": 0.6}, {"kll": 2, "min_factor": 0.5, "floors_supported": 3}),
    ("masonry_wall_capacity", _WALL_ASK, {"gamma_m": 2.5, "ke": 900, "eff_height_mm": 2500},
     {"steel_area_mm2": 400, "steel_stress_mpa": 165}),
    ("column_axial_capacity", _COLUMN_ASK, {"k_factor": 0.9, "slenderness_limit": 30, "cm": 0.6},
     {"k_factor": 0.9, "slenderness_limit": 30, "cm": 0.6, "tie_type": "spiral"}),
]


def _said_as_assumed(got):
    return {row["parameter"] for row in got["result"].get("defaults_used", [])}


@pytest.mark.parametrize("name, given, only_eurocode, only_us", _NEVER_READ, ids=[r[0] for r in _NEVER_READ])
@pytest.mark.parametrize("code", ["aci", "eurocode"])
def test_an_input_the_code_never_reads_is_not_assumed_and_is_said_when_given(name, given, only_eurocode, only_us, code):
    unread = only_us if code == "eurocode" else only_eurocode
    plain = run_calculation(name, {**given, "code": code})
    assert plain["status"] == "success", plain
    assert not _said_as_assumed(plain) & set(unread)
    assert "not_applied" not in plain["result"] and "not_read" not in plain["result"]

    more = run_calculation(name, {**given, "code": code, **unread})
    assert set(more["result"]["not_applied"]) == set(unread)
    assert "Given but not used in this result: " in more["result"]["note"]
    figures = {k: v for k, v in more["result"].items() if k not in ("not_applied", "note")}
    assert figures == {k: v for k, v in plain["result"].items() if k != "note"}


@pytest.mark.parametrize("load, delta_reads_cm", [(None, False), (900, True)])
def test_a_column_with_its_length_reads_the_slenderness_inputs(load, delta_reads_cm):
    given = {**_COLUMN_ASK, "unsupported_length_mm": 4000, "radius_gyration_mm": 120, "cm": 0.6, "k_factor": 0.9}
    if load:
        given["applied_load_kn"] = load
    got = run_calculation("column_axial_capacity", given)["result"]
    assert got.get("not_applied", []) == ([] if delta_reads_cm else ["cm"])
    assert "slenderness_limit" in _said_as_assumed({"result": got})


@pytest.mark.parametrize("load, own_limit", [(None, True), (900, False)])
def test_a_eurocode_column_says_when_its_own_limit_replaced_the_given_one(load, own_limit):
    given = {**_COLUMN_ASK, "unsupported_length_mm": 4000, "radius_gyration_mm": 120, "code": "eurocode",
             "slenderness_limit": 31}
    if load:
        given["applied_load_kn"] = load
    got = run_calculation("column_axial_capacity", given)["result"]
    assert ("slenderness_limit" in got.get("not_applied", [])) is not own_limit
    assert ("limit 31" in got["note"]) is own_limit


@pytest.mark.parametrize("given, unread", [
    ({"seismic_coefficient": 0.1, "ie": 1.25}, ["ie"]),
    ({"seismic_coefficient": 0.2, "code": "eurocode", "lambda_factor": 1.0, "ag_g": 0.2}, ["ag_g", "lambda_factor"]),
    ({"sds": 1.0, "r": 8, "lambda_factor": 1.0}, ["lambda_factor"]),
    ({"code": "eurocode", "ag_g": 0.2, "soil_factor_s": 1.2, "behaviour_factor_q": 3, "r": 8}, ["r"]),
])
def test_the_base_shear_names_the_factors_it_did_not_use(given, unread):
    got = run_calculation("seismic_base_shear", {"seismic_weight_kn": 5000, **given})["result"]
    assert got["not_applied"] == unread
    assert not _said_as_assumed({"result": got}) & {"sds", "r", "ag_g"}


@pytest.mark.parametrize("thickness, taken", [(190, 9.5), (240, 12.0)])
def test_a_eurocode_wall_says_the_eccentricity_it_took(thickness, taken):
    got = run_calculation("masonry_wall_capacity", {**_WALL_ASK, "thickness_mm": thickness, "code": "eurocode"})["result"]
    row = [r for r in got["defaults_used"] if r["parameter"] == "eccentricity_mm"]
    assert len(row) == 1 and row[0]["value"] == pytest.approx(taken)
    given = run_calculation("masonry_wall_capacity", {
        **_WALL_ASK, "thickness_mm": thickness, "code": "eurocode", "eccentricity_mm": taken})["result"]
    assert "eccentricity_mm" not in _said_as_assumed({"result": given})
    assert given["capacity_kn"] == got["capacity_kn"]


@pytest.mark.parametrize("span, cover", [(4000, 40), (6200, 30)])
def test_a_sheet_step_says_which_input_its_code_did_not_read(span, cover):
    book = {"givens": [{"id": "g1", "what": "span", "value": span, "unit": "mm", "source": "user"},
                       {"id": "g2", "what": "cover", "value": cover, "unit": "mm", "source": "user"},
                       {"id": "g3", "what": "support", "value": "simply_supported", "source": "user"},
                       {"id": "g4", "what": "code", "value": "aci", "source": "user"}], "missing": [], "steps": [],
            "plan": [{"id": "s1", "entry": "formula:slab_thickness_min", "why": "the size", "inputs": {
                "span_mm": "g1", "cover_mm": "g2", "support_condition": "g3", "code": "g4"}}]}
    step = sheet.run_step(book, "s1")["steps"][0]
    assert step["status"] == "done", step
    assert step["not_applied"] == ["cover_mm"]
    assert {r["parameter"] for r in step["defaults_used"]} == {"fy_mpa"}
    book["givens"][3]["value"] = "eurocode"
    other = sheet.run_step(book, "s1")["steps"][-1]
    assert "not_applied" not in other and "fy_mpa" not in {r["parameter"] for r in other.get("defaults_used") or []}


@pytest.mark.parametrize("support", ["hinged", "", "overhung"])
def test_a_support_the_solver_does_not_hold_is_never_solved_as_another(support):
    with pytest.raises(ValueError, match="unknown support condition"):
        beam_solver._solve(6.0, [{"kind": "udl", "w": 8}], support)
