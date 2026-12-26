"""The three calculators the owner found messed up, rebuilt (26 Dec 2026).

* rebar_lap_length: with no design code named it is the owner's site rule of
  thumb, 50 bar diameters, said as such; with a code named fy and fc are
  asked for, and to ACI with no confinement term the lap is given at both
  ends of it (ACI 318-19 25.4.2.4). Every answer is in bar diameters too.
* bolt_shear_capacity: to AISC a nominal metric size is its body area,
  pi d^2 / 4 (AISC 360-16 J3.6); to EC3 the tensile stress area.
* modulus_of_elasticity_concrete: the SI figure in MPa by default, EC2 from
  EN 1992-1-1 Table 3.1, kg/cm2 only when the metric-technical form is asked.

Every expected figure is a hand calculation written as a literal, each on
two sets of figures, through the public route the model calls.
"""
from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest

from app.lib import construction_formulas as cf


def _run(name, params):
    return cf.run_calculation(name, dict(params))


def _ok(name, params):
    env = _run(name, params)
    assert env["status"] == "success", env
    return env["result"]


# -------------------------------------------------------------- lap length

@pytest.mark.parametrize("db,lap", [(16, 800.0), (20, 1000.0)])
def test_a_lap_with_no_code_is_the_owners_rule_of_thumb_and_says_so(db, lap):
    r = _ok("rebar_lap_length", {"bar_diameter_mm": db})
    assert r["lap_length_mm"] == pytest.approx(lap, abs=0.05)
    assert r["lap_in_bar_diameters"] == 50
    assert r["basis"] == "platform rule of thumb"
    assert r["source"] == "owner's site rule of thumb, 26 Dec 2026"
    assert "not a code check" in r["note"] and "Name a design code" in r["note"]


def test_the_rule_of_thumb_figure_lives_once_declared_not_in_the_formula():
    from app.agents.hats.design.formulas import construction_formulas_structural_rc as rc
    declared = rc._LAP_K.declared()["rule_of_thumb_diameters"]
    assert declared.value == 50 and declared.source == "owner's site rule of thumb, 26 Dec 2026"
    # no number the formula's code applies is 50 (its own and its inner functions')

    def numbers(code):
        for c in code.co_consts:
            if inspect.iscode(c):
                yield from numbers(c)
            elif isinstance(c, (int, float)) and not isinstance(c, bool):
                yield c
    used = set(numbers(inspect.unwrap(rc.rebar_lap_length).__code__))
    assert 1.3 in used and 50 not in used, sorted(used)


@pytest.mark.parametrize("db,fy,fc,low,high", [
    # psi_s 1.0, psi_g 1.15: ld = 500 x 1.15 / (1.1 x sqrt 30 x c) x 20; lap = 1.3 ld
    (20, 500, 30, 1654.2, 992.5),
    # psi_s 0.8, psi_g 1.0: ld = 420 x 0.8 / (1.1 x sqrt 30 x c) x 16; lap = 1.3 ld
    (16, 420, 30, 773.3, 464.0),
])
def test_aci_with_no_confinement_term_gives_both_ends_labelled(db, fy, fc, low, high):
    r = _ok("rebar_lap_length", {"bar_diameter_mm": db, "fy_mpa": fy, "fc_mpa": fc, "code": "ACI 318-19"})
    ends = r["laps_by_confinement"]
    assert [e["confinement_ratio"] for e in ends] == [1.5, 2.5]
    assert [e["lap_length_mm"] for e in ends] == pytest.approx([low, high], abs=0.05)
    assert [e["lap_in_bar_diameters"] for e in ends] == pytest.approx([round(low / db, 1), round(high / db, 1)])
    assert all(e["when"] for e in ends) and "none is assumed" in r["note"] and "25.4.2.4" in r["note"]
    one = _ok("rebar_lap_length", {"bar_diameter_mm": db, "fy_mpa": fy, "fc_mpa": fc, "code": "aci",
                                   "confinement_ratio": 2.5})
    assert one["lap_length_mm"] == pytest.approx(high, abs=0.05)
    assert one["lap_in_bar_diameters"] == pytest.approx(round(high / db, 1))


@pytest.mark.parametrize("db,lap", [
    # fyd 434.78, fbd = 2.25 x 0.7 x 0.3 x 30^(2/3) / 1.5 = 3.0413; l0 = 1.5 x db/4 x fyd/fbd
    (20, 1072.2),
    (16, 857.8),
])
def test_ec2_is_computed_to_en_1992(db, lap):
    r = _ok("rebar_lap_length", {"bar_diameter_mm": db, "fy_mpa": 500, "fc_mpa": 30, "code": "EC2"})
    assert r["code"] == "eurocode"
    assert r["lap_length_mm"] == pytest.approx(lap, abs=0.05)
    assert r["lap_in_bar_diameters"] == pytest.approx(round(lap / db, 1))


@pytest.mark.parametrize("db,code", [(20, "EC2"), (25, "aci")])
def test_a_code_named_without_fy_asks_for_fy(db, code):
    env = _run("rebar_lap_length", {"bar_diameter_mm": db, "fc_mpa": 30, "code": code})
    assert env["status"] != "success"
    assert "fy_mpa" in env["error"] and "not assumed" in env["error"]


# -------------------------------------------------------------- bolt shear

@pytest.mark.parametrize("size,kn", [
    # 0.75 x 372 x pi x 20^2 / 4 = 0.75 x 372 x 314.16 = 87.65 kN
    ("M20", 87.65),
    # 0.75 x 372 x pi x 24^2 / 4 = 0.75 x 372 x 452.39 = 126.22 kN
    ("M24", 126.22),
])
def test_aisc_bolt_shear_takes_the_nominal_body_area(size, kn):
    r = _ok("bolt_shear_capacity", {"bolt_area_mm2": size})
    assert r["capacity_kn"] == pytest.approx(kn, abs=0.01)


@pytest.mark.parametrize("params,kn", [
    # EC3 keeps the tensile stress area: 0.6 x 800 x 245 / 1.25 = 94.08 kN
    ({"bolt_area_mm2": "M20", "code": "EC3", "grade": "8.8"}, 94.08),
    # 0.6 x 800 x 353 / 1.25 = 135.55 kN
    ({"bolt_area_mm2": "M24", "code": "EC3", "grade": "8.8"}, 135.55),
    # an area given as a number is used as given: 0.75 x 372 x 245 = 68.36 kN
    ({"bolt_area_mm2": 245}, 68.36),
    ({"bolt_area_mm2": 314.16}, 87.65),
])
def test_ec3_keeps_the_tensile_area_and_a_number_is_used_as_given(params, kn):
    assert _ok("bolt_shear_capacity", params)["capacity_kn"] == pytest.approx(kn, abs=0.01)


# -------------------------------------------------------------- concrete modulus

@pytest.mark.parametrize("fck,mpa", [(30, 25743.0), (40, 29725.0)])
def test_no_code_is_the_si_figure_in_mpa_named_as_the_default(fck, mpa):
    r = _ok("modulus_of_elasticity_concrete", {"fck_n_mm2": fck})
    assert (r["value"], r["unit"]) == (mpa, "MPa")
    assert "ACI 318-19" in r["defaults_note"]
    aci = _ok("modulus_of_elasticity_concrete", {"fck_n_mm2": fck, "code": "ACI 318-19"})
    assert (aci["value"], aci["unit"]) == (mpa, "MPa")


@pytest.mark.parametrize("fck,mpa", [
    # Ecm = 22 x ((fck + 8) / 10)^0.3 GPa: (3.8)^0.3 = 1.49259 -> 32837 MPa
    (30, 32837.0),
    # (4.8)^0.3 = 1.60092 -> 35220 MPa
    (40, 35220.0),
])
def test_ec2_is_computed_from_en_1992_table_3_1(fck, mpa):
    for code in ("EC2", "EN 1992-1-1"):
        r = _ok("modulus_of_elasticity_concrete", {"fck_n_mm2": fck, "code": code})
        assert (r["value"], r["unit"]) == (mpa, "MPa")
        assert "Table 3.1" in r["standard"]


@pytest.mark.parametrize("fck,kg,mpa", [
    # 15000 x sqrt(30 x 10.197) = 262354 kg/cm2; x 0.0980665 = 25728 MPa
    (30, 262354.0, 25728.0),
    # 15000 x sqrt(40 x 10.197) = 302941 kg/cm2; x 0.0980665 = 29708 MPa
    (40, 302941.0, 29708.0),
])
def test_kg_per_cm2_only_when_the_metric_technical_form_is_asked_for(fck, kg, mpa):
    r = _ok("modulus_of_elasticity_concrete", {"fck_n_mm2": fck, "code": "metric_technical"})
    assert (r["value"], r["unit"], r["value_mpa"]) == (kg, "kg/cm2", mpa)


_RUPTURE_ON_MAIN = json.loads(
    (Path(__file__).parent / "fixtures" / "modulus_of_rupture_on_main_b510388.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("row", _RUPTURE_ON_MAIN["rows"], ids=lambda r: f"{r['fck_n_mm2']}-{r['code']}")
def test_the_modulus_of_rupture_returns_exactly_what_it_returns_on_main(row):
    # The concrete modulus's held codes gained a flag; the rupture shares the
    # reader, so its every result on two grades and six codes is main's.
    from app.agents.hats.qaqc.formulas.construction_formulas import modulus_of_rupture
    got = modulus_of_rupture(row["fck_n_mm2"]) if row["code"] is None else \
        modulus_of_rupture(row["fck_n_mm2"], code=row["code"])
    assert got == row["result"]
