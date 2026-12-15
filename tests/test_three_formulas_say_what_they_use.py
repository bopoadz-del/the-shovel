"""The three design formulas say what they use and refuse what they assume.

Direct, kit-free tests (the mutation gate runs with no construction kit): each
imports the formula and drives it, with two inputs, so a reverted fix turns a
test red. The arithmetic is unchanged; only the printed figure and the refusal
of an unsaid assumption are asserted here.
"""
import pytest

from app.agents.hats.design.formulas.construction_formulas import (
    composite_column_design,
    concrete_mix_design_sg,
)
from app.agents.hats.design.formulas.construction_formulas_loads import seismic_base_shear


# ── concrete_mix_design_sg: the ratio printed is the ratio used ──────────────
@pytest.mark.parametrize("fine,coarse,shown", [
    (2.5, 4.0, "1:2.5:4"),   # was printed "1:2:4.0" by int(fine) beside qty at 2.5
    (1.5, 3.0, "1:1.5:3"),
])
def test_concrete_mix_prints_the_ratio_it_used(fine, coarse, shown):
    out = concrete_mix_design_sg(0.5, fine_agg_ratio=fine, coarse_agg_ratio=coarse)
    assert out["proportions"] == shown
    # the aggregate masses are worked at the full ratio, not the printed int
    assert out["fine_aggregate_kg_m3"] == round(out["cement_kg_m3"] * fine, 0)


# ── composite_column_design: each column is worked from its own steel ────────
@pytest.mark.parametrize("dia", [600, 800])
def test_composite_names_both_missing_areas_without_any_steel(dia):
    # no steel section and no rebar: both are named, not guessed at zero
    out = composite_column_design(5000, dia)
    assert out.get("status") == "error"
    assert set(out["missing"]) == {"steel_area_mm2", "rebar_area_mm2"}


@pytest.mark.parametrize("grade,shown", [(62.5, "C62.5"), (40.0, "C40")])
def test_composite_prints_the_concrete_grade_it_used(grade, shown):
    # the grade is printed in full (written_...), not int()/:.0f, so C62.5 keeps .5
    out = composite_column_design(5000, 600, grade, True, 0.0, 10_000, 355, 4_000, 500)
    assert shown in out["option_a"]["type"]


# ── seismic_base_shear: site/system values are refused when not given ────────
@pytest.mark.parametrize("kwargs,missing", [
    ({}, {"sds", "r"}),                                                  # ASCE
    ({"code": "eurocode"}, {"ag_g", "soil_factor_s", "behaviour_factor_q"}),  # EN
])
def test_seismic_refuses_ungiven_site_values_by_name(kwargs, missing):
    out = seismic_base_shear(10_000, **kwargs)
    assert out.get("status") == "error"
    assert set(out["missing"]) == missing


@pytest.mark.parametrize("kwargs,cs", [
    ({"sds": 1.0, "r": 8.0}, 0.125),            # given site values compute Cs
    ({"seismic_coefficient": 0.08}, 0.08),      # a stated coefficient works alone
])
def test_seismic_computes_when_the_values_or_a_coefficient_are_given(kwargs, cs):
    out = seismic_base_shear(10_000, **kwargs)
    assert out["seismic_response_coefficient_cs"] == cs
    assert out["code"]  # the code used is always stated
