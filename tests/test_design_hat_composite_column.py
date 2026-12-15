"""Column comparison, EN 1994-1-1 §6.7.3.2: each column is worked from its own
steel. A composite column is a steel section in concrete (steel_area_mm2); a
reinforced concrete column is rebar in concrete (rebar_area_mm2). One whose own
steel is not given is named, not worked. A flat 10 percent is not a steel
contribution, and a section mass is not an area.
"""
from __future__ import annotations

import math

import pytest

from app.agents.hats.design.formulas.construction_formulas import (
    composite_column_design,
)


def _npl(diameter_mm, fck, steel_area=0.0, steel_fy=355.0,
         rebar_area=0.0, rebar_fy=500.0) -> float:
    ag = math.pi * (diameter_mm / 2.0) ** 2
    ac = ag - steel_area - rebar_area
    return (
        steel_area * steel_fy
        + 0.85 * ac * (fck / 1.5)
        + rebar_area * (rebar_fy / 1.15)
    ) / 1000.0


@pytest.mark.parametrize("dia,fck,steel", [(500, 40, 10000), (600, 50, 12000)])
def test_a_composite_column_uses_its_steel_section_and_the_concrete_factors(dia, fck, steel):
    # composite column: a structural steel section in concrete
    r = composite_column_design(
        axial_load_kn=1000, column_diameter_mm=dia, concrete_grade_n_mm2=fck,
        steel_area_mm2=steel, steel_fy_mpa=355,
    )
    assert r["option_a"]["capacity_kn"] == pytest.approx(
        _npl(dia, fck, steel_area=steel, steel_fy=355), abs=1)
    # with only a steel section, the reinforced-concrete column is not worked
    assert r["option_b"]["not_worked"]


@pytest.mark.parametrize("dia,fck,rebar", [(500, 40, 2000), (600, 50, 3000)])
def test_a_reinforced_column_uses_the_concrete_factors_and_its_rebar(dia, fck, rebar):
    # reinforced concrete column: rebar in concrete, no steel section
    r = composite_column_design(
        axial_load_kn=1000, column_diameter_mm=dia, concrete_grade_n_mm2=fck,
        rebar_area_mm2=rebar, rebar_fy_mpa=500,
    )
    assert r["option_b"]["capacity_kn"] == pytest.approx(
        _npl(dia, fck, rebar_area=rebar, rebar_fy=500), abs=1)
    # with no steel section, the composite column is not worked
    assert r["option_a"]["not_worked"]


@pytest.mark.parametrize("dia", [500, 700])
def test_a_call_with_no_steel_names_both_missing_areas(dia):
    out = composite_column_design(axial_load_kn=1000, column_diameter_mm=dia)
    assert out["status"] == "error"
    assert set(out["missing"]) == {"steel_area_mm2", "rebar_area_mm2"}


def test_steel_area_contributes_its_yield_not_a_flat_ten_percent():
    with_steel = composite_column_design(
        axial_load_kn=1000, column_diameter_mm=500, concrete_grade_n_mm2=40,
        steel_area_mm2=10000, steel_fy_mpa=355,
    )
    with_steel_and_mass = composite_column_design(
        axial_load_kn=1000, column_diameter_mm=500, concrete_grade_n_mm2=40,
        steel_area_mm2=10000, steel_fy_mpa=355, i_beam_weight_t=2.0,
    )
    expect = _npl(500, 40, steel_area=10000, steel_fy=355)
    assert with_steel["option_a"]["capacity_kn"] == pytest.approx(expect, abs=1)
    # a section mass is not an area: 2 t does not change the worked capacity
    assert with_steel_and_mass["option_a"]["capacity_kn"] == pytest.approx(expect, abs=1)
    # the steel adds its real yield, far more than a flat ten percent on the
    # concrete-only resistance of the same gross section
    concrete_only = _npl(500, 40)
    assert with_steel["option_a"]["capacity_kn"] != pytest.approx(concrete_only * 1.10, abs=1)
