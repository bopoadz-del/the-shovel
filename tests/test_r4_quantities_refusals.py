"""Refusals of the quantities hat's cost build-ups, named and never computed past.

Every message below is the one the formula prints for the input given; each
figure in it is the input itself (0.15 percent read as a fraction is 15
percent: 0.15 x 100 = 15).
"""
import pytest

from app.agents.base.formulas.construction_formulas_quantities import _and
from app.agents.hats.quantities.formulas.construction_formulas import (
    _first_refusal,
    _negative_refusal,
    _percent_refusal,
    _positive_refusal,
    cost_buildup_formwork,
    crane_cost_estimate,
    mobilization_cost_estimate,
)
from app.agents.hats.quantities.formulas.construction_formulas_quantities import rebar_weight


@pytest.mark.parametrize("names, joined", [
    (["length_m"], "length_m"),
    (["diameter_m", "height_m"], "diameter_m and height_m"),
    (("length_m", "width_m", "thickness_m"), "length_m, width_m and thickness_m"),
])
def test_and_joins_the_names_a_refusal_lists(names, joined):
    assert _and(names) == joined


@pytest.mark.parametrize("field, value, message", [
    ("indirect_percent", 0.15,
     "indirect_percent 0.15 reads as a fraction, and indirect_percent is in percent: "
     "write 15 for 15 percent."),
    ("margin_percent", 0.5,
     "margin_percent 0.5 reads as a fraction, and margin_percent is in percent: "
     "write 50 for 50 percent."),
])
def test_percent_refusal_refuses_a_fraction_in_a_percent_field(field, value, message):
    assert _percent_refusal(field, value) == message


@pytest.mark.parametrize("value, margin, message", [
    (100, True, "margin must be less than 100 percent: margin_percent is the margin on "
                "selling price, so 100 or more leaves no selling price."),
    (15, True, None),
    (18, False, None),
])
def test_percent_refusal_reads_a_percent_and_bounds_the_margin(value, margin, message):
    assert _percent_refusal("margin_percent", value, margin=margin) == message


@pytest.mark.parametrize("field, value, why, message", [
    ("shuttering_uses", 0, "the supply is spread over the uses",
     "shuttering_uses must be more than 0 (given 0): the supply is spread over the uses."),
    ("crane_output_m2_hr", -2.5, "the crane rate is spread over its output",
     "crane_output_m2_hr must be more than 0 (given -2.5): the crane rate is spread over its output."),
    ("shuttering_uses", 6, "the supply is spread over the uses", None),
])
def test_positive_refusal_names_a_divisor_of_0_or_less(field, value, why, message):
    assert _positive_refusal(field, value, why) == message


@pytest.mark.parametrize("value, message", [
    (-10, "area_m2 must be 0 or more (given -10)."),
    (-0.5, "area_m2 must be 0 or more (given -0.5)."),
    (0, None),
])
def test_negative_refusal_names_a_quantity_below_0(value, message):
    assert _negative_refusal("area_m2", value) == message


@pytest.mark.parametrize("checks, refusal", [
    ((None, "area_m2 must be 0 or more (given -5).", None),
     {"error": "area_m2 must be 0 or more (given -5)."}),
    (("shuttering_uses must be more than 0 (given 0): the supply is spread over the uses.",
      "indirect_percent 0.1 reads as a fraction, and indirect_percent is in percent: write 10 for 10 percent."),
     {"error": "shuttering_uses must be more than 0 (given 0): the supply is spread over the uses. "
               "indirect_percent 0.1 reads as a fraction, and indirect_percent is in percent: "
               "write 10 for 10 percent."}),
    ((None, None), None),
])
def test_first_refusal_joins_every_named_check(checks, refusal):
    assert _first_refusal(*checks) == refusal


@pytest.mark.parametrize("remote_area_factor", [None, ""])
def test_crane_cost_estimate_asks_for_the_remote_area_factor(remote_area_factor):
    out = crane_cost_estimate(2, 6, 10000, False, False, 5000, 4000,
                              remote_area_factor=remote_area_factor)
    assert out == {"error": "remote_area_factor not given: give 1 for no remote-area uplift",
                   "needs_input": ["remote_area_factor"]}


_FORMWORK = dict(shuttering_supply_per_m2=60, shuttering_uses=6, scaffolding_per_m2_day=0.5,
                 cycle_days=7, labour_mhr_m2=1.2, labour_rate_per_hr=25, crane_rate_per_hr=300,
                 crane_output_m2_hr=40, indirect_percent=10, margin_percent=5)


@pytest.mark.parametrize("area_m2, change, error", [
    (100, {"shuttering_uses": 0},
     "shuttering_uses must be more than 0 (given 0): the supply is spread over the uses."),
    (100, {"indirect_percent": 0.1},
     "indirect_percent 0.1 reads as a fraction, and indirect_percent is in percent: "
     "write 10 for 10 percent."),
    (-5, {}, "area_m2 must be 0 or more (given -5)."),
])
def test_cost_buildup_formwork_returns_the_refusal_and_prices_nothing(area_m2, change, error):
    assert cost_buildup_formwork(area_m2, **{**_FORMWORK, **change}) == {"error": error}


@pytest.mark.parametrize("remote_area_factor", [None, ""])
def test_mobilization_cost_estimate_asks_for_the_remote_area_factor(remote_area_factor):
    out = mobilization_cost_estimate(50, 12, remote_area_factor=remote_area_factor)
    assert out == {"error": "remote_area_factor not given: give 1 for no remote-area uplift",
                   "needs_input": ["remote_area_factor"]}


@pytest.mark.parametrize("masses, error", [
    ({"total_weight_kg": 1000, "total_mass_kg": 1000},
     "give one mass, not 2: total_weight_kg, total_mass_kg were all given."),
    ({"total_mass_kg": 500, "total_mass_t": 0.5},
     "give one mass, not 2: total_mass_kg, total_mass_t were all given."),
    ({"total_weight_kg": 1000, "total_mass_kg": 1000, "total_mass_t": 1},
     "give one mass, not 3: total_weight_kg, total_mass_kg, total_mass_t were all given."),
])
def test_rebar_weight_refuses_two_masses_for_one_figure(masses, error):
    assert rebar_weight(16, **masses) == {"error": error}
