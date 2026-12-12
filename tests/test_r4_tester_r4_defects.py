"""Round 4 tester defects on PR 963 (owner's policy 12 Dec, P4 and P6).

D24: a key the knowledge line does not read, sent as null, is not one of its
figures and does not stop the line. D25: finite inputs whose result has no
finite size are refused by name, never returned as inf. D26: two bidders under
one name are refused in both tender lines. D27: the mix-content field ranges
agree with the mix-content words (aggregate up to 4000 kg/m3, water up to 400
L/m3)."""
from __future__ import annotations

import pytest

from app.blocks._knowledge import _extreme_shown, _no_finite_result, evaluate
from app.agents.hats.procurement.formulas.construction_knowledge import (
    _repeated_names_refusal,
    evaluate_tender,
)
from app.agents.hats.procurement.formulas.construction_formulas import bid_weighted_totals
from app.lib import construction_formulas as cf


# ── D24 ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "rule_id,values,expected",
    [
        # 960 t at 320 t/h is 3 hours of paving.
        ("asphalt.paving_hours", {"tonnage_to_lay": 960, "paver_rate": 320, "unit": None}, 3.0),
        # 1000 t hauled 12 km is 12000 t-km.
        ("asphalt.haul_ton_km", {"quantity_laid": 1000, "average_haul_distance": 12, "note": None}, 12000.0),
    ],
)
def test_a_null_key_the_line_does_not_read_is_not_one_of_its_figures(rule_id, values, expected):
    assert evaluate(rule_id, **values)["result"] == expected


# ── D25 ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "rule_id,values,named",
    [
        ("asphalt.paving_hours", {"tonnage_to_lay": 960, "paver_rate": 1e-320}, "paver_rate 1e-320"),
        ("asphalt.haul_ton_km", {"quantity_laid": 1e308, "average_haul_distance": 1e10}, "quantity_laid 1e+308"),
    ],
)
def test_a_result_with_no_finite_size_is_refused_naming_the_figures(rule_id, values, named):
    with pytest.raises(ValueError) as caught:
        evaluate(rule_id, **values)
    message = str(caught.value)
    assert message.startswith("the result has no finite size from ") is True
    assert (named in message) == True  # noqa: E712


@pytest.mark.parametrize(
    "value,shown",
    [(960.0, "960"), (0.0, "0"), (1e-320, "1e-320"), (1e308, "1e+308"), (2.5e-7, "2.5e-07")],
)
def test_an_extreme_figure_is_written_in_powers_of_ten_and_an_everyday_one_in_full(value, shown):
    assert _extreme_shown(value) == shown


@pytest.mark.parametrize(
    "values,expected",
    [
        ({"a": 2.0, "b": 1e-320},
         "the result has no finite size from a 2, b 1e-320: check each figure is in the unit the line asks for"),
        ({"a": 1e308, "b": 10.0, "unit": None},
         "the result has no finite size from a 1e+308, b 10: check each figure is in the unit the line asks for"),
    ],
)
def test_the_no_finite_result_refusal_names_only_the_lines_own_inputs(values, expected):
    import sympy

    a, b = sympy.symbols("a b")
    assert _no_finite_result(a / b, values) == expected


# ── D26 ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "names,expected",
    [
        (["A", "A"], "two or more bidders have the same name: A (2 times). Give each bidder its own name."),
        (["A", "B", "B", "C", "C", "C"],
         "two or more bidders have the same name: B (2 times), C (3 times). Give each bidder its own name."),
        (["A", "B"], None),
    ],
)
def test_a_repeated_bidder_name_is_named(names, expected):
    assert _repeated_names_refusal(names) == expected


_TWO_AS = [{"name": "A", "technical": 0.8, "commercial": 0.7},
           {"name": "A", "technical": 60, "commercial": 90}]


@pytest.mark.parametrize(
    "bidders,expected",
    [
        (_TWO_AS, "No totals are computed: two or more bidders have the same name: A (2 times). "
                  "Give each bidder its own name."),
        ([{"name": "A", "technical": 80, "commercial": 70},
          {"name": "A", "technical": 60, "commercial": 90}],
         "No totals are computed: two or more bidders have the same name: A (2 times). "
         "Give each bidder its own name."),
    ],
)
def test_bid_weighted_totals_refuses_two_bidders_under_one_name(bidders, expected):
    out = bid_weighted_totals(bidders=bidders, weights={"technical": 60, "commercial": 40})
    assert out == {"error": expected}


@pytest.mark.parametrize(
    "tenderers,expected",
    [
        (_TWO_AS, "two or more bidders have the same name: A (2 times). Give each bidder its own name."),
        ([{"name": "B", "technical": 80, "commercial": 70},
          {"name": "B", "technical": 60, "commercial": 90},
          {"name": "C", "technical": 50, "commercial": 50}],
         "two or more bidders have the same name: B (2 times). Give each bidder its own name."),
    ],
)
def test_evaluate_tender_refuses_two_bidders_under_one_name(tenderers, expected):
    out = evaluate_tender(tenderers=tenderers, weights={"technical": 60, "commercial": 40})
    assert out == {"error": expected}


# ── D27 ────────────────────────────────────────────────────────────────────
_MIX = dict(quantity_m3=18.9, cement_kg_m3=400, cement_price_per_t=300, aggregate_price_per_t=40,
            water_price_per_m3=5, microsilica_kg_m3=12, microsilica_price_per_kg=2,
            plasticizer_lit_m3=5, plasticizer_price_per_lit=3, plant_cost_per_m3=20,
            labour_cost_per_m3=35, erection_per_m3=10, power_per_m3=4, indirect_per_m3=8,
            waste_percent=3, indirect_percent=18, margin_percent=15)


@pytest.mark.parametrize("field,value", [("aggregate_kg_m3", 3500), ("aggregate_kg_m3", 4000), ("water_l_m3", 400)])
def test_a_mix_content_inside_the_stated_range_is_taken(field, value):
    out = cf.run_calculation("cost_buildup_concrete", {**_MIX, field: value})
    assert (out.get("status"), field) == ("success", field), out


@pytest.mark.parametrize("field,value,limit", [("aggregate_kg_m3", 4001, "4,000"), ("water_l_m3", 401, "400")])
def test_a_mix_content_above_the_stated_range_names_the_same_top(field, value, limit):
    out = cf.run_calculation("cost_buildup_concrete", {**_MIX, field: value})
    assert out.get("status") != "success"
    assert (limit in out["error"]) == True, out  # noqa: E712


# ── natural moisture: one stated convention ────────────────────────────────
@pytest.mark.parametrize(
    "natural,expected",
    [
        # 1000 m3 x 2 t/m3 x (8 - 0.5) / 100 = 150 t: under 1 is under 1 percent
        (0.5, 150.0),
        # 1000 x 2 x (8 - 3) / 100 = 100 t
        (3, 100.0),
    ],
)
def test_natural_moisture_is_a_percent_including_under_one(natural, expected):
    out = evaluate("earthworks.compaction_water", daily_quantity=1000, density=2,
                   optimum_moisture=8, natural_moisture=natural)
    assert out["result"] == expected


@pytest.mark.parametrize("natural", [-1, -0.5])
def test_a_negative_natural_moisture_is_refused_by_name(natural):
    with pytest.raises(ValueError) as caught:
        evaluate("earthworks.compaction_water", daily_quantity=1000, density=2,
                 optimum_moisture=8, natural_moisture=natural)
    assert str(caught.value).startswith("natural_moisture is in percent and must be 0 or more") == True  # noqa: E712


# ── D29: the t/m3 hint on the calculator's own refusal ──────────────────────
@pytest.mark.parametrize(
    "unit,lo,hi,number,expected",
    [
        ("kg/m3", 300, 4000, 1.839, {"unit": "t/m3", "value": 1839.0, "exponent": 3}),
        ("L/m3", 50, 400, 0.16, {"unit": "m3/m3", "value": 160.0, "exponent": 3}),
        ("kg/m3", 50, 1000, 20, None),  # 20000 is out of range too: no hint
        ("kg/m3", 50, 1000, -0.4, None),
        ("mm", 6, 50, 0.012, {"unit": "m", "value": 12.0, "exponent": 3}),
    ],
)
def test_scale_hint_reads_a_content_per_m3_in_its_larger_unit(unit, lo, hi, number, expected):
    from app.lib.formula_registry import Param, scale_hint

    hint = scale_hint(Param(unit, lo, hi), number)
    if hint is not None:
        hint = {**hint, "value": round(hint["value"], 9)}
    assert hint == expected


@pytest.mark.parametrize(
    "value,hint",
    [(1.839, "If that figure is in t/m3, it is 1,839 kg/m³ (multiply by 1e3)."),
     (0.3, "If that figure is in t/m3, it is 300 kg/m³ (multiply by 1e3).")],
)
def test_the_calculator_names_the_kg_figure_of_a_tonne_aggregate(value, hint):
    out = cf.run_calculation("cost_buildup_concrete", {**_MIX, "aggregate_kg_m3": value})
    assert (hint in out["error"]) == True, out  # noqa: E712
