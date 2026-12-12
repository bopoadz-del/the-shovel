"""Knowledge-base formula inputs that are not real values of the quantity
are refused by name (owner's policy 12 Dec 2026, P4 and P6; tester round 3
D12-residual, D18 and D20): a zero content or optimum moisture, a density in
kg/m3 in a t/m3 field, a loose density above the compacted one, a Marshall
flow in another unit, and a null, text, NaN or infinite value.

Every bound is declared on the variable in construction_kb.json; these tests
run the evaluator and its helpers in app.blocks._knowledge."""
import asyncio
import math

import pytest
import sympy

from app.blocks._knowledge import (
    _as_number,
    _bound_by_others,
    _input_refusal,
    _missing_inputs,
    _zero_divisors,
    evaluate,
    get_rule,
)


def _expr(rule_id):
    entry = get_rule(rule_id)
    symbols = {name: sympy.Symbol(name) for name in entry["variables"]}
    return sympy.sympify(entry["expression"], locals=symbols, evaluate=False)


def _refusal(rule_id, values):
    with pytest.raises(ValueError) as exc:
        evaluate(rule_id, **values)
    return str(exc.value)


# The 11 knowledge lines' stored examples, each figure worked by hand:
# 2.18 x 96 / (100 x 1.6) = 1.308; 1000 x 4.5 / 100 = 45; 1000 x 4.45 / 100
# = 44.5; 47.2 - 44.5 = 2.7; 500 - 430 = 70; 1000 x 12 = 12000; 960 / 320 = 3;
# 1633 / 2.6 = 628.0769...; 18 / 1.2 = 15; ceil(3000 / (5000 x 0.25)) = 3;
# 1000 x 2 x (8 - 3) / 100 = 100.
@pytest.mark.parametrize("rule_id, values, result", [
    ("earthworks.swelling_factor", {"A": 2.18, "B": 1.6, "C": 96}, 1.308),
    ("asphalt.bitumen_budget", {"tonnage_laid": 1000, "budget_allowance": 4.5}, 45.0),
    ("asphalt.theoretical_bitumen", {"tonnage_laid": 1000, "bitumen_content": 4.45}, 44.5),
    ("asphalt.material_overconsumption", {"actual_consumption": 47.2, "theoretical_consumption": 44.5}, 2.7),
    ("asphalt.material_stock", {"cumulative_received": 500, "cumulative_consumption": 430}, 70.0),
    ("asphalt.haul_ton_km", {"quantity_laid": 1000, "average_haul_distance": 12}, 12000.0),
    ("asphalt.paving_hours", {"tonnage_to_lay": 960, "paver_rate": 320}, 3.0),
    ("asphalt.marshall_stiffness", {"marshall_stability": 1633, "marshall_flow": 2.6}, 628.0769230769),
    ("earthworks.compacted_material", {"E_loose": 18, "D": 1.2}, 15.0),
    ("earthworks.fill_layers", {"fill_volume": 3000, "area": 5000, "layer_thickness": 0.25}, 3.0),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 2, "optimum_moisture": 8, "natural_moisture": 3}, 100.0),
])
def test_the_stored_examples_keep_their_figures(rule_id, values, result):
    assert evaluate(rule_id, **values)["result"] == pytest.approx(result, rel=1e-9)


# Real values at the edge of a bound are still taken: 1633 / 8 = 204.125;
# a dry fill (natural moisture 0) needs 1000 x 2 x 8 / 100 = 160 t of water;
# a loose density equal to a compacted 1.6 gives 1.6 x 100 / (100 x 1.6) = 1.
@pytest.mark.parametrize("rule_id, values, result", [
    ("asphalt.marshall_stiffness", {"marshall_stability": 1633, "marshall_flow": 8}, 204.125),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 2, "optimum_moisture": 8, "natural_moisture": 0}, 160.0),
    ("earthworks.swelling_factor", {"A": 1.6, "B": 1.6, "C": 100}, 1.0),
])
def test_a_real_value_at_a_bound_is_taken(rule_id, values, result):
    assert evaluate(rule_id, **values)["result"] == pytest.approx(result, rel=1e-9)


@pytest.mark.parametrize("rule_id, values, words", [
    ("asphalt.theoretical_bitumen", {"tonnage_laid": 1000, "bitumen_content": 0},
     "bitumen_content must be more than 0 (given 0): a percent by mass of the mix"),
    ("asphalt.bitumen_budget", {"tonnage_laid": 1000, "budget_allowance": 0},
     "budget_allowance must be more than 0 (given 0): a percent of the mix"),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 2, "optimum_moisture": 0, "natural_moisture": 3},
     "optimum_moisture must be more than 0 (given 0): a percent of dry mass"),
])
def test_a_zero_content_or_optimum_moisture_is_refused_by_name(rule_id, values, words):
    assert _refusal(rule_id, values).startswith(words)


@pytest.mark.parametrize("rule_id, values, words", [
    ("earthworks.swelling_factor", {"A": 2180, "B": 1.6, "C": 96}, "A must be at most 3 (given 2180)"),
    ("earthworks.swelling_factor", {"A": 2.18, "B": 1600, "C": 96}, "B must be at most 3 (given 1600)"),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 2000, "optimum_moisture": 8, "natural_moisture": 3},
     "density must be at most 3 (given 2000)"),
])
def test_a_density_in_kg_per_m3_is_refused_naming_t_per_m3(rule_id, values, words):
    msg = _refusal(rule_id, values)
    assert msg.startswith(words)
    assert "in t/m3" in msg and "kg/m3" in msg


@pytest.mark.parametrize("flow", [150, 10])
def test_a_marshall_flow_in_another_unit_is_refused(flow):
    msg = _refusal("asphalt.marshall_stiffness", {"marshall_stability": 1633, "marshall_flow": flow})
    assert msg.startswith(f"marshall_flow must be at most 8 (given {flow}): a flow in mm")
    assert "2 to 4 mm" in msg


# 1.62 x 96 / 100 = 1.5552, under the loose 1.6: a swelling factor of 0.972.
@pytest.mark.parametrize("values, words", [
    ({"A": 1.5, "B": 1.6, "C": 96}, "B must be at most A (given B 1.6, A 1.5)"),
    ({"A": 1.62, "B": 1.6, "C": 96}, "B must be at most A * C / 100 (given B 1.6, A * C / 100 1.5552)"),
    ({"A": 2.18, "B": 1.6, "C": 96}, ""),
    ({"A": 2.18, "B": 1.6}, ""),
])
def test_bound_by_others_refuses_a_loose_density_above_the_compacted_one(values, words):
    refusal = _bound_by_others(get_rule("earthworks.swelling_factor"), values)
    assert (refusal or "").split(": ")[0] == words


@pytest.mark.parametrize("values", [
    {"A": 1.5, "B": 1.6, "C": 96},
    {"A": 1.62, "B": 1.6, "C": 96},
])
def test_a_swelling_factor_under_1_is_refused_by_name(values):
    msg = _refusal("earthworks.swelling_factor", values)
    assert msg.startswith("B must be at most A")
    assert "never under 1" in msg


@pytest.mark.parametrize("rule_id, values, words", [
    ("asphalt.paving_hours", {"tonnage_to_lay": "1,000", "paver_rate": 320},
     "tonnage_to_lay needs a number, not “1,000”"),
    ("asphalt.paving_hours", {"tonnage_to_lay": 960, "paver_rate": "320 t/h"},
     "paver_rate needs a number, not “320 t/h”"),
    ("earthworks.swelling_factor", {"A": math.nan, "B": 1.6, "C": 96},
     "A needs a number, not a value with no finite size"),
    ("asphalt.paving_hours", {"tonnage_to_lay": 960, "paver_rate": math.inf},
     "paver_rate needs a number, not a value with no finite size"),
    ("earthworks.fill_layers", {"fill_volume": 3000, "area": math.inf, "layer_thickness": 0.25},
     "area needs a number, not a value with no finite size"),
    ("asphalt.haul_ton_km", {"quantity_laid": 10 ** 400, "average_haul_distance": 12},
     "quantity_laid needs a number, not a value with no finite size"),
    ("earthworks.swelling_factor", {"A": 2.18, "B": 1.6, "C": None}, "C not given"),
])
def test_a_value_that_is_not_a_number_is_refused_by_name(rule_id, values, words):
    assert _refusal(rule_id, values).startswith(words)


@pytest.mark.parametrize("values, words", [
    ({"rule_id": "earthworks.swelling_factor", "values": {"A": 2.18, "B": 1.6, "C": None}}, "C not given"),
    ({"rule_id": "asphalt.paving_hours", "values": {"tonnage_to_lay": 960, "paver_rate": "320 t/h"}},
     "paver_rate needs a number"),
])
def test_the_advisor_block_names_the_refused_value(values, words):
    from app.blocks.construction_advisor import ConstructionAdvisorBlock

    out = asyncio.run(ConstructionAdvisorBlock().process({"query": "knowledge formula", **values}))
    assert out["evaluation_error"].startswith(words)
    assert "evaluation" not in out


@pytest.mark.parametrize("value, number", [
    ("4.45", 4.45),
    (" 12 ", 12.0),
    (320, 320.0),
])
def test_as_number_reads_a_plain_number(value, number):
    assert _as_number(value) == number


@pytest.mark.parametrize("value", [
    True, False, "1,000", "320 t/h", math.nan, math.inf, "1e400", 10 ** 400, None, [1],
])
def test_as_number_reads_no_number_from_what_is_not_a_finite_number(value):
    assert _as_number(value) is None


@pytest.mark.parametrize("rule_id, values, refusal", [
    ("earthworks.swelling_factor", {"C": 150},
     "C must be at most 110 (given 150): a percent of the modified Proctor density, 96 for 96 percent"),
    ("asphalt.paving_hours", {"paver_rate": "320 t/h"}, "paver_rate needs a number, not “320 t/h”"),
    ("asphalt.paving_hours", {"tonnage_to_lay": 960}, None),
    ("earthworks.swelling_factor", {"A": 2.18}, None),
])
def test_input_refusal_reads_only_the_values_given(rule_id, values, refusal):
    assert _input_refusal(get_rule(rule_id), values) == refusal


@pytest.mark.parametrize("values, missing", [
    ({"A": 2.18, "B": 1.6, "C": None}, ["C"]),
    ({"A": None, "B": 1.6}, ["A", "C"]),
    ({"A": 2.18, "B": 1.6, "C": 96}, []),
])
def test_missing_inputs_counts_a_null_as_not_given(values, missing):
    assert _missing_inputs(_expr("earthworks.swelling_factor"), values) == missing


@pytest.mark.parametrize("rule_id, values, names", [
    ("earthworks.loader_buckets_per_truck", {"truck_capacity": 18, "bucket_capacity": 0}, ["bucket_capacity"]),
    ("asphalt.paving_hours", {"tonnage_to_lay": 960, "paver_rate": 0}, ["paver_rate"]),
    ("asphalt.paving_hours", {"tonnage_to_lay": 0, "paver_rate": 320}, []),
])
def test_zero_divisors_names_only_a_zero_the_formula_divides_by(rule_id, values, names):
    assert _zero_divisors(_expr(rule_id), values) == names
