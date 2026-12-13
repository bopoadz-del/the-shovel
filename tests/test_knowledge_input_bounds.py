"""Knowledge-base inputs out of range, in the wrong convention or missing
are refused by name (owner's policy 12 Dec 2026, P4, P6, P7).

Every bound is declared on the variable in construction_kb.json (``min``,
``max``, ``above_zero``, ``form``); these tests run the evaluator, and one
test reads the declarations so no entry's bound lives in code."""
import json
from pathlib import Path

import pytest

from app.blocks._knowledge import evaluate

KB = Path(__file__).resolve().parents[1] / "app" / "knowledge" / "construction_kb.json"


@pytest.mark.parametrize("rule_id, values, words", [
    ("asphalt.theoretical_bitumen", {"tonnage_laid": 1000, "bitumen_content": 150},
     "bitumen_content must be at most 100 (given 150)"),
    ("asphalt.bitumen_budget", {"tonnage_laid": 1000, "budget_allowance": 150},
     "budget_allowance must be at most 100 (given 150)"),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 2, "optimum_moisture": 150, "natural_moisture": 3},
     "optimum_moisture must be at most 100 (given 150)"),
    ("earthworks.swelling_factor", {"A": 2.18, "B": 1.6, "C": 150},
     "C must be at most 110 (given 150)"),
])
def test_a_percent_past_its_real_range_is_refused(rule_id, values, words):
    with pytest.raises(ValueError, match=words.replace("(", r"\(").replace(")", r"\)")):
        evaluate(rule_id, **values)


@pytest.mark.parametrize("rule_id, values, name", [
    ("asphalt.marshall_stiffness", {"marshall_stability": 1633, "marshall_flow": -2.6}, "marshall_flow"),
    ("earthworks.fill_layers", {"fill_volume": -3000, "area": 5000, "layer_thickness": 0.25}, "fill_volume"),
    ("asphalt.haul_ton_km", {"quantity_laid": 1000, "average_haul_distance": -12}, "average_haul_distance"),
    ("asphalt.haul_ton_km", {"quantity_laid": 1000, "average_haul_distance": 0}, "average_haul_distance"),
    ("asphalt.material_stock", {"cumulative_received": -500, "cumulative_consumption": 430}, "cumulative_received"),
    ("asphalt.material_overconsumption", {"actual_consumption": -47.2, "theoretical_consumption": 44.5},
     "actual_consumption"),
    ("earthworks.compaction_water",
     {"daily_quantity": -1000, "density": 2, "optimum_moisture": 8, "natural_moisture": 3}, "daily_quantity"),
    ("equipment.shift_quantity", {"daily_quantity": -1000, "shift_hours": 11, "hours_per_day": 20},
     "daily_quantity"),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 0, "optimum_moisture": 8, "natural_moisture": 3}, "density"),
])
def test_a_negative_or_zero_quantity_is_refused_by_name(rule_id, values, name):
    with pytest.raises(ValueError, match=rf"^{name} must be (more than|at least) 0"):
        evaluate(rule_id, **values)


@pytest.mark.parametrize("rule_id, values, result", [
    ("asphalt.material_stock", {"cumulative_received": 0, "cumulative_consumption": 0}, 0.0),
    ("asphalt.theoretical_bitumen", {"tonnage_laid": 0, "bitumen_content": 4.45}, 0.0),
    ("asphalt.haul_ton_km", {"quantity_laid": 0, "average_haul_distance": 12}, 0.0),
])
def test_zero_is_taken_where_it_is_a_real_period_figure(rule_id, values, result):
    assert evaluate(rule_id, **values)["result"] == result


@pytest.mark.parametrize("d", [0.8, 20])
def test_a_swelling_factor_in_the_wrong_convention_names_the_factor_form(d):
    with pytest.raises(ValueError) as exc:
        evaluate("earthworks.compacted_material", E_loose=18, D=d)
    assert str(exc.value).startswith("D must be at ")
    assert "1.31 for 31 percent swell" in str(exc.value)


@pytest.mark.parametrize("rule_id, values", [
    ("earthworks.fill_layers", {"fill_volume": 3000, "area": 5000, "layer_thickness": 250}),
    ("earthworks.grader_volume_rate", {"grader_area_rate": 750, "layer_thickness": 250}),
])
def test_a_layer_thickness_in_millimetres_is_refused_naming_metres(rule_id, values):
    with pytest.raises(ValueError) as exc:
        evaluate(rule_id, **values)
    msg = str(exc.value)
    assert msg.startswith("layer_thickness must be at most 2 (given 250)")
    assert "in metres: write 0.25 for 250 mm" in msg


def test_a_missing_input_is_refused_naming_every_missing_variable():
    with pytest.raises(ValueError, match=r"^area, layer_thickness not given$"):
        evaluate("earthworks.fill_layers", fill_volume=3000)
    with pytest.raises(ValueError, match=r"^B, C not given$"):
        evaluate("earthworks.swelling_factor", A=2.18)


@pytest.mark.parametrize("rule_id, values, result", [
    ("earthworks.swelling_factor", {"A": 2.18, "B": 1.6, "C": 96}, 1.308),
    ("earthworks.compacted_material", {"E_loose": 18, "D": 1.2}, 15.0),
    ("earthworks.fill_layers", {"fill_volume": 3000, "area": 5000, "layer_thickness": 0.25}, 3.0),
    ("earthworks.compaction_water",
     {"daily_quantity": 1000, "density": 2, "optimum_moisture": 8, "natural_moisture": 3}, 100.0),
    ("asphalt.marshall_stiffness", {"marshall_stability": 1633, "marshall_flow": 2.6}, 628.077),
    ("asphalt.haul_ton_km", {"quantity_laid": 1000, "average_haul_distance": 12}, 12000.0),
])
def test_values_in_range_still_give_the_stored_figures(rule_id, values, result):
    assert evaluate(rule_id, **values)["result"] == pytest.approx(result, abs=1e-3)


def test_every_bounded_variable_says_its_bound_in_the_entry_statement():
    """A declared bound is said in the words (P10): the entry's statement
    names what is refused."""
    entries = json.loads(KB.read_text())["entries"]
    for e in entries:
        for name, spec in (e.get("variables") or {}).items():
            if not isinstance(spec, dict):
                continue
            for key in ("min", "max"):
                if key in spec and not (key == "min" and spec[key] == 0):
                    assert f"{spec[key]:g}" in e["statement"], (e["id"], name, key)
            if any(k in spec for k in ("min", "max", "above_zero")):
                assert "refused" in e["statement"].lower(), (e["id"], name)
