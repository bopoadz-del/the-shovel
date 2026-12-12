"""Series inputs read from a formula's declared labels, and the refusal row for
an input written in the wrong convention."""
import pytest

import app.lib.construction_formulas  # noqa: F401 -- registers the formulas
from app.lib.construction_formulas import _series_inputs
from app.lib.formula_registry import get, wrong_convention


@pytest.mark.parametrize("name, series", [
    ("cash_flow", {"monthly_value", "monthly_cost"}),
    ("floor_cycle_progress", {"completed_units", "total_units", "weights"}),
    ("manhours_scurve", {"planned_mh", "actual_mh"}),
])
def test_series_inputs_reads_the_series_label_when_the_signature_cannot_be_read(name, series):
    # No callable to inspect: only the declared "(series" labels say which inputs take a series.
    assert _series_inputs(None, get(name)) == series


@pytest.mark.parametrize("key, label, value, message", [
    ("advance_pct", "advance pct", 10,
     "advance_pct is not taken: give advance_percent in percent (10 for 10 percent)."),
    ("retention_pct", "retention pct", 0.05,
     "retention_pct is not taken: give retention_percent in percent (5 for 5 percent)."),
])
def test_wrong_convention_row_carries_the_formulas_own_message(key, label, value, message):
    assert wrong_convention("cash_flow", key, value) == {
        "parameter": key, "label": label, "unit": "", "value": value,
        "reason": "wrong_convention", "lo": None, "hi": None, "kind": "",
        "above_lo": False, "message": message, "supplied": value,
    }


@pytest.mark.parametrize("name, key", [("cash_flow", "nonsense"), ("no_such_formula", "advance_pct")])
def test_wrong_convention_row_has_no_message_the_formula_does_not_give(name, key):
    row = wrong_convention(name, key, 1)
    assert row["message"] == ""
    assert row["reason"] == "wrong_convention"
