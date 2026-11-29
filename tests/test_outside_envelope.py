"""A figure no calculator can carry exactly is refused, quoted as given."""
import pytest

from app.lib.construction_formulas import run_calculation
from app.lib.formula_registry import convert_written_units, outside_envelope


@pytest.mark.parametrize("value", ["999999999999999", "1000000000000000", 10**15, 2.5,
                                   "0.000000000000000000001234", "1,000,000,000,000,000"])
def test_inside_the_envelope_is_not_refused(value):
    assert outside_envelope(value) is None


@pytest.mark.parametrize("value,quoted", [
    ("9999999999999999", "9999999999999999"),
    ("1000000000000001", "1000000000000001"),
    ("1.000000000000001e15", "1.000000000000001e15"),
    ("1e400 floors", "1e400"),
    ({"a": [1, "2e16 m"]}, "2e16"),
    (10**15 + 1, "a whole number of 16 digits"),
    (float("nan"), "nan"),
    (float("inf"), "inf"),
])
def test_outside_the_envelope_is_refused_quoting_it(value, quoted):
    said = outside_envelope(value)
    assert said is not None and f"with {quoted}:" in said


@pytest.mark.parametrize("text", ["PO-12345678901234567 excavation", "ref#12345678901234567",
                                  "doc 12345678901234567x", "a/12345678901234567"])
def test_joined_reference_in_the_ask_is_not_read(text):
    assert outside_envelope(text, standalone_only=True) is None
    assert outside_envelope(text) is not None  # a passed value is read in full


@pytest.mark.parametrize("text", ["call 12345678901234567 now", "slab 1e400 x 2 x 0.1 m"])
def test_standalone_figure_in_the_ask_is_read(text):
    assert outside_envelope(text, standalone_only=True) is not None


@pytest.mark.parametrize("params,quoted", [
    ({"text": "excavation 1e400 x 2 x 1 m"}, "1e400"),
    ({"length_m": "9007199254740993", "width_m": 2, "depth_m": 1}, "9007199254740993"),
    ({"length_m": 10**400, "width_m": 2, "depth_m": 1}, "a whole number of 401 digits"),
])
def test_run_calculation_refuses_before_reading(params, quoted):
    out = run_calculation("excavation_volume", params)
    assert out["status"] == "error" and out["needs_input"] is True
    assert f"with {quoted}:" in out["error"] and out.get("result") is None


@pytest.mark.parametrize("params,bank", [
    ({"length_m": 10, "width_m": 2, "depth_m": 1, "text": "ref PO-12345678901234567"}, 20.0),
    ({"length_m": 12, "width_m": 3, "depth_m": 2, "text": "excavation 12 x 3 x 2 m"}, 72.0),
])
def test_run_calculation_inside_runs_as_before(params, bank):
    out = run_calculation("excavation_volume", params)
    assert out["status"] == "success" and out["result"]["bank_volume_m3"] == pytest.approx(bank)


@pytest.mark.parametrize("a,refused", [(2059200, False), (3000, False), (10**16 + 1, True), (2e16, True)])
def test_unit_step_rejects_outside_value(a, refused):
    _out, _conv, rejected = convert_written_units("arithmetic_step", {"operator": "divide", "a": a, "b": 3})
    assert [r["reason"] for r in rejected] == (["outside_envelope"] if refused else [])


@pytest.mark.parametrize("value,quoted", [(10**16 + 1, "a whole number of 17 digits"), ("2e16", "2e16")])
def test_input_question_quotes_the_refused_figure(value, quoted):
    from app.lib.source_labels import input_question

    row = {"parameter": "a", "label": "first value", "unit": "", "value": value,
           "reason": "outside_envelope", "lo": None, "hi": None, "kind": "number"}
    question = input_question("arithmetic_step", [row])
    assert f"with {quoted}:" in question and "needs a number" not in question
