"""A figure in the user's words that no float holds exactly is refused, quoted as written."""
import pytest

from app.lib import construction_formulas as cf
from app.lib.construction_formulas import run_calculation
from app.lib.formula_registry import outside_envelope


@pytest.mark.parametrize("text", [
    "length 9007199254740991 m",           # one below the exact-whole limit
    "length 9,007,199,254,740,991 m",
    "length 0.333333333333333333 m",       # fraction digits only round
    "length 999999999999999.123456789 m",
    "slab 1e400 x 2 x 0.1 m",              # no finite size: the readers refuse it
    "",
])
def test_inside_or_not_finite_is_not_refused(text):
    assert outside_envelope(text) is None


@pytest.mark.parametrize("value", [None, 12345678901234567, 1e300, True])
def test_a_value_that_is_not_text_is_not_read(value):
    assert outside_envelope(value) is None


@pytest.mark.parametrize("text,quoted", [
    ("length 9007199254740992 m", "9007199254740992"),   # the limit itself
    ("length 9,007,199,254,740,993 m", "9,007,199,254,740,993"),
    ("call 12345678901234567 now", "12345678901234567"),
    ("slab 2e16 x 2 x 0.1 m", "2e16"),
    ("width 1.5e300 m", "1.5e300"),
    ("depth 1.2e+16 m", "1.2e+16"),
    ("level -3E+20 m", "-3E+20"),
])
def test_a_standalone_figure_at_or_past_the_limit_is_refused_quoting_it(text, quoted):
    said = outside_envelope(text)
    assert said is not None and f"with {quoted}:" in said


@pytest.mark.parametrize("value,quoted", [
    ({"a": ["ok 3", "slab 2e16 m"]}, "2e16"),
    (["fine 4", "fine 5", "x 90071992547409930 y"], "90071992547409930"),
])
def test_text_at_any_depth_is_read(value, quoted):
    said = outside_envelope(value)
    assert said is not None and f"with {quoted}:" in said


def test_a_long_figure_is_quoted_short():
    figure = "1" * 40
    said = outside_envelope(f"x {figure} y")
    assert said is not None and "(40 characters)" in said and figure not in said


@pytest.mark.parametrize("text", ["PO-12345678901234567 excavation", "ref#12345678901234567",
                                  "doc 12345678901234567x", "a/12345678901234567",
                                  "v1.12345678901234567", "12345678901234567-B rev",
                                  "x 12345678901234567#A"])
def test_a_figure_joined_to_a_reference_is_not_read(text):
    assert outside_envelope(text) is None


@pytest.mark.parametrize("params,quoted", [
    ({"text": "excavation 12345678901234567 x 2 x 1 m"}, "12345678901234567"),
    ({"text": "excavation 12 x 3 x 2e16 m"}, "2e16"),
])
def test_run_calculation_refuses_a_figure_in_the_ask_before_reading(params, quoted):
    out = run_calculation("excavation_volume", params)
    assert out["status"] == "error" and out["needs_input"] is True
    assert f"with {quoted}:" in out["error"] and out["question"] == out["error"] and out.get("result") is None


@pytest.mark.parametrize("ask,quoted", [
    ("dig a trench 12345678901234567 m long, 2 m wide, 1 m deep", "12345678901234567"),
    ("trench 10 m by 2 m by 1 m, budget 90071992547409930 AED", "90071992547409930"),
])
def test_the_users_figure_is_refused_even_when_the_model_passed_another(ask, quoted):
    token = cf._CURRENT_ASK.set(ask)
    try:
        out = run_calculation("excavation_volume", {"length_m": 10, "width_m": 2, "depth_m": 1})
    finally:
        cf._CURRENT_ASK.reset(token)
    assert out["status"] == "error" and f"with {quoted}:" in out["error"] and out["question"] == out["error"]


@pytest.mark.parametrize("params,bank", [
    ({"length_m": 10, "width_m": 2, "depth_m": 1, "text": "ref PO-12345678901234567"}, 20.0),
    ({"length_m": 12, "width_m": 3, "depth_m": 2, "text": "excavation 12 x 3 x 2 m"}, 72.0),
])
def test_run_calculation_inside_runs_as_before(params, bank):
    out = run_calculation("excavation_volume", params)
    assert out["status"] == "success" and out["result"]["bank_volume_m3"] == pytest.approx(bank)


@pytest.mark.parametrize("length,net", [("0.333333333333333333", 0.667), ("1.23456789012345678", 2.469)])
def test_an_over_precise_fraction_calculates_as_on_main(length, net):
    out = run_calculation("concrete_volume", {"length_m": length, "width_m": "2", "depth_m": "1"})
    assert out["status"] == "success"
    assert out["result"]["net_volume_m3"] == pytest.approx(net, abs=1e-3)


@pytest.mark.parametrize("length", ["2000000000000000", "1234567.891234567891"])
def test_a_passed_figure_is_left_to_its_input_range_which_names_it(length):
    out = run_calculation("concrete_volume", {"length_m": length, "width_m": "2", "depth_m": "1"})
    said = out.get("question") or out.get("error") or ""
    assert out["status"] == "error" and "outside what" in said and "length" in said
    assert "I cannot calculate with" not in said


@pytest.mark.parametrize("raw,quoted,bank", [
    ('{"text": "excavation 12345678901234567 x 2 x 1 m"}', "12345678901234567", None),
    ('{"text": "excavation 2e16 x 3 x 2 m"}', "2e16", None),
    ('{"length_m": 10, "width_m": 2, "depth_m": 1, "text": "trench 10 x 2 x 1 m"}', None, 20.0),
    ('{"length_m": 12, "width_m": 3, "depth_m": 2, "text": "trench 12 x 3 x 2 m"}', None, 72.0),
])
def test_params_written_as_a_json_string_are_read_by_the_front_door(raw, quoted, bank):
    out = run_calculation("excavation_volume", raw)
    if quoted:
        assert out["status"] == "error" and f"with {quoted}:" in out["error"]
    else:
        assert out["status"] == "success" and out["result"]["bank_volume_m3"] == pytest.approx(bank)


@pytest.mark.parametrize("text,quoted", [
    ("excavation -12345678901234567 x 2 x 1 m", "-12345678901234567"),
    ("level change (-2e16 m)", "-2e16"),
])
def test_a_written_minus_sign_is_part_of_the_refused_figure(text, quoted):
    said = outside_envelope(text)
    assert said is not None and f"with {quoted}:" in said


@pytest.mark.parametrize("text", ["fall -9007199254740991 mm", "drop -0.333333333333333333 m",
                                  "PO--12345678901234567", "range 5-12345678901234567"])
def test_a_minus_inside_the_limit_or_joined_to_a_word_is_not_refused(text):
    assert outside_envelope(text) is None


@pytest.mark.parametrize("ask,quoted", [
    ("trench -12345678901234567 m long, 2 m wide, 1 m deep", "-12345678901234567"),
    ("trench 10 x 2 x 1 m, offset -90071992547409930 mm", "-90071992547409930"),
])
def test_run_calculation_quotes_a_negative_figure_as_written(ask, quoted):
    out = run_calculation("excavation_volume", {"text": ask})
    assert out["status"] == "error" and f"with {quoted}:" in out["error"] and out["question"] == out["error"]

@pytest.mark.parametrize("text,quoted", [
    ("trench 3 x 10^16 m long", "3 x 10^16"),
    ("slab 9.1×10^15 m2", "9.1×10^15"),
    ("depth -2 * 10 ^ 17 m", "-2 * 10 ^ 17"),
    ("span 3 x 10^+16 m", "3 x 10^+16"),
])
def test_a_power_of_ten_written_out_is_refused_quoting_it(text, quoted):
    said = outside_envelope(text)
    assert said is not None and f"with {quoted}:" in said


@pytest.mark.parametrize("text", [
    "trench 3 x 10^15 m long",        # 3e15: inside the limit
    "slab 9 x 10^15 m2",              # 9e15: one step below 2**53
    "beam 2 x 10 m",                  # a dimension, no power
    "plate 3 x 1016 x 20 mm",         # dimensions: 1016 is no power of ten
    "area 1 x 10^400 m2",             # no finite size: the readers refuse it
    "gap 9 x 10^-20 m",               # a power below one
])
def test_a_power_of_ten_inside_the_limit_or_no_power_is_not_refused(text):
    assert outside_envelope(text) is None


@pytest.mark.parametrize("ask,quoted", [
    ("dig a trench 3 x 10^16 m long, 2 m wide, 1 m deep", "3 x 10^16"),
    ("dig a trench 2 m long, 5×10^16 m wide, 1 m deep", "5×10^16"),
])
def test_run_calculation_refuses_a_written_power_of_ten_the_model_replaced(ask, quoted):
    token = cf._CURRENT_ASK.set(ask)
    try:
        out = run_calculation("excavation_volume", {"length_m": 10, "width_m": 2, "depth_m": 1})
    finally:
        cf._CURRENT_ASK.reset(token)
    assert out["status"] == "error" and out.get("needs_input")
    assert f"with {quoted}:" in out["error"] and out["question"] == out["error"]


@pytest.mark.parametrize("text", [
    "tolerance 1e-99999999999999999999",
    "trench 1e99999999999999999999 m long",
    "gap -5e-10000000000000000000 m",
    "slab 3 x 10^99999999999999999999 m",
])
def test_an_exponent_past_any_float_is_read_without_error_and_not_refused(text):
    assert outside_envelope(text) is None


@pytest.mark.parametrize("text,quoted", [
    ("tolerance 1e-99999999999999999999, length 2e16 m", "2e16"),
    ("1e99999999999999999999 m then -12345678901234567 m", "-12345678901234567"),
])
def test_a_figure_after_an_exponent_past_any_float_is_still_read(text, quoted):
    said = outside_envelope(text)
    assert said is not None and f"with {quoted}:" in said


@pytest.mark.parametrize("ask,params,bank", [
    ("dig a trench 10 m long, 2 m wide, 1 m deep, tolerance 1e-99999999999999999999",
     {"length_m": 10, "width_m": 2, "depth_m": 1}, 20.0),
    ("trench 12 x 3 x 2 m, tolerance -5e-10000000000000000000",
     {"length_m": 12, "width_m": 3, "depth_m": 2}, 72.0),
])
def test_run_calculation_answers_when_the_ask_holds_an_exponent_past_any_float(ask, params, bank):
    token = cf._CURRENT_ASK.set(ask)
    try:
        out = run_calculation("excavation_volume", params)
    finally:
        cf._CURRENT_ASK.reset(token)
    assert out["status"] == "success" and out["result"]["bank_volume_m3"] == pytest.approx(bank)
