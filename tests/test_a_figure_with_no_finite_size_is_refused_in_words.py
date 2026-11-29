"""A figure with no finite size -- nan, inf, a whole number or an exponent
past what a float holds -- is refused in words on every path that reads a
figure, quoting what the user wrote; no path raises, and no refusal shows
"inf" for a figure the user did not write that way."""
from __future__ import annotations

import sys

import pytest

from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr
from app.lib.source_labels import _shown_quantity

BIG = 10 ** 400
HUGE = 10 ** 5000
PAST_FLOAT = 2 ** 1024 - 1
TEXT_400 = "1" + "0" * 400
TEXT_5000 = "1" + "0" * 5000

# Inputs the caller passes as numbers: none of them is a figure the user wrote.
PASSED = [BIG, HUGE, PAST_FLOAT, float("nan"), float("inf"), -float("inf"), [HUGE]]
# Inputs written as text, each refused quoting exactly that text.
WRITTEN = [TEXT_400, TEXT_5000, "1e400", "-1e400", "nan", "inf", "1e400 m",
           "1e400 thousand", "1e400 k", "SAR 1e400"]

# Two calculators, three inputs, each with its other inputs valid.
POSITIONS = [
    ("concrete_volume", "length_m", {"width_m": 2, "depth_m": 0.1}),
    ("break_even_point", "fixed_costs",
     {"price_per_unit": 50, "variable_cost_per_unit": 30, "expected_units": 400}),
    ("break_even_point", "expected_units",
     {"fixed_costs": 10000, "price_per_unit": 50, "variable_cost_per_unit": 30}),
]


def _id(value):
    """A test id that never prints a number too long to show."""
    if isinstance(value, list):
        return "list-" + "-".join(_id(v) for v in value)
    if isinstance(value, int) and not isinstance(value, bool):
        return f"int{value.bit_length()}bits"
    text = str(value)
    return text if len(text) <= 20 else f"text{len(text)}chars"


def _run(name, key, others, value, ask=None):
    token = cf._CURRENT_ASK.set(ask) if ask is not None else None
    try:
        return cf.run_calculation(name, {key: value, **others})
    finally:
        if token is not None:
            cf._CURRENT_ASK.reset(token)


# --- the one reader --------------------------------------------------------

@pytest.mark.parametrize("value, expected", [
    ("1,250", 1250.0), ("- 3e1", -30.0), (".5", 0.5), (7, 7.0), (-2.5, -2.5),
    (sys.float_info.max, sys.float_info.max), (repr(sys.float_info.max), sys.float_info.max),
    (10 ** 308, 1e308),
], ids=_id)
def test_figure_value_reads_every_finite_figure(value, expected):
    assert fr.figure_value(value) == expected


@pytest.mark.parametrize("value", [
    True, False, None, "", "ten", [1], BIG, HUGE, PAST_FLOAT, float("nan"),
    float("inf"), -float("inf"), "1e400", "-1e400", TEXT_400, TEXT_5000, "nan", "inf",
], ids=_id)
def test_figure_value_gives_none_for_no_finite_figure(value):
    assert fr.figure_value(value) is None


@pytest.mark.parametrize("value, shown", [
    (HUGE, "100000… (a whole number of 5,001 digits)"),
    (BIG, "100000… (a whole number of 401 digits)"),
    (-PAST_FLOAT, "-179769… (a whole number of 309 digits)"),
    (12345, "12,345"),
    (-7, "-7"),
], ids=_id)
def test_written_figure_never_prints_past_the_digit_limit(value, shown):
    assert fr.written_figure(value) == shown


def test_written_figure_prints_a_float_sized_whole_number_in_full():
    # The largest whole numbers a float holds are still shown digit by digit.
    for value in (10 ** 308, int(sys.float_info.max)):
        shown = fr.written_figure(value)
        assert "…" not in shown and shown.replace(",", "") == str(value)


# The limit is the platform's own: the largest float plus half its last place.
_FLOAT_LIMIT = 2 ** sys.float_info.max_exp - 2 ** (
    sys.float_info.max_exp - sys.float_info.mant_dig - 1)


@pytest.mark.parametrize("value, expected", [
    (_FLOAT_LIMIT - 1, sys.float_info.max),
    (-(_FLOAT_LIMIT - 1), -sys.float_info.max),
    (int(sys.float_info.max), sys.float_info.max),
    (-int(sys.float_info.max), -sys.float_info.max),
], ids=["below-limit", "below-limit-negative", "largest-float-int", "largest-float-int-negative"])
def test_figure_value_reads_a_whole_number_just_inside_a_float(value, expected):
    assert fr.figure_value(value) == expected


@pytest.mark.parametrize("value", [_FLOAT_LIMIT, -_FLOAT_LIMIT, _FLOAT_LIMIT + 1, -(_FLOAT_LIMIT + 1)],
                         ids=["at-limit", "at-limit-negative", "past-limit", "past-limit-negative"])
def test_figure_value_refuses_a_whole_number_at_the_float_limit(value):
    assert fr.figure_value(value) is None
    with pytest.raises(OverflowError):
        float(value)  # the limit is where float() itself gives up


@pytest.mark.parametrize("name, expected", [
    ("_PAST_FLOAT", _FLOAT_LIMIT),
    ("_EXACT_WHOLE", 2 ** sys.float_info.mant_dig),
])
def test_the_limit_is_the_platform_float_limit(name, expected):
    # Both limits are read from the platform's float format.
    assert getattr(fr, name) == expected


@pytest.mark.parametrize("text", ["ten", "3 e1 x"])
def test_figure_value_logs_text_it_could_not_read(text, caplog):
    with caplog.at_level("DEBUG", logger=fr.__name__):
        assert fr.figure_value(text) is None
    assert any(repr(text)[:40] in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("text", ["12", "- 3e1"])
def test_figure_value_logs_nothing_for_a_figure_it_read(text, caplog):
    with caplog.at_level("DEBUG", logger=fr.__name__):
        assert fr.figure_value(text) is not None
    assert not [r for r in caplog.records if r.name == fr.__name__]


# --- every position, through the public path --------------------------------

@pytest.mark.parametrize("ask", [None, "level -3 m slab"])
@pytest.mark.parametrize("value", PASSED, ids=_id)
@pytest.mark.parametrize("name, key, others", POSITIONS)
def test_a_passed_figure_with_no_finite_size_is_refused_in_words(name, key, others, value, ask):
    out = _run(name, key, others, value, ask)
    assert out["status"] == "needs_input", out
    text = out["error"]
    assert "needs a number" in text
    assert "inf" not in text and "nan" not in text
    if isinstance(value, float):
        assert "a value with no finite size" in text
    else:
        assert "a whole number of" in text and "digits" in text


@pytest.mark.parametrize("ask", [None, "level -3 m slab"])
@pytest.mark.parametrize("value", WRITTEN, ids=_id)
@pytest.mark.parametrize("name, key, others", POSITIONS)
def test_a_written_figure_with_no_finite_size_is_quoted_as_written(name, key, others, value, ask):
    out = _run(name, key, others, value, ask)
    assert out["status"] == "needs_input", out
    assert f"needs a number, not “{value}”" in out["error"]


@pytest.mark.parametrize("name, key, others", POSITIONS)
def test_the_largest_float_is_still_read_and_checked_against_the_range(name, key, others):
    # Finite: it reaches the range check, it is not refused as unreadable.
    for value in (sys.float_info.max, repr(sys.float_info.max)):
        out = _run(name, key, others, value)
        assert "outside what" in out["error"] and "needs a number" not in out["error"]


@pytest.mark.parametrize("name, key, others", POSITIONS)
def test_a_finite_figure_in_range_still_calculates(name, key, others):
    for value in (5, "8"):
        out = _run(name, key, others, value)
        assert out["status"] == "success", out


# --- magnitude words --------------------------------------------------------

@pytest.mark.parametrize("ask, expected", [
    ("fixed costs 1e2 thousand, units 400", "fixed costs 100000, units 400"),
    ("fixed costs 2.5 million, units 400", "fixed costs 2500000, units 400"),
], ids=_id)
def test_a_spelled_magnitude_still_scales_a_finite_figure(ask, expected):
    assert cf._normalize_ask(ask) == expected


@pytest.mark.parametrize("ask", [
    "fixed costs 1e400 million, units 400",
    "fixed costs 1e305 billion, units 400",   # finite, but past a float once scaled
], ids=_id)
def test_a_spelled_magnitude_with_no_finite_product_is_left_as_written(ask):
    assert cf._normalize_ask(ask) == ask


@pytest.mark.parametrize("value, expected", [
    ("SAR 1.5 bn", "SAR 1500000000"), ("2 million", 2000000),
], ids=_id)
def test_a_magnitude_suffix_still_scales_a_finite_figure(value, expected):
    assert fr._with_magnitude(value) == expected


@pytest.mark.parametrize("value", ["SAR 1e400 bn", "SAR 1e305 bn", "1e306 thousand"])
def test_a_magnitude_suffix_with_no_finite_product_is_left_as_written(value):
    assert fr._with_magnitude(value) == value


# --- a scaled product shows only digits the user wrote -----------------------

# From here a float no longer holds every whole number.
_EXACT = 2 ** sys.float_info.mant_dig


@pytest.mark.parametrize("text, factor, expected", [
    ("9007199254740", 1e3, 9007199254740000.0),
    ("-9007199254740", 1e3, -9007199254740000.0),
    ("9007199254740.991", 1e3, float(_EXACT - 1)),   # one under the limit, every digit kept
    ("1,250.5", 1e3, 1250500.0),
    ("- 2.5", 1e6, -2500000.0),
], ids=_id)
def test_scaled_figure_reads_a_product_a_float_holds_exactly(text, factor, expected):
    assert fr.scaled_figure(text, factor) == expected


@pytest.mark.parametrize("text, factor", [
    ("9007199254740.992", 1e3),        # exactly the limit
    ("-9007199254740.992", 1e3),
    ("9007199254741", 1e3),
    ("9007199254740993", 1e3),
    ("1e16", 1e3),
    ("1e305", 1e3),                    # finite, but past a float once scaled
    ("1e400", 1e3),                    # no finite figure at all
    ("ten", 1e3),
], ids=_id)
def test_scaled_figure_refuses_a_product_it_cannot_show_digit_for_digit(text, factor):
    assert fr.scaled_figure(text, factor) is None


# A product with a fraction is read the way the same product written plainly
# is read: the nearest float, not refused.
_FRACTION_PRODUCTS = [
    ("1.23456789012345678", 1e3, "1234.56789012345678"),
    ("123456789.0123456789", 1e6, "123456789012345.6789"),
    ("-0.0001234", 1e3, "-0.1234"),
]


@pytest.mark.parametrize("text, factor, plain", _FRACTION_PRODUCTS, ids=_id)
def test_scaled_figure_reads_a_fraction_product_as_the_plain_figure(text, factor, plain):
    assert fr.scaled_figure(text, factor) == fr.figure_value(plain)


@pytest.mark.parametrize("pre", ["", "SAR "])
@pytest.mark.parametrize("text, word, plain", [
    ("1.23456789012345678", "thousand", "1234.56789012345678"),
    ("123456789.0123456789", "million", "123456789012345.6789"),
], ids=_id)
def test_a_magnitude_suffix_with_a_fraction_reads_as_the_plain_figure(pre, text, word, plain):
    shown = fr._with_magnitude(f"{pre}{text} {word}")
    want = fr.figure_value(plain)
    assert shown == (f"{pre.strip()} {want}" if pre else want)


@pytest.mark.parametrize("text, plain", [
    ("1.23456789012345678 thousand", "1234.56789012345678"),
    ("0.0123456789012345678 million", "12345.6789012345678"),
], ids=_id)
def test_a_magnitude_with_a_fraction_calculates_as_the_plain_figure(text, plain):
    got = _run(*_MONEY[0][:2], _MONEY[0][2], text)
    want = _run(*_MONEY[0][:2], _MONEY[0][2], plain)
    assert got["status"] == want["status"] == "success", (got, want)
    assert got["result"]["break_even_units"] == want["result"]["break_even_units"]


@pytest.mark.parametrize("pre", ["", "SAR "])
@pytest.mark.parametrize("value, expected", [
    ("9007199254740.991 thousand", _EXACT - 1),
    ("9007199254740 thousand", 9007199254740000),
    ("-9007199254740 thousand", -9007199254740000),
], ids=_id)
def test_a_magnitude_suffix_under_the_limit_keeps_every_digit(pre, value, expected):
    shown = fr._with_magnitude(pre + value)
    assert shown == (f"{pre.strip()} {expected}" if pre else expected)


@pytest.mark.parametrize("pre", ["", "SAR "])
@pytest.mark.parametrize("value", [
    "9007199254740.992 thousand", "9007199254741 thousand", "1e305 thousand",
    "1e300 million", "1e16 thousand", "9007199254740993 thousand", "-1e305 thousand",
    "-1e305 bn",
], ids=_id)
def test_a_magnitude_suffix_at_or_past_the_limit_is_left_as_written(pre, value):
    assert fr._with_magnitude(pre + value) == pre + value


@pytest.mark.parametrize("value", [
    "9007199254740.992 thousand", "1e305 thousand", "1e300 million", "1e16 thousand",
    "9007199254740993 thousand", "-1e305 thousand",
], ids=_id)
def test_a_spelled_magnitude_at_or_past_the_limit_is_left_as_written(value):
    for pre in ("", "SAR "):
        assert cf._normalize_ask(f"fixed costs {pre}{value}, units 400") == f"fixed costs {value}, units 400"


@pytest.mark.parametrize("value, expected", [
    ("9007199254740.991 thousand", str(_EXACT - 1)), ("9007199254740 thousand", "9007199254740000"),
], ids=_id)
def test_a_spelled_magnitude_under_the_limit_keeps_every_digit(value, expected):
    assert cf._normalize_ask(f"fixed costs {value}, units 400") == f"fixed costs {expected}, units 400"


@pytest.mark.parametrize("value", ["1e305 billion", "SAR 9007199254741 thousand", "2e305 thousand",
                                   "1e400 k", "SAR 9007199254740993 thousand"])
def test_unapplied_magnitude_is_a_figure_with_its_magnitude_word_left_on(value):
    assert fr.unapplied_magnitude(value) is True


@pytest.mark.parametrize("value", ["2.5 m", "5 kN", 5, "thousand", "SAR 1,200", None])
def test_unapplied_magnitude_is_false_for_a_unit_or_no_figure(value):
    assert fr.unapplied_magnitude(value) is False


@pytest.mark.parametrize("value", ["3 k", "SAR 2 mn", "32 mn", "3.2 mn/m", "9007199254740 thousand"])
def test_unapplied_magnitude_is_false_for_a_word_the_scale_applies(value):
    # The pattern matches, but the word is applied, not left: no refusal.
    assert fr._MAGNITUDE_RE.match(value) is not None
    assert fr.unapplied_magnitude(value) is False


# Expected values measured by running main (6ad138d5) on the same inputs.
@pytest.mark.parametrize("formula, args, expected", [
    ("beam_moment_point_load", {"point_load_kn": "32 mn", "span_m": 6}, 48000.0),
    ("beam_moment_point_load", {"point_load_kn": "0.5 mn", "span_m": 8}, 1000.0),
    ("beam_moment_simple", {"udl_w_kn_m": "3.2 mn/m", "span_m": 5}, 10000.0),
    ("beam_moment_simple", {"udl_w_kn_m": "0.8 mn/m", "span_m": 4}, 1600.0),
], ids=["32 mn", "0.5 mn", "3.2 mn/m", "0.8 mn/m"])
def test_mn_after_a_force_is_a_meganewton_as_on_main(formula, args, expected):
    out = cf.run_calculation(formula, dict(args))
    assert out.get("status") == "success", out
    assert out["result"]["max_moment_kn_m"] == expected
    assert [c["parameter"] for c in out.get("conversions", [])] == [next(iter(args))]


@pytest.mark.parametrize("text, expected", [("5 mn", 250000.0), ("SAR 2 mn", 100000.0)])
def test_mn_after_an_amount_is_a_million(text, expected):
    out = cf.run_calculation("break_even_point", {
        "fixed_costs": text, "price_per_unit": 50, "variable_cost_per_unit": 30, "expected_units": 400})
    assert out.get("status") == "success", out
    assert out["result"]["break_even_units"] == expected


@pytest.mark.parametrize("text", ["1e305 thousand", "SAR 9007199254740993 thousand"])
def test_a_magnitude_past_the_limit_on_an_amount_is_refused_quoting_it(text):
    out = cf.run_calculation("break_even_point", {
        "fixed_costs": text, "price_per_unit": 50, "variable_cost_per_unit": 30, "expected_units": 400})
    assert out.get("status") == "needs_input", out
    said = out.get("message") or out.get("error") or ""
    assert f"not “{text}”" in said, out


@pytest.mark.parametrize("value", ["9007199254741 thousand", "SAR 1e305 billion"])
def test_value_and_unit_does_not_read_a_magnitude_word_as_a_unit(value):
    assert fr.value_and_unit(value) is None


@pytest.mark.parametrize("value, expected", [("20 ft", (20.0, "ft")), ("AED 5,000", (5000.0, "AED"))])
def test_value_and_unit_still_reads_a_unit(value, expected):
    assert fr.value_and_unit(value) == expected


@pytest.mark.parametrize("value", ["9007199254741 thousand", "1e305 billion"])
def test_coerce_does_not_strip_a_magnitude_word_as_a_unit(value):
    assert cf._coerce_scalar(value) is value


@pytest.mark.parametrize("value, expected", [("8 m", 8), ("2.5 kg", 2.5)])
def test_coerce_still_strips_a_unit(value, expected):
    assert cf._coerce_scalar(value) == expected


_MONEY = [("break_even_point", "fixed_costs",
           {"price_per_unit": 50, "variable_cost_per_unit": 30, "expected_units": 400}),
          ("break_even_point", "expected_units",
           {"fixed_costs": 10000, "price_per_unit": 50, "variable_cost_per_unit": 30})]


@pytest.mark.parametrize("value", [
    "9007199254741 thousand", "9007199254740.992 thousand", "1e305 billion", "2e305 thousand",
    "1e16 thousand", "SAR 9007199254741 thousand",
], ids=_id)
@pytest.mark.parametrize("name, key, others", _MONEY)
def test_a_magnitude_left_as_written_is_refused_as_written_not_read_without_its_word(name, key, others, value):
    out = _run(name, key, others, value)
    assert out["status"] == "needs_input", out
    assert f"needs a number, not “{value}”" in out["error"]
    assert "inf" not in out["error"]


@pytest.mark.parametrize("value, expected", [("2.5 million", 2500000), ("9007199254 thousand", 9007199254000)],
                         ids=_id)
def test_a_magnitude_under_the_limit_still_calculates_with_its_word(value, expected):
    out = _run(*_MONEY[0][:2], _MONEY[0][2], value)
    assert out["status"] == "success", out
    assert out["result"]["break_even_units"] == expected / 20


# --- the other readers ------------------------------------------------------

@pytest.mark.parametrize("value", [BIG, PAST_FLOAT, float("inf"), "1e400 m", TEXT_400], ids=_id)
def test_restoring_a_written_sign_skips_a_figure_with_no_finite_size(value):
    params = {"length_m": value}
    assert cf._restore_written_signs(params, "level -3 m slab")["length_m"] is value


@pytest.mark.parametrize("value, signed", [(3, -3), ("3 m", "-3 m")])
def test_restoring_a_written_sign_still_restores_a_finite_figure(value, signed):
    assert cf._restore_written_signs({"length_m": value}, "level -3 m slab")["length_m"] == signed


@pytest.mark.parametrize("value", ["1e400", TEXT_5000, "-1e400 m", "nan"], ids=_id)
def test_coerce_keeps_text_with_no_finite_figure_as_written(value):
    assert cf._coerce_scalar(value) is value


@pytest.mark.parametrize("value, expected", [("1.25e+06", 1250000.0), ("1,250", 1250)])
def test_coerce_still_reads_a_finite_figure(value, expected):
    assert cf._coerce_scalar(value) == expected


@pytest.mark.parametrize("value", ["1e400", -float("inf"), BIG], ids=_id)
def test_bare_figure_gives_none_for_no_finite_figure(value):
    assert cf._bare_figure(value) is None


@pytest.mark.parametrize("value, expected", [("12", 12.0), (4, 4.0)])
def test_bare_figure_still_reads_a_finite_figure(value, expected):
    assert cf._bare_figure(value) == expected


@pytest.mark.parametrize("value", ["SAR 1e400", "1e400 ft", {"value": BIG, "unit": "ft"}], ids=_id)
def test_value_and_unit_gives_none_for_no_finite_figure(value):
    assert fr.value_and_unit(value) is None


@pytest.mark.parametrize("value, expected", [("20 ft", (20.0, "ft")), ("AED 5,000", (5000.0, "AED"))])
def test_value_and_unit_still_reads_a_finite_figure(value, expected):
    assert fr.value_and_unit(value) == expected


@pytest.mark.parametrize("value, row, shown", [
    ([HUGE, 2], {"unit": "count"}, "100000… (a whole number of 5,001 digits), 2"),
    (float("nan"), {"unit": "m"}, "a value with no finite size"),
    (float("inf"), {"unit": "%"}, "a value with no finite size"),
    (1500, {"unit": "m"}, "1,500 m"),
], ids=_id)
def test_shown_quantity_never_prints_a_figure_with_no_finite_size(value, row, shown):
    assert _shown_quantity(value, row) == shown


# --- figures read from the ask's own words ----------------------------------

@pytest.mark.parametrize("name, ask, label, written", [
    ("concrete_volume", "slab 1e400 m long 2 m wide 0.1 m deep", "length", "1e400"),
    ("excavation_volume", "trench 2 m long 1e401 m wide 1 m deep", "width", "1e401"),
    ("cost_buildup_rebar", "rebar 1e400 tonnes at 3000 SAR/t", "quantity", "1e400"),
    ("carbon_footprint_concrete", "-1e402 m3 of concrete", "volume", "-1e402"),
], ids=_id)
def test_a_figure_in_the_ask_with_no_finite_size_is_quoted_as_written(name, ask, label, written):
    out = cf.run_calculation(name, {"text": ask})
    assert out["status"] == "needs_input", out
    assert f"The {label} needs a number, not “{written}”" in out["error"]


@pytest.mark.parametrize("ask, volume", [
    ("slab 12 m long 2 m wide 0.1 m deep", 2.4),
    ("slab 1.5e1 m long 2 m wide 0.1 m deep", 3.0),
])
def test_a_finite_figure_in_the_ask_still_calculates(ask, volume):
    out = cf.run_calculation("concrete_volume", {"text": ask})
    assert out["status"] == "success", out
    assert out["result"]["net_volume_m3"] == pytest.approx(volume)


# _extract_dewatering_from_ask: the raft thickness and the floor count.
@pytest.mark.parametrize("ask, label, written", [
    ("raft 1e400 m thick, 3 floors, water depth 4 m", "raft thickness", "1e400"),
    ("1.2 m thick raft, 1e400 floors, water depth 4 m", "number of floors", "1e400"),
])
def test_a_dewatering_figure_with_no_finite_size_is_quoted_as_written(ask, label, written):
    out = cf.run_calculation("dewatering_uplift_check", {"text": ask})
    assert out["status"] == "needs_input", out
    assert f"The {label} needs a number, not “{written}”" in out["error"]


@pytest.mark.parametrize("ask, raft, floors", [
    ("1.2 m thick raft, 3 floors, water depth 4 m", 1.2, 3),
    ("raft thickness 1.5e0 m, 5 floors, water depth 4 m", 1.5, 5),
])
def test_a_finite_dewatering_figure_is_still_read_from_the_ask(ask, raft, floors):
    out = {}
    cf._extract_dewatering_from_ask(ask, out)
    assert out == {"water_depth": 4.0, "raft_thickness": raft, "floor_count": floors}


# _derive_missing_by_unit: a per-m3 figure with no finite size derives nothing.
def _shear_fn():
    return cf._build_calculator_registry()["seismic_base_shear"]


@pytest.mark.parametrize("ask, weight", [
    ("slab 30 x 20 x 0.25 m, concrete 25 kN/m3", 3_750.0),
    ("slab 10 x 8 x 0.5 m, concrete 2.4e1 kN/m3", 960.0),
])
def test_a_finite_per_cubic_metre_figure_still_derives(ask, weight):
    params, rows = cf._derive_missing_by_unit(_shear_fn(), {}, ["seismic_weight_kn"], ask)
    assert params["seismic_weight_kn"] == pytest.approx(weight) and len(rows) == 1


@pytest.mark.parametrize("missing, ask", [
    (["seismic_weight_kn"], "slab 30 x 20 x 0.25 m, concrete 1e400 kN/m3"),
    (["seismic_weight_kn"], None),
    ([], "slab 30 x 20 x 0.25 m, concrete 25 kN/m3"),
])
def test_derive_missing_by_unit_takes_nothing_without_a_finite_figure_or_a_gap(missing, ask):
    given = {"sds": 1.0}
    assert cf._derive_missing_by_unit(_shear_fn(), given, missing, ask) == (given, [])


# _restore_written_signs with no words of the user's: the params come back as given.
@pytest.mark.parametrize("params", [{"length_m": 3}, {"length_m": BIG}], ids=_id)
def test_restore_written_signs_without_user_words_returns_the_params_given(params):
    assert cf._restore_written_signs(params, "") is params


# _scale (inside _normalize_ask) is named here so the gate selects this file.
@pytest.mark.parametrize("ask", ["cost 1e400 thousand", "cost 1e307 billion"])
def test_scale_leaves_a_figure_with_no_finite_product_as_written(ask):
    assert cf._normalize_ask(ask) == ask


# _number reads only a passed number, never text or a bool.
@pytest.mark.parametrize("value", ["12", "3 m", True, False, BIG], ids=_id)
def test_number_reads_no_text_no_bool_and_no_figure_past_a_float(value):
    assert fr._number(value) is None


@pytest.mark.parametrize("value, expected", [(12, 12.0), (-0.5, -0.5)])
def test_number_still_reads_a_finite_passed_number(value, expected):
    assert fr._number(value) == expected


@pytest.mark.parametrize("value, expected", [
    ({"value": 20, "unit": "ft"}, (20.0, "ft")),
    ({"value": "5 m", "unit": "m"}, (5.0, "m")),
])
def test_value_and_unit_still_reads_a_value_and_unit_pair(value, expected):
    assert fr.value_and_unit(value) == expected


@pytest.mark.parametrize("values, expected", [
    ({"crew_size": "1e400", "hours_per_day": "8"}, {"hours_per_day": 8.0}),
    ({"crew_size": BIG, "days_per_week": "5.5"}, {"days_per_week": 5.5}),
    ({"crew_size": 4, "hours_per_day": "10 h"}, {"crew_size": 4.0, "hours_per_day": 10.0}),
], ids=_id)
def test_conversion_context_keeps_only_finite_figures(values, expected):
    assert fr.conversion_context(values) == expected


@pytest.mark.parametrize("value, shown", [(True, "yes"), (False, "no"), (2.0, "2"), (1234, "1,234")])
def test_fmt_value_still_shows_yes_no_and_whole_numbers(value, shown):
    from app.lib.source_labels import _fmt_value

    assert _fmt_value(value) == shown


# --- every reader of the ask text, through the public path -----------------

def _ask_run(name, ask):
    token = cf._CURRENT_ASK.set(ask)
    try:
        return cf.run_calculation(name, {"text": ask})
    finally:
        cf._CURRENT_ASK.reset(token)


BREAK_EVEN_REST = ", price per unit 50, variable cost per unit 30, expected units 400"


@pytest.mark.parametrize("name, ask, quoted", [
    ("concrete_volume", "slab 1e400 x 2 x 0.1 m", "1e400"),
    ("concrete_volume", "slab 1e400 m by 2 m, 0.1 m thick", "1e400 m"),
    ("concrete_volume", "slab 1e400 m long, 2 m wide, 0.1 m thick", "1e400"),
    ("concrete_volume", "slab " + TEXT_400 + " m long, 2 m wide, 0.1 m thick, no waste", TEXT_400),
    ("concrete_volume", "1" * 310 + " m long 2 m wide 0.1 m thick", "1" * 310),
    ("break_even_point", "fixed costs 1e400 thousand" + BREAK_EVEN_REST, "1e400 thousand"),
    ("break_even_point", "fixed costs " + TEXT_400 + " thousand" + BREAK_EVEN_REST, TEXT_400 + " thousand"),
    ("dewatering_uplift_check",
     "dewatering uplift check 3 m of water, 0.5 m thick raft, 1e400 floors", "1e400"),
], ids=_id)
def test_an_ask_figure_with_no_finite_size_is_refused_quoting_the_ask(name, ask, quoted):
    out = _ask_run(name, ask)
    message = str(out.get("error") or out.get("message") or "")
    assert out.get("status") == "needs_input", out
    assert f"“{quoted}”" in message
    assert "inf" not in message and "no finite size" not in message
    assert "missing required" not in message


@pytest.mark.parametrize("name, ask, key, expected", [
    ("concrete_volume", "slab 3e1 x 2 x 0.1 m", "net_volume_m3", 6.0),
    ("concrete_volume", "slab 3e1 m by 2 m, 0.1 m thick", "net_volume_m3", 6.0),
    ("concrete_volume", "slab 40 m by 2 m, 0.1 m thick", "net_volume_m3", 8.0),
    ("break_even_point", "fixed costs 2e1 thousand" + BREAK_EVEN_REST, "break_even_units", 1000.0),
    ("break_even_point", "fixed costs 4 thousand" + BREAK_EVEN_REST, "break_even_units", 200.0),
])
def test_a_finite_ask_figure_is_still_read_on_the_same_readers(name, ask, key, expected):
    out = _ask_run(name, ask)
    assert out.get("status") == "success", out
    assert out["result"][key] == pytest.approx(expected)


@pytest.mark.parametrize("text, expected", [
    ("1e400", None), ("1 x 10^400", None), ("-1e400", None),
    ("2e1", 20.0), ("1,250", 1250.0), ("2 x 10^3", 2000.0), ("abc", None),
])
def test_parse_text_number_gives_no_number_past_a_float(text, expected):
    assert cf._parse_text_number(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("slab 1e400 x 2 x 0.1 m", []),
    ("slab 3 x 2 x 0.1 m", [[(3.0, "m"), (2.0, "m"), (0.1, "m")]]),
    ("slab 5e0 x 2 x 0.1 m", [[(5.0, "m"), (2.0, "m"), (0.1, "m")]]),
])
def test_dimension_chains_make_no_chain_from_a_figure_past_a_float(text, expected):
    from app.lib.construction_formulas_quantities import dimension_chains

    assert dimension_chains(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("slab 1e400 m by 2 m", [("1e400 m", 2.0)]),
    ("slab 4 m by -1e400 m", [(4.0, "-1e400 m")]),
    ("slab 4 m by 2 m", [(4.0, 2.0)]),
    ("slab 3e1 m by 2 m", [(30.0, 2.0)]),
])
def test_plan_size_pairs_keep_a_figure_past_a_float_as_written(text, expected):
    from app.lib.construction_formulas_quantities import plan_size_pairs

    assert plan_size_pairs(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("1e400 m thick", []), ("depth 1e400 m", []),
    ("250 mm thick", [0.25]), ("depth 1.2 m", [1.2]),
])
def test_third_dimension_reads_no_figure_past_a_float(text, expected):
    from app.lib.construction_formulas_quantities import third_dimension_metres

    assert third_dimension_metres(text) == pytest.approx(expected)


@pytest.mark.parametrize("text, expected", [
    ("Y12 bars 1e400 t", None), ("Y12 bars 1e400 kg", None),
    ("Y12 bars 2.5 t", (12.0, 2500.0)), ("Y16 bars 800 kg", (16.0, 800.0)),
])
def test_rebar_run_reads_no_mass_past_a_float(text, expected):
    from app.lib.construction_formulas_quantities import parse_rebar_metres_run_ask

    assert parse_rebar_metres_run_ask(text) == expected


@pytest.mark.parametrize("ask, expected", [
    ("cost 1e400 thousand", "1e400 thousand"), ("cost 1e400 now", "1e400"),
    ("cost 2e1 thousand", 20.0), ("cost 12 now", 12.0),
])
def test_bound_figure_gives_the_number_or_the_figure_as_written(ask, expected):
    import re as _re

    match = _re.search(r"(\d[\de.]*)", ask)
    got = cf._bound_figure(match, 1, ask)
    assert got == expected and type(got) is type(expected)


@pytest.mark.parametrize("num, unit, expected", [
    ("1e400", "m", "1e400 m"), ("1e400 thousand", None, "1e400 thousand"),
    (2.0, "mm", 0.002), (3.0, "m", 3.0),
])
def test_to_param_unit_keeps_a_figure_as_written_with_its_unit(num, unit, expected):
    assert cf._to_param_unit(num, unit, "length_m") == expected


@pytest.mark.parametrize("text", ["slab 4 by 2", "slab 1e400 by 2"])
def test_plan_size_pairs_need_a_length_unit_written(text):
    from app.lib.construction_formulas_quantities import plan_size_pairs

    assert plan_size_pairs(text) == []


@pytest.mark.parametrize("calculator, text", [
    (None, "length 5 m, fixed costs 1e400 thousand"),
    (None, "length 5 m"),
    ("concrete_volume", ""),
])
def test_extract_calculation_params_from_text_reads_nothing_without_a_calculator_or_text(calculator, text):
    fn = cf.CALCULATORS.get(calculator) if calculator else None
    assert cf.extract_calculation_params_from_text(fn, text) == {}


@pytest.mark.parametrize("text, key, expected", [
    ("fixed costs 1e400 thousand", "fixed_costs", "1e400 thousand"),
    ("fixed costs 4 thousand", "fixed_costs", 4000.0),
])
def test_extract_calculation_params_from_text_places_a_figure_past_a_float_as_written(text, key, expected):
    fn = cf.CALCULATORS["break_even_point"]
    assert cf.extract_calculation_params_from_text(fn, text).get(key) == expected
