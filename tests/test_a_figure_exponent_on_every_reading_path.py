"""A figure written with an exponent is read the same way on every path that
reads a figure out of text: the value the caller passed, a spaced sign in
front of it, a list of figures, the unit check in front of the formula, a
magnitude word after it, the sign the user's own words give it, and the
dimensions read from the words of the ask. One rule says where a figure ends
(``formula_registry.EXPONENT``: never in front of a written exponent) and one
function turns the matched text into a number.

Every test goes through ``run_calculation``, the public path, and builds its
own input. Each decision is checked with two formulas or two figures, and
each rule has a case where it must not fire."""
from __future__ import annotations

import math
from contextlib import contextmanager

import pytest

from app.lib import construction_formulas as cf


@contextmanager
def _ask(words):
    token = cf.set_current_ask(words) if words else None
    try:
        yield
    finally:
        if token is not None:
            cf._CURRENT_ASK.reset(token)


def _run(name, params, ask=None):
    with _ask(ask):
        return cf.run_calculation(name, params)


def _ok(env):
    assert env.get("status") == "success", env
    return env["result"]


def _refused(env):
    assert env.get("status") != "success", env
    return str(env.get("error") or env.get("message") or env)


_SLAB = {"width_m": "2", "thickness_m": "0.1", "waste_percent": 0}
_BREAK_EVEN = {"fixed_costs": "10000", "price_per_unit": "50", "variable_cost_per_unit": "30"}
_ASKS = [None, "slab length 3e1 m, width 2 m, 0.1 m thick, level -3 m, no waste"]


# --- a spaced sign in front of an exponent figure --------------------------

@pytest.mark.parametrize("ask", _ASKS)
@pytest.mark.parametrize("length, net", [("+ 3e1", 6.0), ("+ 1.5E1", 3.0)])
def test_a_spaced_plus_sign_keeps_the_exponent_figure(ask, length, net):
    out = _ok(_run("concrete_volume", dict(_SLAB, length_m=length), ask))
    assert math.isclose(out["net_volume_m3"], net)


@pytest.mark.parametrize("ask", _ASKS)
@pytest.mark.parametrize("length, shown", [("- 3e1", "-30 m"), ("- 4.5e1", "-45 m")])
def test_a_spaced_minus_sign_is_refused_naming_the_signed_figure(ask, length, shown):
    message = _refused(_run("concrete_volume", dict(_SLAB, length_m=length), ask))
    assert shown in message and "length" in message.lower()


@pytest.mark.parametrize("units, profit", [("+ 4e2", -2000.0), ("+ 6e2", 2000.0)])
def test_a_spaced_sign_reads_the_same_on_a_second_formula(units, profit):
    out = _ok(_run("break_even_point", dict(_BREAK_EVEN, expected_units=units)))
    assert math.isclose(out["profit_at_expected"], profit)


@pytest.mark.parametrize("units", ["- 4e2", "- 6e2"])
def test_a_spaced_minus_on_a_count_is_refused_not_raised(units):
    message = _refused(_run("break_even_point", dict(_BREAK_EVEN, expected_units=units)))
    assert units.replace(" ", "").replace("e2", "00") in message


# --- an exponent figure followed by words that are not a unit --------------

@pytest.mark.parametrize("ask", _ASKS)
@pytest.mark.parametrize("length", ["3e1 (approx)", "3e1, say", "1.5e1 ~"])
def test_an_exponent_figure_with_trailing_words_is_asked_for_not_cut_to_its_mantissa(ask, length):
    message = _refused(_run("concrete_volume", dict(_SLAB, length_m=length), ask))
    assert length in message


@pytest.mark.parametrize("units", ["4e2 (approx)", "6e2, say"])
def test_a_count_written_so_is_asked_for_too(units):
    message = _refused(_run("break_even_point", dict(_BREAK_EVEN, expected_units=units)))
    assert units in message


@pytest.mark.parametrize("units, plain", [("4e2 (approx)", "400 (approx)"), ("6e2 (about)", "600 (about)")])
def test_an_exponent_figure_is_answered_as_the_same_figure_without_one(units, plain):
    with_exponent = _refused(_run("break_even_point", dict(_BREAK_EVEN, expected_units=units)))
    without = _refused(_run("break_even_point", dict(_BREAK_EVEN, expected_units=plain)))
    assert with_exponent.replace(units, plain) == without


@pytest.mark.parametrize("length, net", [("3e1 m", 6.0), ("4e1m", 8.0)])
def test_an_exponent_figure_with_its_unit_is_still_read(length, net):
    out = _ok(_run("concrete_volume", dict(_SLAB, length_m=length)))
    assert math.isclose(out["net_volume_m3"], net)


@pytest.mark.parametrize("length", ["3 e1", "5 ea"])
def test_a_letter_after_a_space_is_a_unit_and_is_refused_as_one(length):
    message = _refused(_run("concrete_volume", dict(_SLAB, length_m=length)))
    assert "unit" in message


# --- a list of exponent figures --------------------------------------------

@pytest.mark.parametrize("hours, plain", [("1e2, 2e2", "100, 200"), ("1e2 2e2", "100 200"),
                                          ("2.4e1, 4.8E1", "24, 48")])
def test_a_list_of_exponent_figures_reaches_the_formula(hours, plain):
    temps = {"temperature_history_c": "20, 20"}
    got = _ok(_run("concrete_maturity_strength", dict(temps, time_intervals_hours=hours)))
    want = _ok(_run("concrete_maturity_strength", dict(temps, time_intervals_hours=plain)))
    assert got["maturity_index_c_hrs"] == want["maturity_index_c_hrs"]


@pytest.mark.parametrize("temps, plain", [("2e1, 3e1", "20, 30"), ("1.5e1 2.5e1", "15 25")])
def test_a_second_list_input_reads_exponents_the_same(temps, plain):
    hours = {"time_intervals_hours": "24, 24"}
    got = _ok(_run("concrete_maturity_strength", dict(hours, temperature_history_c=temps)))
    want = _ok(_run("concrete_maturity_strength", dict(hours, temperature_history_c=plain)))
    assert got["maturity_index_c_hrs"] == want["maturity_index_c_hrs"]


# --- past float range -------------------------------------------------------

@pytest.mark.parametrize("length", ["1e400", "-2.5e999"])
def test_a_figure_past_float_range_is_refused_as_the_user_wrote_it(length):
    message = _refused(_run("concrete_volume", dict(_SLAB, length_m=length)))
    assert length in message and "inf" not in message


@pytest.mark.parametrize("length, net", [("1e3", 200.0), ("9.9e3", 1980.0)])
def test_a_large_exponent_inside_float_range_is_calculated(length, net):
    out = _ok(_run("concrete_volume", dict(_SLAB, length_m=length)))
    assert math.isclose(out["net_volume_m3"], net)


# --- a magnitude word after an exponent figure -----------------------------

@pytest.mark.parametrize("fixed, plain", [("2e1 thousand", "20 thousand"), ("1.5e0 million", "1.5 million")])
def test_a_magnitude_word_scales_an_exponent_figure(fixed, plain):
    rest = {"price_per_unit": "50", "variable_cost_per_unit": "30", "expected_units": "400"}
    got = _ok(_run("break_even_point", dict(rest, fixed_costs=fixed)))
    want = _ok(_run("break_even_point", dict(rest, fixed_costs=plain)))
    assert got["profit_at_expected"] == want["profit_at_expected"]


@pytest.mark.parametrize("words, plain", [
    ("fixed costs 2e1 thousand, price per unit 50, variable cost per unit 30, expected units 400",
     "fixed costs 20 thousand, price per unit 50, variable cost per unit 30, expected units 400"),
    ("fixed costs 1.2e1 thousand, price per unit 50, variable cost per unit 30, expected units 800",
     "fixed costs 12 thousand, price per unit 50, variable cost per unit 30, expected units 800"),
])
def test_a_magnitude_word_in_the_ask_scales_an_exponent_figure(words, plain):
    got = _ok(_run("break_even_point", {"text": words}, words))
    want = _ok(_run("break_even_point", {"text": plain}, plain))
    assert got["profit_at_expected"] == want["profit_at_expected"]


# --- the sign the user's own words give a figure ---------------------------

@pytest.mark.parametrize("length, net", [("3e1", 6.0), ("3e1 m", 6.0)])
def test_an_exponent_figure_takes_no_sign_from_its_mantissa_written_negative(length, net):
    ask = "slab length 3e1 m, width 2 m, 0.1 m thick, level -3 m, no waste"
    out = _ok(_run("concrete_volume", dict(_SLAB, length_m=length), ask))
    assert math.isclose(out["net_volume_m3"], net)


@pytest.mark.parametrize("length, level, bank", [("4e1", "-4", 160.0), ("5e1", "-5", 200.0)])
def test_a_second_formula_keeps_an_exponent_figure_unsigned(length, level, bank):
    ask = f"trench {length} m long, 2 m wide, 2 m deep, invert at {level} m"
    out = _ok(_run("excavation_volume", {"length_m": length, "width_m": "2", "depth_m": "2"}, ask))
    assert math.isclose(out["bank_volume_m3"], bank)


@pytest.mark.parametrize("length", ["3e1", "3e1 m"])
def test_the_sign_still_goes_back_when_the_user_wrote_the_whole_figure_negative(length):
    ask = "slab length -3e1 m, width 2 m, 0.1 m thick, no waste"
    message = _refused(_run("concrete_volume", dict(_SLAB, length_m=length), ask))
    assert "-30 m" in message


# --- dimensions read from the words of the ask -----------------------------

@pytest.mark.parametrize("words, net", [
    ("slab 3e1 m long, 2 m wide, 0.1 m thick, no waste", 6.0),
    ("slab 4e1 m long, 2 m wide, 1e-1 m thick, no waste", 8.0),
])
def test_dimensions_in_words_read_the_exponent(words, net):
    out = _ok(_run("concrete_volume", {"text": words}, words))
    assert math.isclose(out["net_volume_m3"], net)


@pytest.mark.parametrize("words, net", [
    ("slab 3e1 x 2 x 0.1 m, no waste", 6.0),
    ("slab 2.5e1 x 2 x 0.2 m, no waste", 10.0),
])
def test_dimensions_written_as_a_product_read_the_exponent(words, net):
    out = _ok(_run("concrete_volume", {"text": words}, words))
    assert math.isclose(out["net_volume_m3"], net)


@pytest.mark.parametrize("words, net", [
    ("slab 30 m long, 2 m wide, 0.1 m thick, no waste", 6.0),
    ("slab 30 x 2 x 0.2 m, no waste", 12.0),
])
def test_dimensions_without_an_exponent_read_as_before(words, net):
    out = _ok(_run("concrete_volume", {"text": words}, words))
    assert math.isclose(out["net_volume_m3"], net)


@pytest.mark.parametrize("words, scaled", [("fixed costs 2e1 thousand", "fixed costs 20000"),
                                           ("budget 1.5e0 million AED", "budget 1500000 AED"),
                                           ("fixed costs 20 thousand", "fixed costs 20000")])
def test_normalize_ask_scales_an_exponent_figure_by_its_magnitude_word(words, scaled):
    # _normalize_ask hands each figure and magnitude word to its _scale.
    assert cf._normalize_ask(words) == scaled


@pytest.mark.parametrize("words", ["slab 3e1 m long", "4e2 units"])
def test_normalize_ask_leaves_an_exponent_figure_without_a_magnitude_word(words):
    assert cf._normalize_ask(words) == words
