"""The arithmetic step reads its units through the one unit table: a fraction
is scaled in a product or quotient, a count is a plain number in a product,
and a length unit to a power the table names is written as that unit -- so
the next formula on the sheet can read what the step wrote."""
import math

import pytest

from app.agents.base.formulas import arithmetic, unit_tokens
from app.agents.base.formulas.arithmetic import arithmetic_step
from app.agents.driver import sheet as ws


def _compose(a, b, op):
    """The unit, where the two scales leave no number."""
    factor, unit = (unit_tokens.times if op == "multiply" else unit_tokens.over)(a, b)
    assert factor == 1.0, (a, op, b, factor)
    return unit


# --- _as_plain ------------------------------------------------------------------

@pytest.mark.parametrize("value,unit,plain", [(10, "%", 0.1), (5, "percent", 0.05), (2, "‰", 0.002),
                                              (0.25, "fraction", 0.25)])
def test_as_plain_scales_a_fraction_by_the_table(value, unit, plain):
    got, composes, reading = arithmetic._as_plain(value, unit)
    assert got == pytest.approx(plain) and composes == "-"
    assert reading == f"{value:g} {unit} = {plain:g}"


@pytest.mark.parametrize("unit", ["m", "m3", "currency", "-", "nr*m", "kg/m", "nr", "count"])
def test_as_plain_leaves_any_other_unit_as_given(unit):
    # a count too: it is kept for the product's unit, where a rate per it cancels
    assert arithmetic._as_plain(3.5, unit) == (3.5, unit, "")


@pytest.mark.parametrize("count", ["nr", "count"])
def test_compose_drops_a_count_from_a_product_only(count):
    assert _compose(count, "m", "multiply") == "m"
    assert _compose("kg", count, "multiply") == "kg"
    # a quotient keeps it: "per nr" is what the rate is per
    assert _compose("AED", count, "divide") == f"AED/{count}"


# --- a rate times the unit it is per ------------------------------------------

@pytest.mark.parametrize("rate,other,of", [
    ("AED/nr", "nr", "AED"), ("kg/nr", "count", "kg"), ("currency/m2", "m2", "currency"),
    ("AED/m", "metre", "AED"), ("t/m3", "M3", "t"),
    ("AED/bag", "bag", "AED"), ("kg/Coil", "coil", "kg"),   # a name the table does not hold: the same name
])
def test_per_names_what_a_rate_is_of_against_the_unit_it_is_per(rate, other, of):
    assert _compose(rate, other, "multiply") == of == _compose(other, rate, "multiply")


@pytest.mark.parametrize("rate,other,left", [
    ("kg/AED", "USD", "kg*USD/AED"),    # two currencies: no exchange rate is given
    ("AED/nr", "-", "AED/nr"), ("AED/nr", "m", "AED*m/nr"), ("AED", "nr", "AED"),
    ("AED/m2/day", "day", "AED/m2"), ("AED/m2/day", "m2/day", "AED/day/day"),
    ("AED/degC", "degF", "AED*degF/degC"), ("AED/kelvin", "degC", "AED*degC/kelvin"),   # an offset unit
    ("AED/bag", "bags", "AED*bags/bag"),    # not in the table, not the same name
    ("AED/man-day", "man-hour", "AED*man-hour/man-day"),          # one scale, but a day needs its hours
    ("AED/man-hour", "working day", "AED*working day/man-hour"),
])
def test_only_the_unit_a_rate_is_per_is_struck_out(rate, other, left):
    assert _compose(rate, other, "multiply") == left


# --- a power of a length ------------------------------------------------

@pytest.mark.parametrize("unit,expect", [("m", ("m", 1)), ("mm2", ("mm", 2)), ("ft3", ("ft", 3)),
                                         ("m4", ("m", 4)), (" cm ", ("cm", 1))])
def test_length_power_reads_a_powered_length(unit, expect):
    assert unit_tokens.length_power(unit) == expect


@pytest.mark.parametrize("unit", ["kg", "nr", "%", "-", "m5", "ha", "currency", "m*m", "", "l", "mm1x"])
def test_length_power_is_none_for_anything_else(unit):
    # m5 is not in the table; ha and l are an area and a volume with no base length
    assert unit_tokens.length_power(unit) is None


@pytest.mark.parametrize("base,power,name", [("mm", 2, "mm2"), ("m", 3, "m3"), ("ft", 1, "ft")])
def test_a_length_times_itself_is_named_as_the_table_knows_it(base, power, name):
    product = "-"
    for _ in range(power):
        product = _compose(product, base, "multiply")
    assert product == name


@pytest.mark.parametrize("a,b,left", [("m4", "m", "m4*m"), ("mm3", "mm3", "mm3*mm3")])
def test_a_power_past_the_table_is_not_named(a, b, left):
    assert _compose(a, b, "multiply") == left


# --- a product's and a quotient's unit ---------------------------------------------------------------------

@pytest.mark.parametrize("a,b,op,unit", [
    ("mm", "mm", "multiply", "mm2"), ("m", "m2", "multiply", "m3"), ("M", "m", "multiply", "M2"),
    ("m3", "m", "multiply", "m4"), ("m3", "m", "divide", "m2"), ("ft3", "ft2", "divide", "ft"),
    ("m2", "m2", "divide", "-"), ("m", "m3", "divide", "1/m2"), ("kN/m2", "m", "multiply", "kN/m"),
])
def test_compose_reduces_one_length_unit_to_a_power(a, b, op, unit):
    assert _compose(a, b, op) == unit


@pytest.mark.parametrize("a,b,op,unit", [
    ("m2", "m3", "multiply", "m2*m3"),    # power 5 is not in the table
    ("currency", "m2", "divide", "currency/m2"),
    ("kg", "kg", "multiply", "kg*kg"),    # not a length
])
def test_compose_keeps_the_written_composition_otherwise(a, b, op, unit):
    assert _compose(a, b, op) == unit


# --- arithmetic_step --------------------------------------------------------------

@pytest.mark.parametrize("amount,pct,expect", [(1_250_000, 10, 125_000), (20_000_000, 5, 1_000_000)])
def test_a_percent_of_an_amount_is_the_amount_times_the_fraction(amount, pct, expect):
    out = arithmetic_step("multiply", amount, pct, "currency", "%")
    assert out["result"] == pytest.approx(expect) and out["result_unit"] == "currency"
    assert out["method"].endswith(f"(taking {pct:g} % = {pct / 100:g})")
    # either order
    assert arithmetic_step("multiply", pct, amount, "%", "currency")["result"] == pytest.approx(expect)


@pytest.mark.parametrize("amount,pct", [(500, 10), (90, 4.5)])
def test_dividing_by_a_percent_divides_by_the_fraction(amount, pct):
    out = arithmetic_step("divide", amount, pct, "currency", "%")
    assert out["result"] == pytest.approx(amount / (pct / 100)) and out["result_unit"] == "currency"


def test_two_percents_in_one_product_are_both_read():
    out = arithmetic_step("multiply", 50, 20, "%", "%")
    assert out["result"] == pytest.approx(0.1) and out["result_unit"] == "-"
    assert "50 % = 0.5; 20 % = 0.2" in out["method"]


@pytest.mark.parametrize("a,b", [(10, 5), (2.5, 0.5)])
def test_percents_add_as_percents(a, b):
    # a sum is not a product: the percent is kept, and nothing is scaled
    out = arithmetic_step("add", a, b, "%", "%")
    assert out["result"] == pytest.approx(a + b) and out["result_unit"] == "%"
    assert "taking" not in out["method"]


@pytest.mark.parametrize("unit", ["%", "nr"])
def test_a_fraction_or_count_is_still_not_added_to_an_amount(unit):
    out = arithmetic_step("add", 100, 10, "currency", unit)
    assert out["error"] == f"cannot add currency and {unit}: they are not the same kind of quantity"


@pytest.mark.parametrize("a,au,b,bu,unit", [
    (7, "nr", 850, "AED/nr", "AED"), (12, "nr", 3, "kg/nr", "kg"), (5, "count", 100, "currency/nr", "currency"),
    (10, "m", 50, "AED/m", "AED"), (2.5, "m3", 2.4, "t/m3", "t"),
])
def test_a_quantity_times_a_rate_per_its_unit_is_the_rate_s_unit(a, au, b, bu, unit):
    for x, xu, y, yu in ((a, au, b, bu), (b, bu, a, au)):   # either order
        out = arithmetic_step("multiply", x, y, xu, yu)
        assert out["result"] == pytest.approx(a * b) and out["result_unit"] == unit
        assert out["method"] == f"{x:g} {xu} * {y:g} {yu} = {a * b:g} {unit}"


@pytest.mark.parametrize("a,au,b,bu,unit", [
    (10, "USD", 5, "kg/AED", "USD*kg/AED"),  # another currency
    (3, "-", 850, "AED/nr", "AED/nr"),       # a plain number: still per nr
    (4, "degC", 9, "AED/kelvin", "degC*AED/kelvin"),   # an offset unit
])
def test_a_quantity_not_in_the_unit_a_rate_is_per_does_not_cancel_it(a, au, b, bu, unit):
    out = arithmetic_step("multiply", a, b, au, bu)
    assert out["result"] == pytest.approx(a * b) and out["result_unit"] == unit


@pytest.mark.parametrize("qty,rate", [(7, 850), (120, 37.5)])
def test_quantity_times_unit_rate_through_run_calculation(qty, rate):
    from app.lib.construction_formulas import run_calculation

    out = run_calculation("arithmetic_step", {"operator": "multiply", "a": qty, "b": rate,
                                              "a_unit": "nr", "b_unit": "AED/nr"})
    assert out["status"] == "success", out
    step = out["result"]
    assert step["result"] == pytest.approx(qty * rate) and step["result_unit"] == "AED"
    assert step["method"] == f"{qty:g} nr * {rate:g} AED/nr = {qty * rate:g} AED"


@pytest.mark.parametrize("bars,length", [(40, 3.92), (12, 6.0)])
def test_a_count_times_a_length_is_a_length(bars, length):
    out = arithmetic_step("multiply", bars, length, "nr", "m")
    assert out["result"] == pytest.approx(bars * length) and out["result_unit"] == "m"
    assert "taking" not in out["method"]


@pytest.mark.parametrize("a,au,b,bu,value", [
    (12, "nr", 2, "-", 24), (40, "count", 1.5, "-", 60),      # a plain multiplier
    (200, "nr", 5, "%", 10), (64, "count", 12.5, "%", 8),    # a waste percent, read as its fraction
])
def test_a_count_times_a_plain_number_or_a_percent_keeps_the_count(a, au, b, bu, value):
    for x, xu, y, yu in ((a, au, b, bu), (b, bu, a, au)):   # either order
        out = arithmetic_step("multiply", x, y, xu, yu)
        assert out["result"] == pytest.approx(value) and out["result_unit"] == au
        assert out["method"].split(" = ")[1].startswith(f"{value:g} {au}")
    # a blank unit is the plain number too
    assert arithmetic_step("multiply", a, 2, au, "")["result_unit"] == au


@pytest.mark.parametrize("a,b,rate,unit", [
    (7, 50, "AED/nr/day", "AED/day"), (3, 40, "kg/count/m", "kg/m"),
])
def test_a_count_against_a_rate_per_two_things_cancels_the_one_it_is_per(a, b, rate, unit):
    count = rate.split("/")[1]
    out = arithmetic_step("multiply", a, b, count, rate)
    assert out["result"] == pytest.approx(a * b) and out["result_unit"] == unit
    back = arithmetic_step("multiply", b, a, rate, count)   # the other order keeps it too
    assert back["result"] == pytest.approx(a * b) and back["result_unit"] == unit


@pytest.mark.parametrize("count", ["nr", "count"])
def test_a_count_times_a_unit_that_is_not_per_anything_is_still_that_unit(count):
    # the edge beside the two above: no slash in the other unit, so the count goes
    assert arithmetic_step("multiply", 6, 2.5, count, "kg")["result_unit"] == "kg"
    assert arithmetic_step("multiply", 3, 4, "m2", count)["result_unit"] == "m2"
    assert arithmetic_step("multiply", 3, 4, count, count)["result_unit"] == "-"   # as before


@pytest.mark.parametrize("a,au,b,bu,unit", [(200, "nr", 5, "%", "nr"), (7, "nr", 50, "AED/nr/day", "AED/day")])
def test_count_products_through_run_calculation(a, au, b, bu, unit):
    from app.lib.construction_formulas import run_calculation

    out = run_calculation("arithmetic_step", {"operator": "multiply", "a": a, "b": b,
                                              "a_unit": au, "b_unit": bu})
    assert out["status"] == "success", out
    assert out["result"]["result_unit"] == unit


@pytest.mark.parametrize("a,b", [(12, 12), (16, 20)])
def test_a_length_times_the_same_length_unit_is_an_area(a, b):
    out = arithmetic_step("multiply", a, b, "mm", "mm")
    assert out["result"] == pytest.approx(a * b) and out["result_unit"] == "mm2"


@pytest.mark.parametrize("operator", ["power", "", "modulo"])
def test_an_operator_not_among_the_four_is_refused(operator):
    assert arithmetic_step(operator, 7, 850, "nr", "AED/nr") == {
        "error": "operator must be one of add, subtract, multiply, divide"}


def test_a_percent_divisor_that_is_zero_is_refused():
    assert "zero" in arithmetic_step("divide", 5, 0, "currency", "%")["error"]


# --- the public path: a step's unit is read by the next formula on the sheet -----

def _sheet(givens, plan):
    s = ws.new_sheet("t-units", "q")
    s, problems = ws.apply_update(s, {"givens": givens, "plan": plan})
    assert problems == []
    return s


@pytest.mark.parametrize("bars,length,dia", [(40, 3.92, 12), (25, 6.0, 16)])
def test_a_count_times_length_step_feeds_a_mass_formula(bars, length, dia):
    s = _sheet([{"id": "g1", "value": bars, "unit": "nr"}, {"id": "g2", "value": length, "unit": "m"},
                {"id": "g3", "value": dia, "unit": "mm"}],
               [{"id": "s1", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "multiply", "a": "g1", "b": "g2"}},
                {"id": "s2", "entry": "formula:rebar_weight", "output": "total_mass_kg",
                 "inputs": {"bar_diameter_mm": "g3", "total_length_m": "s1"}}])
    s = ws.run_step(ws.run_step(s, "s1", "c1"), "s2", "c2")
    steps = {st["id"]: st for st in s["steps"]}
    assert steps["s2"]["status"] == "done", steps["s2"].get("error")
    unit_mass = math.pi / 4 * (dia / 1000) ** 2 * 7850
    assert steps["s2"]["result"]["value"] == pytest.approx(unit_mass * bars * length, rel=1e-3)


@pytest.mark.parametrize("amount,pct", [(1_125_000, 5), (800_000, 10)])
def test_a_percent_step_then_a_subtraction_gives_the_net(amount, pct):
    s = _sheet([{"id": "g1", "value": amount, "unit": "currency"}, {"id": "g2", "value": pct, "unit": "%"}],
               [{"id": "s1", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "multiply", "a": "g1", "b": "g2"}},
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "subtract", "a": "g1", "b": "s1"}}])
    s = ws.run_step(ws.run_step(s, "s1", "c1"), "s2", "c2")
    steps = {st["id"]: st for st in s["steps"]}
    assert steps["s1"]["result"]["value"] == pytest.approx(amount * pct / 100)
    assert steps["s2"]["result"] == {"name": "result", "value": pytest.approx(amount * (1 - pct / 100)),
                                     "unit": "currency"}


# --- a sum or difference of two units of one kind ---------------------------------

@pytest.mark.parametrize("op,a,au,b,bu,want,read", [
    ("add", -43, "m", 250, "mm", -42.75, "250 mm = 0.25 m"),
    ("subtract", 12, "m", 500, "mm", 11.5, "500 mm = 0.5 m"),
    ("add", 900, "kg", 2, "t", 2900, "2 t = 2000 kg"),
    ("subtract", 2, "t", 900, "kg", 1.1, "900 kg = 0.9 t"),
])
def test_a_second_value_of_the_first_ones_kind_is_put_into_its_unit(op, a, au, b, bu, want, read):
    out = arithmetic_step(op, a, b, au, bu)
    assert out["result"] == pytest.approx(want) and out["result_unit"] == au
    assert out["method"].endswith(f"(taking {read})")


@pytest.mark.parametrize("au,bu", [("m", "metre"), ("AED", "aed"), ("AED", "currency")])
def test_one_unit_under_two_spellings_adds_with_no_reading(au, bu):
    out = arithmetic_step("add", 7, 5, au, bu)
    assert out["result"] == 12 and out["result_unit"] == au
    assert "taking" not in out["method"]


@pytest.mark.parametrize("op,au,bu,why", [
    ("add", "m", "kg", "they are not the same kind of quantity"),
    ("subtract", "m2", "m", "they are not the same kind of quantity"),
    ("add", "m", "-", "they are not the same kind of quantity"),
    ("add", "nr", "item", "the unit table does not hold item"),
    ("add", "coil", "nr", "the unit table does not hold coil"),
    ("add", "AED", "USD", "they are different currencies and no exchange rate is given"),
    ("subtract", "SAR/m2", "AED/m2", "they are different currencies and no exchange rate is given"),
    ("add", "degC", "degF", "they do not convert by a scale alone"),
    ("add", "working days", "working hours", "they do not convert by a scale alone"),
    ("subtract", "man-hours", "man-days", "they do not convert by a scale alone"),
])
def test_a_sum_of_units_that_do_not_convert_by_a_scale_is_refused_naming_both(op, au, bu, why):
    out = arithmetic_step(op, 100, 10, au, bu)
    assert out == {"error": f"cannot {op} {au} and {bu}: {why}"}


@pytest.mark.parametrize("op,a,au,b,bu,want,unit", [
    ("multiply", 2, "m", 500, "mm", 1, "m2"), ("multiply", 500, "mm", 2, "m", 1, "m2"),
    ("multiply", 2, "ha", 100, "mm", 2000, "m3"),
    ("divide", 14, "d", 1, "wk", 2, "-"), ("divide", 480, "min", 60, "h", 8 / 60, "-"),
    ("divide", 6, "m2", 2, "mm", 3000, "m"), ("divide", 5, "m", 2, "km", 0.0025, "-"),
    ("divide", 18, "t", 3500, "kg/d", 18 / 3.5, "d"), ("divide", 12, "m", 300, "mm/d", 40, "d"),
    ("divide", 50, "m3", 2000, "L/h", 25, "h"), ("multiply", 2400, "kg/m3", 2, "L", 4.8, "kg"),
    ("multiply", 2, "t", 3, "AED/kg", 6000, "AED"), ("multiply", 10, "mm", 50, "AED/m", 0.5, "AED"),
    ("multiply", 50, "AED/m2", 3, "ft2", 150 * 0.09290304, "AED"), ("multiply", 10, "L/s", 60, "min", 36000, "L"),
    ("divide", 500, "kN", 250, "MPa", 2000, "mm2"), ("divide", 30, "kN", 1.5, "bar", 0.2, "m2"),
    ("divide", 100, "kN*m", 250, "N/mm2", 400000, "mm3"), ("multiply", 25, "MPa", 0.2, "m2", 5e6, "N"),
    ("divide", 5e8, "mm4", 0.25, "m", 2e6, "mm3"), ("divide", 30, "kN/m2", 1, "MPa", 0.03, "-"),
])
def test_two_units_of_one_kind_reduce_across_their_scales(op, a, au, b, bu, want, unit):
    out = arithmetic_step(op, a, b, au, bu)
    assert out["result"] == pytest.approx(want, rel=1e-12) and out["result_unit"] == unit
    # the working shows the bare product and what it is in the unit given
    bare = a * b if op == "multiply" else a / b
    assert out["method"].split("(taking ")[1].startswith(f"{bare:.15g} ")
    assert out["method"].rstrip(")").endswith(f"{out['result']:.15g} {'' if unit == '-' else unit}".strip())


@pytest.mark.parametrize("op,a,au,b,bu,unit", [
    ("divide", 400, "L", 100, "km", "L/km"), ("divide", 1000, "L", 50, "m2", "L/m2"),
    ("divide", 3, "AED", 2, "USD", "AED/USD"), ("divide", 10, "man-days", 8, "man-hours", "man-days/man-hours"),
])
def test_a_rate_two_currencies_and_a_day_of_unknown_hours_stay_as_written(op, a, au, b, bu, unit):
    out = arithmetic_step(op, a, b, au, bu)
    assert out["result"] == pytest.approx(a / b) and out["result_unit"] == unit and "taking" not in out["method"]


@pytest.mark.parametrize("op,a,au,b,bu", [
    ("multiply", 30, "m3/h", 2, "d"), ("divide", 90, "m3", 5, "m3/min/week"), ("divide", 3, "days", 8, "hours"),
    ("add", 1, "m3/day", 24, "m3/h"), ("subtract", 40, "m2/h", 100, "m2/week"),
])
def test_an_hour_against_a_day_is_asked_for_and_never_taken_as_24(op, a, au, b, bu):
    if bu == "m3/min/week":
        b, bu, a, au = 5, "week", 90, "m3/min"
        op = "multiply"
    out = arithmetic_step(op, a, b, au, bu)
    assert set(out) == {"error"} and "hours_per_day" in out["error"] and au in out["error"] and bu in out["error"]


@pytest.mark.parametrize("small,large,ratio", [("mN", "MN", 1e9), ("mPa", "MPa", 1e9), ("mg", "Mg", 1e9),
                                               ("mN/m2", "MN/m2", 1e9)])
def test_a_capital_that_carries_the_size_is_kept(small, large, ratio):
    from app.agents.base.formulas.construction_formulas_planning import convert_units, unit_key

    assert unit_key(small) != unit_key(large)
    assert convert_units(2, large, small)["value_out"] == pytest.approx(2 * ratio)
    assert arithmetic_step("add", 1, 1, small, large)["result"] == pytest.approx(ratio + 1)
    assert arithmetic_step("divide", 3, 2, large, small)["result"] == pytest.approx(1.5 * ratio)


@pytest.mark.parametrize("written,plain", [("mpa", "MPa"), ("MPA", "MPa"), ("KN", "kN"), ("M3", "m3"), ("KG", "kg")])
def test_any_other_case_is_read_as_before(written, plain):
    assert arithmetic_step("add", 1, 1, written, plain)["result"] == 2


@pytest.mark.parametrize("a,b,want", [(1, 50, 0.5), (1, 12.5, 0.875)])
def test_a_percent_is_taken_from_a_plain_number_as_its_fraction(a, b, want):
    out = arithmetic_step("subtract", a, b, "-", "%")
    assert out["result"] == pytest.approx(want) and out["result_unit"] == "-"
    assert out["method"].endswith(f"(taking {b:g} % = {b / 100:g})")


@pytest.mark.parametrize("a,b,unit,want", [(3e-7, 7, "m", 3e-7 / 7), (5, 3e11, "kg", 5 / 3e11)])
def test_a_small_quotient_keeps_its_figures(a, b, unit, want):
    assert arithmetic_step("divide", a, b, unit, "-")["result"] == pytest.approx(want, rel=1e-14)


# --- the parts ---------------------------------------------------------------------

@pytest.mark.parametrize("a,b,scale", [("t", "kg", 1000), ("mm", "m", 0.001), ("m", "kg", None), ("AED", "USD", None),
                                       ("degF", "degC", None), ("man-day", "man-hour", None), ("bag", "Bag", 1)])
def test_over_scale_is_the_number_one_unit_is_of_another(a, b, scale):
    got = unit_tokens._over_scale(a, b)
    assert got == (None if scale is None else pytest.approx(scale))


@pytest.mark.parametrize("a,b", [("h", "d"), ("week", "min")])
def test_over_scale_asks_when_an_hour_meets_a_day(a, b):
    with pytest.raises(unit_tokens.DayOrHours, match=a):
        unit_tokens._over_scale(a, b)
    said = arithmetic._day_or_hours(unit_tokens.DayOrHours(f"{a} and {b}"))
    assert said.startswith(f"{a} and {b} are hours against days") and "pe_unit_convert" in said


@pytest.mark.parametrize("of,per,left", [
    (["t", "kg"], ["kg"], (1.0, ["t"], [])),      # its own unit first, the other scale after
    (["t"], ["kg", "d"], (1000.0, [], ["d"])), (["AED"], ["m"], (1.0, ["AED"], ["m"]))])
def test_struck_takes_the_same_unit_before_another_scale(of, per, left):
    assert unit_tokens._struck(of, per) == left


@pytest.mark.parametrize("of,per,left", [
    (["m", "mm"], [], (0.001, ["m2"], [])), (["m3"], ["km"], (0.001, ["m2"], [])),
    (["ha"], ["m"], (1.0, ["ha"], ["m"])), (["kg"], ["m"], (1.0, ["kg"], ["m"])),
    (["cm"], ["cm"], (1.0, [], []))])
def test_lengths_joined_keep_the_highest_power_s_unit(of, per, left):
    assert unit_tokens._lengths_joined(of, per) == left


@pytest.mark.parametrize("base,power,written", [("m", 1, "m"), ("mm", 3, "mm3")])
def test_power_name_is_the_table_s(base, power, written):
    assert unit_tokens._power_name(base, power) == written


@pytest.mark.parametrize("of,per,opened", [
    (["MPa"], [], (1.0, ["N"], ["mm2"])), (["kN"], ["bar"], (0.01, ["kN", "m2"], ["kN"])),
    (["psi"], [], (pytest.approx(6.894757293168361), ["kN"], ["m2"])), (["kg"], ["d"], (1.0, ["kg"], ["d"]))])
def test_a_pressure_opened_is_its_force_over_its_area(of, per, opened):
    assert unit_tokens._pressures_opened(of, per) == opened


@pytest.mark.parametrize("of,per,factor,left", [(("kN",), ("MPa",), 1000, "mm2"), (("t",), ("kg", "d"), 1000, "1/d")])
def test_reduced_gives_the_number_and_the_unit(of, per, factor, left):
    got, token = unit_tokens.reduced(unit_tokens.Token(of, per))
    assert got == pytest.approx(factor) and unit_tokens.name(token) == left
    assert unit_tokens._cancelled(["m", "t"], ["kg", "mm"]) == (pytest.approx(1e6), [], [])


@pytest.mark.parametrize("a,b,same", [("mm2", "MM2", True), ("mN", "MN", False), ("kg", "t", False)])
def test_same_unit_keeps_the_capitals_that_carry_the_size(a, b, same):
    assert arithmetic._same_unit(a, b) is same


@pytest.mark.parametrize("op,a,au,b,bu,before", [
    ("add", 3, "m2", 2, "ft2", "3.18581 m2"), ("subtract", 3, "d", 2, "h", "2.91667 d"),
    ("divide", 1, "m", 3, "-", "0.333333 m"), ("add", 10.32256, "d", 1, "d", "11.3226 d"),
])
def test_arithmetic_step_method_prints_each_figure_as_long_as_the_one_used(op, a, au, b, bu, before):
    """The written working adds up from the figures it prints: the inputs and
    the result in the method are the ones used, and a sum's reading of the
    second value adds to the printed result -- never a figure cut to six."""
    out = arithmetic_step(op, a, b, au, bu)
    head, _, reading = out["method"].partition(" (taking ")
    left, right = head.split(" = ")
    assert right == f"{out['result']:.15g} {out['result_unit']}" and before not in out["method"]
    assert left.startswith(f"{a:.15g} {au} ")
    if reading:
        used = float(reading.rstrip(")").split(" = ")[1].split(" ")[0])
        sign = 1 if op == "add" else -1
        assert float(right.split(" ")[0]) == pytest.approx(a + sign * used, rel=1e-9)


@pytest.mark.parametrize("op,a,au,b,bu,want,read", [
    ("add", 5, "t", 1234567890123.45, "kg", 1234567895.12345, "1234567890123.45 kg = 1234567890.12345 t"),
    ("add", 1, "m", 123456789012345, "mm", 123456789013.345, "123456789012345 mm = 123456789012.345 m"),
    ("subtract", 987654321098, "kg", 1.25, "t", 987654319848, "1.25 t = 1250 kg"),
])
def test_a_converted_sum_keeps_fifteen_significant_figures(op, a, au, b, bu, want, read):
    """The second value is put into the first one's unit by the two scales,
    not by a reading rounded to twelve figures, and the working prints the
    figures it used."""
    out = arithmetic_step(op, a, b, au, bu)
    assert out["result"] == pytest.approx(want, rel=1e-15, abs=1e-9) and out["result_unit"] == au
    assert out["method"] == f"{a:.15g} {au} {'+' if op == 'add' else '-'} {b:.15g} {bu} = {want:.15g} {au} (taking {read})"


@pytest.mark.parametrize("unit,target", [("mm", "m"), ("ft2", "m2"), ("kg", "t"), ("h", "d"), ("in", "cm")])
def test_into_unit_agrees_with_the_unit_table_reading(unit, target):
    from app.agents.base.formulas.construction_formulas_planning import convert_units

    for value in (3.0, 1234.5678):
        number, _ = arithmetic._into_unit(value, unit, target)
        assert number == pytest.approx(convert_units(value, unit, target)["value_out"], rel=1e-11)


# --- what cancels, and the panel's words ---------------------------------------------

@pytest.mark.parametrize("a,b,op,unit", [
    ("d", "day", "divide", "-"), ("m3", "m3/day", "divide", "day"), ("m3/h", "h/d", "multiply", "m3/d"),
    ("day", "-", "divide", "day"), ("m3", "week", "divide", "m3/week"), ("MVA/nr", "MVA", "divide", "1/nr"),
    ("kN", "kPa", "divide", "m2"), ("N", "MPa", "divide", "mm2"), ("kPa", "m2", "multiply", "kN"),
    ("SAR", "USD", "divide", "SAR/USD"),
])
def test_like_units_cancel_and_nothing_else_does(a, b, op, unit):
    assert _compose(a, b, op) == unit


@pytest.mark.parametrize("pressure", sorted(unit_tokens._PRESSURE_IS))
def test_a_pressure_is_the_force_over_area_the_table_says_it_is(pressure):
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    ratio = parse_unit("/".join(unit_tokens._PRESSURE_IS[pressure]))
    assert ratio.dimension == "pressure" and ratio.scale == parse_unit(pressure).scale


@pytest.mark.parametrize("unit,value,words", [
    ("m3/week", 42, "m\u00b3/week"), ("d", 1, "day"), ("d", 30.1, "days"), ("weeks", 2, "weeks"), ("day", 0, "days"),
    ("kN", 3, "kN"), ("h", 5, "h"), ("month", 3, "months"), ("man-hours", 1, "man-hour"), ("m3/days", 4, "m\u00b3/day"),
    ("day*h", 2, "days\u00b7h"), ("1/day", 3, "1/day"), ("SAR/m2", 9, "SAR/m\u00b2"), ("-", 7, ""), ("", 7, ""),
])
def test_the_panel_prints_a_unit_in_words(unit, value, words):
    assert unit_tokens.shown(unit, value) == words


@pytest.mark.parametrize("value,src,dst,asked", [
    (None, "mm", "m", "requires value"), (5, "", "m", "requires from_unit and to_unit"),
    (5, "mm", " ", "requires from_unit and to_unit")])
def test_the_converter_names_what_it_was_not_given(value, src, dst, asked):
    from app.agents.base.formulas.construction_formulas_planning import pe_unit_convert

    assert asked in pe_unit_convert(value, src, dst)["error"]


# --- a unit is only ever made by cancelling through the table --------------------------

def _joined_units(source: str) -> list:
    """The lines of ``source`` that give something named a unit a text made by
    writing names around a "/" or a "*"."""
    import ast

    def joins(node) -> bool:
        if isinstance(node, ast.JoinedStr):
            marks = "".join(str(v.value) for v in node.values if isinstance(v, ast.Constant))
            return any(m in marks for m in "/*") and any(isinstance(v, ast.FormattedValue) for v in node.values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return any(isinstance(n, ast.Constant) and str(n.value).strip() in ("/", "*") for n in ast.walk(node))
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
                and isinstance(node.func.value, ast.Constant) and str(node.func.value.value).strip() in ("/", "*"))

    def named(node) -> str:
        return str(getattr(node, "id", None) or getattr(node, "attr", None) or getattr(node, "arg", None)
                   or getattr(node, "value", "")).lower()

    found = []
    for node in ast.walk(ast.parse(source)):
        pairs = []
        if isinstance(node, ast.Assign):
            pairs = [(t.slice if isinstance(t, ast.Subscript) else t, node.value) for t in node.targets]
        elif isinstance(node, ast.Dict):
            pairs = [(k, v) for k, v in zip(node.keys, node.values) if k is not None]
        elif isinstance(node, ast.keyword):
            pairs = [(node, node.value)]
        found += [value.lineno for key, value in pairs
                  if named(key).endswith("unit") and any(joins(n) for n in ast.walk(value))]
    return found


@pytest.mark.parametrize("where", ["app/agents/base/formulas", "app/agents/driver"])
def test_no_code_beside_the_reducer_makes_a_unit_by_joining_two(where):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    made = {f"{path.name}:{line}" for path in (root / where).rglob("*.py") if path.name != "unit_tokens.py"
            for line in _joined_units(path.read_text(encoding="utf-8"))}
    assert made == set()


@pytest.mark.parametrize("line,caught", [
    ('unit = f"{a}/{b}"', True), ('return_unit = a + "/" + b', True), ('out = {"result_unit": "*".join((a, b))}', True),
    ('held(unit=f"{a}*{b}")', True), ('unit = unit_tokens.over(a, b)', False), ('note = f"{a}/{b}"', False)])
def test_a_joined_unit_would_be_seen(line, caught):
    assert bool(_joined_units(line)) is caught


@pytest.mark.parametrize("operator,a_unit,b_unit", [("multiply", "m3", "SAR/m3"), ("divide", "m3", "day")])
def test_the_step_returns_the_reducers_unit_and_no_other(monkeypatch, operator, a_unit, b_unit):
    for name in ("times", "over"):
        monkeypatch.setattr(unit_tokens, name, lambda a, b: (10.0, "from the reducer"))
    out = arithmetic_step(operator, 6, 2, a_unit, b_unit)
    assert out["result_unit"] == "from the reducer" and out["result"] == (120 if operator == "multiply" else 30)
    # a sum is in the first value's own unit, as it was given
    assert arithmetic_step("add", 6, 2, a_unit, a_unit)["result_unit"] == a_unit


@pytest.mark.parametrize("output,unit", [("elapsed_days", "d"), ("elapsed_weeks", "week")])
def test_the_date_steps_units_are_the_tables_own(output, unit):
    from app.agents.base.formulas.construction_formulas_planning import parse_unit
    from app.lib import formula_registry

    assert formula_registry.get("calendar_date_step").outputs[output] == unit
    assert parse_unit(unit).dimension == "time" and unit_tokens.name(unit_tokens.read(unit)) == unit
