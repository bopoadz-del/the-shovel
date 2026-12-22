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
    return (unit_tokens.times if op == "multiply" else unit_tokens.over)(a, b)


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
    assert unit_tokens.times(rate, other) == of == unit_tokens.times(other, rate)


@pytest.mark.parametrize("rate,other,left", [
    ("AED/m", "mm", "AED*mm/m"),        # one kind, another scale: never struck out, the number would be wrong
    ("kg/AED", "USD", "kg*USD/AED"),    # two currencies: no exchange rate is given
    ("AED/nr", "-", "AED/nr"), ("AED/nr", "m", "AED*m/nr"), ("AED", "nr", "AED"),
    ("AED/m2/day", "day", "AED/m2"), ("AED/m2/day", "m2/day", "AED/day/day"),
    ("AED/degC", "degF", "AED*degF/degC"), ("AED/kelvin", "degC", "AED*degC/kelvin"),   # an offset unit
    ("AED/bag", "bags", "AED*bags/bag"),    # not in the table, not the same name
    ("AED/man-day", "man-hour", "AED*man-hour/man-day"),          # one scale, but a day needs its hours
    ("AED/man-hour", "working day", "AED*working day/man-hour"),
])
def test_only_the_unit_a_rate_is_per_is_struck_out(rate, other, left):
    assert unit_tokens.times(rate, other) == left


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
        product = unit_tokens.times(product, base)
    assert product == name


@pytest.mark.parametrize("a,b,left", [("m4", "m", "m4*m"), ("mm3", "mm3", "mm3*mm3")])
def test_a_power_past_the_table_is_not_named(a, b, left):
    assert unit_tokens.times(a, b) == left


# --- a product's and a quotient's unit ---------------------------------------------------------------------

@pytest.mark.parametrize("a,b,op,unit", [
    ("mm", "mm", "multiply", "mm2"), ("m", "m2", "multiply", "m3"), ("M", "m", "multiply", "M2"),
    ("m3", "m", "multiply", "m4"), ("m3", "m", "divide", "m2"), ("ft3", "ft2", "divide", "ft"),
    ("m2", "m2", "divide", "-"), ("m", "m3", "divide", "1/m2"), ("kN/m2", "m", "multiply", "kN/m"),
])
def test_compose_reduces_one_length_unit_to_a_power(a, b, op, unit):
    assert _compose(a, b, op) == unit


@pytest.mark.parametrize("a,b,op,unit", [
    ("m", "mm", "multiply", "m*mm"),      # two length units: not one power
    ("m2", "m3", "multiply", "m2*m3"),    # power 5 is not in the table
    ("m", "mm", "divide", "m/mm"),        # one kind at two scales: the number says how many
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
    (10, "mm", 50, "AED/m", "mm*AED/m"),     # per m, given in mm: composed, not cancelled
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
    ("add", "nr", "item", "they are not the same kind of quantity"),
    ("add", "AED", "USD", "they are different currencies and no exchange rate is given"),
    ("subtract", "SAR/m2", "AED/m2", "they are different currencies and no exchange rate is given"),
    ("add", "degC", "degF", "they do not convert by a scale alone"),
    ("add", "working days", "working hours", "they do not convert by a scale alone"),
    ("subtract", "man-hours", "man-days", "they do not convert by a scale alone"),
])
def test_a_sum_of_units_that_do_not_convert_by_a_scale_is_refused_naming_both(op, au, bu, why):
    out = arithmetic_step(op, 100, 10, au, bu)
    assert out == {"error": f"cannot {op} {au} and {bu}: {why}"}


@pytest.mark.parametrize("au,bu", [("m", "mm"), ("kg", "t")])
def test_a_product_of_two_units_of_one_kind_is_not_converted(au, bu):
    out = arithmetic_step("multiply", 2, 500, au, bu)
    assert out["result"] == 1000 and out["result_unit"] == f"{au}*{bu}"
    assert "taking" not in out["method"]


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
    ("kN", "MPa", "divide", "kN/MPa"), ("day", "week", "divide", "day/week"), ("SAR", "USD", "divide", "SAR/USD"),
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
        monkeypatch.setattr(unit_tokens, name, lambda a, b: "from the reducer")
    assert arithmetic_step(operator, 6, 2, a_unit, b_unit)["result_unit"] == "from the reducer"
    # a sum is in the first value's own unit, as it was given
    assert arithmetic_step("add", 6, 2, a_unit, a_unit)["result_unit"] == a_unit


@pytest.mark.parametrize("output,unit", [("elapsed_days", "d"), ("elapsed_weeks", "week")])
def test_the_date_steps_units_are_the_tables_own(output, unit):
    from app.agents.base.formulas.construction_formulas_planning import parse_unit
    from app.lib import formula_registry

    assert formula_registry.get("calendar_date_step").outputs[output] == unit
    assert parse_unit(unit).dimension == "time" and unit_tokens.name(unit_tokens.read(unit)) == unit
