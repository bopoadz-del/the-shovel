"""One input boundary for both calculator paths, and dates held under a tag.

A formula's supplied inputs are read in one place
(``formula_registry.normalise_inputs``) whoever calls it: the calculator
called directly (``run_calculation``) and a working-sheet step
(``sheet.run_step``). What one accepts the other accepts, what one refuses
the other refuses for the same reason, and where both run the figure is the
same to the last digit.

A calendar date is ``{"kind": "date", "value": "<ISO day>"}``: text under a
tag, with no number in it. It is refused where it meets a numeric input, at
that one boundary, and a step holds a date result as a date.

Every case here is built from the registry's own declarations or from
invented figures; nothing names a project, a document or a question.
"""
from __future__ import annotations

import dataclasses
import math

import pytest

from app.agents.base.formulas.arithmetic import finite_number
from app.agents.base.formulas.construction_formulas_planning import parse_unit
from app.agents.driver import sheet as ws
from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr


def _numeric_inputs():
    return [(spec.name, key) for spec in fr.all_specs() for key, p in fr.parameters(spec).items()
            if p.kind in ("number", "integer") and p.lo is not None and p.hi is not None]


NUMERIC = _numeric_inputs()
IDS = [f"{f}.{n}" for f, n in NUMERIC]


def _param(formula, name):
    return fr.parameters(fr.get(formula))[name]


def _inside(p) -> float:
    floor = p.lo if p.lo > 0 else p.hi * 1e-3
    middle = math.sqrt(floor * p.hi) if floor > 0 else (p.lo + p.hi) / 2
    middle = float(f"{middle:.2g}")
    if p.kind == "integer":
        return float(max(math.ceil(p.lo), round(middle)))
    return middle if p.lo <= middle <= p.hi else (p.lo + p.hi) / 2


def _step(formula, inputs, givens=None, output=None):
    """The step a sheet holds after running ``formula`` once on ``inputs``."""
    plan = {"id": "s1", "entry": f"formula:{formula}", "inputs": inputs}
    if output:
        plan["output"] = output
    update = {"plan": [plan]}
    if givens:
        update["givens"] = givens
    sheet, problems = ws.apply_update(ws.new_sheet("t", "q"), update)
    assert not problems, problems
    return ws._step(ws.run_step(sheet, "s1"), "s1")


def _door_refusals(formula, params):
    out = cf.run_calculation(formula, dict(params))
    return {(r["parameter"], r["reason"]) for r in out.get("rejected") or []}


def _step_refusals(formula, inputs, givens=None):
    return {(r["input"], r["reason"]) for r in _step(formula, inputs, givens).get("refused") or []}


# -- the typed result ---------------------------------------------------------

@pytest.mark.parametrize("formula,name", NUMERIC, ids=IDS)
def test_every_input_comes_back_accepted_or_refused_never_a_bare_number(formula, name):
    p = _param(formula, name)
    for supplied in (_inside(p), f"{_inside(p):.12g} kN", "not a figure"):
        read = fr.normalise_inputs(formula, {name: supplied})
        assert isinstance(read, fr.Inputs)
        assert all(isinstance(h, (fr.Accepted, fr.Refused)) for h in read.held.values())
        held = read.held[name]
        if isinstance(held, fr.Refused):
            assert held.reason and held.row["parameter"] == name
        else:
            assert fr._number(held.value) is not None


# -- parity: the direct calculator and a sheet step ---------------------------

def _other_kind(unit: str) -> str:
    declared = parse_unit(unit)
    return "m2" if declared is not None and declared.dimension == "force" else "kN"


@pytest.mark.parametrize("formula,name", NUMERIC, ids=IDS)
def test_both_paths_refuse_the_same_input_for_the_same_reason(formula, name):
    p = _param(formula, name)
    for supplied in (f"{_inside(p):.12g} {_other_kind(p.unit)}",
                     f"{_inside(p):.12g}", "not a figure", "2041-03-10"):
        door = {row for row in _door_refusals(formula, {name: supplied}) if row[0] == name}
        step = {row for row in _step_refusals(formula, {name: supplied}) if row[0] == name}
        assert door == step, (supplied, door, step)


@pytest.mark.parametrize("operator,figure,other,unit", [
    ("subtract", 1234567.891, 234567.123, "m3"),
    ("divide", 987654.3219, 39.0, "m2"),
    ("multiply", 7654321.05, 0.37, "XYZ"),
    ("add", 0.000123456789, 98765.4321, "t"),
])
def test_a_figure_from_the_sheet_and_the_same_figure_written_run_to_the_same_digit(operator, figure, other, unit):
    """Invented figures. The sheet hands a given on as its number and unit;
    the direct calculator is given the same figure written with its unit."""
    door = cf.run_calculation("arithmetic_step", {
        "operator": operator, "a": f"{fr.written_in_full(figure)} {unit}",
        "b": f"{fr.written_in_full(other)} {unit}"})
    assert door["status"] == "success", door
    st = _step("arithmetic_step", {"operator": operator, "a": "g1", "b": "g2"},
               givens=[{"id": "g1", "value": figure, "unit": unit},
                       {"id": "g2", "value": other, "unit": unit}])
    assert st["status"] == "done", st
    assert st["result"]["value"] == door["result"]["result"]
    assert st["result"]["unit"] == door["result"]["result_unit"]


# -- a bare number with its unit declared beside it ---------------------------

UNIT_BESIDE = [(f, n) for f, n in NUMERIC if fr.unit_beside(fr.parameters(fr.get(f)), n)]


def test_the_registry_has_inputs_with_their_unit_beside():
    assert UNIT_BESIDE


@pytest.mark.parametrize("formula,name", UNIT_BESIDE, ids=[f"{f}.{n}" for f, n in UNIT_BESIDE])
@pytest.mark.parametrize("unit", ["m3", "SAR", "%", "m3/d", "segments"])
def test_a_figure_written_with_its_unit_is_split_into_number_and_unit(formula, name, unit):
    read = fr.normalise_inputs(formula, {name: f"1,250.5 {unit}", f"{name}_unit": "typed beside"})
    assert read.held[name] == fr.Accepted(1250.5, unit)
    assert read.held[f"{name}_unit"].value == unit  # the written unit is the figure's own


# -- a rate of the count the call states --------------------------------------

def _price_and_count():
    """Formulas with one input declared a price and one declared a count."""
    found = []
    for spec in fr.all_specs():
        params = fr.parameters(spec)
        dims = {k: getattr(parse_unit(p.unit), "dimension", None) for k, p in params.items()
                if p.kind == "number"}
        prices = [k for k, d in dims.items() if d == "currency"]
        counts = [k for k, d in dims.items() if d == "count"]
        if len(prices) == 1 and len(counts) == 1 and len(dims) == 2:
            found.append((spec.name, prices[0], counts[0]))
    return found


PRICED = _price_and_count()


def test_the_registry_has_a_price_times_a_count():
    assert PRICED


@pytest.mark.parametrize("formula,price,count", PRICED, ids=[p[0] for p in PRICED])
def test_a_rate_per_the_measure_the_count_is_stated_in_is_read_on_both_paths(formula, price, count):
    params = {count: "850 m", price: "4300 XYZ/m"}
    read = fr.normalise_inputs(formula, params)
    assert not read.refusals()
    assert read.held[price].value == 4300.0
    assert any(c["parameter"] == price and c["from_unit"] == "XYZ/m" for c in read.conversions)
    assert _door_refusals(formula, params) == set() == _step_refusals(formula, params)


@pytest.mark.parametrize("formula,price,count", PRICED, ids=[p[0] for p in PRICED])
@pytest.mark.parametrize("stated,rate", [
    ("850 m", "4300 XYZ/m2"),    # per another measure than the count's: the 2 is not dropped
    ("850 m", "4300 XYZ/km"),    # per another size of the measure
    ("850", "4300 XYZ/m"),       # the count states no measure
    ("850 m2", "4300 XYZ/m"),
])
def test_a_rate_per_any_other_measure_is_refused_whole_on_both_paths(formula, price, count, stated, rate):
    params = {count: stated, price: rate}
    read = fr.normalise_inputs(formula, params)
    held = read.held[price]
    assert isinstance(held, fr.Refused) and held.reason == "wrong_unit"
    assert held.row["given_unit"] == rate.split(" ", 1)[1]
    assert _door_refusals(formula, params) == {(price, "wrong_unit")} == _step_refusals(formula, params)


# -- the tagged date ----------------------------------------------------------

@pytest.mark.parametrize("written", ["2041-03-10", {"kind": "date", "value": "2041-03-10"}])
def test_a_date_is_read_from_iso_text_or_its_tag(written):
    assert fr.date_value(written) == {"kind": "date", "value": "2041-03-10"}


@pytest.mark.parametrize("not_a_date", [
    20410310, 20410310.0, "20410310", "2041-3-10", "10/03/2041", "2041-02-30", "", None, True,
    {"kind": "date", "value": 20410310}, {"value": "2041-03-10"}, {"kind": "number", "value": "2041-03-10"},
])
def test_nothing_else_is_a_date(not_a_date):
    assert fr.date_value(not_a_date) is None


DAYS = ["2041-03-10", "2044-12-31", "2040-02-29"]


@pytest.mark.parametrize("day", DAYS)
def test_a_date_has_no_number_in_it_for_any_reader(day):
    tagged = fr.date_value(day)
    for reader in (fr._number, fr.figure_value, finite_number, ws._number):
        assert reader(tagged) is None
        assert reader(tagged["value"]) is None
    assert fr.value_and_unit(tagged) is None
    assert fr.result_kind(tagged["value"]) == "date"


@pytest.mark.parametrize("formula,name", NUMERIC, ids=IDS)
def test_a_date_is_refused_by_every_numeric_input_at_the_boundary(formula, name):
    read = fr.normalise_inputs(formula, {name: fr.date_value("2041-03-10")})
    held = read.held[name]
    assert isinstance(held, fr.Refused) and held.reason == "not_a_number"
    assert held.row["value"] == "2041-03-10"


@pytest.mark.parametrize("day,as_a_number", [("2041-03-10", 20410310), ("2044-12-31", 20441231.0)])
def test_a_given_date_is_held_as_a_date_and_a_number_is_never_one(day, as_a_number):
    sheet, problems = ws.apply_update(ws.new_sheet("t", "q"), {"givens": [
        {"id": "g1", "value": day, "unit": "date"},
        {"id": "g2", "value": {"kind": "date", "value": day}, "unit": "-"}]})
    assert not problems
    assert [(g["kind"], g["value"], g["unit"]) for g in sheet["givens"]] == [("date", day, "date")] * 2
    same, problems = ws.apply_update(sheet, {"givens": [{"id": "g3", "value": as_a_number, "unit": "date"}]})
    assert same is sheet and problems == ["given g3 is a date: write its value as text, YYYY-MM-DD"]


@pytest.mark.parametrize("start,amount,unit,period,shifted,elapsed", [
    ("2041-03-10", 30, "day", "day", "2041-04-09", 30.0),
    ("2044-01-31", 1, "month", "month", "2044-02-29", 29.0),
    ("2040-06-15", 2, "weeks", "week", "2040-06-29", 14.0),
    ("2042-11-05", 45, "-", "day", "2042-12-20", 45.0),
])
def test_a_date_step_runs_on_given_dates_and_holds_its_result_as_a_date(
        start, amount, unit, period, shifted, elapsed):
    givens = [{"id": "g1", "value": start, "unit": "date"},
              {"id": "g2", "value": amount, "unit": unit}]
    plan = [{"id": "s1", "entry": "formula:calendar_date_step",
             "inputs": {"start_date": "g1", "amount": "g2", "period_unit": period}},
            {"id": "s2", "entry": "formula:calendar_date_step",
             "inputs": {"start_date": "g1", "end_date": "s1"}}]
    sheet, problems = ws.apply_update(ws.new_sheet("t", "q"), {"givens": givens, "plan": plan})
    assert not problems
    sheet = ws.run_step(sheet, "s1")
    first = ws._step(sheet, "s1")
    assert first["status"] == "done", first
    assert first["result"] == {"name": "result_date", "kind": "date", "value": shifted, "unit": "date"}
    sheet = ws.run_step(sheet, "s2")
    second = ws._step(sheet, "s2")
    assert second["status"] == "done", second
    assert second["result"] == {"name": "elapsed_days", "value": elapsed, "unit": "d"}
    assert sheet["done"] is True
    # The held date is no figure: only the numbers are results code wrote as
    # one -- the step's own and the run's others held beside it (``also``).
    assert [(row["step"], row["name"]) for row in ws.code_results(sheet)] == [
        ("s2", "elapsed_days"), *(("s2", h["name"]) for h in second["also"])]
    assert {h["name"] for h in second["also"]} >= {"elapsed_weeks", "days_counting_both_dates"}
    # The same two calls on the direct calculator give the same results.
    door = cf.run_calculation("calendar_date_step",
                              {"start_date": start, "amount": amount, "period_unit": period})
    assert door["result"]["result_date"] == first["result"]["value"]
    door = cf.run_calculation("calendar_date_step", {"start_date": start, "end_date": shifted})
    assert door["result"]["elapsed_days"] == second["result"]["value"]


@pytest.mark.parametrize("formula,name", UNIT_BESIDE, ids=[f"{f}.{n}" for f, n in UNIT_BESIDE])
@pytest.mark.parametrize("day", DAYS)
def test_a_held_date_given_to_a_numeric_input_is_refused_on_both_paths(formula, name, day):
    st = _step(formula, {name: "g1"}, givens=[{"id": "g1", "value": day, "unit": "date"}])
    assert st["status"] == "failed"
    assert {(r["input"], r["reason"]) for r in st["refused"]} == {(name, "not_a_number")}
    assert (name, "not_a_number") in _door_refusals(formula, {name: fr.date_value(day)})


# -- which output a step keeps ------------------------------------------------

class _TwoResults:
    """A formula that returns one result or another by its inputs."""
    main_output = ""
    outputs = {"elapsed": "d", "shifted": "-", "rule": "-"}


class _EchoesAnInput:
    main_output = ""
    outputs = {"total": "currency", "days": "day"}


@pytest.mark.parametrize("spec,chosen,result,supplied,kept", [
    (_TwoResults, "", {"elapsed": 30, "rule": "text"}, {}, "elapsed"),
    (_TwoResults, "", {"shifted": "2041-04-09", "rule": "text"}, {}, "shifted"),
    (_TwoResults, "", {"elapsed": 30, "shifted": "2041-04-09"}, {}, ""),
    (_TwoResults, "rule", {"elapsed": 30, "rule": "text"}, {}, "rule"),
    # an input handed back is not a result of the run's own
    (_EchoesAnInput, "", {"total": 5.0, "days": 3.0}, {"days": 3.0}, "total"),
    (_EchoesAnInput, "", {"total": 5.0, "days": 3.0}, {}, ""),
])
def test_a_step_keeps_the_only_figure_of_its_own_the_run_returned(spec, chosen, result, supplied, kept):
    assert ws._output_of(spec, chosen, result, supplied) == kept


# -- the registry sweep -------------------------------------------------------

def _sweep():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "sweep_step_results.py"
    module_spec = importlib.util.spec_from_file_location("sweep_step_results", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.sweep()


SWEEP = _sweep()


@pytest.mark.parametrize("formula", sorted(SWEEP["runs"]))
def test_a_step_holds_every_value_a_swept_formula_returns_as_the_formula_gave_it(formula):
    """Whatever shape the formula returns (named outputs, a bare value, a
    record), a step that names one of its values keeps that same value."""
    values, result = SWEEP["runs"][formula]
    kept = [k for k, v in result.items() if k not in values and fr.result_kind(v) in fr.HELD_KINDS]
    assert kept, result
    for output in kept:
        st = _step(formula, dict(values), output=output)
        assert st["status"] == "done", (output, st)
        held = st["result"]["value"]
        assert held == result[output] and type(held) is type(result[output]) or held == float(result[output])


# -- held values that are not figures -----------------------------------------

@pytest.mark.parametrize("entry,figure", [
    ({"value": 42.0, "unit": "m"}, 42.0),
    ({"value": "1,250", "unit": "-"}, 1250.0),
    ({"kind": "text", "value": "0042", "unit": "-"}, None),      # a text that looks like a number
    ({"kind": "flag", "value": True, "unit": "-"}, None),
    ({"kind": "date", "value": "2041-03-10", "unit": "date"}, None),
    (None, None),
])
def test_only_an_entry_with_no_kind_is_a_figure(entry, figure):
    assert ws._figure(entry) == figure


@pytest.mark.parametrize("entry,crosses_as", [
    ({"value": 42.0, "unit": "m"}, {"value": 42.0, "unit": "m"}),
    ({"value": 7.0}, {"value": 7.0, "unit": "-"}),
    ({"kind": "text", "value": "0042", "unit": "-"}, {"kind": "text", "value": "0042"}),
    ({"kind": "date", "value": "2041-03-10", "unit": "date"}, {"kind": "date", "value": "2041-03-10"}),
    ({"kind": "flag", "value": False, "unit": "-"}, {"kind": "flag", "value": False}),
])
def test_a_held_value_crosses_under_its_tag(entry, crosses_as):
    assert ws._held(entry) == crosses_as


@pytest.mark.parametrize("formula,name", UNIT_BESIDE, ids=[f"{f}.{n}" for f, n in UNIT_BESIDE])
@pytest.mark.parametrize("held", [{"kind": "text", "value": "0042"}, {"kind": "flag", "value": True},
                                  {"kind": "date", "value": "2041-03-10"}])
def test_a_tagged_value_is_never_read_as_a_number_whatever_it_looks_like(formula, name, held):
    read = fr.normalise_inputs(formula, {name: held})
    assert isinstance(read.held[name], fr.Refused) and read.held[name].reason == "not_a_number"
    assert read.values()[name] == held  # still supplied: refused, not missing


@pytest.mark.parametrize("value,tagged", [
    ({"kind": "date", "value": "2041-03-10"}, ("date", "2041-03-10")),
    ({"kind": "text", "value": "0042"}, ("text", "0042")),
    ({"kind": "flag", "value": False}, ("flag", False)),
    ({"kind": "date", "value": 20410310}, None),
    ({"kind": "text", "value": 42}, None),
    ({"kind": "flag", "value": "yes"}, None),
    ({"kind": "number", "value": 42}, None),
    ({"value": 42, "unit": "m"}, None),
    ("2041-03-10", None),
])
def test_a_tagged_value_is_one_of_three_kinds_in_its_own_shape(value, tagged):
    assert fr.tagged_value(value) == tagged


@pytest.mark.parametrize("values,as_text", [
    ({"a": {"kind": "date", "value": "2041-03-10"}, "b": 3}, {"a": "2041-03-10", "b": 3}),
    ({"a": {"kind": "date", "value": "not a day"}, "b": "x"}, {"a": {"kind": "date", "value": "not a day"}, "b": "x"}),
    ({}, {}),
])
def test_dates_as_text_untags_only_dates(values, as_text):
    assert fr.dates_as_text(values) == as_text


@pytest.mark.parametrize("value,kind", [
    (True, "flag"), (False, "flag"), (3, "number"), (2.5, "number"), (float("nan"), ""),
    ("2041-03-10", "date"), ("text", "text"), ("  ", ""), (None, ""), ([1], "table"), ({"a": 1}, "table"),
])
def test_the_kind_of_a_result(value, kind):
    assert fr.result_kind(value) == kind


@pytest.mark.parametrize("unknown,values", [("no_such_formula", {"a": "12 m"}), ("", {"x": 1, "y": None})])
def test_an_unknown_formula_has_its_inputs_handed_back_untouched(unknown, values):
    read = fr.normalise_inputs(unknown, values)
    assert read.values() == values and read.refusals() == []
    assert all(isinstance(h, fr.Accepted) for h in read.held.values())


@pytest.mark.parametrize("result,own", [
    (None, []), (5.0, []), ("text", []),
    ({"elapsed": 30, "rule": "text"}, ["elapsed"]),
    ({"elapsed": 30, "shifted": "2041-04-09"}, ["elapsed", "shifted"]),
])
def test_only_a_named_result_has_figures_of_its_own(result, own):
    assert ws._own_results(_TwoResults, result, {}) == own


@pytest.mark.parametrize("params", [
    {"operator": "add", "a": "12 m", "b": "30 cm"},
    {"operator": "multiply", "a": "4.5", "b": "2 XYZ"},
])
def test_the_direct_calculator_reads_the_ask_inside_the_one_boundary(params):
    """``run_calculation`` hands its own reading of the user's words
    (``_read_the_ask``) to ``normalise_inputs`` as the hook between unit
    conversion and the range check; the call still runs to a figure, the
    same one a sheet step keeps."""
    door = cf.run_calculation("arithmetic_step", dict(params))
    assert door["status"] == "success", door
    st = _step("arithmetic_step", dict(params))
    assert st["status"] == "done" and st["result"]["value"] == door["result"]["result"]


@dataclasses.dataclass
class _Record:
    ratio: float
    passes: bool


class _OneOutput:
    outputs = {"depth": "mm"}


class _TwoOutputs:
    outputs = {"depth": "mm", "width": "mm"}


@pytest.mark.parametrize("spec,returned,named", [
    (_OneOutput, 12.5, {"depth": 12.5}),
    (_TwoOutputs, 12.5, {"value": 12.5}),
    (_TwoOutputs, _Record(0.8, False), {"ratio": 0.8, "passes": False}),
    (_OneOutput, {"depth": 3.0, "note": "text"}, {"depth": 3.0, "note": "text"}),
    (_OneOutput, None, None),
])
def test_a_bare_value_or_a_record_is_read_as_named_outputs(spec, returned, named):
    assert fr.named_result(spec, returned) == named


@pytest.mark.parametrize("formula", [spec.name for spec in fr.all_specs()])
def test_no_formula_the_sweep_runs_is_without_a_result_a_step_can_keep(formula):
    assert formula not in SWEEP["unholdable"]
    assert SWEEP["ran"] >= 80, SWEEP["not_run"]
