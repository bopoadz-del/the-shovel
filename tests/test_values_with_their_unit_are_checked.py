"""A tolerance check takes its four values with their unit: a value in another
unit of the same kind is put into the first one's, another kind is refused,
and a bare figure beside one written with a unit has its unit asked for, never
taken from its neighbour. Through the registry and as a sheet step. Every
figure below is invented for the test."""
import pytest

from app.agents.driver import sheet as ws
from app.lib import formula_registry as fr

TOL = "tolerance_check"


def _registry(values):
    """The values as the formula receives them, or the reasons refused."""
    out, _conv, rejected = fr.convert_written_units(TOL, values)
    if rejected:
        return None, rejected
    checked, refused = fr.check_inputs(TOL, out)
    assert refused == []
    return fr.get(TOL).fn(**checked), []


def _step(givens, inputs):
    """One tolerance step on a sheet whose givens are ((value, unit), ...)."""
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {
        "givens": [{"id": f"g{i}", "value": v, "unit": u} for i, (v, u) in enumerate(givens, 1)],
        "plan": [{"id": "s1", "entry": f"formula:{TOL}", "inputs": inputs}]})
    assert problems == []
    return ws.run_step(s, "s1", "c")["steps"][0]


def _held(step):
    return {r["name"]: (r["value"], r["unit"]) for r in step["results"]}


# (measured, specified, plus, unit the plus is in, the limits in the first unit, within?)
WRITTEN = [("645.078 m", "645.060 m", "5 mm", 645.055, 645.065, False),
           ("2.010 m", "2.000 m", "15 mm", 1.985, 2.015, True)]


@pytest.mark.parametrize("measured,specified,plus,low,high,within", WRITTEN)
def test_values_written_with_their_unit_are_put_into_the_first_ones(measured, specified, plus, low, high, within):
    got, refused = _registry({"measured": measured, "specified": specified, "tolerance_plus": plus})
    assert refused == []
    assert (got["lower_limit"], got["upper_limit"], got["within_tolerance"]) == (
        pytest.approx(low), pytest.approx(high), within)
    assert got["deviation_unit"] == got["margin_unit"] == "m"


@pytest.mark.parametrize("measured,specified,plus,low,high,within", WRITTEN)
def test_the_shared_unit_stated_gives_the_same_result(measured, specified, plus, low, high, within):
    bare = {"measured": float(measured.split()[0]), "specified": float(specified.split()[0])}
    stated, _ = _registry({**bare, "tolerance_plus": plus, "unit": "m"})
    written, _ = _registry({"measured": measured, "specified": specified, "tolerance_plus": plus})
    assert stated == written
    assert (stated["lower_limit"], stated["upper_limit"]) == (pytest.approx(low), pytest.approx(high))


@pytest.mark.parametrize("measured,specified,plus", [(645.078, 645.060, "5 mm"), (12.5, 12.0, "0.5 m")])
def test_a_bare_figure_beside_a_unit_has_its_unit_asked_for(measured, specified, plus):
    got, refused = _registry({"measured": measured, "specified": specified, "tolerance_plus": plus})
    assert got is None
    assert [(r["parameter"], r["reason"], r["needs"]) for r in refused] == [
        ("measured", "needs_conversion_input", ["unit"]), ("specified", "needs_conversion_input", ["unit"])]
    step = _step([(measured, "-"), (specified, "-"), (float(plus.split()[0]), plus.split()[1])],
                 {"measured": "g1", "specified": "g2", "tolerance_plus": "g3"})
    assert step["status"] == "failed"
    assert f"To use {fr.written_number(measured)} as the measured value, I need the unit the four values are in." \
        in step["error"]


@pytest.mark.parametrize("values", [{"measured": 0.00434, "specified": 0.0041, "tolerance_plus": 0.0002},
                                    {"measured": 3, "specified": 2, "tolerance_plus": 1, "tolerance_minus": 2}])
def test_values_with_no_unit_run_as_before(values):
    got, refused = _registry(values)
    assert refused == []
    assert got == fr.get(TOL).fn(**values)
    assert not any(k.endswith("_unit") for k in got)


@pytest.mark.parametrize("plus,kind", [("5 kN", "force"), ("2 h", "time")])
def test_another_kind_is_refused_naming_both(plus, kind):
    got, refused = _registry({"measured": "645.078 m", "specified": "645.06 m", "tolerance_plus": plus})
    assert got is None
    assert [(r["parameter"], r["reason"], r["given_dimension"]) for r in refused] == [("tolerance_plus", "wrong_unit", kind)]
    step = _step([(645.078, "m"), (645.06, "m"), (float(plus.split()[0]), plus.split()[1])],
                 {"measured": "g1", "specified": "g2", "tolerance_plus": "g3"})
    assert step["status"] == "failed" and f"{plus} is a {kind}" in step["error"]


@pytest.mark.parametrize("givens,low,high,margin", [
    ([(645.078, "m"), (645.06, "m"), (5, "mm")], 645.055, 645.065, -0.013),
    ([(2010, "mm"), (2000, "mm"), (1.5, "cm")], 1985, 2015, 5)])
def test_a_steps_deviation_limits_and_margin_are_held_in_the_stated_unit(givens, low, high, margin):
    step = _step(givens, {"measured": "g1", "specified": "g2", "tolerance_plus": "g3"})
    assert step["status"] == "done"
    held = _held(step)
    unit = givens[0][1]
    assert held["lower_limit"] == (pytest.approx(low), unit)
    assert held["upper_limit"] == (pytest.approx(high), unit)
    assert held["margin"] == (pytest.approx(margin), unit)
    assert held["deviation"][1] == unit


@pytest.mark.parametrize("measured,specified,plus", [("645.078 m", "645.06 m", "5 mm"), (7.2, 7.0, 0.3)])
def test_the_minus_tolerance_left_out_is_the_plus_one(measured, specified, plus):
    left_out, _ = _registry({"measured": measured, "specified": specified, "tolerance_plus": plus})
    same, _ = _registry({"measured": measured, "specified": specified, "tolerance_plus": plus,
                         "tolerance_minus": plus})
    assert (left_out["lower_limit"], left_out["upper_limit"]) == (same["lower_limit"], same["upper_limit"])


def _sibling_formulas():
    """Every formula with an input whose unit is a sibling input's value, and
    how many inputs share each sibling."""
    found = {}
    for spec in fr.all_specs():
        for p in fr.parameters(spec).values():
            if p.unit_from:
                found.setdefault(spec.name, {}).setdefault(p.unit_from, []).append(p.name)
    return found


@pytest.mark.parametrize("name,groups", [
    ("pe_unit_convert", {"from_unit": ["value"]}),
    ("crew_days_from_rate_row", {"quantity_unit": ["quantity"]}),
    (TOL, {"unit": ["measured", "specified", "tolerance_minus", "tolerance_plus"]})])
def test_the_formulas_with_a_sibling_unit_are_these(name, groups):
    found = _sibling_formulas()
    assert set(found) == {"pe_unit_convert", "crew_days_from_rate_row", TOL}
    assert {sibling: sorted(keys) for sibling, keys in found[name].items()} == groups


@pytest.mark.parametrize("name,values", [
    ("pe_unit_convert", {"value": 12, "to_unit": "m"}),
    ("pe_unit_convert", {"value": "3 ft", "to_unit": "m"}),
    ("crew_days_from_rate_row", {"work_item": "a row", "quantity": 40}),
    ("crew_days_from_rate_row", {"work_item": "a row", "quantity": "40 m2"})])
def test_a_formula_with_one_input_on_a_sibling_unit_is_asked_for_nothing_new(name, values):
    _out, _conv, refused = fr.convert_written_units(name, values)
    assert not [r for r in refused if r.get("reason") == "needs_conversion_input"]
