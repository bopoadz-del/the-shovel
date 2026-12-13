"""Owner's ruling 12 Dec (seat run on PR 963, CP5 and CP18), "A for both":

- A percentage on a factor input (a multiplier whose range starts at 1) is
  read as 1 plus that share only when the % sign is written: "25%" is 1.25.
  A bare 25 is still refused, and the refusal names the form that would be
  read (25% reads as the factor 1.25). A share input (a range within 0 to 1)
  keeps reading "25%" as 0.25; its bare 25 is refused by its range alone,
  with no percent form named (the existing share wording stands).
- A list input on the working sheet names the user's numbers by pointer
  (given ids, earlier step ids); code fetches each number from the sheet,
  and the exit check follows each pointer. A number typed into the list is
  still the model's own.

Every figure below is invented for the test."""
import dataclasses

import pytest

from app.agents.driver import sheet as ws
from app.lib import formula_registry as fr
from app.lib import source_labels


def _factor_input():
    spec = fr.get("mobilization_cost_estimate")
    return spec.name, fr.parameters(spec)["remote_area_factor"]


def _share_input():
    spec = fr.get("crane_lift_capacity")
    return spec.name, fr.parameters(spec)["max_utilization"]


def _read(name, key, value):
    read = fr.normalise_inputs(name, {key: value})
    refusals = [r for r in read.refusals() if r.get("parameter") == key]
    # values() hands a refused input back as supplied; only an accepted one
    # is a value the formula runs on.
    return (None if refusals else read.values().get(key)), refusals


# --- the % sign on a factor ---------------------------------------------------

@pytest.mark.parametrize("written,factor", [("15%", 1.15), ("15 %", 1.15), ("40%", 1.4),
                                            ("2.5%", 1.025)])
def test_a_percentage_written_with_its_sign_reads_as_the_factor(written, factor):
    name, p = _factor_input()
    assert fr._is_factor(p)
    value, refusals = _read(name, p.name, written)
    assert refusals == []
    assert value == pytest.approx(factor)


@pytest.mark.parametrize("bare,factor", [(15, 1.15), (40, 1.4)])
def test_a_bare_figure_on_a_factor_is_refused_and_the_percent_form_is_named(bare, factor):
    name, p = _factor_input()
    value, refusals = _read(name, p.name, bare)
    assert value is None
    assert [r["reason"] for r in refusals] == ["out_of_range"]
    assert refusals[0]["percent"] == {"written": f"{bare}%", "factor": pytest.approx(factor),
                                      "reads": "factor"}


@pytest.mark.parametrize("written", ["100%", "150%", "250 %"])
def test_a_percentage_of_a_hundred_or_more_on_a_factor_is_refused_by_name(written):
    # 100% or more says either the uplift or the whole: refused with that
    # reason named, never dropped and never read either way.
    name, p = _factor_input()
    value, refusals = _read(name, p.name, written)
    assert value is None
    assert [r["reason"] for r in refusals] == ["percent_whole_or_more"]
    question = source_labels.input_question(name, refusals)
    assert "that much more or that much of the whole" in question
    assert "not read" in question


@pytest.mark.parametrize("written", ["100%", "180%"])
def test_the_sheet_names_why_a_percentage_of_a_hundred_or_more_is_refused(written):
    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {
        "givens": [{"id": "g1", "value": float(written.rstrip("%")), "unit": "%"}],
        "plan": [{"id": "s1", "entry": "formula:mobilization_cost_estimate",
                  "inputs": {"remote_area_factor": "g1"}}]})
    assert problems == []
    step = ws.run_step(s, "s1", "c1")["steps"][0]
    assert step["status"] == "failed"
    # said in a sentence (no bare reason code): names the input and why it is asked
    assert step["error"].startswith("The remote area factor is a factor")
    assert "that much more or that much of the whole" in step["error"]
    assert "percent_whole_or_more" not in step["error"]


# --- factor or share comes from the declared data, never the name ---------------

@pytest.mark.parametrize("unit,lo,hi,reads", [
    ("factor", 1, 3, "factor"), ("factor", 1, 2, "factor"),
    # a ratio whose range starts at 1 is not a factor: only the declared unit says so
    ("ratio", 1, 3, None), ("ratio", 1, 200, None),
    ("ratio", 0, 1, "share"), ("fraction", 0, 1, "share"),
    ("ratio", 0, 5, None), ("m", 1, 3, None),
])
def test_factor_or_share_comes_from_the_declared_unit(unit, lo, hi, reads):
    _name, p = _factor_input()
    declared = dataclasses.replace(p, unit=unit, lo=lo, hi=hi)
    assert fr.percent_reading(declared) == reads
    # The same declared data under any name or label reads the same way.
    for name, label in [("bulking_factor", "bulking factor (1.25 for +25 percent)"),
                        ("share_pct", "share in percent"), ("x", "")]:
        assert fr.percent_reading(dataclasses.replace(declared, name=name, label=label)) == reads


def _declared(formula, key):
    return formula, fr.parameters(fr.get(formula))[key]


@pytest.mark.parametrize("formula,key,written", [
    ("scaffold_load_capacity", "safety_factor", "50%"),
    ("column_axial_capacity", "slenderness_limit", "25%"),
])
def test_a_percentage_on_a_ratio_that_is_not_declared_a_factor_is_refused(formula, key, written):
    name, p = _declared(formula, key)
    assert fr.percent_reading(p) is None
    value, refusals = _read(name, key, written)
    assert value is None and refusals
    assert "percent" not in refusals[0]


@pytest.mark.parametrize("written", ["50%", "8 %"])
def test_the_refusal_says_the_input_is_not_a_percentage(written):
    name, p = _declared("scaffold_load_capacity", "safety_factor")
    _value, refusals = _read(name, p.name, written)
    assert refusals[0]["reason"] == "percent_not_read"
    question = source_labels.input_question(name, refusals)
    assert "not a percentage" in question and "not read" in question


@pytest.mark.parametrize("formula,key,bare", [
    ("scaffold_load_capacity", "safety_factor", 50),
    ("column_axial_capacity", "slenderness_limit", 250),
])
def test_a_bare_figure_on_a_ratio_names_no_percent_form(formula, key, bare):
    name, p = _declared(formula, key)
    assert fr.factor_hint(p, bare) is None


@pytest.mark.parametrize("formula", ["crane_cost_estimate", "mobilization_cost_estimate"])
def test_the_remote_area_factor_is_declared_a_factor_in_the_data(formula):
    assert fr.parameters(fr.get(formula))["remote_area_factor"].unit == "factor"


def test_a_bare_share_below_one_on_a_factor_gets_no_percent_hint():
    name, p = _factor_input()
    _value, refusals = _read(name, p.name, 0.15)
    assert refusals and "percent" not in refusals[0]


def test_a_factor_written_as_a_factor_is_unchanged():
    name, p = _factor_input()
    value, refusals = _read(name, p.name, 1.15)
    assert refusals == [] and value == pytest.approx(1.15)


# --- a share input is unchanged -----------------------------------------------

def test_a_percentage_on_a_share_input_still_reads_as_the_share():
    name, p = _share_input()
    assert not fr._is_factor(p)
    value, refusals = _read(name, p.name, "25%")
    assert refusals == [] and value == pytest.approx(0.25)


@pytest.mark.parametrize("bare", [25, 12.5])
def test_a_bare_figure_on_a_share_input_is_refused_by_its_range_alone(bare):
    name, p = _share_input()
    value, refusals = _read(name, p.name, bare)
    assert value is None
    assert refusals[0]["reason"] == "out_of_range"
    assert "percent" not in refusals[0]
    assert fr.factor_hint(p, bare) is None


@pytest.mark.parametrize("utilisation", [25, 30])
def test_the_sheet_refusal_on_a_share_names_no_percent_form(utilisation):
    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {
        "givens": [{"id": "g1", "value": 100, "unit": "t"},
                   {"id": "g2", "value": 5, "unit": "t"},
                   {"id": "g3", "value": 40, "unit": "t"},
                   {"id": "g4", "value": utilisation, "unit": "-"}],
        "plan": [{"id": "s1", "entry": "formula:crane_lift_capacity", "output": "net_capacity_t",
                  "inputs": {"chart_capacity_t": "g1", "deductions_t": "g2", "load_t": "g3",
                             "max_utilization": "g4"}}]})
    assert problems == []
    step = ws.run_step(s, "s1", "c1")["steps"][0]
    assert step["status"] == "failed"
    assert "utili" in step["error"].lower() and "reads as" not in step["error"]


# --- the uplifts declared "factor" in the data (#963 on #966) -------------------

@pytest.mark.parametrize("formula,key", [
    ("excavation_volume", "bulking_factor"), ("cut_fill_balance", "bulking_factor"),
    ("backfill_volume", "swell_factor"), ("concrete_mix_proportions", "dry_volume_factor"),
    ("precast_beam_erection_check", "dynamic_factor"),
    ("crane_cost_estimate", "remote_area_factor"), ("mobilization_cost_estimate", "remote_area_factor"),
])
def test_each_uplift_is_declared_a_factor_in_the_data(formula, key):
    _f, p = _declared(formula, key)
    assert p.unit == "factor" and fr.percent_reading(p) == "factor"
    value, refusals = _read(formula, key, "20%")
    assert refusals == [] and value == pytest.approx(1.2)


_DECLARED_UPLIFTS = {
    "bulking_factor": ["cut_fill_balance", "excavation_volume"],
    "swell_factor": ["backfill_volume"],
    "dry_volume_factor": ["concrete_mix_proportions"],
    "dynamic_factor": ["precast_beam_erection_check"],
    "remote_area_factor": ["crane_cost_estimate", "mobilization_cost_estimate"],
}


def _read_as_factor():
    return [(spec.name, p.name) for spec in fr.all_specs()
            for p in fr.parameters(spec).values() if fr.percent_reading(p) == "factor"]


@pytest.mark.parametrize("name,formulas", sorted(_DECLARED_UPLIFTS.items()))
def test_only_the_declared_uplifts_read_a_percentage_as_a_factor(name, formulas):
    found = _read_as_factor()
    assert sorted(f for f, p in found if p == name) == formulas
    assert {p for _, p in found} == set(_DECLARED_UPLIFTS)
    assert len(found) == 7


# --- the two input boundaries, read directly ------------------------------------

@pytest.mark.parametrize("values", [{"a": 1}, {"x": "15%", "y": [1, 2]}])
def test_an_unknown_formula_hands_its_values_back_unrefused(values):
    assert fr.check_inputs("no_such_formula_anywhere", values) == (values, [])


@pytest.mark.parametrize("items,figures", [
    ([{"value": 3, "unit": "-"}, {"value": 5, "unit": "-"}], [3, 5]),
    ([{"value": 2.5, "unit": "-"}, 7], [2.5, 7]),
])
def test_a_fetched_list_goes_to_the_boundary_as_its_figures(items, figures):
    spec = fr.get("mobilization_cost_estimate")
    assert ws._formula_values(spec, {"durations": items}) == {"durations": figures}


# --- lists name the user's numbers by pointer -----------------------------------

_DURATIONS = [[10, 20, 12, 25, 18, 35], [4, 7, 5, 9, 8, 14]]


def _durations_sheet(low, likely, high, checked=True, figures=(10, 20, 12, 25, 18, 35)):
    givens = [{"id": f"g{i}", "value": v, "unit": "days"}
              for i, v in enumerate(figures, start=1)]
    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {"givens": givens, "plan": [
        {"id": "s1", "entry": "formula:monte_carlo_percentiles", "output": "p80",
         "inputs": {"low": low, "most_likely": likely, "high": high}}]})
    assert problems == []
    if checked:
        for g in s["givens"]:
            g["checked"] = "user"
    return s


@pytest.mark.parametrize("figures", _DURATIONS)
def test_a_list_of_given_ids_is_fetched_from_the_sheet(figures):
    s = ws.run_step(_durations_sheet(["g1", "g2"], ["g3", "g4"], ["g5", "g6"], figures=figures),
                    "s1", "c1")
    step = s["steps"][0]
    assert step["status"] == "done", step.get("error")
    assert step["inputs"]["low"] == [float(figures[0]), float(figures[1])]
    assert step["inputs"]["high"] == [float(figures[4]), float(figures[5])]


@pytest.mark.parametrize("figures", _DURATIONS)
def test_the_exit_check_follows_each_pointer_in_a_list(figures):
    lists = (["g1", "g2"], ["g3", "g4"], ["g5", "g6"])
    s = ws.run_step(_durations_sheet(*lists, figures=figures), "s1", "c1")
    assert ws.rests_quantities(s, "s1") == []  # every number is the user's, checked
    unchecked = ws.run_step(_durations_sheet(*lists, checked=False, figures=figures), "s1", "c1")
    assert sorted(n for n, _u in ws.rests_quantities(unchecked, "s1")) == sorted(figures)


@pytest.mark.parametrize("typed", [11, 9])
def test_a_number_typed_into_a_list_stays_the_models_own(typed):
    s = ws.run_step(_durations_sheet([typed, "g2"], ["g3", "g4"], ["g5", "g6"]), "s1", "c1")
    assert s["steps"][0]["status"] == "done"
    assert [n for n, _u in ws.rests_quantities(s, "s1")] == [typed]


@pytest.mark.parametrize("low,named", [(["g1", "g9"], ("low", "g9")),
                                       (["s7", "g2"], ("low", "s7"))])
def test_a_list_pointer_to_nothing_is_refused_with_the_plan_and_says_which(low, named):
    # As a single input that names an id not on the sheet, the plan is refused
    # and the input and the id are named.
    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {"givens": [
        {"id": f"g{i}", "value": v, "unit": "days"}
        for i, v in enumerate([10, 20, 12, 25, 18, 35], start=1)], "plan": [
        {"id": "s1", "entry": "formula:monte_carlo_percentiles", "output": "p80",
         "inputs": {"low": low, "most_likely": ["g3", "g4"], "high": ["g5", "g6"]}}]})
    assert len(problems) == 1
    assert all(word in problems[0] for word in named) and "not on the sheet" in problems[0]
    assert not s.get("plan")


@pytest.mark.parametrize("name,inputs", [
    ("low", {"low": ["g1", "s1"], "most_likely": ["g1"], "high": ["g1"]}),
    ("high", {"low": ["g1"], "most_likely": ["g1"], "high": ["s1", "g1"]}),
])
def test_a_list_pointer_to_its_own_step_is_refused(name, inputs):
    s = ws.new_sheet("t-1", "q")
    _s, problems = ws.apply_update(s, {"givens": [{"id": "g1", "value": 10, "unit": "days"}], "plan": [
        {"id": "s1", "entry": "formula:monte_carlo_percentiles", "output": "p80", "inputs": inputs}]})
    assert problems == [f"plan step s1 input {name} refers to itself"]


@pytest.mark.parametrize("figures,item,new", [(_DURATIONS[0], 2, 22), (_DURATIONS[1], 1, 3)])
def test_correcting_a_given_inside_a_list_reopens_the_step(figures, item, new):
    s = ws.run_step(_durations_sheet(["g1", "g2"], ["g3", "g4"], ["g5", "g6"], figures=figures),
                    "s1", "c1")
    before = s["steps"][0]
    assert before["status"] == "done"
    s, problems = ws.apply_update(s, {"givens": [{"id": f"g{item}", "value": new, "unit": "days"}]})
    assert problems == []
    # the step that read the corrected number is no longer done on the old one
    assert [st["id"] for st in s["steps"]] == [] and not s["done"]
    again = ws.run_step(s, "s1", "c1")["steps"][0]
    assert again["status"] == "done"
    assert again["inputs"]["low"][item - 1] == float(new)
    assert again["result"] != before["result"]


def test_correcting_a_given_leaves_a_list_step_that_does_not_name_it():
    s = ws.run_step(_durations_sheet(["g1", "g2"], ["g3", "g4"], ["g5", "g6"]), "s1", "c1")
    s, problems = ws.apply_update(s, {"givens": [{"id": "g9", "value": 3, "unit": "days"}]})
    assert problems == [] and [st["id"] for st in s["steps"]] == ["s1"]


@pytest.mark.parametrize("items", [["g2", "s1"], ["s1", 7, "g2"]])
def test_a_step_named_in_a_list_is_traced_both_ways(items):
    plan = {"plan": [
        {"id": "s1", "entry": "formula:a", "output": "x", "inputs": {"a": "g1"}},
        {"id": "s2", "entry": "formula:b", "output": "y", "inputs": {"items": items}},
        {"id": "s3", "entry": "formula:c", "output": "z", "inputs": {"b": "s2"}}]}
    # what a step rests on (the defaults it carries) and what a correction reopens
    assert ws._upstream(plan, "s3") == ["s2", "s1"]
    assert ws._upstream(plan, "s2") == ["s1"]
    assert ws.dependents(plan, ["g1"]) == {"s1", "s2", "s3"}
    assert ws.dependents(plan, ["g2"]) == {"s2", "s3"}


@pytest.mark.parametrize("written", ["-5%", "-150%"])
def test_a_negative_percentage_on_a_factor_is_refused_by_its_range(written):
    name, p = _factor_input()
    value, refusals = _read(name, p.name, written)
    assert value is None
    assert [r["reason"] for r in refusals] == ["out_of_range"]


@pytest.mark.parametrize("bare,written,factor", [(12.3456789, "12.3456789%", 1.123456789),
                                                 (25.000001, "25.000001%", 1.25000001)])
def test_the_percent_hint_keeps_every_digit_of_the_figure(bare, written, factor):
    _name, p = _factor_input()
    hint = fr.factor_hint(p, bare)
    assert hint["written"] == written and hint["factor"] == pytest.approx(factor, abs=1e-12)


@pytest.mark.parametrize("figures", _DURATIONS)
def test_a_list_typed_in_full_is_unchanged(figures):
    low, likely, high = figures[0:2], figures[2:4], figures[4:6]
    s = ws.run_step(_durations_sheet(low, likely, high, figures=figures), "s1", "c1")
    assert s["steps"][0]["inputs"]["low"] == [float(v) for v in low]
    assert sorted(n for n, _u in ws.rests_quantities(s, "s1")) == sorted(figures)
