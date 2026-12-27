"""What the working sheet keeps of a calculation and what it says of it: an
assumption is said once and only when one was made; a step whose plan names no
output of several keeps every figure; money is in the currency its quantities
name. Every figure below is invented for the test."""
import json

import pytest

from app.agents.driver import sheet as ws
from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr


def _run(givens, plan):
    """The sheet with ``givens`` ((value, unit), ...) as g1, g2, ... and
    ``plan`` ((entry, inputs[, output]), ...) as s1, s2, ..., every step run."""
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {
        "givens": [{"id": f"g{i}", "value": v, "unit": u} for i, (v, u) in enumerate(givens, 1)],
        "plan": [{"id": f"s{i}", "entry": f"formula:{name}", "inputs": inputs,
                  **({"output": output[0]} if output else {})}
                 for i, (name, inputs, *output) in enumerate(plan, 1)]})
    assert problems == []
    for step in list(s["plan"]):
        s = ws.run_step(s, step["id"], "c")
    return s


def _step(s, sid):
    return next(st for st in s["steps"] if st["id"] == sid)


# -- an assumption is said once, and only when one was made --------------------

@pytest.mark.parametrize("rate,amount,days", [(0.1, 2_000_000, (30, 60, 120)), (0.05, 750_000, (10, 20, 45))])
def test_a_rate_that_was_given_leaves_no_flat_amount_assumed(rate, amount, days):
    """The recorded turn: three damages steps on the contract's rate, a range
    worked on them. The flat amount is the other way to state the rate."""
    damages = [("delay_damages_daily", {"rate_percent": "g1", "contract_amount": "g2", "days": d}, "total_amount")
               for d in days]
    s = _run([(rate, "%"), (amount, "SAR")], damages + [
        ("monte_carlo_cost_percentiles", {"low": "s1", "most_likely": "s2", "high": "s3"}, "p80")])
    assert [st["status"] for st in s["steps"]] == ["done"] * 4
    assert _step(s, "s1")["result"]["value"] == pytest.approx(rate / 100 * amount * days[0])
    assert not any(st.get("defaults_used") for st in s["steps"][:3])
    assert ws.assumed_lines(s) == ["Assumed, not given, for the p80: number of trials 10,000; random seed 1."]


@pytest.mark.parametrize("name,inputs,output", [
    ("delay_damages_daily", {"amount_per_day": 5000}, "daily_amount"),
    ("delay_damages_daily", {"rate_percent": 0.2, "contract_amount": 90000}, "daily_amount"),
    ("composite_column_design", {"axial_load_kn": 900, "column_diameter_mm": 500, "rebar_area_mm2": 4000,
                                 "concrete_grade_n_mm2": 40, "rebar_fy_mpa": 500}, "sections_carrying_the_load"),
    ("composite_column_design", {"axial_load_kn": 900, "column_diameter_mm": 600, "steel_area_mm2": 9000,
                                 "concrete_grade_n_mm2": 40, "steel_fy_mpa": 355}, "sections_carrying_the_load"),
    ("wind_load_on_formwork", {"wind_velocity_m_s": 20, "formwork_area_m2": 6}, "wind_force_kn"),
    ("wind_load_on_formwork", {"wind_velocity_m_s": 30, "formwork_area_m2": 9, "formwork_height_m": 3}, "wind_force_kn"),
    ("calculate_payment", {"claimed_amount": 900, "certified_amount": 800, "retention_rate": 0.1}, "net_payment_due"),
    ("calculate_payment", {"claimed_amount": 70, "certified_amount": 70, "retention_rate": 0.05}, "net_payment_due"),
])
def test_an_input_nobody_gave_and_the_run_did_not_use_is_not_assumed(name, inputs, output):
    s = _run([], [(name, inputs, output)])
    assert _step(s, "s1")["status"] == "done", _step(s, "s1")
    taken = {r["parameter"] for r in _step(s, "s1").get("defaults_used") or []}
    assert not taken & {"rate_percent", "contract_amount", "amount_per_day", "days", "i_beam_weight_t",
                        "steel_area_mm2", "rebar_area_mm2", "formwork_height_m", "formwork_width_m", "contract_value"}


@pytest.mark.parametrize("name,inputs,output,assumed", [
    ("beam_shear_simple", {"udl_w_kn_m": 12, "span_m": 6}, "max_shear_kn", "central point load 0"),
    ("fall_arrest_force", {"worker_mass_kg": 90, "free_fall_m": 1.2, "deceleration_distance_m": 1},
     "max_arrest_force_kn", "gravitational acceleration 9.81"),
    ("calculate_payment", {"claimed_amount": 900, "certified_amount": 800, "retention_rate": 0.1},
     "net_payment_due", "previously certified amount 0"),
])
def test_a_real_assumption_is_still_said(name, inputs, output, assumed):
    line, = ws.assumed_lines(_run([], [(name, inputs, output)]))
    assert assumed in line


@pytest.mark.parametrize("grade,strength", [("10.9", 1000), ("4.6", 400)])
def test_a_bolt_class_that_was_given_stands_for_the_strength(grade, strength):
    inputs = {"bolt_area_mm2": 245, "code": "eurocode", "grade": grade}
    step = _step(_run([], [("bolt_shear_capacity", inputs, "capacity_kn")]), "s1")
    assert step["status"] == "done", step
    assert "shear_strength_mpa" not in {r["parameter"] for r in step["defaults_used"]}
    direct = cf.run_calculation("bolt_shear_capacity", dict(inputs))["result"]
    assert direct["shear_strength_mpa"] == strength
    assert "shear_strength_mpa" not in {r["parameter"] for r in direct["defaults_used"]}
    del inputs["grade"]  # no class either: a Eurocode run asks for one, a US run assumes a strength and says so
    step = _step(_run([], [("bolt_shear_capacity", inputs, "capacity_kn")]), "s1")
    assert step["status"] == "failed" and "grade" in step["error"]
    step = _step(_run([], [("bolt_shear_capacity", dict(inputs, code="aci"), "capacity_kn")]), "s1")
    assert "shear_strength_mpa" in {r["parameter"] for r in step["defaults_used"]}


@pytest.mark.parametrize("sides,times", [((5, 2), 3), ((4, 3), 7)])
def test_one_assumption_taken_by_several_steps_is_said_once_with_each_figure_once(sides, times):
    volume = ("concrete_volume", {"length_m": sides[0], "width_m": sides[1], "thickness_m": 0.5}, "volume_m3")
    s = _run([], [volume, volume, ("arithmetic_step", {"operator": "multiply", "a": "s1", "b": times})])
    line, = ws.assumed_lines(s)
    assert line.count("number of elements 1") == 1 and line.count("the volume") == 1
    assert line.endswith("; carried into the result.")


@pytest.mark.parametrize("params", [{"contract_amount": 500000}, {"contract_amount": 80000, "days": 4}])
def test_damages_with_neither_a_rate_nor_a_flat_amount_are_refused(params):
    step = _step(_run([], [("delay_damages_daily", params, "daily_amount")]), "s1")
    assert step["status"] == "failed" and "delay damages rate" in step["error"]


# -- a step that names no output of several keeps them all ---------------------

def _evm(pv, ev, ac, unit="SAR"):
    return [(pv, unit), (ev, unit), (ac, unit)], ("calculate_evm", {"pv": "g1", "ev": "g2", "ac": "g3"})


@pytest.mark.parametrize("pv,ev,ac", [(300, 68, 82), (853_040, 914_920, 635_000)])
def test_a_step_that_names_no_output_is_done_with_every_figure(pv, ev, ac):
    givens, evm = _evm(pv, ev, ac)
    s = _run(givens, [evm])
    step = _step(s, "s1")
    assert step["status"] == "done" and "error" not in step and "result" not in step
    assert s["done"] is True and ws.open_steps(s) == []
    assert {r["name"]: (r["value"], r["unit"]) for r in step["results"]} == {
        "CPI": (round(ev / ac, 3), "-"), "SPI": (round(ev / pv, 3), "-"),
        "CV": (ev - ac, "SAR"), "SV": (ev - pv, "SAR")}
    # every reader of a step's result reads each of them
    assert [(r["step"], r["name"], r["value"]) for r in ws.code_results(s)] == [
        ("s1", r["name"], r["value"]) for r in step["results"]]
    assert [r["unit_shown"] for r in _step(ws.for_panel(s), "s1")["results"]] == ["", "", "SAR", "SAR"]
    assert '"results":[' in ws.render(s) and json.loads(ws.render(s))["steps"][0]["results"]


@pytest.mark.parametrize("wanted,minus", [("CV", 5), ("SV", 9)])
def test_a_later_step_says_which_figure_it_reads_or_is_told_the_names(wanted, minus):
    givens, evm = _evm(300, 68, 82)
    later = {"operator": "subtract", "a": "s1", "b": minus, "b_unit": "SAR"}
    s = _run(givens, [evm, ("arithmetic_step", later)])
    told = _step(s, "s2")
    assert told["status"] == "failed" and "s1.CPI, s1.SPI, s1.CV, s1.SV" in told["error"]
    assert s["done"] is False and ws.open_steps(s) == ["s2"]
    s = _run(givens, [evm, ("arithmetic_step", {**later, "a": f"s1.{wanted}"})])
    value = {"CV": 68 - 82, "SV": 68 - 300}[wanted]
    assert _step(s, "s2")["result"]["value"] == value - minus
    # what the later step rests on is followed back through the named figure
    assert {(n, u) for n, u in ws.rests_quantities(s, "s2")} == {(300, "SAR"), (68, "SAR"), (82, "SAR"), (minus, "SAR")}
    # a correction behind the named figure opens the later step again
    s, problems = ws.apply_update(s, {"givens": [{"id": "g2", "value": 70, "unit": "SAR"}]})
    assert problems == [] and s["steps"] == []


@pytest.mark.parametrize("name,a", [("total", "s1.total"), ("margin", "s1.margin")])
def test_a_named_figure_the_step_holds_nowhere_is_refused_with_the_names(name, a):
    givens, evm = _evm(300, 68, 82)
    s = _run(givens, [(*evm, "CPI"), ("arithmetic_step", {"operator": "add", "a": a, "b": 1})])
    error = _step(s, "s2")["error"]
    held = ["s1.CPI", *(f"s1.{h['name']}" for h in _step(s, "s1")["also"])]
    assert repr(name) in error and error.endswith("write one of: " + ", ".join(held))
    assert {"s1.CV", "s1.SV"} <= set(held)


@pytest.mark.parametrize("name,value", [("CV", 68 - 82), ("SV", 68 - 300)])
def test_a_figure_the_run_holds_beside_the_kept_one_is_read_by_its_name(name, value):
    givens, evm = _evm(300, 68, 82)
    s = _run(givens, [(*evm, "CPI")])
    assert _step(s, "s1")["result"]["name"] == "CPI"
    s["plan"].append({"id": "s2", "entry": "formula:x", "inputs": {"a": f"s1.{name}"}})
    values, problems = ws.resolve_inputs(s, "s2")
    assert problems == [] and values["a"] == {"value": value, "unit": "SAR"}


@pytest.mark.parametrize("picked", [["s1.CV", "s1.SV"], ["s1.SV", "s1.CPI"]])
def test_a_list_input_names_figures_of_a_step(picked):
    givens, evm = _evm(300, 68, 82)
    s = _run(givens, [evm])
    s["plan"].append({"id": "s2", "entry": "formula:x", "inputs": {"items": picked}})
    kept = {f"s1.{r['name']}": r["value"] for r in _step(s, "s1")["results"]}
    values, problems = ws.resolve_inputs(s, "s2")
    assert problems == [] and [v["value"] for v in values["items"]] == [kept[p] for p in picked]


@pytest.mark.parametrize("missing", ["bank", "loose"])
def test_a_missing_input_of_a_step_that_keeps_several_is_closed(missing):
    s = _run([], [("excavation_volume", {"length_m": 4, "width_m": 2, "depth_m": 1.5, "bulking_factor": 1.2})])
    s["missing"] = [{"for": "s1", "input": missing, "label": missing, "asked": True}]
    assert ws.close_answered(s)["missing"] == []


@pytest.mark.parametrize("width,depth", [(2, 1.5), (3, 2.5)])
def test_a_default_of_a_step_that_keeps_several_travels_with_it(width, depth):
    s = _run([], [("composite_column_design", {"axial_load_kn": 10, "column_diameter_mm": 500, "rebar_area_mm2": 900,
                                               "concrete_grade_n_mm2": 40, "rebar_fy_mpa": 500}),
                  ("scaffold_load_capacity", {"platform_area_m2": width * depth}),
                  ("arithmetic_step", {"operator": "add", "a": "s2.intended_load_kn", "b": 1, "b_unit": "kN"})])
    assert [st["status"] for st in s["steps"]] == ["done"] * 3, s["steps"]
    carried, = _step(s, "s3")["rests_on_defaults"]
    assert carried["step"] == "s2" and carried["results"] == _step(s, "s2")["results"]
    line = next(x for x in ws.assumed_lines(s) if "safety factor" in x)
    assert "for the figures of Scaffold load capacity" in line and line.endswith("carried into the result.")


@pytest.mark.parametrize("bad", [{"pv": 5, "ev": 4}, {"ev": 4, "ac": 3}])
def test_a_formula_that_refuses_is_still_failed(bad):
    step = _step(_run([], [("calculate_evm", bad)]), "s1")
    assert step["status"] != "done" and "results" not in step and "result" not in step


@pytest.mark.parametrize("name", ["calculate_evm", "calculate_payment"])
def test_the_declared_outputs_are_names_the_run_returns(name):
    inputs = {"calculate_evm": {"bac": 900, "pv": 300, "ev": 68, "ac": 82},
              "calculate_payment": {"claimed_amount": 9, "certified_amount": 8, "retention_rate": 0.1}}[name]
    spec = fr.get(name)
    assert set(spec.outputs) <= set(spec.fn(**inputs))


# -- money is in the one currency its quantities name --------------------------

@pytest.mark.parametrize("code", ["SAR", "EUR"])
def test_money_is_written_in_the_currency_every_quantity_names(code):
    s = _run([(300, code), (68, code), (0.5, "%")], [
        ("delay_damages_daily", {"rate_percent": "g3", "contract_amount": "g1", "days": 4}, "total_amount"),
        ("monte_carlo_cost_percentiles", {"low": "s1", "most_likely": "g2", "high": "g1"}, "p80")])
    assert [_step(s, i)["result"]["unit"] for i in ("s1", "s2")] == [code, code]


@pytest.mark.parametrize("units", [("SAR", "USD"), ("currency", "currency"), ("SAR", "currency"), ("SAR", "-")])
def test_money_keeps_the_generic_word_when_no_one_currency_is_named(units):
    s = _run([(300, units[0]), (68, units[1])],
             [("monte_carlo_cost_percentiles", {"low": "g2", "most_likely": "g2", "high": "g1"}, "p80")])
    assert _step(s, "s1")["result"]["unit"] == "currency"
    s = _run([(300, units[0]), (68, units[1])],
             [("calculate_evm", {"pv": "g1", "ev": "g2", "ac": "g2"}, "CV")])
    assert _step(s, "s1")["result"]["unit"] == "currency"


@pytest.mark.parametrize("unit,code,expected", [
    ("currency/m3", "SAR", "SAR/m3"), ("currency", "USD", "USD"), ("currency/m3", "", "currency/m3"),
    ("m3", "SAR", "m3"), ("-", "SAR", "-"),
])
def test_only_the_generic_word_is_replaced(unit, code, expected):
    assert ws._in_currency(unit, code) == expected


@pytest.mark.parametrize("unit,named", [
    ("SAR/t", {"SAR"}), ("Currency", {"currency"}), ("m3/week", set()), ("-", set()), ("", set()),
])
def test_the_currencies_a_unit_names_are_read_by_the_unit_table(unit, named):
    assert ws._currencies(unit) == named


@pytest.mark.parametrize("result, kept", [
    ({"area": 6.0, "area_unit": "m2", "side": 2, "rows": [[1]]}, ["area"]),
    ({"other": 4.0, "note": "text", "side": 2}, ["other"]),  # nothing under a declared name: its figures
    (["area", "perimeter"], []), (None, []), ("area", [])])
def test_only_single_values_a_run_returned_are_kept(result, kept):
    from types import SimpleNamespace
    spec = SimpleNamespace(outputs={"area": "m2", "rows": "-"})
    assert ws._several_outputs(spec, result, {"side": 2}) == kept
