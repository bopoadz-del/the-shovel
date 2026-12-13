"""A sheet step that keeps a formula's ``value`` records the unit the result
states for that value (its ``unit`` key) when the result holds both; a bare
``unit`` with no ``value`` is never a figure's unit, and an output other than
``value`` keeps its own declared unit. Every input below is invented."""
import functools
import re

import pytest

from app.agents.driver import sheet as ws
from app.lib import formula_registry


def _sheet_with(givens, plan):
    s = ws.new_sheet("t-unit", "q")
    s, problems = ws.apply_update(s, {"givens": givens, "plan": plan})
    assert problems == []
    return s


def _step(s, step_id):
    return next(st for st in s["steps"] if st["id"] == step_id)


def _direct(name, **inputs):
    return formula_registry.get(name).fn(**inputs)


# --- the result's own unit is recorded for ``value`` --------------------------

@pytest.mark.parametrize("fck", [30, 45])
def test_a_value_step_records_the_unit_the_result_states(fck):
    s = _sheet_with([{"id": "g1", "value": fck, "unit": "N/mm2"}],
                    [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "value",
                      "inputs": {"fck_n_mm2": "g1"}}])
    step = _step(ws.run_step(s, "s1", "c1"), "s1")
    direct = _direct("modulus_of_rupture", fck_n_mm2=fck)
    assert step["status"] == "done", step
    declared = formula_registry.get("modulus_of_rupture").outputs["value"]
    # the result states MPa, the declaration says N/mm2: one unit, so the
    # declared spelling is recorded
    assert direct["unit"] == "MPa" and declared == "N/mm2"
    assert step["result"] == {"name": "value", "value": pytest.approx(direct["value"]), "unit": declared}


@pytest.mark.parametrize("code,unit", [("aci", "MPa"), ("metric_technical", "kg/cm2")])
def test_the_recorded_unit_follows_the_switch_input(code, unit):
    s = _sheet_with([{"id": "g1", "value": 30, "unit": "N/mm2"}],
                    [{"id": "s1", "entry": "formula:modulus_of_elasticity_concrete", "output": "value",
                      "inputs": {"fck_n_mm2": "g1", "code": code}}])
    step = _step(ws.run_step(s, "s1", "c1"), "s1")
    assert step["status"] == "done", step
    assert step["result"]["unit"] == unit
    assert step["result"]["value"] == pytest.approx(
        _direct("modulus_of_elasticity_concrete", fck_n_mm2=30, code=code)["value"])


@pytest.mark.parametrize("fck", [25, 40])
def test_two_value_steps_chain_with_their_own_units(fck):
    # s1 and s2 each keep a formula's ``value``; s3 divides them in code.
    # The chain carries MPa into s3, not the declared "currency".
    s = _sheet_with([{"id": "g1", "value": fck, "unit": "N/mm2"}],
                    [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "value",
                      "inputs": {"fck_n_mm2": "g1"}},
                     {"id": "s2", "entry": "formula:modulus_of_elasticity_concrete", "output": "value",
                      "inputs": {"fck_n_mm2": "g1", "code": "aci"}},
                     {"id": "s3", "entry": "formula:arithmetic_step",
                      "inputs": {"operator": "divide", "a": "s2", "b": "s1"}}])
    for sid in ("s1", "s2", "s3"):
        s = ws.run_step(s, sid, f"c-{sid}")
    assert [_step(s, sid)["result"]["unit"] for sid in ("s1", "s2")] == ["N/mm2", "MPa"]
    rupture = _direct("modulus_of_rupture", fck_n_mm2=fck)["value"]
    elastic = _direct("modulus_of_elasticity_concrete", fck_n_mm2=fck, code="aci")["value"]
    final = _step(s, "s3")["result"]
    assert final["value"] == pytest.approx(elastic / rupture)
    assert "currency" not in final["unit"]
    assert s["done"] is True


# --- where it must NOT fire --------------------------------------------------

@pytest.mark.parametrize("work_item,quantity", [("blockwork walls", 600), ("internal wall plaster", 1200)])
def test_a_bare_unit_without_value_is_not_the_figures_unit(work_item, quantity):
    # This formula's ``unit`` is the work item's measure (m2), not the unit of
    # its crew-day figure: the step keeps the declared "d".
    s = _sheet_with([{"id": "g1", "value": quantity, "unit": "m2"}],
                    [{"id": "s1", "entry": "formula:crew_days_from_rate_row", "output": "duration_crew_days",
                      "inputs": {"work_item": work_item, "quantity": "g1", "quantity_unit": "m2"}}])
    step = _step(ws.run_step(s, "s1", "c1"), "s1")
    direct = _direct("crew_days_from_rate_row", work_item=work_item, quantity=quantity, quantity_unit="m2")
    assert "value" not in direct and direct["unit"] == "m2"
    assert step["status"] == "done", step
    assert step["result"] == {"name": "duration_crew_days", "value": pytest.approx(direct["duration_crew_days"]),
                              "unit": formula_registry.get("crew_days_from_rate_row").outputs["duration_crew_days"]}
    assert step["result"]["unit"] != "m2"


@pytest.mark.parametrize("work_item", ["blockwork walls", "ceiling plaster"])
def test_naming_value_on_a_result_without_value_fails_and_reads_no_unit(work_item):
    s = _sheet_with([{"id": "g1", "value": 100, "unit": "m2"}],
                    [{"id": "s1", "entry": "formula:crew_days_from_rate_row", "output": "value",
                      "inputs": {"work_item": work_item, "quantity": "g1", "quantity_unit": "m2"}}])
    step = _step(ws.run_step(s, "s1", "c1"), "s1")
    assert step["status"] == "failed" and "result" not in step
    assert "has no output 'value'" in step["error"]


@pytest.mark.parametrize("fck", [30, 50])
def test_another_output_keeps_its_declared_unit_beside_a_result_unit(fck):
    # The result's ``unit`` belongs to its ``value``; a step keeping another
    # output records that output's declared unit.
    s = _sheet_with([{"id": "g1", "value": fck, "unit": "N/mm2"}],
                    [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "split_cylinder_aci_n_mm2",
                      "inputs": {"fck_n_mm2": "g1"}}])
    step = _step(ws.run_step(s, "s1", "c1"), "s1")
    assert step["status"] == "done", step
    declared = formula_registry.get("modulus_of_rupture").outputs["split_cylinder_aci_n_mm2"]
    assert step["result"]["unit"] == declared
    assert step["result"]["value"] == pytest.approx(
        _direct("modulus_of_rupture", fck_n_mm2=fck)["split_cylinder_aci_n_mm2"])


# --- the same rule where a tool's result is recorded (record_result) ----------

@pytest.mark.parametrize("body,units,output,expect", [
    ({"value": 4.2, "unit": "MPa"}, {}, "value", "MPa"),
    ({"value": 7.0, "unit": "kg/cm2"}, {}, "value", "kg/cm2"),
    ({"value": 7.0, "unit": "kg/cm2"}, {"value": "t"}, "value", "t"),       # a named unit for the output wins
    ({"value": 3.0, "unit": ""}, {}, "value", "-"),                         # an empty unit is none
    ({"value": 3.0, "unit": 5}, {}, "value", "-"),                          # a unit that is not text is none
    ({"days": 50.0, "unit": "m2"}, {}, "days", "-"),                        # bare unit: not this figure's
    ({"days": 60.0, "unit": "m2"}, {"days": "d"}, "days", "d"),
])
def test_record_result_reads_the_value_unit_only_beside_value(body, units, output, expect):
    tool_result = {"result": body, "units": units}
    s = ws.record_result(ws.new_sheet("t-r", "q"), "s1", "c1", tool_result, output)
    assert s["steps"][0]["result"] == {"name": output, "value": pytest.approx(body[output]), "unit": expect}


# --- the same rule where the calculator's answer is rendered (render) ---------

from app.agents.driver import render  # noqa: E402


@pytest.mark.parametrize("code,unit", [("aci", "MPa"), ("metric_technical", "kg/cm2")])
@pytest.mark.parametrize("currency", [None, "SAR"])
def test_render_prints_the_value_in_the_unit_the_result_states(code, unit, currency):
    inputs = {"fck_n_mm2": 30, "code": code}
    result = dict(_direct("modulus_of_elasticity_concrete", **inputs))
    if currency:
        result["currency"] = currency  # a money code on the result is not this figure's unit
    envelope = {"calculation": "modulus_of_elasticity_concrete", "status": "success", "result": result}
    head = render.headline(envelope)
    assert head.endswith(f" {unit}."), head
    assert "currency" not in head and "SAR" not in head
    text = render.render_calculation(envelope, inputs)
    line = next(ln for ln in text.splitlines() if ln.startswith("Result:"))
    shown = re.search(r"\bvalue ([\d,.]+)( [^;]+)?[;.]", line)
    assert shown and shown.group(2), line                      # the value carries a unit
    assert shown.group(2).strip() not in ("currency", "SAR")    # and it is not the money one
    assert shown.group(2).strip()[:2] == unit[:2]


@pytest.mark.parametrize("currency,total", [("SAR", 500.0), ("AED", 1250.0)])
def test_render_keeps_a_money_output_in_its_currency_beside_a_result_unit(currency, total):
    # ``unit`` here sits beside ``total_cost``, not ``value``: it is not read.
    envelope = {"calculation": "unit_cost_total", "status": "success",
                "result": {"total_cost": total, "unit": "m3", "currency": currency}}
    head = render.headline(envelope)
    assert head.endswith(f" {currency}."), head
    assert "m3" not in head


@pytest.mark.parametrize("work_item,quantity", [("blockwork walls", 600), ("internal wall plaster", 1200)])
def test_render_does_not_print_a_bare_unit_beside_another_figure(work_item, quantity):
    inputs = {"work_item": work_item, "quantity": quantity, "quantity_unit": "m2"}
    envelope = {"calculation": "crew_days_from_rate_row", "status": "success",
                "result": _direct("crew_days_from_rate_row", **inputs)}
    days = envelope["result"]["duration_crew_days"]
    assert render.headline(envelope) == f"Headline: Duration crew days is {days:g} d."


# --- the paths beside the rule that the same lines decide ------------------

@pytest.mark.parametrize("days,other", [(50.0, 999.0), (60.0, 7.5)])
def test_a_declared_main_output_leads_the_headline_over_a_primary_result(days, other):
    # The formula declares the output its answer leads with; a primary_result
    # naming another figure does not replace it, and its unit is the main
    # output's own (declared "d"), not the primary_result's.
    envelope = {"calculation": "crew_days_from_rate_row", "status": "success",
                "result": {"duration_crew_days": days, "unit": "m2",
                           "primary_result": {"value": other, "unit": "kg", "label": "another figure"}}}
    assert render.headline(envelope) == f"Headline: Duration crew days is {days:g} d."


@pytest.mark.parametrize("code", ["aci", "metric_technical"])
def test_value_and_unit_beside_a_primary_result_are_not_listed_again(code):
    # With a primary_result, the result's value / unit repeat it: the Result
    # line lists neither as a figure of its own.
    inputs = {"fck_n_mm2": 30, "code": code}
    result = dict(_direct("modulus_of_elasticity_concrete", **inputs))
    envelope = {"calculation": "modulus_of_elasticity_concrete", "status": "success", "result": result}
    plain, _labels, units = render._outputs(envelope, inputs)
    # value is listed when nothing repeats it; its stated unit is printed beside
    # it, so the stamped "unit" key is not listed as a result of its own.
    assert "value" in plain and "unit" not in plain
    assert units["value"] == result["unit"]
    result["primary_result"] = {"value": result["value"], "unit": result["unit"], "label": "modulus"}
    outputs, _labels, _units = render._outputs(envelope, inputs)
    assert not {"value", "unit", "primary_result"} & set(outputs)
    assert set(outputs) == set(plain) - {"value", "unit"}


# --- a recorded unit is read twice: by the answer and by the next step ---------
# Every formula that declares ``value`` is chained into a second step below.

def _run_plan(givens, plan):
    s = _sheet_with(givens, plan)
    for st in plan:
        s = ws.run_step(s, st["id"], f"c-{st['id']}")
    return s


def _reads_as(number, unit):
    return formula_registry.value_and_unit(f"{number:g} {unit}")


_CHAINED = {"concrete_volume", "modulus_of_rupture", "modulus_of_elasticity_concrete", "productivity_rate"}


@pytest.mark.parametrize("name", sorted(_CHAINED))
def test_every_formula_declaring_value_is_chained_below(name):
    formula_registry._load_all()
    declared = {n for n, sp in formula_registry._REGISTRY.items() if "value" in dict(sp.outputs)}
    assert name in declared
    assert len(declared) == len(_CHAINED)


@pytest.mark.parametrize("step_id", ["s9", "missing"])
def test_running_a_step_the_plan_does_not_hold_fails_and_records_no_unit(step_id):
    s = _sheet_with([{"id": "g1", "value": 30, "unit": "N/mm2"}],
                    [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "value",
                      "inputs": {"fck_n_mm2": "g1"}}])
    step = _step(ws.run_step(s, step_id, "c1"), step_id)
    assert step["status"] == "failed" and "result" not in step
    assert step["error"] == f"{step_id} is not a plan step"


@pytest.mark.parametrize("tool_result", [None, "12.5 MPa"])
def test_record_result_of_no_result_object_fails_and_records_no_unit(tool_result):
    s = ws.record_result(ws.new_sheet("t-r", "q"), "s1", "c1", tool_result, "value")
    step = s["steps"][0]
    assert step["status"] == "failed" and "result" not in step
    assert step["error"] == "the tool returned no result object"


@pytest.mark.parametrize("quantity", [100, 240])
def test_a_rate_whose_stated_unit_cannot_be_read_back_is_refused_as_a_unit(quantity):
    # productivity_rate states "/hr" beside its value (output per man-hour,
    # the measure left out). The registry cannot read "12.5 /hr" back, so the
    # step records the declared unit and the next step refuses that as a
    # unit, never as a bad number.
    direct = _direct("productivity_rate", output_quantity=quantity, labor_hours=8, crew_size=4)
    assert direct["unit"] == "/hr" and _reads_as(direct["value"], direct["unit"]) is None
    s = _run_plan([{"id": "g1", "value": quantity, "unit": "nr"}, {"id": "g2", "value": 8, "unit": "man-hour"},
                   {"id": "g3", "value": 4, "unit": "nr"}],
                  [{"id": "s1", "entry": "formula:productivity_rate", "output": "value",
                    "inputs": {"output_quantity": "g1", "labor_hours": "g2", "crew_size": "g3"}},
                   {"id": "s2", "entry": "formula:crew_sizing",
                    "inputs": {"quantity": "g1", "rate_per_crew_day": "s1"}}])
    first, second = _step(s, "s1"), _step(s, "s2")
    assert first["result"] == {"name": "value", "value": pytest.approx(direct["value"]),
                               "unit": formula_registry.get("productivity_rate").outputs["value"]}
    assert second["status"] == "failed"
    # said in a sentence, as the calculator path says it: the unit is not read
    assert second["error"].startswith("I do not recognise the unit in ")
    assert "the rate (units per crew-day) is in count/d" in second["error"]


@pytest.mark.parametrize("fck", [100, 150])
def test_a_stated_unit_the_registry_reads_carries_into_the_next_step(fck):
    # modulus_of_rupture's value is recorded in N/mm2; the next step reads it.
    s = _run_plan([{"id": "g1", "value": fck, "unit": "N/mm2"}],
                  [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "value",
                    "inputs": {"fck_n_mm2": "g1"}},
                   {"id": "s2", "entry": "formula:modulus_of_rupture", "output": "value",
                    "inputs": {"fck_n_mm2": "s1"}}])
    first, second = _step(s, "s1"), _step(s, "s2")
    assert first["result"]["unit"] == "N/mm2"
    assert _reads_as(first["result"]["value"], "N/mm2")[1] == "N/mm2"
    assert second["status"] == "done", second
    assert second["result"]["value"] == pytest.approx(
        _direct("modulus_of_rupture", fck_n_mm2=first["result"]["value"])["value"])


@pytest.mark.parametrize("code,unit", [("aci", "MPa"), ("metric_technical", "kg/cm2")])
def test_a_read_unit_too_large_for_the_next_input_is_refused_on_range(code, unit):
    s = _run_plan([{"id": "g1", "value": 30, "unit": "N/mm2"}],
                  [{"id": "s1", "entry": "formula:modulus_of_elasticity_concrete", "output": "value",
                    "inputs": {"fck_n_mm2": "g1", "code": code}},
                   {"id": "s2", "entry": "formula:modulus_of_rupture", "output": "value",
                    "inputs": {"fck_n_mm2": "s1"}}])
    assert _step(s, "s1")["result"]["unit"] == unit
    # said in a sentence: the value read and the range the calculator accepts
    error = _step(s, "s2")["error"]
    assert error.startswith("The characteristic concrete strength given (")
    assert "is outside what the Concrete modulus of rupture calculator accepts (5 N/mm² to 150 N/mm²)" in error


@pytest.mark.parametrize("length", [10, 20])
def test_a_value_with_no_stated_unit_chains_on_its_declared_unit(length):
    s = _run_plan([{"id": "g1", "value": length, "unit": "m"}, {"id": "g2", "value": 5, "unit": "m"},
                   {"id": "g3", "value": 0.2, "unit": "m"}, {"id": "g4", "value": 4, "unit": "m3/day"},
                   {"id": "g5", "value": 10, "unit": "days"}],
                  [{"id": "s1", "entry": "formula:concrete_volume", "output": "value",
                    "inputs": {"length_m": "g1", "width_m": "g2", "thickness_m": "g3"}},
                   {"id": "s2", "entry": "formula:crew_sizing", "output": "crew_days",
                    "inputs": {"quantity": "s1", "rate_per_crew_day": "g4", "duration_days": "g5"}}])
    first = _step(s, "s1")
    assert "unit" not in _direct("concrete_volume", length_m=length, width_m=5, thickness_m=0.2)
    assert first["result"]["unit"] == formula_registry.get("concrete_volume").outputs["value"]
    assert first["result"]["value"] == pytest.approx(
        _direct("concrete_volume", length_m=length, width_m=5, thickness_m=0.2)["value"])
    second = _step(s, "s2")
    assert second["status"] == "done", second
    assert second["result"]["value"] == pytest.approx(first["result"]["value"] / 4, abs=0.01)


@pytest.mark.parametrize("unit,expect", [
    ("MPa", "MPa"), ("kg/cm2", "kg/cm2"),          # read back: taken
    ("/hr", ""), ("/worker-hr", ""),               # not read back: the declared unit stands
    ("MPa (aci)", ""), ("N/mm2 approx", ""),       # read back as another unit: not this record
    ("e3", "e3"),                                  # read in the written form "1 e3" (unspaced it is a number)
    ("", ""), ("   ", ""),
])
def test_stated_value_unit_takes_only_a_unit_the_registry_reads_back(unit, expect):
    assert ws.stated_value_unit({"value": 1.0, "unit": unit}, "value") == expect


@pytest.mark.parametrize("unit,declared,expect", [
    ("MPa", "N/mm2", ""), ("N/mm2", "MPa", ""),          # one unit, two spellings: the declared stands
    ("kg/cm2", "N/mm2", "kg/cm2"), ("MPa", "kg/cm2", "MPa"),  # another scale: the stated unit is taken
    ("MPa", "currency", "MPa"), ("m3", "m2", "m3"),       # another kind
    ("kelvin", "degC", "kelvin"), ("degC", "kelvin", "degC"),  # same scale, another zero
    ("degC", "C", ""),                                    # same zero and scale: one unit
    ("MPa", "", "MPa"),                                   # nothing declared
])
def test_a_stated_unit_that_is_the_declared_unit_keeps_the_declared_spelling(unit, declared, expect):
    assert ws.stated_value_unit({"value": 1.0, "unit": unit}, "value", declared) == expect


@pytest.mark.parametrize("quantity", [100, 240])
def test_the_answer_prints_the_unit_the_step_records(quantity):
    # The answer and the next step read the same unit: the declared one when
    # the stated one cannot be read back.
    inputs = {"output_quantity": quantity, "labor_hours": 8, "crew_size": 4}
    envelope = {"calculation": "productivity_rate", "status": "success",
                "result": _direct("productivity_rate", **inputs)}
    _plain, _labels, units = render._outputs(envelope, inputs)
    assert units["value"] == formula_registry.get("productivity_rate").outputs["value"]


@pytest.mark.parametrize("fck", [30, 45])
def test_the_answer_and_the_step_print_one_spelling_for_one_unit(fck):
    # modulus_of_rupture states MPa beside a value declared N/mm2: the step
    # records N/mm2 and the answer prints N/mm2, not MPa.
    envelope = {"calculation": "modulus_of_rupture", "status": "success",
                "result": _direct("modulus_of_rupture", fck_n_mm2=fck)}
    s = _run_plan([{"id": "g1", "value": fck, "unit": "N/mm2"}],
                  [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "value",
                    "inputs": {"fck_n_mm2": "g1"}}])
    _plain, _labels, units = render._outputs(envelope, {"fck_n_mm2": fck})
    assert envelope["result"]["unit"] == "MPa"
    assert units["value"] == _step(s, "s1")["result"]["unit"] == "N/mm2"


# --- TEST DEBT from the 6c6a4dc verdict ----------------------------------------

@pytest.mark.parametrize("raw,clean", [(" MPa ", "MPa"), ("\tkg/cm2 ", "kg/cm2")])
def test_a_stated_unit_is_recorded_and_printed_stripped(raw, clean):
    body = {"value": 4.2, "unit": raw}
    s = ws.record_result(ws.new_sheet("t-r", "q"), "s1", "c1", {"result": body, "units": {}}, "value")
    assert s["steps"][0]["result"]["unit"] == clean
    envelope = {"calculation": "modulus_of_elasticity_concrete", "status": "success", "result": body}
    assert render.headline(envelope).endswith(f" {clean}.")
    _plain, _labels, units = render._outputs(envelope, {})
    assert units["value"] == clean


def _with_spec(monkeypatch, name, **changes):
    import dataclasses
    formula_registry._load_all()
    spec = dataclasses.replace(formula_registry._REGISTRY[name], **changes)
    monkeypatch.setitem(formula_registry._REGISTRY, name, spec)
    return spec


@pytest.mark.parametrize("own", ["GPa", "psi"])
def test_an_outputs_own_unit_key_comes_before_the_stated_unit(monkeypatch, own):
    formula_registry._load_all()
    real = formula_registry._REGISTRY["modulus_of_rupture"].fn

    @functools.wraps(real)
    def fn(*a, **kw):
        out = dict(real(*a, **kw))
        out.update({"unit": "MPa", "value_unit": own})
        return out

    _with_spec(monkeypatch, "modulus_of_rupture", fn=fn)
    s = _run_plan([{"id": "g1", "value": 30, "unit": "N/mm2"}],
                  [{"id": "s1", "entry": "formula:modulus_of_rupture", "output": "value",
                    "inputs": {"fck_n_mm2": "g1"}}])
    assert _step(s, "s1").get("result", {}).get("unit") == own, _step(s, "s1")


@pytest.mark.parametrize("code,unit", [("aci", "MPa"), ("metric_technical", "kg/cm2")])
def test_a_main_output_value_leads_in_its_stated_unit_not_the_currency(monkeypatch, code, unit):
    _with_spec(monkeypatch, "modulus_of_elasticity_concrete", main_output="value")
    result = dict(_direct("modulus_of_elasticity_concrete", fck_n_mm2=30, code=code))
    result["currency"] = "SAR"
    head = render.headline({"calculation": "modulus_of_elasticity_concrete", "status": "success",
                            "result": result})
    assert head.endswith(f" {unit}."), head
    assert "SAR" not in head


@pytest.mark.parametrize("currency", ["SAR", "AED"])
def test_a_stated_money_placeholder_is_read_in_the_results_currency(currency):
    # A result that states the placeholder "currency" beside its value prints
    # the money code, as the declared placeholder does.
    envelope = {"calculation": "modulus_of_rupture", "status": "success",
                "result": {"value": 572000.0, "unit": "currency", "currency": currency}}
    head = render.headline(envelope)
    assert head.endswith(f" {currency}."), head
    assert "currency" not in head
