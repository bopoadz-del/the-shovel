"""Keys that present another output of the same result are not results.

A calculator result can carry ``value`` (its figure repeated under the generic
name), ``unit`` (the unit of ``value``) and ``<key>_unit`` (the unit of
``<key>``). The answer's ``Result:`` line printed them as results of their
own ("unit currency; value 447,000"). Every case below runs on two inputs, and
each rule has a case where it must not fire.
"""
import pytest

from app.agents.driver import render
from app.lib.construction_formulas import run_calculation


def _result_line(env, inputs):
    lines = [l for l in render.result_lines(env, inputs) if l.startswith("Result: ")]
    assert lines, render.result_lines(env, inputs)
    return lines[0]


def _mobilization(personnel, currency):
    return dict(num_personnel=personnel, duration_months=12, office_rate_per_person_month=200,
                office_setup_cost=10000, camp_rate_per_person_month=300, camp_setup_cost=20000,
                transport_rate_per_person_month=100, safety_medical_rate_per_person_month=50,
                safety_setup_cost=5000, it_rate_per_person_month=20, warehouse_equipment_cost=7000,
                demobilization_cost=3000, remote_area_factor=1, currency=currency)


@pytest.mark.parametrize("personnel,currency,total", [(50, "SAR", "447,000"), (20, "AED", "205,800")])
def test_a_money_result_does_not_list_its_placeholder_unit_or_its_repeated_value(personnel, currency, total):
    inputs = _mobilization(personnel, currency)
    env = run_calculation("mobilization_cost_estimate", dict(inputs))
    assert env["status"] == "success"
    assert env["result"]["unit"] == "currency" and env["result"]["value"] == env["result"]["grand_total"]
    line = _result_line(env, inputs)
    assert f"grand total {total} {currency}" in line
    assert "unit currency" not in line
    assert "value " not in line


@pytest.mark.parametrize("quantity,crew,hours,rate", [(100, 2, 4, "25"), (90, 3, 2, "45")])
def test_a_rate_result_does_not_list_its_stamped_units_or_its_repeated_value(quantity, crew, hours, rate):
    inputs = dict(output_quantity=quantity, crew_size=crew, hours=hours)
    env = run_calculation("productivity_rate", dict(inputs))
    result = env["result"]
    assert result["unit"] == "/hr" and "rate_per_worker_hour_unit" in result
    line = _result_line(env, inputs)
    assert f"rate per hour {rate} output/man-hour" in line
    assert "rate per worker hour" in line and "output/worker-hour" in line
    assert "unit /hr" not in line and "/worker-hr" not in line and "rate per worker hour unit" not in line
    assert "value " not in line


@pytest.mark.parametrize("dims,volume", [((10, 5, 2), "105"), ((4, 3, 1), "12.6")])
def test_a_volume_result_does_not_repeat_its_figure_as_value(dims, volume):
    inputs = dict(length=dims[0], width=dims[1], depth=dims[2], waste_percent=5)
    env = run_calculation("concrete_volume", dict(inputs))
    line = _result_line(env, inputs)
    assert f"volume {volume} m³" in line
    assert "value " not in line


@pytest.mark.parametrize("fck,figure", [(30, "25,743"), (40, "29,725")])
def test_a_value_that_is_the_only_figure_keeps_it_and_drops_the_unit_entry_beside_it(fck, figure):
    """The value is the only figure, so it stays; the `unit` entry beside it
    goes, because the figure is already printed with that unit."""
    inputs = dict(fck_n_mm2=fck, code="aci")
    env = run_calculation("modulus_of_elasticity_concrete", dict(inputs))
    assert env["result"]["unit"] == "MPa"
    line = _result_line(env, inputs)
    assert f"value {figure} MPa" in line
    assert "unit MPa" not in line
    assert line.count("MPa") == 1


@pytest.mark.parametrize("fck", [30, 40])
def test_a_value_with_a_different_figure_beside_it_keeps_it_and_drops_the_unit_entry(fck):
    """`value` differs from `value_mpa`, so it is not a repeat and stays; the
    `unit` entry beside it goes, because `value` is printed with that unit."""
    inputs = dict(fck_n_mm2=fck, code="metric_technical")
    env = run_calculation("modulus_of_elasticity_concrete", dict(inputs))
    result = env["result"]
    assert result["value"] != result["value_mpa"]
    line = _result_line(env, inputs)
    assert "value " + render._value(result["value"]) + " kg/cm" in line
    assert "unit kg/cm" not in line
    assert line.count("kg/cm") == 1


# --- where the rules must not fire -------------------------------------------

@pytest.mark.parametrize("factor", [1.0, 2.0])
def test_a_value_equal_only_to_an_input_echo_is_kept(factor):
    """An input the result echoes is not a figure the formula found: a value
    equal to it is not that figure repeated."""
    inputs = _mobilization(30, "SAR")
    env = run_calculation("mobilization_cost_estimate", dict(inputs))
    result = dict(env["result"])
    result.update(remote_area_factor=factor, value=factor)
    # remote_area_factor is no longer defaulted, so the run is given it; the
    # line is drawn against inputs that do not name it, so the result's
    # remote_area_factor stays an echo printed as a figure of its own.
    shown = {k: v for k, v in inputs.items() if k != "remote_area_factor"}
    line = _result_line({**env, "result": result}, shown)
    assert f"remote area factor {factor:g}" in line
    assert f"value {factor:g}" in line


@pytest.mark.parametrize("figure", [7, 9.5])
def test_a_bare_value_result_is_kept(figure):
    env = {"status": "success", "calculation": "", "result": {"value": figure}}
    assert _result_line(env, {}) == f"Result: value {figure:g}."


@pytest.mark.parametrize("unit", ["kg", "Nr"])
def test_a_unit_with_no_value_beside_it_is_kept(unit):
    """A ``unit`` with no ``value`` is not a figure's unit (a work item's
    measure, for one)."""
    env = {"status": "success", "calculation": "", "result": {"count": 3, "unit": unit}}
    assert f"unit {unit}" in _result_line(env, {})


@pytest.mark.parametrize("figure,unit", [(4, "kg/day"), (6, "t/h")])
def test_a_key_unit_beside_a_figure_printed_without_a_unit_is_kept(figure, unit):
    env = {"status": "success", "calculation": "", "result": {"rate": figure, "rate_unit": unit}}
    line = _result_line(env, {})
    assert f"rate {figure}" in line and unit in line


@pytest.mark.parametrize("figure,unit", [(4, "kg/day"), (6, "t/h")])
def test_a_key_unit_beside_a_figure_declared_with_a_phrase_is_kept(figure, unit):
    """A declared unit written as words that is not a unit is not printed, so
    the figure is shown without a unit and its ``<key>_unit`` stays."""
    outputs = {"rate": figure, "rate_unit": unit}
    assert render._without_stamps(dict(outputs), set(), {"rate": "same unit as input"}) == outputs
    assert render._without_stamps(dict(outputs), set(), {"rate": "as given by the user"}) == outputs
    # Must fire: the same figure declared with a real unit drops its stamp.
    assert render._without_stamps(dict(outputs), set(), {"rate": unit}) == {"rate": figure}


@pytest.mark.parametrize("unit", ["kg/day", "t/h"])
def test_a_key_unit_whose_figure_is_absent_is_kept(unit):
    env = {"status": "success", "calculation": "", "result": {"total": 5, "rate_unit": unit}}
    assert unit in _result_line(env, {})


@pytest.mark.parametrize("count", [2, 3])
def test_a_unit_that_is_a_figure_is_kept_even_beside_a_repeated_value(count):
    """A number under ``unit`` is a count, not a unit written beside value."""
    env = {"status": "success", "calculation": "", "result": {"total": 5, "value": 5, "unit": count}}
    line = _result_line(env, {})
    assert f"unit {count}" in line
    assert "value " not in line


@pytest.mark.parametrize("quantity,crew", [(100, 2), (90, 3)])
def test_carried_still_requires_every_figure_once_the_stamps_are_dropped(quantity, crew):
    """``_outputs`` drops the stamps, and ``carried`` reads ``_outputs``. Its
    verdicts do not change: a string output never had to be written, and a
    dropped ``value`` has a kept twin holding the same figure, which the answer
    must still write. This pins that the drop does not loosen the check."""
    inputs = dict(output_quantity=quantity, crew_size=crew, hours=4)
    env = run_calculation("productivity_rate", dict(inputs))
    outputs, _labels, _units = render._outputs(env, inputs)
    assert "unit" not in outputs and "value" not in outputs and "rate_per_worker_hour_unit" not in outputs
    result = env["result"]
    answer = " ".join(str(result[k]) for k in ("rate_per_hour", "rate_per_worker_hour",
                                                 "rate_per_crew_hour", "crew_hours"))
    assert render.carried(env, inputs, answer)
    assert not render.carried(env, inputs, str(result["rate_per_hour"]))


@pytest.mark.parametrize("fck,figure", [(30, "3.396"), (40, "3.921")])
def test_outputs_beside_a_primary_result_drop_its_mirror_keys(fck, figure):
    """``_outputs``: a result that names its primary_result does not list the
    primary block, nor the label repeated beside it, as results."""
    inputs = dict(fck_n_mm2=fck, code="aci")
    env = run_calculation("modulus_of_rupture", dict(inputs))
    assert isinstance(env["result"].get("primary_result"), dict) and env["result"].get("label")
    outputs, _labels, _units = render._outputs(env, inputs)
    assert "primary_result" not in outputs and "label" not in outputs
    lines = render.result_lines(env, inputs)
    assert lines[0] == f"Result: modulus of rupture {figure} N/mm²."
    assert not any("primary" in l.lower() or "label" in l.lower() for l in lines)


@pytest.mark.parametrize("figure,unit", [(5, "kg"), (0, "t")])
def test_the_unit_of_a_repeated_value_stays_when_what_it_repeats_has_no_unit(figure, unit):
    """A repeated value is dropped; its unit goes with it only when the output
    it repeats is shown with a unit. Otherwise it is the figure's only unit."""
    env = {"status": "success", "calculation": "", "result": {"total": figure, "value": figure, "unit": unit}}
    line = _result_line(env, {})
    assert "value " not in line
    assert f"total {figure}" in line and f"unit {unit}" in line


@pytest.mark.parametrize("count", [3, 7])
def test_a_number_under_unit_is_kept_even_when_what_value_repeats_has_a_unit(count):
    """Only a unit written as text is a figure's unit: a number under ``unit``
    stays, though the repeated value beside it is shown with a unit elsewhere."""
    inputs = dict(output_quantity=100, crew_size=2, hours=4)
    env = run_calculation("productivity_rate", dict(inputs))
    result = {**env["result"], "unit": count}
    line = _result_line({**env, "result": result}, inputs)
    assert "rate per hour 25 output/man-hour" in line
    assert f"unit {count}" in line and "value " not in line


@pytest.mark.parametrize("flag,figure", [(True, 1), (False, 0)])
def test_a_yes_no_value_is_not_a_repeat_of_a_figure(flag, figure):
    """True equals 1 to Python; a yes/no value is still not a figure repeated."""
    env = {"status": "success", "calculation": "", "result": {"value": flag, "count": figure}}
    line = _result_line(env, {})
    assert ("value yes" if flag else "value no") in line and f"count {figure}" in line


@pytest.mark.parametrize("figure,key,flag,word", [(1, "ok", True, "yes"), (0, "passed", False, "no")])
def test_a_figure_value_beside_an_equal_yes_no_output_is_kept(figure, key, flag, word):
    """A yes/no output equal to the figure (True == 1 to Python) is not a
    twin that shows it: the figure `value` stays."""
    env = {"status": "success", "calculation": "", "result": {"value": figure, key: flag}}
    line = _result_line(env, {})
    assert f"value {figure}" in line
    assert f"{key} {word}" in line


@pytest.mark.parametrize("figure, shown", [(10, "10%"), (0.25, "0.25%"), ("10%", "10%"), ("7.5 %", "7.5%")])
def test_a_percentage_shows_its_sign_once_and_drops_the_unit_beside_it(figure, shown):
    """A number, and a text that carries the sign already: either is printed
    with its unit, so the ``<key>_unit`` beside it is no result of its own."""
    outputs = {"rate": figure, "rate_unit": "%"}
    kept = render._without_stamps(dict(outputs), set(), {"rate": "%"})
    assert kept == {"rate": figure}
    assert render._phrases(kept, {}, {"rate": "%"}) == [f"rate {shown}"]
    # With no unit of its own printed, the unit beside it stays.
    assert render._without_stamps(dict(outputs), set(), {}) == outputs


@pytest.mark.parametrize("figure, unit", [("10", "m"), ("about 4", "m3")])
def test_a_text_printed_without_its_unit_keeps_the_unit_beside_it(figure, unit):
    outputs = {"rate": figure, "rate_unit": unit}
    assert render._without_stamps(dict(outputs), set(), {"rate": unit}) == outputs
