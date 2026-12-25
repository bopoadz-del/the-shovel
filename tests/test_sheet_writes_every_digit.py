"""A sheet value passed to a formula input with no ``<input>_unit`` companion
is written as text with its unit. That text is read back by the registry as a
number, so it carries every digit: a ten-digit given and an eight-digit step
result reach the formula exactly (no exponent form, no zeroed tail).

Figures are made up."""
import pytest

from app.agents.driver import sheet as ws
from app.lib import formula_registry
from app.lib.formula_registry import value_and_unit, written_in_full


def _sheet_with(givens, plan):
    s = ws.new_sheet("t1", "q")
    s, _ = ws.apply_update(s, {"givens": givens, "plan": plan})
    return s


@pytest.mark.parametrize("rate,qty", [(1234567891.0, 3.0), (9876543217.0, 7.0)])
def test_a_ten_digit_given_reaches_a_formula_input_with_no_unit_companion_exactly(rate, qty):
    spec = formula_registry.get("unit_cost_total")
    assert "unit_rate_unit" not in formula_registry.parameters(spec)
    out = ws._formula_values(spec, {"unit_rate": {"value": rate, "unit": "SAR"},
                                    "quantity": {"value": qty, "unit": "nr"}})
    assert value_and_unit(out["unit_rate"]) == (rate, "SAR")
    s = _sheet_with([{"id": "g1", "value": qty, "unit": "nr"},
                     {"id": "g2", "value": rate, "unit": "SAR"}],
                    [{"id": "s1", "entry": "formula:unit_cost_total",
                      "inputs": {"quantity": "g1", "unit_rate": "g2"}}])
    step = ws.run_step(s, "s1", "c1")["steps"][0]
    assert step["status"] == "done", step.get("error")
    assert step["result"]["value"] == rate * qty


@pytest.mark.parametrize("a,b,rate", [(1234.5678, 10000.0, 3.0), (8765.4321, 1000.0, 11.0)])
def test_an_eight_digit_step_result_reaches_the_next_step_exactly(a, b, rate):
    s = _sheet_with([{"id": "g1", "value": a, "unit": "nr"}, {"id": "g2", "value": b, "unit": "-"},
                     {"id": "g3", "value": rate, "unit": "SAR"}],
                    [{"id": "s1", "entry": "formula:arithmetic_step",
                      "inputs": {"operator": "multiply", "a": "g1", "b": "g2"}},
                     {"id": "s2", "entry": "formula:unit_cost_total",
                      "inputs": {"quantity": "s1", "unit_rate": "g3"}}])
    s = ws.run_step(ws.run_step(s, "s1", "c1"), "s2", "c2")
    first, second = (st["result"]["value"] for st in s["steps"])
    assert len(written_in_full(first).replace(".", "")) >= 8
    assert second == first * rate


@pytest.mark.parametrize("number,text", [
    (1234567891.0, "1234567891"), (12345678.9, "12345678.9"), (0.00002, "0.00002"),
    (-7.25, "-7.25"), (3, "3"), (1e20, "100000000000000000000"),
])
def test_written_in_full_keeps_every_digit_and_never_an_exponent(number, text):
    assert written_in_full(number) == text
    assert float(written_in_full(number)) == float(number)


@pytest.mark.parametrize("number", [float("inf"), float("nan")])
def test_written_in_full_names_a_value_no_float_holds(number):
    assert written_in_full(number) in ("inf", "nan")


# --- the other places a figure is written as text that code reads back ------

@pytest.mark.parametrize("value,unit", [(1234.56789, "mm"), (98765.4321, "m")])
def test_a_measurement_is_shown_with_every_digit_so_it_reads_back(value, unit):
    from app.containers.construction.documents import _measurements

    shown = _measurements([{"value": value, "unit": unit}])[0]["shown"]
    assert shown == f"{written_in_full(value)} {unit}"
    assert value_and_unit(shown) == (value, unit)


@pytest.mark.parametrize("length,density", [("12.3456789", "25.1234567"), ("8.7654321", "18.7654321")])
def test_a_derived_input_shows_the_figures_it_was_made_from_in_full(monkeypatch, length, density):
    from app.lib import construction_formulas as cf

    monkeypatch.setattr(cf, "_declared_units", lambda fn: {"load": "kN"})
    _, rows = cf._derive_missing_by_unit(None, {}, ["load"], f"a slab {length} x 2 x 0.25 m at {density} kN/m3")
    assert rows[0]["from"] == f"1 x {length} x 2 x 0.25 m3 x {density} kN/m3"
    assert rows[0]["value"] == float(length) * 2 * 0.25 * float(density)


@pytest.mark.parametrize("value,unit", [(1234567.891, "m2"), (0.000123456789, "m3")])
def test_a_formwork_note_writes_the_result_in_full(value, unit):
    from app.lib.construction_formulas_quantities import _fw_presentation_note

    note = _fw_presentation_note(unit, value, "")
    assert note == f"Result {written_in_full(value)} {unit}."
    assert "e" not in note.split()[1]


@pytest.mark.parametrize("hours", [7.123456789, 9.87654321])
def test_a_workbook_shift_formula_carries_the_hours_in_full(hours):
    from app.lib.pm_excel import generate_cost_loaded_schedule

    wb = generate_cost_loaded_schedule({"hours_per_day": hours},
                                       [{"id": "A1", "name": "a", "duration": 3, "manpower": 2, "manhours": 40}])
    # The formula reads the shift from its own cell, which holds every digit.
    checks = [(ws_, c) for ws_ in wb.worksheets for row in ws_.iter_rows() for c in row
              if isinstance(c.value, str) and c.value.startswith("=E") and "*G" in c.value]
    assert checks and all(ws_[c.value.split("*")[1]].value == hours for ws_, c in checks)


@pytest.mark.parametrize("figure", [1234567.891, 245.1234567])
def test_attach_written_units_writes_a_text_inputs_figure_in_full(figure):
    from app.lib import construction_formulas as cf

    fn = formula_registry.get("bolt_shear_capacity").fn
    out = cf._attach_written_units("bolt_shear_capacity", fn, {"bolt_area_mm2": figure},
                                   {"bolt_area_mm2": figure}, f"each bolt has area {figure} mm2 net", None)
    assert out["bolt_area_mm2"] == f"{written_in_full(figure)} mm2 net"


@pytest.mark.parametrize("missing,ask", [([], "a slab 4 x 2 x 0.25 m at 25 kN/m3"), (["load"], "")])
def test_derive_missing_by_unit_derives_nothing_without_a_missing_input_or_an_ask(monkeypatch, missing, ask):
    from app.lib import construction_formulas as cf

    monkeypatch.setattr(cf, "_declared_units", lambda fn: {"load": "kN"})
    assert cf._derive_missing_by_unit(None, {"x": 1}, missing, ask) == ({"x": 1}, [])


@pytest.mark.parametrize("existing,value", [(["Area", "measured"], 12.5), (["Two", "words"], 0.125)])
def test_fw_presentation_note_joins_a_listed_note_before_the_result(existing, value):
    from app.lib.construction_formulas_quantities import _fw_presentation_note

    assert _fw_presentation_note("m2", value, existing) == f"{' '.join(existing)} Result {value} m2."


@pytest.mark.parametrize("cost,baseline", [(1500.0, True), (0, False)])
def test_generate_cost_loaded_schedule_adds_a_cost_baseline_only_when_a_cost_is_given(cost, baseline):
    from app.lib.pm_excel import generate_cost_loaded_schedule

    wb = generate_cost_loaded_schedule({"hours_per_day": 8},
                                       [{"id": "A1", "name": "a", "duration": 3, "manpower": 2, "cost": cost}])
    found = any(isinstance(c.value, str) and c.value.startswith("COST BASELINE")
                for ws_ in wb.worksheets for row in ws_.iter_rows() for c in row)
    assert found is baseline


@pytest.mark.parametrize("value,text", [(1234567891.5, "1234567891.5"), (0.00002, "0.00002"), (float("inf"), "inf")])
def test_llm_memory_shown_writes_the_figure_in_full(value, text):
    from app.core.llm_memory import _shown

    assert _shown(value) == text


@pytest.mark.parametrize("missing,ask", [(None, "a slab 4 x 2 x 0.25 m at 25 kN/m3"), (["load"], None)])
def test_derive_missing_by_unit_takes_a_none_missing_or_ask_as_nothing_to_derive(monkeypatch, missing, ask):
    from app.lib import construction_formulas as cf

    monkeypatch.setattr(cf, "_declared_units", lambda fn: {"load": "kN"})
    assert cf._derive_missing_by_unit(None, {"x": 2}, missing, ask) == ({"x": 2}, [])


@pytest.mark.parametrize("name,bound", [("no_such_formula_here", {"a": 1.5}), ("", {"b": 7})])
def test_attach_written_units_leaves_the_call_as_passed_for_an_unregistered_name(name, bound):
    from app.lib import construction_formulas as cf

    assert cf._attach_written_units(name, None, dict(bound), dict(bound), "1.5 m and 7 kg", None) == bound


@pytest.mark.parametrize("partition", [0, 1])
def test_written_in_full_round_trips_over_the_representable_range(partition):
    """Property, not smoke: any finite double reads back to the same double
    through the production parser (value_and_unit). Seeded, reproducible."""
    import random
    import struct

    rng = random.Random(20261208)
    cases = [0.0, 1.0, -1.0, 1e20, 5e-324, 1.7976931348623157e308]
    for _ in range(300):
        v = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if v == v and abs(v) != float("inf"):
            cases.append(v)
    for _ in range(700):
        cases.append(rng.uniform(-1, 1) * 10 ** rng.uniform(-12, 18))
    for v in cases[partition::2]:
        text = written_in_full(v)
        assert "e" not in text and "E" not in text
        assert float(text) == v
        assert value_and_unit(f"{text} SAR") == (v, "SAR")
