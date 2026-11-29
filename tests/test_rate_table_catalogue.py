"""The planner template's production rates as catalogue entries: one
knowledge entry per work item (its unit and crew),
the figures held once in the shipped knowledge base, and a duration
calculator that takes the row the caller names and checks the quantity's
unit against that row's. No row is chosen from a description."""
from __future__ import annotations

import json
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import os

import pytest

from app.agents.hats.planning.formulas import productivity_benchmarks as pb
from app.agents.hats.planning.formulas.productivity_benchmarks import _exact, _exact_text, _outside, _plain
from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _refused(*args, given=True):
    """The calculator's returned refusal (it never raises for an input):
    its reason, after checking it names the input to give again."""
    res = pb.crew_days_from_rate_row(*args)
    assert "duration_crew_days" not in res, res
    assert isinstance(res["needs_input"], list) and len(res["needs_input"]) == 1, res
    assert ("required" in res) is given, res
    return res["error"]


def _run(work_item, quantity, unit):
    return cf.run_calculation(
        "crew_days_from_rate_row",
        {"work_item": work_item, "quantity": quantity, "quantity_unit": unit})


@pytest.mark.parametrize("item,qty,unit,want_days,want_crew", [
    ("blockwork walls", 600, "m2", 50.0, "mason + helper (1:1)"),
    ("Internal wall plaster", 1200, "M2", 60.0, "mason + helper"),
    ("ceramic tiles floors", 900, "m²", 22.5, "mason (tiler)"),
])
def test_duration_is_quantity_over_the_named_rows_rate(item, qty, unit, want_days, want_crew):
    out = _run(item, qty, unit)
    assert out["status"] == "success", out
    res = out["result"]
    assert res["duration_crew_days"] == pytest.approx(want_days)
    assert res["crew"] == want_crew
    assert res["unit"] == "m2"
    assert "unverified" in res["provenance"]
    # The template states no exclusions; none are invented for it.
    assert res["not_covered"] == pb._EXCLUSIONS_NOT_STATED


@pytest.mark.parametrize("item,qty,unit", [
    ("blockwork walls", 30, "m3"),
    ("internal wall plaster", 50, "m"),
    ("epoxy paint floors", 10, ""),
])
def test_a_quantity_in_another_unit_is_refused_naming_both(item, qty, unit):
    msg = _refused(item, qty, unit, given=bool(unit))
    assert item in msg and "m2" in msg
    assert (unit or "no unit") in msg
    out = _run(item, qty, unit or "none")
    assert out["status"] != "success", out


@pytest.mark.parametrize("item", [
    "Demolish existing blockwork walls",
    "Remove wall tiles",
    "blockwork",
])
def test_a_name_that_is_not_a_row_is_refused_with_the_rows_listed(item):
    msg = _refused(item, 100, "m2")
    assert "not a planner template row" in msg
    assert "blockwork walls" in msg and "ceiling painting common areas" in msg


@pytest.mark.parametrize("a,b,same", [
    ("m2", "M2", True), ("m²", "m2", True), (" m 2", "m2", True), ("sqm", "m2", True),
    ("ft2", "m2", False), ("m3", "m2", False), ("", "", False), ("m2", "", False),
    ("crew", "crew", False), (["m2"], "m2", False), (None, "m2", False),
])
def test_same_unit(a, b, same):
    assert pb._same_unit(a, b) is same


@pytest.mark.parametrize("index", range(len(pb.ROW_IDS)))
def test_every_row_is_one_knowledge_entry_with_a_catalogue_file(index):
    rows = pb.template_rows()
    assert len(rows) == len(pb.ROW_IDS) and len(rows) > 1
    for rid, (item, unit, crew, rate, _flag, not_covered) in [(pb.ROW_IDS[index], rows[index])]:
        path = os.path.join(_ROOT, "catalogue", "knowledge", rid + ".json")
        doc = json.load(open(path, encoding="utf-8"))
        assert doc["id"] == "knowledge:" + rid
        assert doc["hints"]["approved"] is False
        assert doc["facts"]["cites"]["entry"] == rid
        stated = doc["facts"]["described_as"]
        assert item in stated and unit in stated
        assert rate > 0 and crew and not_covered == ()


@pytest.mark.parametrize("item,rate", [("blockwork walls", 12.0), ("ceiling plaster", 20.0)])
def test_the_benchmark_and_the_duration_read_the_same_row(item, rate):
    bench = pb.productivity_benchmark(item)
    assert bench["rate_per_crew_day"] == rate
    assert pb.crew_days_from_rate_row(item, rate * 3, "m2")["duration_crew_days"] == pytest.approx(3.0)


@pytest.mark.parametrize("index", [0, 1, -1])
def test_a_named_row_missing_from_the_knowledge_base_raises(monkeypatch, index):
    from app.blocks import _knowledge

    real = _knowledge.shipped_entry
    gone = pb.ROW_IDS[index]
    monkeypatch.setattr(_knowledge, "shipped_entry",
                        lambda rid: None if rid == gone else real(rid))
    with pytest.raises(LookupError, match=gone):
        pb.template_rows()
    monkeypatch.setattr(_knowledge, "shipped_entry", real)
    assert len(pb.template_rows()) == len(pb.ROW_IDS)


@pytest.mark.parametrize("qty,item,crews,want_days", [
    (600, "blockwork walls", 5, 10.0),
    (1800, "acrylic emulsion ceilings", 4, 10.0),
])
def test_chain_bill_quantity_to_row_to_programme_days(qty, item, crews, want_days):
    """A bill quantity, the row named, then the crew-days spread over crews."""
    first = _run(item, qty, "m2")
    assert first["status"] == "success", first
    crew_days = first["result"]["duration_crew_days"]
    second = cf.run_calculation("arithmetic_step", {
        "operator": "divide", "a": crew_days, "b": crews})
    assert second["status"] == "success", second
    assert float(second["result"]["result"]) == pytest.approx(want_days)


@pytest.mark.parametrize("item,qty,unit,want_days", [
    ("blockwork walls", 600, "sqm", 50.0),
    ("ceiling plaster", 400, "sq.m", 20.0),
])
def test_another_spelling_of_the_rows_unit_is_the_same_unit(item, qty, unit, want_days):
    out = _run(item, qty, unit)
    assert out["status"] == "success", out
    assert out["result"]["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("args,named", [
    (("blockwork walls", float("inf"), "m2"), "finite"),
    (("ceiling plaster", float("-inf"), "m2"), "finite"),
    ((["blockwork walls"], 600, "m2"), "not ['blockwork walls']"),
    (("ceiling plaster", 600, ["m2"]), "['m2']"),
    (("blockwork walls", 600, "kg"), "kg"),
])
def test_degenerate_inputs_are_refused_naming_the_input(args, named):
    assert named in _refused(*args)
    item, qty, unit = args
    out = _run(item, qty, unit)
    if any(isinstance(v, list) and len(v) == 1 for v in args):
        # The calculator's front door reads a one-entry list as its entry.
        assert out["status"] == "success", out
        assert out["result"]["duration_crew_days"] == pytest.approx(qty / pb.productivity_benchmark(
            item[0] if isinstance(item, list) else item)["rate_per_crew_day"])
    else:
        assert out["status"] != "success", out


@pytest.mark.parametrize("item", [["blockwork walls", "ceiling plaster"], ["a", "b"]])
def test_more_than_one_row_named_is_refused(item):
    out = _run(item, 600, "m2")
    assert out["status"] != "success", out
    assert "one planner template row" in str(out.get("error"))


def _shipped_ids_with_prefix(prefix):
    path = os.path.join(_ROOT, "app", "knowledge", "construction_kb.json")
    data = json.load(open(path, encoding="utf-8"))
    return {e["id"] for e in data["entries"] if str(e.get("id", "")).startswith(prefix)}


@pytest.mark.parametrize("prefix", ["productivity.", "productivity.blockwork"])
def test_every_template_row_in_the_knowledge_base_is_named_by_the_table(prefix):
    shipped = _shipped_ids_with_prefix(prefix)
    assert shipped, prefix
    assert shipped <= set(pb.ROW_IDS)
    assert len(pb.ROW_IDS) == len(set(pb.ROW_IDS))
    assert len(pb.template_rows()) == len(_shipped_ids_with_prefix("productivity."))


@pytest.mark.parametrize("stated,want", [
    ((), "not stated by the planner template"),
    (("supply only",), ["supply only"]),
])
def test_exclusions_are_the_sources_own_or_said_not_stated(monkeypatch, stated, want):
    rows = [(item, unit, crew, rate, flag, stated if i == 0 else ())
            for i, (item, unit, crew, rate, flag, _nc) in enumerate(pb.template_rows())]
    monkeypatch.setattr(pb, "template_rows", lambda: rows)
    out = pb.crew_days_from_rate_row(rows[0][0], 24, rows[0][1])
    assert out["not_covered"] == want


# A unit written in the quantity is the sibling-unit declaration's job
# (Param(unit_from="quantity_unit")): converted into quantity_unit when it
# is the same kind, refused naming both when it is not, taken as
# quantity_unit when that is blank. Never dropped.
@pytest.mark.parametrize("item,written,unit,want_days", [
    # The row's own unit written twice (what the real model sends).
    ("blockwork walls", "600 m2", "m2", 50.0),
    ("ceiling plaster", "1,200 m2", "M2", 1200 / 20),
    # Same kind, another unit: converted (1 ft2 = 0.09290304 m2).
    ("internal wall plaster", "2000 sq ft", "m2", 2000 * 0.09290304 / 20),
    ("blockwork walls", "6.5 sqft", "m2", 6.5 * 0.09290304 / 12),
])
def test_a_unit_written_in_the_quantity_is_converted_to_quantity_unit(item, written, unit, want_days):
    out = _run(item, written, unit)
    assert out["status"] == "success", out
    assert out["result"]["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("item,written,unit,given_kind", [
    ("blockwork walls", "30 m3", "m2", "volume"),
    ("internal wall plaster", "600 m", "m2", "length"),
])
def test_a_quantity_of_another_kind_than_quantity_unit_is_refused_naming_both(item, written, unit, given_kind):
    out = _run(item, written, unit)
    assert out["status"] != "success", out
    assert "duration_crew_days" not in (out.get("result") or {})
    text = str(out.get("error") or "") + str(out.get("question") or "")
    assert "quantity of the work item" in text, out
    assert given_kind in text and "area" in text, out


@pytest.mark.parametrize("written,blank,want_unit,want_days", [
    ("600 m2", "", "m2", 50.0),
    ("1,200 m2", None, "m2", 100.0),
    ("600 m2", "-", "m2", 50.0),
])
def test_a_blank_quantity_unit_takes_the_unit_written_in_the_quantity(written, blank, want_unit, want_days):
    values, _conv, rejected = fr.convert_written_units(
        "crew_days_from_rate_row",
        {"work_item": "blockwork walls", "quantity": written, "quantity_unit": blank})
    assert rejected == []
    assert values["quantity_unit"] == want_unit
    out = _run("blockwork walls", written, blank)
    assert out["status"] == "success", out
    assert out["result"]["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("written,unit", [("30 m3", ""), ("600 m", None)])
def test_a_written_unit_taken_into_a_blank_quantity_unit_still_meets_the_row_check(written, unit):
    # The adopted unit is the one the row check reads: a volume or a length
    # against an m2 row is refused there, not computed.
    out = _run("blockwork walls", written, unit)
    assert out["status"] != "success", out
    assert "duration_crew_days" not in (out.get("result") or {})


@pytest.mark.parametrize("written,unit,ok", [
    # A quantity_unit the conversion tool does not know: only the same
    # written unit is that unit; another is refused, not dropped.
    ("600 nr", "nr", True),
    ("40 item", "Item", True),
    ("600 m2", "nr", False),
    ("40 m3", "item", False),
])
def test_an_unknown_quantity_unit_accepts_only_itself(written, unit, ok):
    values, _conv, rejected = fr.convert_written_units(
        "crew_days_from_rate_row",
        {"work_item": "blockwork walls", "quantity": written, "quantity_unit": unit})
    if ok:
        assert rejected == [] and values["quantity"] == float(written.split()[0])
    else:
        assert [r["reason"] for r in rejected] == ["wrong_unit"], rejected
        assert rejected[0]["unit"] == unit and values["quantity"] == written


@pytest.mark.parametrize("value,unit,want", [(600, "m2", 600), ("1,200", "m2", "1,200"), (None, "m2", None)])
def test_a_quantity_without_a_written_unit_is_left_to_the_range_check(value, unit, want):
    values, conv, rejected = fr.convert_written_units(
        "crew_days_from_rate_row",
        {"work_item": "blockwork walls", "quantity": value, "quantity_unit": unit})
    assert values["quantity"] == want and values["quantity_unit"] == unit
    assert conv == [] and rejected == []


@pytest.mark.parametrize("written,unit,want", [
    # Another unit of the same kind: the number goes on with ITS unit, so
    # the calculator converts it and reports that; the front door does not.
    ("2000 sq ft", "m2", (2000.0, "sq ft")),
    ("10 ft2", "M2", (10.0, "ft2")),
    # The same unit, another spelling: the sibling's word stands.
    ("600 m2", "m2", (600.0, "m2")),
    ("1,200 m2", "M2", (1200.0, "M2")),
])
def test_a_written_unit_of_the_siblings_kind_reaches_the_calculator(written, unit, want):
    values, conv, rej = fr.convert_written_units(
        "crew_days_from_rate_row",
        {"work_item": "blockwork walls", "quantity": written, "quantity_unit": unit})
    assert rej == [] and conv == []
    assert (values["quantity"], values["quantity_unit"]) == want


@pytest.mark.parametrize("key,want", [("quantity", "quantity_unit"), ("work_item", ""), ("quantity_unit", "")])
def test_the_sibling_unit_declaration_reaches_the_parameter_spec(key, want):
    params = fr.parameters(fr.get("crew_days_from_rate_row"))
    assert params[key].unit_from == want


@pytest.mark.parametrize("extra", ["not_in_signature", "quantity_per_floor"])
def test_parameters_lists_only_inputs_the_function_takes(extra):
    # A declared input the function does not take is not an input.
    spec = fr.get("crew_days_from_rate_row")
    odd = replace(spec, params={**spec.params, extra: fr.Param("-", unit_from="quantity_unit")})
    params = fr.parameters(odd)
    assert extra not in params
    assert sorted(params) == ["quantity", "quantity_unit", "work_item"]


@pytest.mark.parametrize("name,values", [
    ("no_such_formula", {"quantity": "600 m2", "quantity_unit": "m2"}),
    ("crew_days_from_rate_rows", {"quantity": "30 m3"}),
])
def test_an_unknown_formula_leaves_the_values_as_given(name, values):
    out, conv, rejected = fr.convert_written_units(name, values)
    assert out == values and out is not values
    assert conv == [] and rejected == []


@pytest.mark.parametrize("item,bare,want_days", [
    ("internal wall plaster", "2000", 100.0),
    ("blockwork walls", "1,200", 100.0),
])
def test_a_bare_quantity_with_its_unit_beside_it_computes(item, bare, want_days):
    out = _run(item, bare, "m2")
    assert out["status"] == "success", out
    assert out["result"]["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("item,qty,ok", [
    # The declared range starts at 0 inclusive (as crew_sizing's quantity):
    # no work takes no crew-days, a true figure. Below 0 is refused.
    ("blockwork walls", 0, True),
    ("ceiling plaster", "0", True),
    ("blockwork walls", -5, False),
    ("ceiling plaster", -0.5, False),
])
def test_the_quantitys_lower_bound_is_zero_inclusive(item, qty, ok):
    out = _run(item, qty, "m2")
    if ok:
        assert out["status"] == "success", out
        assert out["result"]["duration_crew_days"] == 0.0
    else:
        assert out["status"] != "success", out
        assert "duration_crew_days" not in (out.get("result") or {})


@pytest.mark.parametrize("param,gap", [
    # A unit named by a sibling input is a declared unit; "-" alone is not.
    (fr.Param("-", lo=0.0, hi=1.0, label="q", unit_from="q_unit"), False),
    (fr.Param("", lo=0.0, hi=1.0, label="q", unit_from="size_unit"), False),
    (fr.Param("-", lo=0.0, hi=1.0, label="q"), True),
    (fr.Param("", lo=0.0, hi=1.0, label="q"), True),
])
def test_param_gaps_reads_a_unit_named_by_a_sibling_input(param, gap):
    gaps = fr._param_gaps("formula:x.q", "number", param, True)
    assert ("formula:x.q:unit" in gaps) is gap
    assert "formula:x.q:range" not in gaps and "formula:x.q:label" not in gaps


@pytest.mark.parametrize("label,gap", [("", True), ("  ", True), ("quantity", False), ("q", False)])
def test_param_gaps_names_a_missing_label_beside_a_sibling_unit(label, gap):
    param = fr.Param("-", lo=0.0, hi=1.0, label=label, unit_from="q_unit")
    gaps = fr._param_gaps("formula:x.q", "number", param, True)
    assert ("formula:x.q:label" in gaps) is gap
    assert "formula:x.q:unit" not in gaps


def _sheet_step(given_value, given_unit, inputs):
    from app.agents.driver import sheet as ws

    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {
        "givens": [{"id": "g1", "value": given_value, "unit": given_unit}],
        "plan": [{"id": "s1", "entry": "formula:crew_days_from_rate_row",
                  "inputs": inputs, "output": "duration_crew_days"}]})
    assert problems == [], problems
    return ws.run_step(s, "s1", "c1")["steps"][0]


@pytest.mark.parametrize("item,value,unit,want_days,shown", [
    # A given keeps its own unit on the sheet, so the quantity reaches the
    # row check in sq ft: it is put into the row's m2 there, not refused.
    ("blockwork walls", 2000, "sq ft", 2000 * 0.09290304 / 12, "2,000 sq ft = 185.80608 m2"),
    ("ceiling plaster", 6.5, "sqft", 6.5 * 0.09290304 / 20, "6.5 sqft = 0.60386976 m2"),
    ("internal wall plaster", 350, "m2", 17.5, "none"),
])
def test_a_given_in_another_unit_of_the_rows_kind_is_converted_on_the_sheet(item, value, unit, want_days, shown):
    step = _sheet_step(value, unit, {"work_item": item, "quantity": "g1", "quantity_unit": "m2"})
    assert step["status"] == "done", step
    assert float(step["result"]["value"]) == pytest.approx(want_days)
    out = _run(item, value, unit)
    assert out["status"] == "success", out
    assert out["result"]["duration_crew_days"] == pytest.approx(want_days)
    assert out["result"]["unit_conversion"].startswith(shown)


@pytest.mark.parametrize("item,value,unit,kind", [
    ("blockwork walls", 30, "m3", "volume"),
    ("ceiling plaster", 40, "m", "length"),
])
def test_a_given_of_another_kind_is_still_refused_on_the_sheet(item, value, unit, kind):
    step = _sheet_step(value, unit, {"work_item": item, "quantity": "g1", "quantity_unit": "m2"})
    assert step["status"] != "done", step
    msg = _refused(item, value, unit)
    assert kind in msg and "area" in msg


@pytest.mark.parametrize("qty,unit,want", [
    (2000, "sq ft", (185.80608, "2,000 sq ft = 185.80608 m2")),
    (10, "ft2", (0.9290304, "10 ft2 = 0.9290304 m2")),
    (600, "M2", (600.0, "")),
])
def test_into_row_unit_converts_only_within_the_rows_kind(qty, unit, want):
    value, shown = pb._into_row_unit(qty, unit, "m2")
    assert value == pytest.approx(want[0]) and shown == want[1]


@pytest.mark.parametrize("qty,unit", [(30, "m3"), (5, "kg"), (5, "nr"), (5, ""), (5, None), (5, ["m2"])])
def test_into_row_unit_refuses_another_kind_or_no_unit(qty, unit):
    with pytest.raises(ValueError) as err:
        pb._into_row_unit(qty, unit, "m2")
    assert "measured in m2" in str(err.value)


# --- one meaning on every path (the five faults on main after the first merge) ---

@pytest.mark.parametrize("args,field,given", [
    (("blockwork walls", 600, "m3"), "quantity_unit", True),
    (("ceiling plaster", 40, "m"), "quantity_unit", True),
    (("demolish blockwork walls", 600, "m2"), "work_item", True),
    (("not a row", 1, "m2"), "work_item", True),
    ((["a", "b"], 1, "m2"), "work_item", True),
    (("blockwork walls", float("nan"), "m2"), "quantity", True),
    (("blockwork walls", 600, "-"), "quantity_unit", False),
    (("ceiling plaster", 25, " - "), "quantity_unit", False),
    (("blockwork walls", 600, ""), "quantity_unit", False),
    (("ceiling plaster", 25, None), "quantity_unit", False),
    # An absent quantity or work item is asked for, as an absent unit is
    # (the 58ad8b2 and bc0f32dc grades): null, and text with nothing in it.
    (("blockwork walls", None, "m2"), "quantity", False),
    (("ceiling plaster", "  ", "m2"), "quantity", False),
    ((None, 600, "m2"), "work_item", False),
    (("", 25, "m2"), "work_item", False),
    ((None, None, None), "work_item", False),
    # A quantity that was given and is no finite number is refused as given.
    (("blockwork walls", "abc", "m2"), "quantity", True),
    (("ceiling plaster", "12 or so", "m2"), "quantity", True),
    (("blockwork walls", True, "m2"), "quantity", True),
    (("blockwork walls", [600], "m2"), "quantity", True),
    (("ceiling plaster", {"value": 25}, "m2"), "quantity", True),
    (("blockwork walls", float("inf"), "m2"), "quantity", True),
    (("blockwork walls", "inf", "m2"), "quantity", True),
])
def test_every_refusal_is_returned_naming_the_input(args, field, given):
    res = pb.crew_days_from_rate_row(*args)
    assert res["needs_input"] == [field], res
    assert res.get("required") == ([field] if given else None), res


@pytest.mark.parametrize("value,absent", [
    (None, True), ("", True), ("  \t", True),
    (0, False), (0.0, False), ("0", False), ("-", False), (False, False), ([], False),
])
def test_absent_is_null_or_text_with_nothing_in_it(value, absent):
    """``_absent`` named directly: zero, the "-" marker, False and an empty
    list were GIVEN (and are judged as values); only null and blank text
    were not."""
    assert pb._absent(value) is absent


@pytest.mark.parametrize("quantity", ["nan", "-inf", "1,000", "6 hundred", False, (600,), float("-inf")])
def test_a_given_quantity_that_is_no_finite_number_is_refused_and_never_raises(quantity):
    """More shapes of a quantity that was given and is no finite number:
    each is a returned refusal naming the quantity, as given."""
    res = pb.crew_days_from_rate_row("blockwork walls", quantity, "m2")
    assert res["needs_input"] == ["quantity"] and res["required"] == ["quantity"], res
    assert "not a finite number" in res["error"] and "duration_crew_days" not in res, res


# A whole number too large to be a float: Python raises on turning it into a
# float, and past 4300 digits on printing it (the a34052a grade).
_FLOAT_MAX = int(__import__("sys").float_info.max)
_PAST_FLOAT = [10 ** 400, -(10 ** 400), 2 ** 1024, 10 ** 5000, 2 ** 1024 - 1, _FLOAT_MAX + 1, -_FLOAT_MAX - 1]


def _short_id(value):
    """A test id for a number or text too long to print (pytest prints the
    value itself otherwise, and Python refuses past 4300 digits)."""
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 10 ** 20:
        return f"{'-' if value < 0 else ''}int{value.bit_length()}bits"
    if isinstance(value, str) and len(value) > 40:
        return f"text{len(value)}chars"
    return None


@pytest.mark.parametrize("huge", _PAST_FLOAT, ids=_short_id)
@pytest.mark.parametrize("where,field", [(0, "work_item"), (1, "quantity"), (2, "quantity_unit")])
def test_a_whole_number_too_large_for_a_float_is_refused_in_words_wherever_it_is_given(huge, where, field):
    """As the quantity, the work item or the unit: a returned refusal naming
    that input as given, described by its size. Nothing raises, and no
    refusal carries Python's own words or prints the number."""
    args = ["blockwork walls", 600, "m2"]
    args[where] = huge
    res = pb.crew_days_from_rate_row(*args)
    assert res["needs_input"] == [field] and res["required"] == [field], res
    assert f"a whole number of {huge.bit_length()} bits" in res["error"], res
    assert "Exceeds the limit" not in res["error"] and "float" not in res["error"], res
    assert "duration_crew_days" not in res and len(res["error"]) < 400, res


@pytest.mark.parametrize("text", ["1" + "0" * 400, "1" + "0" * 5000, "-" + "9" * 400], ids=_short_id)
def test_the_same_figure_written_as_text_is_refused_the_same_way(text):
    """One value, two spellings: the text form of a figure past a float is a
    quantity that is no finite number too, quoted cut, never whole."""
    res = pb.crew_days_from_rate_row("blockwork walls", text, "m2")
    assert res["needs_input"] == ["quantity"] and res["required"] == ["quantity"], res
    assert "not a finite number" in res["error"] and len(res["error"]) < 200, res


@pytest.mark.parametrize("value,past", [
    (2 ** 1024, True), (-(2 ** 1024), True), (10 ** 400, True),
    (2 ** 1024 - 1, True), (_FLOAT_MAX + 1, True), (-_FLOAT_MAX - 1, True),
    (_FLOAT_MAX, False), (-_FLOAT_MAX, False), (2 ** 1023, False),
    (0, False), (600, False), (True, False), (1e308, False),
    (float("inf"), False), ("1e400", False), (None, False), ([10 ** 400], False),
], ids=_short_id)
def test_past_float_is_a_whole_number_of_more_bits_than_a_float_holds(value, past):
    """``_past_float`` named directly: only a whole number, only past the
    float range; a float, text, a truth value and a list are never it."""
    assert pb._past_float(value) is past


@pytest.mark.parametrize("value,want", [
    (600, "600"), ("abc", "'abc'"), ([1, 2], "[1, 2]"), (None, "None"),
    (10 ** 400, "a whole number of 1329 bits"), (10 ** 5000, "a whole number of 16610 bits"),
    ("x" * 200, "'" + "x" * 76 + "..."), (2 ** 1024 - 1, "a whole number of 1024 bits"),
    (_FLOAT_MAX, str(_FLOAT_MAX)[:77] + "..."),
], ids=_short_id)
def test_shown_quotes_a_given_value_cut_and_never_prints_a_number_past_a_float(value, want):
    """``_shown`` named directly: the value as written when it is short, cut
    to 80 characters when it is long, described by its size when it is a
    whole number past a float."""
    assert pb._shown(value) == want
    assert len(pb._shown(value)) <= 80


_UNPRINTABLE = [[10 ** 5000], {"v": 10 ** 5000}, (1, 10 ** 5000)]


@pytest.mark.parametrize("value", _UNPRINTABLE, ids=["list", "dict", "tuple"])
@pytest.mark.parametrize("position", ["work_item", "quantity", "quantity_unit"])
def test_a_value_holding_a_number_too_large_to_print_is_refused_in_words_in_every_position(value, position):
    """A list or mapping that HOLDS a whole number past 4300 digits cannot be
    printed either: the refusal is still returned, naming the input, and
    nothing raises (the calculator, the sheet step and the front door)."""
    inputs = {"work_item": "blockwork walls", "quantity": 600, "quantity_unit": "m2", position: value}
    res = pb.crew_days_from_rate_row(inputs["work_item"], inputs["quantity"], inputs["quantity_unit"])
    assert res["needs_input"] == [position] and res["required"] == [position], res
    assert "too large to print" in res["error"] and type(value).__name__ in res["error"], res
    step = _sheet_step(1, "m2", dict(inputs))
    assert step["status"] in ("failed", "waiting_input"), step
    assert "Exceeds the limit" not in json.dumps(step, default=lambda o: type(o).__name__), step


@pytest.mark.parametrize("value,want", [
    ([10 ** 5000], "a list holding a whole number too large to print"),
    ({"v": 10 ** 5000}, "a dict holding a whole number too large to print"),
    ([10 ** 400], None),      # 401 digits: Python prints it, so it is quoted (cut)
    ([1, 2], "[1, 2]"),
], ids=["list", "dict", "printable_big", "small"])
def test_shown_names_a_container_it_cannot_print_and_still_quotes_one_it_can(value, want):
    shown = pb._shown(value)
    assert len(shown) <= 80
    assert shown == want if want is not None else shown.startswith("[1000000000") and shown.endswith("...")


@pytest.mark.parametrize("unit", [7, ["m2"], {"unit": "m2"}, True, 2.5])
def test_a_unit_that_is_not_text_is_refused_as_given_naming_the_rows_unit(unit):
    """A unit is written as text: anything else that was given is a wrong
    value, refused naming the row's own unit; it is never asked for as if
    absent and never run through the unit reader."""
    res = pb.crew_days_from_rate_row("blockwork walls", 600, unit)
    assert res["needs_input"] == ["quantity_unit"] and res["required"] == ["quantity_unit"], res
    assert "written as text" in res["error"] and "m2" in res["error"], res


@pytest.mark.parametrize("item", ["x" * 500, "not a row " * 60], ids=_short_id)
def test_a_long_work_item_that_is_no_row_is_quoted_cut(item):
    res = pb.crew_days_from_rate_row(item, 600, "m2")
    assert res["needs_input"] == ["work_item"] and res["required"] == ["work_item"], res
    assert item not in res["error"] and "is not a planner template row" in res["error"], res


@pytest.mark.parametrize("unit", [10 ** 5000, 10 ** 400, 7, ["m2"], True], ids=_short_id)
@pytest.mark.parametrize("item,quantity", [("blockwork walls", 600), ("ceiling plaster", 25)])
def test_a_unit_that_is_not_text_fails_the_sheet_step_in_words_and_never_raises(unit, item, quantity):
    """The 107cf8b grade: a unit written in a plan step as anything but text
    (a whole number past 4300 digits cannot even be printed). The step fails
    with the calculator's reason, in words; run_step does not raise, and the
    same input through check_inputs does not raise either."""
    step = _sheet_step(1, "m2", {"work_item": item, "quantity": quantity, "quantity_unit": unit})
    assert step["status"] == "failed", step
    assert "written as text" in step["error"], step
    assert "Exceeds the limit" not in step["error"] and "could not run" not in step["error"], step
    from app.lib import formula_registry
    _values, rejected = formula_registry.check_inputs(
        "crew_days_from_rate_row", {"work_item": item, "quantity": quantity, "quantity_unit": unit})
    assert rejected == [], rejected


@pytest.mark.parametrize("unit", [7, 10 ** 5000, ["m2"], True, 2.5], ids=_short_id)
@pytest.mark.parametrize("quantity", [2e12, 5e13])
def test_a_unit_that_is_not_text_is_named_even_when_the_quantity_is_past_the_range(unit, quantity):
    """The 6f645aa grade: with a unit given that is not text, a quantity past
    0..1e12 was refused at the front door as out of range, so the input that
    is wrong (the unit) was never named. A unit that was given, whatever it
    is, leaves the range to the calculator, which names the unit."""
    from app.lib import formula_registry
    inputs = {"work_item": "blockwork walls", "quantity": quantity, "quantity_unit": unit}
    _values, rejected = formula_registry.check_inputs("crew_days_from_rate_row", dict(inputs))
    assert rejected == [], rejected
    step = _sheet_step(1, "m2", dict(inputs))
    assert step["status"] == "failed", step
    assert "written as text" in step["error"] and "m2" in step["error"], step
    assert "out_of_range" not in step["error"] and "outside what" not in step["error"], step


@pytest.mark.parametrize("unit", [7, True, 2.5])
@pytest.mark.parametrize("quantity", [2e12, 5e13])
def test_the_calculator_path_names_a_unit_that_is_not_text_before_the_quantitys_range(unit, quantity):
    """The same input through ``run_calculation``: the refusal is the unit's,
    in words, and the quantity is not called out of range."""
    res = cf.run_calculation("crew_days_from_rate_row",
                             {"work_item": "blockwork walls", "quantity": quantity, "quantity_unit": unit})
    assert res["status"] == "error" and "written as text" in res["error"] and "m2" in res["error"], res
    assert "outside what" not in json.dumps(res, default=str), res


@pytest.mark.parametrize("unit", [None, "", "-", "  "], ids=["none", "empty", "dash", "spaces"])
@pytest.mark.parametrize("quantity", [2e12, 5e13])
def test_a_quantity_past_the_range_with_no_unit_at_all_is_still_refused_at_the_front_door(unit, quantity):
    """The other side: no unit given (none, blank or "-") means the figure is
    in the calculator's own unit, so the front door holds the range."""
    from app.lib import formula_registry
    inputs = {"work_item": "blockwork walls", "quantity": quantity}
    if unit is not None:
        inputs["quantity_unit"] = unit
    _values, rejected = formula_registry.check_inputs("crew_days_from_rate_row", inputs)
    assert [(r["parameter"], r["reason"]) for r in rejected] == [("quantity", "out_of_range")], rejected


@pytest.mark.parametrize("unit", ["sq ft", "m2"])
@pytest.mark.parametrize("quantity", [2e12, 5e13])
def test_a_quantity_past_the_range_with_a_text_unit_is_the_calculators_to_judge(unit, quantity):
    """Unchanged by this fix: a text unit leaves the range to the calculator."""
    from app.lib import formula_registry
    _values, rejected = formula_registry.check_inputs(
        "crew_days_from_rate_row", {"work_item": "blockwork walls", "quantity": quantity, "quantity_unit": unit})
    assert rejected == [], rejected


@pytest.mark.parametrize("quantity", [_FLOAT_MAX, -_FLOAT_MAX, 2 ** 1023], ids=_short_id)
def test_the_largest_whole_numbers_a_float_holds_are_numbers_refused_on_the_range(quantity):
    """The other side of the boundary: a whole number a float still holds is
    a finite number. It is refused for being outside the calculator's range,
    in the row's unit, not for being no number; and nothing raises."""
    res = pb.crew_days_from_rate_row("blockwork walls", quantity, "m2")
    assert res["needs_input"] == ["quantity"] and res["required"] == ["quantity"], res
    assert "outside what this calculator accepts" in res["error"] and "not a finite number" not in res["error"], res


@pytest.mark.parametrize("item,want_days", [("blockwork walls", 50.0), ("ceiling plaster", 30.0)])
def test_a_quantity_written_as_text_that_is_a_number_still_runs(item, want_days):
    """The negative of the refusals: numeric text is a number, not refused."""
    rate = pb.crew_days_from_rate_row(item, 1, "m2")["rate_per_crew_day"]
    res = pb.crew_days_from_rate_row(item, str(want_days * rate), "m2")
    assert "error" not in res, res
    assert res["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("inputs,needs", [
    ({"work_item": "blockwork walls", "quantity": None, "quantity_unit": "m2"}, "quantity of the work item"),
    ({"work_item": "ceiling plaster", "quantity": None, "quantity_unit": "sq ft"}, "quantity of the work item"),
    ({"work_item": None, "quantity": 5, "quantity_unit": "m2"},
     "planner template row (work item, as the row names it)"),
    ({"work_item": None, "quantity": 600, "quantity_unit": "sq ft"},
     "planner template row (work item, as the row names it)"),
])
def test_a_null_input_waits_on_the_sheet_as_it_is_asked_by_the_calculator(inputs, needs):
    """One meaning on every path: a null quantity or work item written in a
    plan step leaves the step waiting for that input (never ``failed``, never
    Python's own words), and the same null through run_calculation is asked."""
    step = _sheet_step(1, "m2", inputs)
    assert step["status"] == "waiting_input", step
    assert step["needs"] == [needs], step
    assert "error" not in step, step
    out = cf.run_calculation("crew_days_from_rate_row", dict(inputs))
    assert out["status"] == "needs_input", out
    asked = [k for k, v in inputs.items() if v is None]
    assert asked[0] in (out.get("missing") or out.get("needs_input") or []), out


@pytest.mark.parametrize("empty", ["", "   "])
@pytest.mark.parametrize("item", ["blockwork walls", "ceiling plaster"])
def test_a_blank_quantity_written_in_the_plan_waits_as_a_null_one_does(empty, item):
    """Blank text is no value: the step waits for the quantity, it is not
    refused as "not a number"."""
    step = _sheet_step(1, "m2", {"work_item": item, "quantity": empty, "quantity_unit": "m2"})
    assert step["status"] == "waiting_input" and step["needs"] == ["quantity of the work item"], step
    assert cf.run_calculation("crew_days_from_rate_row",
                              {"work_item": item, "quantity": empty, "quantity_unit": "m2"})["status"] == "needs_input"


@pytest.mark.parametrize("quantity", ["abc", "12 or so"])
def test_a_quantity_that_is_no_number_fails_the_step_in_words_not_pythons(quantity):
    """A given quantity that is not a number is a wrong value: the step
    fails with a reason a reader can act on, and nothing says "could not
    run" or quotes a Python exception."""
    step = _sheet_step(1, "m2", {"work_item": "blockwork walls", "quantity": quantity, "quantity_unit": "m2"})
    assert step["status"] == "failed", step
    assert "could not run" not in step["error"] and "float()" not in step["error"], step
    assert "quantity" in step["error"], step


@pytest.mark.parametrize("args", [
    ("blockwork walls", 600, "m2"), ("ceiling plaster", 2000, "sq ft"), ("blockwork walls", 0, "M2"),
])
def test_a_row_that_fits_is_not_refused(args):
    res = pb.crew_days_from_rate_row(*args)
    assert "error" not in res and "needs_input" not in res, res
    assert res["duration_crew_days"] >= 0


@pytest.mark.parametrize("item,qty,unit,status", [
    # A given value that is wrong: status error, with the question.
    ("blockwork walls", 600, "m3", "error"),
    ("demolish blockwork walls", 600, "m2", "error"),
    ("blockwork walls", "30 m3", "", "error"),
    # No unit at all ("-" is no unit, as blank is): asked for.
    ("blockwork walls", 600, "-", "needs_input"),
    ("ceiling plaster", 25, "-", "needs_input"),
])
def test_a_refusal_reaches_the_public_path_as_a_question_not_a_break(item, qty, unit, status):
    out = _run(item, qty, unit)
    assert out["status"] == status, out
    assert out.get("needs_input") is True and out.get("question"), out
    assert "raised" not in out and "failed:" not in str(out.get("error")), out


@pytest.mark.parametrize("item,written,unit,want_days,shown", [
    ("blockwork walls", "2000 sq ft", "m2", 2000 * 0.09290304 / 12, "2,000 sq ft = 185.80608 m2"),
    ("ceiling plaster", "6.5 sqft", "M2", 6.5 * 0.09290304 / 20, "6.5 sqft = 0.60386976 m2"),
    ("blockwork walls", "2000 sq ft", "-", 2000 * 0.09290304 / 12, "2,000 sq ft = 185.80608 m2"),
    # Negative: no conversion made, none reported.
    ("blockwork walls", "600 m2", "M2", 50.0, "none"),
    ("ceiling plaster", "1,000 sqm", "m2", 50.0, "none"),
])
def test_unit_conversion_states_the_conversion_the_user_input_got(item, written, unit, want_days, shown):
    out = _run(item, written, unit)
    assert out["status"] == "success", out
    res = out["result"]
    assert res["duration_crew_days"] == pytest.approx(want_days)
    assert res["unit_conversion"].startswith(shown), res
    # The envelope and the result agree: the conversion is said once, by the result.
    assert not out.get("conversions"), out


@pytest.mark.parametrize("value", [600, 25])
def test_a_no_unit_given_keeps_the_plans_quantity_unit_on_the_sheet(value):
    step = _sheet_step(value, "-", {"work_item": "blockwork walls", "quantity": "g1", "quantity_unit": "m2"})
    assert step["status"] == "done", step
    assert float(step["result"]["value"]) == pytest.approx(value / 12)


@pytest.mark.parametrize("value", [600, 25])
def test_a_no_unit_given_with_no_plan_unit_waits_for_the_unit(value):
    step = _sheet_step(value, "-", {"work_item": "blockwork walls", "quantity": "g1"})
    assert step["status"] == "waiting_input", step
    assert step["needs"] == ["unit the quantity is measured in"], step


@pytest.mark.parametrize("value", [600, 30])
def test_an_absent_unit_refusal_from_the_formula_waits_on_the_sheet(value):
    # The plan writes the "-" marker itself: the formula asks for the unit.
    step = _sheet_step(value, "m2", {"work_item": "blockwork walls", "quantity": value, "quantity_unit": "-"})
    assert step["status"] == "waiting_input", step
    assert step["needs"] == ["unit the quantity is measured in"], step


@pytest.mark.parametrize("value,unit,reason", [
    (30, "m3", "volume"), (600, "nr", "nr"),
])
def test_a_wrong_given_on_the_sheet_fails_with_the_reason(value, unit, reason):
    step = _sheet_step(value, unit, {"work_item": "blockwork walls", "quantity": "g1", "quantity_unit": "m2"})
    assert step["status"] == "failed", step
    assert reason in step["error"] and "could not run" not in step["error"], step


def _probe_fn(kind):
    from typing import List

    def probe_series(qs: List[float], qs_unit: str = "") -> dict:
        return {"total": 0.0}

    def probe_one(qs: float, qs_unit: str = "") -> dict:
        return {"total": 0.0}

    return probe_series if kind == "series" else probe_one


def _decorator(unit_from, tag):
    # formula(...) returns the registry's _register, which checks the
    # declaration against the signature before it registers anything.
    return fr.formula(owner="planning", display_name="probe", description="probe",
                      name=f"probe_unit_from_{tag}",
                      inputs={"qs": fr.Param("-", unit_from=unit_from), "qs_unit": fr.Param("-")},
                      outputs={"total": "-"})


@pytest.mark.parametrize("unit_from", ["qs_unit", "other_unit"])
def test_a_series_cannot_declare_unit_from(unit_from):
    _register = _decorator(unit_from, f"series_{unit_from}")
    with pytest.raises(ValueError, match="series input 'qs'"):
        _register(_probe_fn("series"))
    assert fr.get(f"probe_unit_from_series_{unit_from}") is None


@pytest.mark.parametrize("kind,unit_from", [("number", "qs_unit"), ("series", "")])
def test_a_single_figure_or_a_series_without_unit_from_registers(kind, unit_from):
    tag = f"{kind}_{unit_from or 'none'}"
    _register = _decorator(unit_from, tag)
    fn = _probe_fn(kind)
    try:
        assert _register(fn) is fn
        assert fr.get(f"probe_unit_from_{tag}").fn is fn
        # The same function declared again is the same formula, not a clash.
        assert _register(fn) is fn
    finally:
        fr._REGISTRY.pop(f"probe_unit_from_{tag}", None)


@pytest.mark.parametrize("kind", ["number", "series"])
def test_another_function_under_a_registered_name_is_refused(kind):
    tag = f"twice_{kind}"
    _register = _decorator("", tag)
    first = _probe_fn(kind)
    try:
        _register(first)
        with pytest.raises(ValueError, match="declared twice"):
            _register(_probe_fn(kind))
        assert fr.get(f"probe_unit_from_{tag}").fn is first
    finally:
        fr._REGISTRY.pop(f"probe_unit_from_{tag}", None)


@pytest.mark.parametrize("item,qty,unit,said,field", [
    # A value the caller GAVE and the calculator refused: the question the
    # user reads carries the calculator's own reason, not "needs the ...".
    ("acrylic emulsion ceilings", "300 linear metres", "linear metres", "linear metres", "quantity_unit"),
    ("blockwork walls", 40, "kg", "kg", "quantity_unit"),
    ("granite cladding", 30, "m2", "not a planner template row", "work_item"),
])
def test_a_refused_given_value_is_asked_again_with_the_calculators_reason(item, qty, unit, said, field):
    out = _run(item, qty, unit)
    assert out["status"] == "error", out
    assert out["missing"] == [field], out
    question = out["question"]
    assert said in question and ("does not apply" in question or "not a planner template row" in question), out
    assert "calculator needs the" not in question, out
    assert question.endswith("should I use?"), out
    assert question.count(said) == 1 and out["error"].count(said) == 1, out


@pytest.mark.parametrize("unit", ["-", "", None])
def test_an_absent_unit_is_asked_for_without_a_refusal_reason(unit):
    # Negative: nothing was given, so nothing was refused.
    out = _run("ceiling plaster", 25, unit)
    assert out["status"] == "needs_input", out
    assert "calculator needs the" in out["question"], out
    assert "does not apply" not in out["question"], out


@pytest.mark.parametrize("detail,label_word,want", [
    ("row 'x' is measured in m2; the quantity is in kg.", "unit", "Row 'x' is measured in m2; the quantity is in kg."),
    ("the quantity is not a finite number", "quantity", "The quantity is not a finite number."),
    ("", "quantity", "did not accept the quantity"),
])
def test_input_question_states_a_refused_value_by_its_reason(detail, label_word, want):
    from app.lib.source_labels import input_question

    field = "quantity_unit" if label_word == "unit" else "quantity"
    q = input_question("crew_days_from_rate_row",
                       [{"parameter": field, "value": 1, "reason": "refused", "detail": detail}])
    assert want in q and q.count(want) == 1, q
    assert label_word in q.rsplit(".", 1)[-1] and q.endswith("should I use?"), q
    # Two inputs refused for one reason: the reason is said once, both are asked.
    two = input_question("crew_days_from_rate_row",
                         [{"parameter": "quantity", "value": 1, "reason": "refused", "detail": detail},
                          {"parameter": "quantity_unit", "value": "kg", "reason": "refused", "detail": detail}])
    assert two.count(want) == 1 and "What values should I use" in two, two


@pytest.mark.parametrize("item,qty,want_days", [
    ("blockwork walls", 600, 50.0),
    ("Internal wall plaster", 1200, 60.0),
])
def test_run_calculation_reads_params_written_as_text_like_a_dict(item, qty, want_days):
    """construction_formulas.run_calculation: params that arrive as a JSON
    object string (compact or indented) are read as the same keyword arguments."""
    obj = {"work_item": item, "quantity": qty, "quantity_unit": "m2"}
    for raw in (json.dumps(obj), "  " + json.dumps(obj, indent=2)):
        out = cf.run_calculation("crew_days_from_rate_row", raw)
        assert out["status"] == "success", (raw, out)
        assert out["result"]["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("raw", [42, "no keyword arguments here", 3.5])
def test_run_calculation_refuses_params_it_cannot_read(raw):
    """construction_formulas.run_calculation: params that are neither an object
    nor readable text are refused, not run with nothing."""
    out = cf.run_calculation("crew_days_from_rate_row", raw)
    assert out == {"status": "error", "error": "params must be an object of keyword arguments."}


@pytest.mark.parametrize("raw", [None, ""])
def test_run_calculation_with_no_params_asks_for_every_input(raw):
    """construction_formulas.run_calculation: no params at all is an empty call:
    the inputs are asked for, nothing is refused as unreadable."""
    out = cf.run_calculation("crew_days_from_rate_row", raw)
    assert out["status"] == "needs_input", out
    assert {"work_item", "quantity"} <= set(out["missing"]), out



# ── the quantity's range holds in the row's unit, on every path ──────────
# The declared range (0 to 1e12) is read in the unit the quantity is
# divided in, the row's. A number in another unit is held to it only after
# it is put into that unit, whatever path it came by.

@pytest.mark.parametrize("item,written,unit,want_days", [
    # In range once converted, though the number as written is above 1e12.
    ("blockwork walls", "1.2e12 cm2", "m2", 1.2e8 / 12),
    ("ceiling plaster", 1.2e12, "mm2", 1.2e6 / 20),
    ("blockwork walls", "1.2e12 cm2", "", 1.2e8 / 12),
    ("ceiling plaster", "1.2e12 cm2", "sq ft", 1.2e8 / 20),
])
def test_a_quantity_in_range_in_the_rows_unit_runs(item, written, unit, want_days):
    out = _run(item, written, unit)
    assert out["status"] == "success", out
    assert out["result"]["duration_crew_days"] == pytest.approx(want_days)


@pytest.mark.parametrize("item,written,unit,shown", [
    # Out of range once converted, though the number as written is below 1e12.
    ("blockwork walls", "2e11 ha", "m2", "200,000,000,000 ha = 2,000,000,000,000,000 m2"),
    ("ceiling plaster", "5e11 km2", "m2", "500,000,000,000 km2 = 5e+17 m2"),
    ("blockwork walls", "2e11 ha", "", "200,000,000,000 ha = 2,000,000,000,000,000 m2"),
    ("ceiling plaster", "2e11 ha", "-", "200,000,000,000 ha = 2,000,000,000,000,000 m2"),
    # Already in the row's unit: held as it is.
    ("blockwork walls", 1.2e12, "m2", "1,200,000,000,000 m2"),
    ("ceiling plaster", "-5 m2", "m2", "-5 m2"),
])
def test_a_quantity_out_of_range_in_the_rows_unit_is_asked_again(item, written, unit, shown):
    out = _run(item, written, unit)
    assert out["status"] == "error", out
    assert out["missing"] == ["quantity"], out
    question = out["question"]
    assert shown in question and "0 to 1,000,000,000,000 m2" in question, question
    assert question.endswith("should I use?"), question
    assert "duration_crew_days" not in (out.get("result") or {})


@pytest.mark.parametrize("quantity,unit,figure", [
    (1000000000001, "m2", "1,000,000,000,001 m2"),
    (1000000000049, "m2", "1,000,000,000,049 m2"),
    (1e12 + 0.0002, "m2", "1,000,000,000,000.0002 m2"),
    # The 546a01e grade: past the bound once converted. The unit converter
    # rounds to 12 digits, which put each of these ON the bound (accepted)
    # or showed a rounded figure after "=". Each product below is the
    # written quantity times the unit table's factor, digit for digit.
    (10763910416800, "sq ft", "10,763,910,416,800 sq ft = 1,000,000,000,008.387072 m2"),
    (10763910416760, "sq ft", "10,763,910,416,760 sq ft = 1,000,000,000,004.6709504 m2"),
    (10763910416710, "sq ft", "10,763,910,416,710 sq ft = 1,000,000,000,000.0257984 m2"),
    (1195990046302, "yd2", "1,195,990,046,302 yd2 = 1,000,000,000,000.76902272 m2"),
    (100000000.0001, "ha", "100,000,000.0001 ha = 1,000,000,000,001 m2"),
    # A whole number a float cannot hold, in the row's own unit: quoted as given, not as its float (...992).
    (9007199254740993, "m2", "9,007,199,254,740,993 m2"),
    (10 ** 16 + 1, "m2", "10,000,000,000,000,001 m2"),
    # The other 546a01e verdict's quantity: 4.2 m2 past the bound once converted.
    (10763910416755, "sq ft", "10,763,910,416,755 sq ft = 1,000,000,000,004.2064352 m2"),
])
def test_a_quantity_just_past_the_bound_is_quoted_exactly_never_as_the_bound(quantity, unit, figure):
    """The e2d6e97 grade: rounded to ten digits, 1,000,000,000,001 m2 was
    refused as "1e+12 m2 ... outside (0 to 1e+12 m2)", a sentence that
    contradicts itself. The figure is quoted exactly, on the direct call,
    through run_calculation and on the sheet."""
    bound = "(0 to 1,000,000,000,000 m2)"
    res = pb.crew_days_from_rate_row("blockwork walls", quantity, unit)
    assert figure in res["error"] and bound in res["error"] and "1e+12" not in res["error"], res
    out = _run("blockwork walls", quantity, unit)
    assert out["status"] == "error" and figure in out["question"] and "1e+12" not in out["question"], out
    step = _sheet_step(1, "m2", {"work_item": "blockwork walls", "quantity": quantity, "quantity_unit": unit})
    assert step["status"] == "failed" and figure in step["error"] and "1e+12" not in step["error"], step


@pytest.mark.parametrize("value,want", [
    (600, "600"), (600.0, "600"), (12.5, "12.5"), (0.05, "0.05"), (0, "0"), (-3, "-3"),
    (1e12, "1,000,000,000,000"), (1000000000001, "1,000,000,000,001"),
    (1e12 + 0.0002, "1,000,000,000,000.0002"), (9999999999999998.0, "9,999,999,999,999,998"),
    (1e16, "1e+16"), (5e17, "5e+17"), (1e-5, "1e-05"), (0.0001, "0.0001"),
    (1.2345678901234567e20, "1.2345678901234567e+20"), (-1.234567e-7, "-1.234567e-07"),
], ids=_short_id)
def test_figure_writes_every_digit_in_plain_notation_until_it_stops_being_readable(value, want):
    assert pb._figure(value) == want


# ── the conversion into the row's unit is exact (the 546a01e grade) ─────────
# The quantity as written, times the unit table's own factor, in exact
# arithmetic: the range is decided on that product, and the working shown is
# true as written. Expected figures were worked out with Decimal alone.

_SQFT, _YD2, _HA = Decimal("0.09290304"), Decimal("0.83612736"), Decimal("10000")


@pytest.mark.parametrize("quantity,unit,factor,shown", [
    # The largest whole quantity inside the bound, in each unit: one more is refused above.
    (10763910416709, "sq ft", _SQFT, "10,763,910,416,709 sq ft = 999,999,999,999.93289536 m2"),
    (1195990046301, "yd2", _YD2, "1,195,990,046,301 yd2 = 999,999,999,999.93289536 m2"),
    (100000000, "ha", _HA, "100,000,000 ha = 1,000,000,000,000 m2"),
    # Ordinary quantities: the working adds up to the last digit.
    (12345.678901234567, "sq ft", _SQFT, "12,345.678901234567 sq ft = 1,146.95110078855102738368 m2"),
    (2000, "sq ft", _SQFT, "2,000 sq ft = 185.80608 m2"),
    (1076391041671.5, "sq ft", _SQFT, "1,076,391,041,671.5 sq ft = 100,000,000,000.04903136 m2"),
])
def test_a_converted_quantity_is_the_exact_product_and_the_working_adds_up(quantity, unit, factor, shown):
    res = pb.crew_days_from_rate_row("blockwork walls", quantity, unit)
    assert res["unit_conversion"] == shown, res
    # The sentence is true as written: left times the factor IS the right.
    left, right = (Decimal(side.split(" ")[0].replace(",", "")) for side in shown.split(" = "))
    assert left * factor == right
    # The duration is worked from that product, not from a rounding of it.
    assert res["duration_crew_days"] == float(right) / res["rate_per_crew_day"]
    out = _run("blockwork walls", quantity, unit)
    assert out["status"] == "success" and out["result"]["unit_conversion"] == shown, out
    step = _sheet_step(1, "m2", {"work_item": "blockwork walls", "quantity": quantity, "quantity_unit": unit})
    assert step["status"] == "done", step


@pytest.mark.parametrize("quantity,unit,shown", [
    # A whole number no float equals is written in full, as it was given (the 546a01e grade: it read "1e+17").
    (100000000000000001, "sq ft", "100,000,000,000,000,001 sq ft = 9,290,304,000,000,000.09290304 m2"),
    (123456789012345678901, "sq ft", "123,456,789,012,345,678,901 sq ft = 11,469,511,007,885,511,100.76675904 m2"),
    # A product past a float is written in full too (the 546a01e grade: it read "= inf m2"); nothing is raised.
    (1.7e308, "acre", "1.7e+308 acre = " + f"{687965591808 * 10 ** 300:,}" + " m2"),
    (1e308, "km2", "1e+308 km2 = " + f"{10 ** 314:,}" + " m2"),
    (2e305, "km2", "2e+305 km2 = " + f"{2 * 10 ** 311:,}" + " m2"),
    # A figure a float equals is written in that float's shortest form.
    (1e20, "sq ft", "1e+20 sq ft = 9.290304e+18 m2"),
    (5e17, "ft2", "5e+17 ft2 = 4.645152e+16 m2"),
], ids=["1e17+1", "21digits", "acre", "km2", "2e305km2", "1e20", "5e17"])
def test_a_figure_past_plain_notation_is_still_written_exactly(quantity, unit, shown):
    assert "inf" not in shown and "≈" not in shown
    res = pb.crew_days_from_rate_row("blockwork walls", quantity, unit)
    assert shown in res["error"] and "(0 to 1,000,000,000,000 m2)" in res["error"], res
    out = _run("blockwork walls", quantity, unit)
    assert out["status"] == "error" and shown in out["question"], out


@pytest.mark.parametrize("value,want", [
    (600, Fraction(600)), (-3, Fraction(-3)), (0.1, Fraction(1, 10)), (1e12 + 0.0002, Fraction(10000000000000002, 10000)),
    (10 ** 30 + 1, Fraction(10 ** 30 + 1)), (2 ** 53 + 1, Fraction(9007199254740993)),
    # Text is read as the front door reads it: whole-number text is that whole number, other text its float.
    ("9007199254740993", Fraction(9007199254740993)), (" 1000000000000000001 ", Fraction(10 ** 18 + 1)),
    ("-42", Fraction(-42)),
    (" 12.5 ", Fraction(25, 2)), ("1e3", Fraction(1000)), ("1000000000000.00001", Fraction(10 ** 12)),
    ("1e-99999", Fraction(0)),
], ids=_short_id)
def test_exact_reads_a_number_as_it_was_given(value, want):
    assert _exact(value) == want


@pytest.mark.parametrize("written,unit,shown", [
    ("9007199254740993", "m2", "9,007,199,254,740,993 m2"),
    ("1000000000000000001", "mm2", "1,000,000,000,000,000,001 mm2 = 1,000,000,000,000.000001 m2"),
    ("10000000000000001", "cm2", "10,000,000,000,000,001 cm2 = 1,000,000,000,000.0001 m2"),
])
def test_a_whole_number_written_as_text_is_the_same_figure_on_the_direct_call_and_the_front_door(written, unit,
                                                                                               shown):
    """The e7b7a0e grade: the direct call read whole-number text as a float
    (accepting 1000000000000000001 mm2 as 1e+18 mm2 = the bound, and quoting
    ...993 as ...992) while the front door kept the whole number."""
    res = pb.crew_days_from_rate_row("blockwork walls", written, unit)
    assert shown in res["error"] and "(0 to 1,000,000,000,000 m2)" in res["error"], res
    out = _run("blockwork walls", written, unit)
    assert out["status"] == "error" and shown in out["question"], out


@pytest.mark.parametrize("figure,want", [
    (Fraction(0), "0"), (Fraction(600), "600"), (Fraction(-5, 2), "-2.5"), (Fraction(1, 8), "0.125"),
    (Fraction(10 ** 12 + 1), "1,000,000,000,001"), (Fraction(100000000000000001, 100000), "1,000,000,000,000.00001"),
    (Fraction(1, 10 ** 6), "0.000001"), (Fraction(-1234567, 1000), "-1,234.567"),
    (Fraction(1, 3), None), (Fraction(22, 7), None), (Fraction(-1, 6), None),
])
def test_plain_writes_every_digit_or_says_there_is_no_finite_form(figure, want):
    assert _plain(figure) == want


@pytest.mark.parametrize("figure,want", [
    (Fraction(0), ("0", True)), (Fraction(25, 2), ("12.5", True)),
    (Fraction(10 ** 16 - 1), ("9,999,999,999,999,999", True)),         # the last figure written in full
    (Fraction(10 ** 16), ("1e+16", True)),                               # from here a float's form: equal when it is
    (Fraction(10 ** 17 + 1), ("100,000,000,000,000,001", True)),         # no float equals it: in full
    (Fraction(1, 10000), ("0.0001", True)), (Fraction(1, 100000), ("1e-05", True)),
    (Fraction(1, 3), ("0.3333333333333333", False)), (Fraction(-2, 3), ("-0.6666666666666666", False)),
    (Fraction(10) ** 400, (f"{10 ** 400:,}", True)), (-Fraction(10) ** 400 * 3, ("-" + f"{3 * 10 ** 400:,}", True)),
    # No finite decimal form AND past a float: 17 significant digits, not called equal.
    (Fraction(10 ** 400, 3), ("3.3333333333333333e+399", False)),
    (Fraction(-10 ** 400, 7), ("-1.4285714285714286e+399", False)),
], ids=["zero", "12.5", "below1e16", "1e16", "1e17+1", "1e-4", "1e-5", "third", "minus2thirds", "1e400", "-3e400",
        "1e400over3", "-1e400over7"])
def test_exact_text_says_whether_what_it_writes_is_the_figure(figure, want):
    assert _exact_text(figure) == want


@pytest.mark.parametrize("figure,outside", [
    (Fraction(10 ** 12), False), (Fraction(10 ** 12) + Fraction(1, 10 ** 9), True),
    # Below zero by less than any float can hold: its float is zero, which is inside.
    (Fraction(0), False), (Fraction(-1, 10 ** 400), True), (Fraction(1, 2), False),
    (Fraction(10) ** 400, True),
], ids=["bound", "hair_past", "zero", "hair_below", "half", "past_float"])
def test_outside_is_decided_on_the_exact_figure(figure, outside):
    assert _outside(pb._QUANTITY, figure) is outside


@pytest.mark.parametrize("quantity,given,row,in_row,shown", [
    # Into a unit that is not the table's base: divided by that unit's factor too.
    (3, "ft", "mm", Fraction(4572, 5), "3 ft = 914.4 mm"),
    (2, "ha", "km2", Fraction(1, 50), "2 ha = 0.02 km2"),
    # A quotient with no finite decimal form is written to a float's digits and not called equal.
    (1, "m", "ft", Fraction(1250, 381), "1 m ≈ 3.2808398950131235 ft"),
    (5, "m", "yd", Fraction(6250, 1143), "5 m ≈ 5.468066491688539 yd"),
])
def test_into_row_unit_gives_the_exact_figure_by_both_units_factors(quantity, given, row, in_row, shown):
    assert pb._into_row_unit(quantity, given, row) == (in_row, shown)


@pytest.mark.parametrize("figure", [Fraction(10) ** 400, -Fraction(10) ** 400], ids=["up", "down"])
def test_a_figure_past_a_float_is_outside_a_range_that_declares_no_bound(figure):
    assert _outside(fr.Param("-"), figure) is True
    assert _outside(fr.Param("-"), Fraction(5)) is False


@pytest.mark.parametrize("quantity,given,row", [(20, "degF", "degC"), (5, "man-days", "man-hours")])
def test_a_unit_that_does_not_convert_by_a_plain_factor_is_refused_not_approximated(quantity, given, row):
    with pytest.raises(ValueError, match="does not apply"):
        pb._into_row_unit(quantity, given, row)
    # The same pair the other way round is refused too; the same unit is not.
    with pytest.raises(ValueError, match="does not apply"):
        pb._into_row_unit(quantity, row, given)
    assert pb._into_row_unit(quantity, row, row) == (Fraction(quantity), "")


@pytest.mark.parametrize("item,qty,unit,ok", [
    # The bound itself is inside (hi is inclusive); just above it is not.
    ("blockwork walls", 1e12, "m2", True),
    ("ceiling plaster", 1e12 * (1 + 1e-9), "m2", False),
    ("blockwork walls", 1e16, "mm2", True),
    ("ceiling plaster", 2e11, "ha", False),
])
def test_the_calculator_checks_the_range_after_converting(item, qty, unit, ok):
    if ok:
        res = pb.crew_days_from_rate_row(item, qty, unit)
        assert "duration_crew_days" in res, res
    else:
        msg = _refused(item, qty, unit)
        assert "outside" in msg and "0 to 1,000,000,000,000 m2" in msg, msg


@pytest.mark.parametrize("value,unit,ok", [
    (1.2e12, "cm2", True),
    (2e11, "ha", False),
])
def test_the_range_is_held_in_the_rows_unit_on_the_sheet(value, unit, ok):
    step = _sheet_step(value, unit, {"work_item": "blockwork walls", "quantity": "g1",
                                     "quantity_unit": "m2"})
    if ok:
        assert step["status"] == "done", step
        assert float(step["result"]["value"]) == pytest.approx(1.2e8 / 12)
    else:
        assert step["status"] != "done", step
        assert "outside" in json.dumps(step), step


@pytest.mark.parametrize("values,refused", [
    # A unit given beside the figure: the front door does not hold the
    # range against the number in that unit; the calculator does, in its own.
    ({"quantity": 2e12, "quantity_unit": "mm2"}, False),
    ({"quantity": 2e12, "quantity_unit": "ha"}, False),
    # No unit at all: the front door still holds the range.
    ({"quantity": 2e12}, True),
    ({"quantity": 2e12, "quantity_unit": "-"}, True),
    ({"quantity": -1, "quantity_unit": " "}, True),
])
def test_the_front_door_holds_the_range_only_on_a_number_with_no_unit(values, refused):
    _out, rejected = fr.check_inputs("crew_days_from_rate_row", values)
    assert bool(rejected) is refused, rejected
    if refused:
        assert rejected[0]["reason"] == "out_of_range", rejected



@pytest.mark.parametrize("lo,hi,above_lo,number,inside", [
    (0.0, 10.0, False, 0.0, True),
    (0.0, 10.0, False, 10.0, True),
    (0.0, 10.0, False, 10.5, False),
    (0.0, 10.0, False, -1.0, False),
    (0.0, 10.0, True, 0.0, False),
    (0.0, 10.0, False, float("nan"), False),
])
def test_in_declared_range_reads_the_declared_bounds(lo, hi, above_lo, number, inside):
    assert fr.in_declared_range(fr.Param("-", lo=lo, hi=hi, above_lo=above_lo), number) is inside


@pytest.mark.parametrize("values", [{"quantity": 2e12}, {"x": "600 m2", "y": None}])
def test_check_inputs_leaves_an_unknown_formulas_values_as_given(values):
    out, rejected = fr.check_inputs("no_such_formula_here", values)
    assert out == values and rejected == []


@pytest.mark.parametrize("step_id", ["s9", "missing"])
def test_run_step_on_a_step_not_in_the_plan_fails_naming_it(step_id):
    from app.agents.driver import sheet as ws

    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {
        "givens": [{"id": "g1", "value": 600, "unit": "m2"}],
        "plan": [{"id": "s1", "entry": "formula:crew_days_from_rate_row",
                  "inputs": {"work_item": "blockwork walls", "quantity": "g1",
                             "quantity_unit": "m2"}, "output": "duration_crew_days"}]})
    assert problems == [], problems
    step = ws.run_step(s, step_id, "c1")["steps"][0]
    assert step["status"] == "failed" and step_id in step["error"], step
