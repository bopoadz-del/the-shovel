"""A figure a tool result of the turn holds is that tool's figure.

The exit check (``citation_provenance.figure_provenance``) keeps a figure of
the answer when a tool RETURNED it in this turn: the number at the precision
the answer writes it to, in a unit of the same kind. The same reading backs
a working sheet's given. What the model wrote itself -- a call's arguments, a
sheet's givens -- is never a tool's figure, and a figure no result holds is
still removed. Every figure here is invented.
"""
import json

import pytest

from app.agents import citation_provenance as cp
from app.agents.driver import sheet as ws


def _turn(*calls, ask="What is it?"):
    msgs = [{"role": "user", "content": ask}]
    for i, (name, args, result) in enumerate(calls):
        cid = f"c{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "name": name,
                     "content": result if isinstance(result, str) else json.dumps(result)})
    return msgs


def _checked(answer, msgs):
    return cp.figure_provenance(answer, None, msgs, enforce=True, tool_passages=True)


def _evaluated(result, unit, **values):
    return ("advisor_lookup", {"rule": "r", "values": values},
            {"ok": True, "result": {"evaluation": {"result": result, "unit": unit}, "asked": values}})


def _stating(values):
    """The user's words that give each of ``values`` to the platform."""
    return "Work it out with " + " and ".join(f"{k} = {v}" for k, v in values.items()) + "."


# -- the number, at the precision written --------------------------------------

@pytest.mark.parametrize("held,written,decimals,same", [
    (41.8779, 41.88, 2, True),
    (41.8779, 41.9, 1, True),
    (41.7, 41.8, 1, False),
    (7250418.0000002, 7250418.0, 0, True),
    (7250425.0, 7250418.0, 0, False),
    (0.5, 0.5, 12, True),
    (0.5000001, 0.5, 12, False),
])
def test_a_held_number_is_the_written_one_only_at_the_precision_written(held, written, decimals, same):
    assert cp._same_figure(held, written, decimals) is same


@pytest.mark.parametrize("token,decimals", [("1,250.50", 2), ("40", 0), ("0.125", 3), ("7,250,418", 0)])
def test_the_decimals_a_figure_is_written_with(token, decimals):
    assert cp._written_decimals(token) == decimals


# -- what a result holds -------------------------------------------------------

@pytest.mark.parametrize("payload,held", [
    ({"result": 41.5, "unit": "minute"}, [(41.5, "minute")]),
    ({"count": 3, "sum": 4200.0, "unit": None}, [(3.0, ""), (4200.0, "")]),
    ({"rows": [{"value": 12.0, "unit": "m"}, {"value": 8.0}]}, [(12.0, "m"), (8.0, "")]),
    ([{"note": "a wall 12 m long", "flag": True}], [(12.0, "m")]),
    ({"bad": float("nan"), "ok": 2.5}, [(2.5, "")]),
    ({"beyond a float": 10 ** 400, "ok": 2.5}, [(2.5, "")]),
    ("total 77.25 kg", [(77.25, "kg")]),
    (None, []),
])
def test_every_quantity_a_result_holds_with_the_unit_named_beside_it(payload, held):
    out = []
    cp._json_quantities(payload, out)
    assert out == held


@pytest.mark.parametrize("given,returned", [(41.5, 77.25), (6.0, 903.125)])
def test_a_tool_holds_what_it_returned_never_what_it_was_given(given, returned):
    ev = cp.build_evidence(None, _turn(_evaluated(returned, "minute", x=given), ask=_stating({"x": given})),
                           tool_passages=True)
    numbers = [n for n, _u in cp.tool_quantities(ev)]
    assert returned in numbers and given not in numbers


@pytest.mark.parametrize("given,returned", [(41.5, 77.25), (6.0, 903.125)])
def test_a_tool_of_no_declared_kind_worked_on_numbers_nobody_gave_holds_nothing(given, returned):
    """The call's own number came from the model: the result may rest on it."""
    ev = cp.build_evidence(None, _turn(_evaluated(returned, "minute", x=given)), tool_passages=True)
    assert cp.tool_quantities(ev) == []
    earlier = ("lookup", {"q": "x"}, f"the rate is {given}")
    ev = cp.build_evidence(None, _turn(earlier, _evaluated(returned, "minute", x=given)), tool_passages=True)
    assert returned in [n for n, _u in cp.tool_quantities(ev)]


@pytest.mark.parametrize("returned", [77.25, 903.125])
def test_a_result_that_did_not_return_holds_nothing(returned):
    failed = ("lookup", {"q": "x"}, {"ok": False, "result": {"error": f"the total is {returned}", "sum": returned}})
    assert cp.tool_quantities(cp.build_evidence(None, _turn(failed), tool_passages=True)) == []


@pytest.mark.parametrize("returned", [77.25, 903.125])
def test_the_models_own_notes_hold_nothing(returned):
    note = ("read_memory", {"key": "k"}, {"ok": True, "result": {"note": f"the total is {returned}", "sum": returned}})
    assert cp.tool_quantities(cp.build_evidence(None, _turn(note), tool_passages=True)) == []


def _declared_computed(monkeypatch, stated):
    """A tool declared ``computed`` whose statement states ``stated``, each
    figure with a row behind it."""
    from app.agents.core import tool_registry

    spec = tool_registry.ResultSpec(
        name="a_declared_tool", owner="test", display_name="A declared tool", kind="computed",
        statement=lambda _result: [tool_registry.Statement(figure=f, what="total", source="s", rows=("r1",),
                                                          basis="sum") for f in stated])
    real = tool_registry.result_spec
    monkeypatch.setattr(tool_registry, "result_spec", lambda n: spec if n == spec.name else real(n))
    return spec.name


@pytest.mark.parametrize("stated,beside", [(4200.0, 77.25), (903.125, 12.0)])
def test_a_computed_tool_holds_what_it_states_and_nothing_else_of_its_result(monkeypatch, stated, beside):
    name = _declared_computed(monkeypatch, [stated])
    msgs = _turn((name, {"q": "x"}, {"ok": True, "result": {"sum": stated, "unit": "m", "beside": beside}}))
    ev = cp.build_evidence(None, msgs, tool_passages=True)
    assert cp._stated_numbers(ev) == [stated]
    assert cp.tool_quantities(ev) == [(stated, "m")]
    assert cp.given_check(msgs)(stated, "m") == "tool" and cp.given_check(msgs)(beside, "") == ""


@pytest.mark.parametrize("text,held", [("the total is 77.25 kg", (77.25, "kg")), ("rate 903.125", (903.125, ""))])
def test_a_result_that_is_plain_text_is_read_as_text(text, held):
    ev = cp.build_evidence(None, _turn(("lookup", {"q": "x"}, text)), tool_passages=True)
    assert held in cp.tool_quantities(ev)


@pytest.mark.parametrize("value,unit", [(4200.0, "m"), (77.25, "kg")])
def test_a_sheet_handed_back_is_not_a_tools_figure(value, unit):
    """Its givens are what the model wrote."""
    sheet, problems = ws.apply_update(ws.new_sheet("@t", "q"), {
        "givens": [{"id": "g1", "what": "a figure", "value": value, "unit": unit, "source": "somewhere"}]})
    assert not problems
    ev = cp.build_evidence(None, _turn(("sheet_update", {}, {"ok": True, "sheet": sheet})), tool_passages=True)
    assert cp.tool_quantities(ev) == []
    assert cp.tool_quantities(cp.build_evidence(None, [{"role": "user", "content": f"{value} {unit}"}])) == []


# -- the quantity: number and unit ---------------------------------------------

@pytest.mark.parametrize("number,unit,decimals,held,backed", [
    (30.0, "min", 0, (0.5, "h"), True),            # the same quantity at another scale
    (41.88, "%", 2, (0.418779, ""), True),         # a share: a pure number at the percent's scale
    (41.88, "%", 2, (41.8779, ""), True),          # a bare number: the unit is a reading of it
    (41.88, "kg", 2, (41.8779, ""), True),
    (41.88, "kg", 2, (41.8779, "minute"), False),  # another kind of unit: another quantity
    (41.88, "kg", 2, (0.418779, ""), False),       # only a unit of a pure number rescales it
    (41.95, "kg", 2, (41.8779, "kg"), False),      # near, not the figure
    (-5.0, "m", 0, (5.0, "m"), False),             # the other sign
    (5.0, "m", 0, (5.0, None), False),             # a digit inside a written unit
    (5.0, "", 0, (5.0, "m"), True),                # no unit written: the number alone
    (5.0, "widgets", 0, (5.0, "m"), True),         # a unit nobody can compare: the number alone
    (12050.0, "SAR", 0, (12050.0, "SAR"), True),
    (12050.0, "USD", 0, (12050.0, "SAR"), False),  # another currency: no rate between two, another quantity
    (40.0, "USD/m2", 0, (40.0, "SAR/m2"), False),
    (40.0, "SAR/m2", 0, (40.0, "SAR/m2"), True),
    (12050.0, "SAR", 0, (12050.0, "currency"), True),  # an amount in whichever currency
])
def test_a_tool_holds_the_quantity_only_in_a_unit_of_its_kind(number, unit, decimals, held, backed):
    assert cp.held_by_a_tool(number, unit, decimals, [held]) is backed


@pytest.mark.parametrize("answer,unit_kind", [
    ("It took 40 days in all.", "time"), ("It cost SAR 1,200 in all.", "currency"),
    ("It is 12.5% of it.", cp._unit_kind("%")[0]), ("It is 3 m long.", "length"),
])
def test_a_mentions_unit_is_read_as_the_converter_reads_it(answer, unit_kind):
    (m, _value), = cp._figure_mentions(answer)
    assert cp._unit_kind(cp._mention_unit(answer, m))[0] == unit_kind


@pytest.mark.parametrize("answer,unit", [
    ("The area is 2,680 m*m.", ""),             # the pattern stops at "m": not a length
    ("The strip is 12 m-wide here.", ""),
    ("The density is 40 kg/m3 here.", "kg/m3"),  # the whole word, where the converter reads it
    ("The run is 3 m.", "m"), ("The run is 3 m, as drawn.", "m"),
])
def test_a_unit_the_pattern_reads_only_the_head_of_is_read_whole_or_not_at_all(answer, unit):
    (m, _value), = cp._figure_mentions(answer)
    assert cp._mention_unit(answer, m) == unit


# -- the exit check ------------------------------------------------------------

@pytest.mark.parametrize("result,unit,written", [(41.877912, "minute", "41.88 min"), (903.1254, "kg", "903.13 kg")])
def test_a_figure_a_tool_returned_is_kept_and_credited_to_a_tool(result, unit, written):
    out, trail = _checked(f"The figure is {written} for this item.",
                          _turn(_evaluated(result, unit, x=6.0), ask=_stating({"x": 6.0})))
    assert written in out
    assert [e for e in trail if e["figure"] == written and e.get("tool_result")]


@pytest.mark.parametrize("result,unit,written", [
    (41.877912, "minute", "41.95 min"),   # in no result
    (41.877912, "minute", "41.88 kg"),    # the same digits, another kind of quantity
    (641.877912, "minute", "41.88 min"),  # its digits inside a longer run
])
def test_a_figure_no_tool_result_holds_has_no_source(result, unit, written):
    out, trail = _checked(f"The figure is {written} for this item.",
                          _turn(_evaluated(result, unit, x=6.0), ask=_stating({"x": 6.0})))
    assert written in out and [e["source"] for e in trail] == [None]


@pytest.mark.parametrize("ratio,written", [(0.1278350515, "12.78%"), (0.4188, "41.88%")])
def test_a_share_a_calculator_returned_as_a_ratio_is_kept_written_in_percent(ratio, written):
    text = f"Result: result {ratio}; result unit -; method a / b."
    out, _trail = _checked(f"The share is {written} of the whole.", _turn(("ratio_tool", {"a": "x"}, text)))
    assert written in out


def _sheet_turn(given, unit, total_from_tool):
    """A turn whose sheet multiplies a given by a share the user stated."""
    calls = []
    if total_from_tool is not None:
        calls.append(("table_total", {"column": "amount"}, {"ok": True, "result": {"count": 3, "sum": total_from_tool, "unit": None}}))
    msgs = _turn(*calls, ask="At 25 % done, what is the value?")
    sheet, problems = ws.apply_update(ws.new_sheet("@t", "q"), {
        "givens": [{"id": "g1", "what": "the total", "value": given, "unit": unit, "source": "the table"},
                   {"id": "g2", "what": "share done", "value": 25, "unit": "%", "source": "user"}],
        "plan": [{"id": "s1", "entry": "formula:arithmetic_step", "output": "result",
                  "inputs": {"a": "g1", "b": "g2", "operator": "multiply"}}]})
    assert not problems
    sheet = ws.run_step(ws.mark_given(sheet, cp.given_check(msgs)), "s1", "c9")
    step = next(s for s in sheet["steps"] if s["id"] == "s1")
    assert step["status"] == "done", step
    return msgs + _turn(("run_step", {"step": "s1"}, {"ok": True, "step": step, "sheet": sheet}))[1:], sheet


@pytest.mark.parametrize("total,written", [(7250400.0, "SAR 1,812,600"), (48200.0, "SAR 12,050.00")])
def test_a_step_on_a_given_a_tool_returned_keeps_its_result(total, written):
    msgs, sheet = _sheet_turn(total, "SAR", total)
    assert next(g for g in sheet["givens"] if g["id"] == "g1").get("checked") == "tool"
    out, _trail = _checked(f"The value is {written} at that share.", msgs)
    assert written in out


@pytest.mark.parametrize("total,written", [(7250400.0, "SAR 1,812,600"), (48200.0, "SAR 12,050.00")])
def test_a_step_on_a_given_nobody_gave_still_loses_its_credit(total, written):
    """The given is the model's own number: no tool returned it."""
    msgs, sheet = _sheet_turn(total, "SAR", None)
    assert not next(g for g in sheet["givens"] if g["id"] == "g1").get("checked")
    out, trail = _checked(f"The value is {written} at that share.", msgs)
    assert written in out and [e["source"] for e in trail] == [None]


@pytest.mark.parametrize("total,written", [
    (7250400.0, "SAR 1,812,607"),      # near the step's result, not it
    (7250400.0, "1,812,600 kg"),       # the result's digits in another kind of unit
    (7250400.0, "SAR 812,600"),        # its digits inside a longer run
    (7250400.0, "USD 1,812,600"),      # the result's digits in another currency
    (48200.0, "SAR 12,050.07"),
])
def test_a_steps_result_is_one_quantity_at_the_precision_written(total, written):
    msgs, _sheet = _sheet_turn(total, "SAR", total)
    out, trail = _checked(f"The value is {written} at that share.", msgs)
    assert written in out and [e["source"] for e in trail] == [None]


@pytest.mark.parametrize("number,unit,who", [(4200.0, "m", "tool"), (4200.0, "", "tool"), (4200.0, "kg", ""), (6.0, "", "")])
def test_the_given_check_names_a_tool_for_a_quantity_a_tool_returned(number, unit, who):
    msgs = _turn(("list_things", {}, {"ok": True, "result": {"sum": 4200.0, "unit": "m"}}),
                 ("table_total", {"top": 6}, {"ok": True, "result": {"sum": 77.0, "top": 6}}))
    assert cp.given_check(msgs)(number, unit) == who


@pytest.mark.parametrize("depth", [7.25, 13.5])
def test_a_given_a_search_read_in_a_passage_is_the_passages_not_a_tools(depth):
    msgs = _turn(("search_project_documents", {"query": "cap depth"}, {"ok": True, "result": {"results": [
        {"text": f"The cap depth is {depth} m.", "doc_name": "drawing.pdf", "page": 4}]}}))
    assert cp.given_check(msgs)(depth, "m") == "passage"


def _amount_read(amount, code):
    return _turn(("list_things", {}, {"ok": True, "result": {"sum": amount, "unit": code}}))


@pytest.mark.parametrize("amount,held,written,kept", [
    (12050.0, "SAR", "SAR 12,050", True), (12050.0, "SAR", "USD 12,050", False),
    (903.5, "EUR", "EUR 903.50", True), (903.5, "EUR", "GBP 903.50", False),
])
def test_an_amount_a_tool_read_in_one_currency_is_not_the_answers_in_another(amount, held, written, kept):
    out, trail = _checked(f"The amount is {written} for this item.", _amount_read(amount, held))
    assert written in out
    assert bool([e for e in trail if e["figure"] == written and e.get("tool_result")]) is kept


@pytest.mark.parametrize("amount,held,given,who", [
    (12050.0, "SAR", "SAR", "tool"), (12050.0, "SAR", "USD", ""), (903.5, "EUR", "GBP", ""), (903.5, "EUR", "", "tool"),
])
def test_a_given_in_another_currency_than_the_tool_read_is_nobodys(amount, held, given, who):
    assert cp.given_check(_amount_read(amount, held))(amount, given) == who


@pytest.mark.parametrize("unit,named", [
    ("SAR", {"SAR"}), ("SAR/m2", {"SAR"}), ("USD per day", {"USD"}), ("currency", set()), ("currency/t", set()),
    ("m2", set()), ("", set()), ("widgets", set()),
])
def test_the_currencies_a_written_unit_names(unit, named):
    assert cp._currencies(unit) == named
