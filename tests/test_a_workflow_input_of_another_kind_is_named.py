"""A workflow input given in another kind than the workflow reads it in is the
workflow's own refusal, naming the input: never a raw program error.

Shown on the real model (27 Dec 2026): the payment certificate was given the
measured items as a list where it reads one total, and the variation order was
given the contract value as text with its currency. Both crashed, and the turn
spent a round and a model call reading the crash. One reader per kind
(``helpers.as_number``, ``as_table``, ``as_text``, ``as_paths``) and one place
that turns its refusal into the workflow's answer (the container's ``route``)
close the kind of fault, for every workflow the model is offered."""
from __future__ import annotations

import pytest

from app.containers.construction import ConstructionContainer
from app.containers.construction import helpers
from app.containers.construction.helpers import (
    InputOfAnotherKind, another_kind, as_number, as_paths, as_table, as_text,
)
from tests import _net_guard
from tests.conftest import requires_construction_kit

RAW = ("argument must be", "not supported between", "unsupported operand", "has no attribute",
       "object is not", "could not convert", "invalid literal", "indices must be", "unhashable",
       "path should be", "should be a str")


# -- the readers ---------------------------------------------------------------------

@pytest.mark.parametrize("given, number", [
    (4037050, 4037050.0), (0, 0.0), (12.5, 12.5), ("10", 10.0), (" 7.25 ", 7.25), ("1e3", 1000.0),
    ("SAR 1,754,504,456.25", 1754504456.25), ("10%", 10.0), ("-840,000", -840000.0),
    ("1.754.504,25 EUR", 1754504.25),
])
def test_a_figure_is_read_as_its_number(given, number):
    assert as_number(given, "contract_value") == number


@pytest.mark.parametrize("given", [None, ""])
def test_a_number_not_given_is_none_so_the_next_source_is_read(given):
    assert as_number(given, "contract_value") is None
    assert (as_number(given, "contract_value") or 0.0) == 0.0


@pytest.mark.parametrize("given, kind", [
    (["x", 1], "a list"), ((1, 2), "a list"), ({"a": 1}, "a table"), (True, "yes or no"),
    ("about ten", "the text 'about ten'"), ("5 to 6", "the text '5 to 6'"),
    ("2025-11-30", "the text '2025-11-30'"),
])
def test_what_is_not_one_number_is_refused_by_the_inputs_name(given, kind):
    with pytest.raises(InputOfAnotherKind) as refused:
        as_number(given, "measured_works")
    assert refused.value.name == "measured_works"
    assert str(refused.value) == f"measured_works: one number is needed, and {kind} was given"


@pytest.mark.parametrize("reader, good, read", [
    (as_table, {"concrete": 12}, {"concrete": 12}), (as_table, None, {}),
    (as_text, "week", "week"), (as_text, 7, "7"), (as_text, None, ""),
    (as_paths, "a.jpg", ["a.jpg"]), (as_paths, ["a.jpg", "b.jpg"], ["a.jpg", "b.jpg"]), (as_paths, None, []),
])
def test_a_table_a_text_and_paths_are_read_as_given(reader, good, read):
    assert reader(good, "an_input") == read


@pytest.mark.parametrize("reader, bad, needed", [
    (as_table, ["x", 1], "a table of names and values"), (as_table, "words", "a table of names and values"),
    (as_table, 5, "a table of names and values"),
    (as_text, ["x"], "one piece of text"), (as_text, {"a": 1}, "one piece of text"), (as_text, True, "one piece of text"),
    (as_paths, ["a.jpg", 1], "a file path, or a list of file paths"),
    (as_paths, {"a": 1}, "a file path, or a list of file paths"), (as_paths, 3, "a file path, or a list of file paths"),
])
def test_another_kind_is_refused_and_says_what_is_needed(reader, bad, needed):
    with pytest.raises(InputOfAnotherKind) as refused:
        reader(bad, "an_input")
    assert refused.value.name == "an_input" and refused.value.needed == needed
    assert str(refused.value).startswith(f"an_input: {needed} is needed, and ")


@pytest.mark.parametrize("got, said", [(3, "the number 3"), (2.5, "the number 2.5"), ("x" * 80, "the text '" + "x" * 60 + "'")])
def test_the_refusal_says_what_was_given(got, said):
    refusal = another_kind("an_input", "a table of names and values", got)
    assert isinstance(refusal, InputOfAnotherKind) and isinstance(refusal, ValueError)
    assert (refusal.name, refusal.needed) == ("an_input", "a table of names and values")
    assert str(refusal) == f"an_input: a table of names and values is needed, and {said} was given"


# -- the two calls shown on the real model ---------------------------------------------

_ITEMS = [{"description": "culvert item B, 110 m at 7,100", "quantity": 110, "unit": "m", "rate": 7100, "amount": 781000},
          {"description": "culvert item G, 45 m at 14,490", "quantity": 45, "unit": "m", "rate": 14490, "amount": 652050}]


@requires_construction_kit
@pytest.mark.parametrize("measured", [_ITEMS, _ITEMS[:1], {"items": _ITEMS}])
async def test_the_certificate_given_items_where_it_reads_one_total_names_the_input(measured):
    out = await ConstructionContainer().route("payment_certificate", {"message": ""}, {
        "gross_valuation": 4037050, "previous_certified": 2343600, "retention_percent": 10,
        "materials_on_site": 0, "payment_period": "November 2025", "measured_works": measured})
    assert out["status"] == "error" and out["input"] == "measured_works"
    assert out["error"].startswith("measured_works: one number is needed, and ")
    assert not any(raw in out["error"] for raw in RAW)


@requires_construction_kit
@pytest.mark.parametrize("measured, gross", [(1433050, 4037050), ("SAR 1,433,050.00", 4037050)])
async def test_the_certificate_given_the_total_runs_as_before(measured, gross):
    out = await ConstructionContainer().route("payment_certificate", {"message": ""}, {
        "gross_valuation": gross, "previous_certified": 2343600, "retention_percent": 10,
        "materials_on_site": 0, "payment_period": "November 2025", "measured_works": measured})
    assert out.get("status") != "error", out.get("error")
    assert "InputOfAnotherKind" not in str(out) and "input" not in out


_VARIATION = {"description": "Omit 120 m of one culvert and build 120 m of another, per the Engineer's instruction.",
              "variation_data": {"lines": [
                  {"kind": "OMIT", "description": "culvert A", "quantity": 120, "unit": "m", "rate": 7000, "amount": -840000},
                  {"kind": "ADD", "description": "culvert D", "quantity": 120, "unit": "m", "rate": 9480, "amount": 1137600}]}}


@requires_construction_kit
@pytest.mark.parametrize("contract_value", ["SAR 1,754,504,456.25", 1754504456.25, "1754504456.25"])
async def test_the_variation_given_the_contract_value_as_text_runs_on_its_figure(contract_value):
    out = await ConstructionContainer().route(
        "variation_order_manager", {"message": ""}, {**_VARIATION, "contract_value": contract_value})
    assert out["status"] == "success" and out["net"] == 297600.0
    same = await ConstructionContainer().route(
        "variation_order_manager", {"message": ""}, {**_VARIATION, "contract_value": 1754504456.25})
    assert out["cumulative_impact"] == same["cumulative_impact"]


@requires_construction_kit
@pytest.mark.parametrize("contract_value", [["x", 1], "about two billion"])
async def test_the_variation_given_a_contract_value_that_is_no_number_names_it(contract_value):
    out = await ConstructionContainer().route(
        "variation_order_manager", {"message": ""}, {**_VARIATION, "contract_value": contract_value})
    assert out["status"] == "error" and out["input"] == "contract_value"
    assert out["error"].startswith("contract_value: one number is needed, and ")


# -- the mechanism: every workflow the model is offered, every declared input ----------

def _offered():
    from app.agents.driver import routes

    try:
        held = ConstructionContainer().get_actions()
    except Exception:  # noqa: BLE001 -- without the kit no workflow is held: nothing to try
        return []
    return [a for a in routes.catalogue() if a in held and routes.card_inputs(a)]


_KINDS = {"a list": ["x", 1], "a table": {"a": 1}, "money text": "SAR 1,754,504,456.25", "words": "about ten"}


@requires_construction_kit
@pytest.mark.parametrize("action", _offered() or ["none offered"])
async def test_no_declared_input_of_another_kind_brings_a_raw_error(action):
    from app.agents.driver import routes

    if action == "none offered":
        pytest.skip("the construction kit holds no workflow in this profile")
    container, tried = ConstructionContainer(), 0
    for key in routes.card_inputs(action):
        for label, bad in _KINDS.items():
            out = await container.route(action, {"message": ""}, {key: bad})
            tried += 1
            assert isinstance(out, dict), (action, key, label)
            error = str(out.get("error") or "")
            assert not any(raw in error for raw in RAW), (action, key, label, error[:160])
            if out.get("input"):
                assert out["status"] == "error" and error.startswith(f"{out['input']}: ")
    assert tried >= len(_KINDS)
    # A workflow that words its deliverable with the model reaches for it once
    # its inputs are read; that call is refused here and is not what is tested.
    _net_guard.pop_attempts()


@requires_construction_kit
@pytest.mark.parametrize("action, key, bad, needed", [
    ("as_built_deviation_report", "tolerance_mm", ["x", 1], "one number"),
    ("resource_histogram", "period_unit", {"a": 1}, "one piece of text"),
    ("tender_bid_analysis", "weights", ["x", 1], "a table of names and values"),
    ("safety_compliance_audit", "photos", ["a.jpg", 1], "a file path, or a list of file paths"),
])
async def test_the_refusal_comes_from_the_one_place_and_names_the_input(action, key, bad, needed):
    out = await ConstructionContainer().route(action, {"message": ""}, {key: bad})
    assert out == {"status": "error", "action": action, "input": key,
                   "error": str(helpers.another_kind(key, needed, bad))}
