"""Each small rule of the bill and drawing readers, held by its own case: with the rule taken out, a case here fails.
None of them needs the construction kit."""
from __future__ import annotations

import pytest

from app.blocks.drawing_qto import DrawingQTOBlock
from app.containers.construction import ConstructionContainer
from app.containers.construction.boq import _cashflow_figures_from_message
from app.containers.construction.documents import ConstructionDocumentsMixin
from app.lib.written_number import _call_figures, _call_rows, marks_of_the_call, point_use


@pytest.mark.parametrize("boilerplate", [frozenset(), frozenset({"PROJECT OFFICE"})])
def test_a_title_block_with_no_text_gives_no_field(boilerplate):
    got = DrawingQTOBlock()._extract_title_block([], None, boilerplate)
    assert got["drawing_number"] is None and set(got.values()) == {None}


class _Message(str):
    """A message whose own say is whether it holds one."""

    def __new__(cls, text, holds):
        made = super().__new__(cls, text)
        made.holds = holds
        return made

    def __bool__(self):
        return self.holds


@pytest.mark.parametrize("text, read", [
    ("cash flow for SAR 60M over 18 months", {"contract_value": 60_000_000.0, "duration_months": 18.0}),
    ("USD 1,250,000 over six months", {"contract_value": 1_250_000.0, "duration_months": 6.0})])
def test_a_cash_flow_message_that_is_absent_gives_no_figures(text, read):
    assert _cashflow_figures_from_message(_Message(text, True)) == read
    assert _cashflow_figures_from_message(_Message(text, False)) == {}


@pytest.mark.parametrize("given", [{}, {"measurements": []}])
async def test_quantities_with_nothing_measured_say_so(given):
    out = await ConstructionContainer().extract_quantities(given, {})
    assert out["status"] == "error" and out["error"].startswith("No measurements found")
    assert out["quantities"] == {} and out["measurements"] == []


@pytest.mark.parametrize("quantities", [{"concrete_volume_m3": 40}, {"steel_weight_kg": 900, "concrete_volume_m3": 12}])
def test_an_estimate_with_no_rates_names_both_it_needs(quantities):
    out = ConstructionContainer()._estimate_costs(quantities, {})
    assert out["status"] == "error" and out["error"].startswith("No rates supplied.")
    assert out["error"].endswith("Missing: concrete_usd_per_m3, steel_usd_per_kg")


@pytest.mark.parametrize("hint", ["contract", "schedule"])
async def test_a_text_is_of_the_type_its_sender_names(hint):
    text = "Bill of quantities. Item no 1, unit rate 40."
    read, reader = ConstructionDocumentsMixin._analyse_text_only, ConstructionContainer()
    assert (await read(reader, text, hint))["doc_type"] == hint and (await read(reader, text))["doc_type"] == "bom"


@pytest.mark.parametrize("figure, use", [("2.500,75", True), ("2,500.75", False)])
def test_figures_that_do_not_show_their_marks_take_the_calls(figure, use):
    with marks_of_the_call({"total": figure}):
        assert point_use(["900.000"], given_in_the_call=True) is use
        assert point_use(["900.000"]) is None and point_use(["12,5 m", "900.000"], given_in_the_call=True) is True


@pytest.mark.parametrize("given, found", [
    ({"rows": [{"rate": "45.5"}, {"note": "clause 14.2"}], "total": "SAR 1,250"}, [("rate", "45.5"), ("total", "SAR 1,250")]),
    ({"clause": "14.2", "span": "12 m", "monthly": ["8 %", 3]}, [("span", "12 m"), ("monthly", "8 %")])])
def test_the_figures_of_a_call_are_found_wherever_they_stand(given, found):
    assert list(_call_figures(given)) == found


@pytest.mark.parametrize("given, rows", [
    ({"boq": [{"quantity": "10", "rate": "125", "amount": "1,250"}, {"quantity": "4", "rate": "9"}]}, [("10", "125", "1,250")]),
    ({"qty": 3, "unit_price": "1.500", "total": "4.500", "parts": [{"qty": 1, "rate": 2, "line_total": 2}]}, [(3, "1.500", "4.500"), (1, 2, 2)])])
def test_the_rows_of_a_call_are_those_that_state_all_three(given, rows):
    assert list(_call_rows(given)) == rows


@pytest.mark.parametrize("text, items", [("12 Doors, 3 Fan", [(12, "Doors")]), ("5 Bay\n7 Windows", [(7, "Windows")])])
def test_a_count_is_of_something_with_a_name(text, items):
    read = ConstructionDocumentsMixin._extract_measurements_advanced(ConstructionContainer(), text, {})
    assert [(row["value"], row["item"]) for row in read if row["type"] == "count"] == items
