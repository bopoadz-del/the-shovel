"""Each path that prices something, called directly: what it says when no
location or currency was given, and what it does with the one it is given.

The benchmark block is handed in, so these run with or without the kit.
"""
from __future__ import annotations

import pytest
from fastapi import BackgroundTasks, HTTPException

import app.containers.construction.boq
import app.containers.construction.documents
import app.routers.exports as exports
from app.blocks.historical_benchmark import HistoricalBenchmarkBlock
from app.containers.construction import ConstructionContainer
from app.lib import boq_pricing
from app.lib.construction_formulas_quantities import shape_fw_calc_result

CONCRETE = {"concrete": {"quantity": 10, "unit": "m3"}}
BLOCKWORK = {"blockwork": {"quantity": 20, "unit": "m2"}}


@pytest.fixture
def container(monkeypatch):
    made = ConstructionContainer()
    monkeypatch.setattr(made, "_get_historical_benchmark_block", HistoricalBenchmarkBlock, raising=False)
    return made


def test_the_container_still_runs_these_two_modules():
    assert issubclass(ConstructionContainer, app.containers.construction.boq.ConstructionBoqMixin)
    assert issubclass(ConstructionContainer, app.containers.construction.documents.ConstructionDocumentsMixin)


@pytest.mark.parametrize("action", ["generate_cost_estimate", "estimate_costs"])
@pytest.mark.parametrize("quantities,base", [(CONCRETE, 1500.0), (BLOCKWORK, 900.0)])
async def test_an_estimate_uses_the_location_given_and_names_none_otherwise(container, action, quantities, base):
    run = getattr(container, action)
    plain = await run({"quantities": quantities}, {})
    in_data = await run({"quantities": quantities, "location": "Mexico"}, {})
    in_params = await run({"quantities": quantities}, {"location": "Tokyo"})
    assert plain["location"] is None
    assert plain["summary"]["subtotal"] == pytest.approx(base)
    assert (in_data["location"], in_params["location"]) == ("Mexico", "Tokyo")
    assert in_data["summary"]["subtotal"] == pytest.approx(base * 0.60)
    assert in_params["summary"]["subtotal"] == pytest.approx(base * 1.35)


@pytest.mark.parametrize("data", [{}, {"quantities": {}, "location": "Mexico"}])
async def test_nothing_to_price_is_an_error_not_an_empty_estimate(container, data):
    for action in ("generate_cost_estimate", "estimate_costs"):
        got = await getattr(container, action)(data, {})
        assert got["status"] == "error"
        assert got["error"].startswith("No quantities")


@pytest.mark.parametrize("volume", [10, 4])
async def test_measurements_alone_are_priced_at_the_location_given(container, volume):
    measured = {"measurements": [{"type": "volume", "value": volume}]}
    plain = await container.estimate_costs(measured, {})
    there = await container.estimate_costs({**measured, "location": "Mexico"}, {})
    assert plain["status"] == there["status"] == "success"
    assert plain["line_items"][0]["total"] == pytest.approx(volume * 150.0)
    assert there["summary"]["subtotal"] == pytest.approx(plain["summary"]["subtotal"] * 0.60)


@pytest.mark.parametrize("item,unit,base", [("concrete", "m3", 150.0), ("blockwork", "m2", 45.0)])
async def test_a_unit_cost_is_the_base_rate_until_a_location_is_given(container, item, unit, base):
    assert await container._lookup_unit_cost(item, unit) == base
    assert await container._lookup_unit_cost(item, unit, location="Mexico") == pytest.approx(base * 0.60)
    assert await container._lookup_unit_cost("moon dust", unit) is None


@pytest.mark.parametrize("item", ["concrete", "blockwork"])
async def test_a_unit_cost_with_no_rate_source_is_none(container, monkeypatch, item):
    monkeypatch.setattr(container, "_get_historical_benchmark_block", lambda: None)
    assert await container._lookup_unit_cost(item, "m3") is None


@pytest.mark.parametrize("quantities,base", [(CONCRETE, 1500.0), (BLOCKWORK, 900.0)])
async def test_a_procurement_list_is_priced_at_the_location_given(container, quantities, base):
    plain = await container.procurement_list_generator({"quantities": quantities}, {})
    there = await container.procurement_list_generator({"quantities": quantities, "location": "Mexico"}, {})
    assert plain["total_procurement_cost"] == pytest.approx(base)
    assert there["total_procurement_cost"] == pytest.approx(base * 0.60)


@pytest.mark.parametrize("rate,qty", [(200.0, 3), ("75.5", 4)])
async def test_a_procurement_list_keeps_the_rates_an_estimate_already_holds(container, rate, qty):
    lines = [{"item": "Concrete", "quantity": qty, "unit": "m3", "adjusted_rate": rate}]
    got = await container.procurement_list_generator({"line_items": lines, "location": "Mexico"}, {})
    assert got["total_procurement_cost"] == pytest.approx(float(rate) * qty)


_TWO = [(a, c) for a, c in boq_pricing.available_assets().items() if len(c) > 1]


@pytest.mark.parametrize("asset,held", _TWO)
async def test_a_card_in_two_currencies_names_both_and_prices_in_the_one_chosen(container, asset, held):
    asked = container._ask_which_currency(asset, boq_pricing)
    assert asked["missing"] == ["currency"]
    assert asked["currencies"] == held
    assert all(code in asked["error"] for code in held)
    lines = [{"description": "Blockwork to walls", "unit": "m2", "quantity": 12}]
    assert await container._price_bill_from_rate_card(lines, None, asset, None, asset, boq_pricing) == asked
    for code in held:
        priced = await container._price_bill_from_rate_card(
            lines, None, asset, code, asset, boq_pricing, asked_currency=code)
        assert f"{asset}/{code}" in priced["rate_basis"]


@pytest.mark.parametrize("location", [None, "Mexico"])
async def test_the_document_pipeline_prices_at_the_location_given(container, monkeypatch, location):
    async def read(text, hint=None):
        return {"status": "success", "doc_type": "boq", "extracted_quantities": CONCRETE}

    estimates = []
    price = container.generate_cost_estimate

    async def kept(data, params):
        estimates.append(await price(data, params))
        return estimates[-1]

    monkeypatch.setattr(container, "_analyse_text_only", read)
    monkeypatch.setattr(container, "generate_cost_estimate", kept)
    got = await container.auto_pipeline({"extracted_text": "bill text", "location": location}, {})
    assert "cost_estimate" in got["downstream_actions_run"]
    assert estimates[0]["location"] == location


@pytest.mark.parametrize("data", [{}, {"location": "Mexico"}])
async def test_the_document_pipeline_needs_a_document(container, data):
    got = await container.auto_pipeline(data, {})
    assert got == {"status": "error", "error": "Provide file_path or extracted_text"}


@pytest.mark.parametrize("name,result,unit", [
    ("mobilization_cost_estimate", {"grand_total": 5000.0}, "currency"),
    ("productivity_rate", {"value": 12.5}, "/hr"),
])
def test_a_shaped_result_carries_its_unit_and_an_unlisted_one_is_left_alone(name, result, unit):
    got = shape_fw_calc_result(name, dict(result))
    assert (got["unit"], got["value"]) == (unit, next(iter(result.values())))
    assert shape_fw_calc_result("not_a_shaped_calculator", dict(result)) == result


def _bill(monkeypatch, file_path):
    monkeypatch.setattr(exports, "_check_owner", lambda pid, uid: {"name": "P"})
    monkeypatch.setattr(exports, "_require_document_in_project", lambda pid, did: {"file_path": file_path})


async def _price(asset, currency=None):
    req = exports.PriceBoqRequest(document_id="d", asset_type=asset, currency=currency, ingest=False)
    return await exports.price_boq("p", req, BackgroundTasks(), {"user_id": "u"})


@pytest.mark.parametrize("asset,held", _TWO)
@pytest.mark.parametrize("blank", [None, ""])
async def test_the_download_asks_which_currency_too(monkeypatch, asset, held, blank):
    _bill(monkeypatch, "bill.xlsx")
    with pytest.raises(HTTPException) as caught:
        await _price(asset, blank)
    assert caught.value.status_code == 400
    assert all(code in caught.value.detail for code in held)
    assert "Name the currency" in caught.value.detail


@pytest.mark.parametrize("missing", [None, ""])
async def test_the_download_needs_a_stored_file(monkeypatch, missing):
    _bill(monkeypatch, missing)
    with pytest.raises(HTTPException) as caught:
        await _price("Villas", "SAR")
    assert (caught.value.status_code, caught.value.detail) == (404, "document not found")
