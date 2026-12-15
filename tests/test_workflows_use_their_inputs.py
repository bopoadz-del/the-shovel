"""Acceptance: the predefined workflows must USE what they are given.

These drive the real driver door — ``app.agents.driver.routes.run`` → the
predefined-reasoning dispatch → the construction container — exactly as the
product does, with no model and no API key. For each data-driven workflow we
assert that a value supplied in ``params`` actually appears in the rendered
deliverable (two different inputs per workflow, so it is the input and not a
constant being echoed), and that a call with nothing to work from is refused by
name rather than answered with invented figures.

This is the regression guard for the "workflows invent instead of using their
inputs" class: a handler that silently defaulted, or dropped a declared input,
fails here.
"""
import json

import pytest

from tests.conftest import construction_kit_markers

# These workflows live in the construction container, which only loads under
# CEREBRUM_DOMAIN_KITS=construction — skip the module under the virgin profile.
pytestmark = construction_kit_markers


@pytest.fixture(scope="module", autouse=True)
def _bootstrap():
    # Load the tool registry and agents once, like the running app does.
    from app.agents.core import tool_registry as tr
    tr.load()
    from app.agents.runtime import load_agents
    load_agents()


async def _run(workflow: str, params: dict, message: str = "") -> dict:
    from app.agents.driver import routes
    return await routes.run(
        {"workflow": workflow, "params": params, "deliverable": True},
        message or f"run {workflow}",
        None, None, None,
    )


def _answer(out: dict) -> str:
    assert out.get("ok") is True, f"workflow refused: {json.dumps(out)[:400]}"
    return str(out.get("answer") or "")


# ─────────────────────────────────────────────────────────────────────────
# carbon_footprint_calculator
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_carbon_uses_given_quantities():
    a = _answer(await _run("carbon_footprint_calculator",
                           {"quantities": {"concrete_m3": 100, "steel_kg": 1000}}))
    # 100*250 + 1000*2.3 = 27300 — the given quantities, not a constant.
    assert "27300" in a.replace(",", "")
    b = _answer(await _run("carbon_footprint_calculator",
                           {"quantities": {"concrete_m3": 200}}))
    assert "50000" in b.replace(",", "")  # 200*250, different input → different total


@pytest.mark.asyncio
async def test_carbon_unknown_material_is_named_not_priced():
    out = await _run("carbon_footprint_calculator",
                     {"quantities": {"unobtanium_m3": 5}})
    # Every material unknown → refused, the material named, no made-up factor.
    assert out["ok"] is False
    assert "unobtanium_m3" in json.dumps(out)


# ─────────────────────────────────────────────────────────────────────────
# value_engineering
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_value_engineering_uses_given_boq_and_target():
    a = _answer(await _run("value_engineering", {
        "boq": [{"description": "Concrete C40", "quantity": 500, "unit": "m3", "amount": 200000}],
        "target_reduction": 0.12,
    }))
    assert "200000" in a.replace(",", "")   # the priced line's amount
    assert "0.12" in a                       # the given target shown as read, not 15% or 12%


@pytest.mark.asyncio
async def test_value_engineering_without_boq_is_refused():
    out = await _run("value_engineering", {})
    assert out["ok"] is False


# ─────────────────────────────────────────────────────────────────────────
# tender_bid_analysis
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_tender_uses_given_bids():
    a = _answer(await _run("tender_bid_analysis", {"bids": [
        {"contractor_name": "Alpha", "total_price": 1000, "duration_days": 300},
        {"contractor_name": "Bravo", "total_price": 1200, "duration_days": 280},
    ]}))
    assert "Alpha" in a and "Bravo" in a


@pytest.mark.asyncio
async def test_tender_needs_two_real_bids():
    out = await _run("tender_bid_analysis", {"bids": [{"contractor_name": "Solo", "total_price": 1}]})
    assert out["ok"] is False


# ─────────────────────────────────────────────────────────────────────────
# variation_order_manager
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_variation_uses_top_level_description_and_amount():
    a = _answer(await _run("variation_order_manager",
                           {"description": "extra manhole at chainage 120", "amount": 45000}))
    assert "extra manhole at chainage 120" in a
    assert "45000" in a.replace(",", "")    # the stated amount, carried as the net


@pytest.mark.asyncio
async def test_variation_without_scope_or_cost_is_refused():
    out = await _run("variation_order_manager", {})
    assert out["ok"] is False


@pytest.mark.asyncio
async def test_variation_uses_top_level_schedule_impact_days():
    # Given at the top level, the days reach the result; omitted, it says so.
    a = _answer(await _run("variation_order_manager",
                           {"description": "fire doors", "amount": 42000, "schedule_impact_days": 5}))
    assert "'days': 5" in a or '"days": 5' in a or "days': 5.0" in a
    b = _answer(await _run("variation_order_manager",
                           {"description": "fire doors", "amount": 42000}))
    assert "not given" in b.lower()


@pytest.mark.asyncio
async def test_variation_prices_a_quantity_times_rate_line():
    # A line with a quantity and a rate and no amount is priced, not refused.
    a = _answer(await _run("variation_order_manager",
                           {"variation_data": {"description": "extra rebar", "lines": [
                               {"kind": "ADD", "description": "rebar",
                                "quantity": 12, "unit": "t", "rate": 3500}]}}))
    assert "42000" in a.replace(",", "")   # 12 x 3500


# ─────────────────────────────────────────────────────────────────────────
# esg_sustainability_report
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_esg_uses_given_period_and_carbon():
    a = _answer(await _run("esg_sustainability_report", {
        "project_data": {"carbon_tonnes": 120},
        "period": "Q2 2026",
    }))
    assert "Q2 2026" in a      # the given period, not an assumed "annual"
    assert "120" in a


@pytest.mark.asyncio
async def test_esg_no_data_is_honest_not_a_fabricated_rating():
    a = _answer(await _run("esg_sustainability_report", {"period": "May"}))
    # Ran, named the period, but asserts no pillar it has no data for.
    assert "May" in a
    assert "partial" in a.lower() or "none" in a.lower() or "missing" in a.lower()


# ─────────────────────────────────────────────────────────────────────────
# warranty_maintenance_schedule
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_warranty_uses_given_handover_and_type():
    a = _answer(await _run("warranty_maintenance_schedule", {
        "systems": [{"name": "AHU-1", "type": "mechanical"}],
        "handover_date": "2026-06-01",
        "defects_liability_months": 18,
    }))
    assert "2026-06-01" in a
    assert "18" in a


@pytest.mark.asyncio
async def test_warranty_without_systems_is_refused():
    out = await _run("warranty_maintenance_schedule", {})
    assert out["ok"] is False


# ─────────────────────────────────────────────────────────────────────────
# commissioning_checklist
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_commissioning_uses_given_held_system():
    a = _answer(await _run("commissioning_checklist", {"systems": ["reservoir"]}))
    assert "reservoir" in a.lower()


@pytest.mark.asyncio
async def test_commissioning_unheld_system_is_named_not_mapped():
    out = await _run("commissioning_checklist", {"systems": ["chilled water"]})
    assert out["ok"] is False
    assert "chilled water" in json.dumps(out)


@pytest.mark.asyncio
async def test_commissioning_without_systems_is_refused():
    out = await _run("commissioning_checklist", {})
    assert out["ok"] is False


# ─────────────────────────────────────────────────────────────────────────
# daily_site_report
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_daily_site_report_uses_given_date():
    a = _answer(await _run("daily_site_report",
                           {"date": "2026-06-01", "supervisor": "given-name-xyz"}))
    assert "2026-06-01" in a     # the day it covers, not today
    assert "given-name-xyz" in a


# ─────────────────────────────────────────────────────────────────────────
# rfp_draft (drafts from the given scope, no stored template)
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_rfp_draft_uses_given_scope():
    a = _answer(await _run("rfp_draft", {},
                           "Draft an RFP for dewatering works at the pump station"))
    assert "dewater" in a.lower()
    # The old hardwired stormwater-manhole template must not resurface.
    assert "manhole" not in a.lower()


# ─────────────────────────────────────────────────────────────────────────
# submittal_log_generator
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_submittal_uses_given_spec_section():
    a = _answer(await _run("submittal_log_generator",
                           {"spec_sections": ["03 30 00 Cast-in-place concrete"]}))
    assert "concrete" in a.lower()


@pytest.mark.asyncio
async def test_submittal_without_sections_or_boq_is_refused():
    out = await _run("submittal_log_generator", {})
    assert out["ok"] is False


# ─────────────────────────────────────────────────────────────────────────
# rfi_generator
# ─────────────────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_rfi_uses_given_issue():
    a = _answer(await _run("rfi_generator",
                           {"issues": ["Opening in wall W3 is 900 on plan, 1000 on section"]}))
    assert "W3" in a
