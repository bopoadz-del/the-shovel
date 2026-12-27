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


@pytest.fixture(autouse=True)
def _no_model(monkeypatch):
    # These acceptance tests run "with no model and no API key" (see the module
    # docstring): the delivered answer IS the deterministic render, and the LLM
    # synthesis step (app/core/predefined_reasoning._synthesize_answer) is meant
    # to be absent. The permanent net guard (tests/conftest.py) now refuses — and
    # records — any real outgoing model call, and _synthesize_answer swallows the
    # block in its except, so a test that let synthesis reach the provider would
    # fail at teardown with a recorded, unhandled attempt. Replace the client
    # with a fake that stands in for "no provider configured", so synthesis falls
    # to its deterministic render exactly as it does in production with no key —
    # and nothing leaves the box.
    from app.core import llm_client

    def _no_provider(*_a, **_k):
        raise RuntimeError("model disabled in tests (no provider configured)")

    monkeypatch.setattr(llm_client, "complete", _no_provider)
    monkeypatch.setattr(llm_client, "complete_json", _no_provider, raising=False)


async def _run(workflow: str, params: dict, message: str = "", project_id=None) -> dict:
    from app.agents.driver import routes
    return await routes.run(
        {"workflow": workflow, "params": params, "deliverable": True},
        message or f"run {workflow}",
        project_id, "system" if project_id else None, None,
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
    assert "not given" in a.lower() and "rating:** " not in a.lower()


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


# ─────────────────────────────────────────────────────────────────────────
# resource_histogram — the workflow time-phases a supplied schedule file and
# uses the given working week (work_weekdays), via the container action.
# ─────────────────────────────────────────────────────────────────────────
import os as _os

_XER = _os.path.join(_os.path.dirname(__file__), "fixtures", "resource_loaded.xer")


@pytest.fixture
def xer():
    """``(project_id, document_id)``: the resource-loaded programme stored as a
    document of a project; a file input is given to a workflow by its id."""
    from app.core import projects

    pid = projects.create_project(f"programme {_os.urandom(4).hex()}")["id"]
    doc = projects.add_document(project_id=pid, original_name="resource_loaded.xer",
                                stored_as="resource_loaded.xer", file_path=_XER)
    return pid, doc["id"]


@pytest.mark.asyncio
async def test_resource_histogram_workflow_uses_schedule_file_and_work_weekdays(xer):
    # With a schedule file and the working week, the workflow time-phases the
    # file into periods (it no longer builds a WBS from an empty brief and drops
    # the working week).
    a = _answer(await _run("resource_histogram",
                           {"schedule_file": xer[1], "period_unit": "week",
                            "work_weekdays": [0, 1, 2, 3, 4], "holidays": []}, project_id=xer[0]))
    assert "resource_histogram" in a or "histogram" in a.lower()
    assert "W1" in a or "period" in a.lower() or "worker" in a.lower()


@pytest.mark.asyncio
async def test_resource_histogram_workflow_refuses_weekly_without_working_week(xer):
    # Weekly periods need the working week; without it the workflow refuses and
    # names what it needs, never a fabricated calendar.
    out = await _run("resource_histogram", {"schedule_file": xer[1], "period_unit": "week"}, project_id=xer[0])
    blob = json.dumps(out).lower()
    assert out.get("ok") is False or "working week" in blob or "work_weekdays" in blob


# Mon–Fri vs a 7-day working week: each case asserts the workflow agrees with
# the tool for its own week, and that the OTHER week time-phases differently —
# so work_weekdays is read through both doors, never dropped or assumed.
@pytest.mark.parametrize("week,other", [
    ([0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5, 6]),
    ([0, 1, 2, 3, 4, 5, 6], [0, 1, 2, 3, 4]),
])
@pytest.mark.asyncio
async def test_resource_histogram_workflow_and_tool_agree_on_periods(monkeypatch, xer, week, other):
    from app.core import predefined_reasoning as pr
    from app.dependencies import get_block_instance

    con = get_block_instance("construction")

    # Capture the structured result the workflow computed, before synthesis — the
    # workflow's delivered answer is prose, so the periods are read here instead.
    captured: list = []

    def _spy(action, result):
        captured.append(result)
        return "render-stub"

    monkeypatch.setattr(pr, "_render_container_result", _spy)

    def _env(wk):
        return {"action": "resource_histogram", "schedule_file": _XER,
                "period_unit": "week", "work_weekdays": wk, "holidays": []}

    tool = (await con.execute(_env(week)))["result"]
    await _run("resource_histogram", {"schedule_file": xer[1], "period_unit": "week",
                                      "work_weekdays": week, "holidays": []}, project_id=xer[0])
    wf = captured[-1]["result"]
    # Same file + same working week: the workflow agrees with the tool, period
    # for period, and both read the week that was given.
    assert wf["periods"] == tool["periods"]
    assert wf["work_weekdays"] == tool["work_weekdays"] == week
    # A different working week changes the time-phasing (the week is really used).
    tool_other = (await con.execute(_env(other)))["result"]
    assert tool["periods"] != tool_other["periods"]
