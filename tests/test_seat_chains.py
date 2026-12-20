"""Seat chains: one test per fix made from the seat, two inputs each, the
second step fed by the first. Every test here began as a turn that came out
wrong through the door the model uses."""
import asyncio

import pytest

from app.agents.core import tool_registry
from app.agents.driver import routes
from tests.conftest import construction_kit_markers

pytestmark = construction_kit_markers


@pytest.fixture
def workflow(monkeypatch):
    """Run a workflow through the door the model calls. The write-up step has
    no model here, so the answer is the workflow's own result, rendered."""
    from app.core import llm_client

    async def no_model(*_a, **_k):
        raise RuntimeError("no model in this test")

    monkeypatch.setattr(llm_client, "complete", no_model)
    tool_registry.load()

    def run(name, params):
        return asyncio.new_event_loop().run_until_complete(routes.run(
            {"workflow": name, "deliverable": False, "params": params}, "", None, None, None))
    return run


@pytest.mark.parametrize("over_mm, tolerance_mm", [(12, 10), (7, 5)])
def test_as_built_out_of_tolerance_is_not_approved_and_the_fixed_figure_then_is(workflow, over_mm, tolerance_mm):
    design = [1450, 1500]
    built = [1450 + tolerance_mm // 2, 1500 + over_mm]
    out = workflow("as_built_deviation_report", {
        "measurements": built, "design_measurements": design, "tolerance_mm": tolerance_mm})
    answer = out["answer"]
    assert "within acceptable tolerance" not in answer and "APPROVED" not in answer
    assert f"beyond the {tolerance_mm} mm tolerance" in answer and "CONDITIONAL" in answer
    # the second step is fed by the first: the measurement it named is rectified to the
    # edge of the tolerance, and the same report then approves
    assert "measurement 2" in answer
    again = workflow("as_built_deviation_report", {
        "measurements": [built[0], 1500 + tolerance_mm], "design_measurements": design,
        "tolerance_mm": tolerance_mm})["answer"]
    assert "APPROVED" in again and "Every compared measurement is within the tolerance" in again


def _calc(name, params):
    from app.lib import construction_formulas as cf
    env = cf.run_calculation(name, params)
    assert env.get("status") == "success", env
    return env["result"]


@pytest.mark.parametrize("q_prev, q_now, h_prev, h_period", [(60, 150, 220, 300), (0, 40, 0, 100)])
def test_report_line_is_fed_by_the_measured_quantity_and_the_stock_by_its_reconciliation(q_prev, q_now, h_prev, h_period):
    # the first step: a source's daily output turned into the budget man-hours for one unit
    rate = _calc("manhours_per_unit_from_source", {"output_per_day": 20, "crew_size": 5, "hours_per_day": 8})
    budget = rate["manhours_per_unit"]
    line = _calc("labour_productivity_report_line", {
        "budget_manhours_per_unit": budget, "quantity_to_date": q_now, "quantity_to_date_previous": q_prev,
        "hours_this_period": h_period, "hours_to_date_previous": h_prev, "forecast_quantity": 400})
    allowance = (q_now - q_prev) * budget
    assert line["budget_allowance_this_period"] == pytest.approx(allowance)
    assert line["variance_this_period"] == pytest.approx(allowance - h_period)
    assert line["productivity_factor_to_date"] == pytest.approx((h_prev + h_period) / (q_now * budget))
    # nothing moved this period: the per-period figures are not worked, never zero
    still = _calc("labour_productivity_report_line", {
        "budget_manhours_per_unit": budget, "quantity_to_date": q_now, "quantity_to_date_previous": q_now,
        "hours_this_period": 10, "hours_to_date_previous": h_prev + h_period, "forecast_quantity": 400})
    assert still["productivity_factor_this_period"] is None and "not worked" in still["not_worked"]
    # no hours of the day given: the rate is not worked and says why
    assert "hours of the working day" in _calc("manhours_per_unit_from_source", {
        "output_per_day": 20, "crew_size": 5})["not_worked"]
    stock = _calc("material_stock_reconciliation", {
        "opening_stock": q_prev + 10, "receipts": q_now * 3, "closing_stock": 10, "accounted_for": q_now * 2})
    assert stock["wastage"] == pytest.approx(q_prev + q_now * 3 - q_now * 2)
    assert stock["excess_wastage_percent"] is None and "allowed wastage" in stock["not_worked"]
    waste = _calc("material_wastage_percent", {
        "theoretical_production": stock["consumption"], "agreed_production": q_now * 2})
    assert waste["wastage_percent"] == pytest.approx(stock["wastage_percent"])


@pytest.mark.parametrize("hours_a, hours_b", [(8, 10), (9, 6)])
def test_sources_side_by_side_each_use_their_own_day_and_stages_add_into_the_item(hours_a, hours_b):
    one = {"output_per_day": 16, "crew_size": 2, "hours_per_day": hours_a, "unit": "m2", "crew_basis": "whole gang"}
    stated = _calc("manhours_per_unit_from_source", {k: one[k] for k in ("output_per_day", "crew_size", "hours_per_day")})["manhours_per_unit"]
    other = {"stated_manhours_per_unit": stated * 2, "unit": "m2", "crew_basis": "whole gang"}
    side = _calc("rate_sources_side_by_side", {"sources": {"first": one, "second": other}})
    assert side["highest_over_lowest"] == pytest.approx(2.0)
    third = {"output_per_day": 16, "crew_size": 2, "hours_per_day": hours_b, "unit": "m2", "crew_basis": "skilled only"}
    mixed = _calc("rate_sources_side_by_side", {"sources": {"first": one, "third": third}})
    assert mixed["crew_bases_agree"] is False and mixed["highest_over_lowest"] is None
    stages = _calc("rate_sources_side_by_side", {"sources": {"base coat": one, "finish coat": other},
                                                 "stages_of_one_item": True})
    assert stages["finished_item_manhours_per_unit"] == pytest.approx(stated * 3)
    # a source without its hours of the day is named with what it lacks, where the model reads it
    short = _calc("rate_sources_side_by_side", {"sources": {"first": one, "fourth": {**third, "hours_per_day": None}}})
    assert "fourth: not worked" in short["each_source"] and "hours of the working day" in short["each_source"]
