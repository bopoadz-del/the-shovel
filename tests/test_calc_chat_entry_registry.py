"""Every registered calculation is exercised through the chat entry.

The chat loop reaches a calculator through ONE door: the ``construction_calc``
tool handler (``app.agents.base.tools.handle_construction_calc``) called with a
``ToolCall``. A calculation that is unit-tested only as a bare Python function
can still break at that door (parameter binding, unit conversion, the
missing-input ask, the result envelope).

Two parts:

1. ``test_every_registered_calculation_has_a_chat_entry_case`` walks
   ``formula_registry.all_specs()`` and fails for any registered calculation
   that has no case here AND no other test that drives it through the chat
   entry. A formula registered later therefore cannot slip through untested.

2. ``CASES``: per calculation
   - a typical case whose expected values are worked by hand in the comment
     (never copied from the product's output);
   - a missing-input case: one required input dropped -> status
     ``needs_input`` and the question names that input by its declared label;
   - a unit case where the formula takes a physical unit: the same input given
     as a string in another unit -> the same result plus a recorded conversion.

   ``missing=None`` is only allowed when the registry declares no required
   input; ``unit=None`` only when no input carries a physical unit. Both are
   checked against the registry, so neither can be used to skip a case.
"""
from __future__ import annotations

import asyncio
import pathlib
import re
from typing import Any, Dict, NamedTuple, Optional, Tuple

import pytest

from app.agents.base.tools import handle_construction_calc
from app.agents.core.tool_registry import ToolCall
from app.lib import formula_registry as fr

# Units that are not physical quantities: a value in them has no other unit to
# be converted from, so a unit case cannot exist for an input declared in them.
_NON_PHYSICAL_UNITS = {"", "-", "count", "ratio", "fraction", "%", "currency"}


_CPM_ACTIVITIES = [
    {"id": "A", "duration": 3},
    {"id": "B", "duration": 2, "predecessors": ["A"]},
    {"id": "C", "duration": 4, "predecessors": ["A"]},
    {"id": "D", "duration": 1, "predecessors": ["B", "C"]}]


class Case(NamedTuple):
    params: Dict[str, Any]
    expect: Dict[str, Any]
    missing: Optional[str]
    unit: Optional[Tuple[Dict[str, Any], Dict[str, Any]]]


def _dispatch(calculation: str, params: Dict[str, Any]) -> Dict[str, Any]:
    call = ToolCall(
        agent=None,
        name="construction_calc",
        args={"calculation": calculation, "params": dict(params)},
        user_message=f"Calculate {calculation}",
        history=[],
    )
    out = asyncio.run(handle_construction_calc(call))
    assert isinstance(out, dict) and isinstance(out.get("result"), dict), out
    return out["result"]


def _value(result: Dict[str, Any], key: str) -> Any:
    body = result.get("result")
    assert isinstance(body, dict), result
    if key in body:
        return body[key]
    raise AssertionError(f"{key!r} not in result {sorted(body)}")


def _check(result: Dict[str, Any], expect: Dict[str, Any]) -> None:
    assert result.get("status") == "success", result
    for key, want in expect.items():
        got = _value(result, key)
        if isinstance(want, float):
            assert got == pytest.approx(want, abs=0.011), (key, got, want)
        else:
            assert got == want, (key, got, want)


_DEFL = {"ec_mpa": 200000, "i_mm4": 1e8}
_CRANE_PLAN = {"utilization_pct": 65, "shifts_per_day": 2, "hours_per_shift": 9.5,
               "cycle_time_minutes": 20, "working_days": 26}

CASES: Dict[str, Case] = {
    # One arithmetic step with units: 2,059,200 currency / 3,000 m2
    # = 686.4 currency/m2 (the unit is composed from the two given beside).
    "arithmetic_step": Case(
        {"operator": "divide", "a": 2059200, "b": 3000, "a_unit": "currency", "b_unit": "m2"},
        {"result": 686.4, "result_unit": "currency/m2"}, "b", None),
    # Elapsed days, end minus start: 2041-03-10 to 2041-04-09 is 30. The
    # start date is required. The period count is a count, so there is no
    # unit case.
    "calendar_date_step": Case(
        {"start_date": "2041-03-10", "end_date": "2041-04-09"},
        {"elapsed_days": 30}, "start_date", None),
    # Totals to date: gross = 1,000,000 work + 50,000 materials = 1,050,000;
    # retention 5% of the work = 50,000; net = 1,000,000; due = net less the
    # 600,000 already certified = 400,000. Money and percent carry no
    # physical unit, so there is no unit case.
    "interim_payment_to_date": Case(
        {"work_value_to_date": 1_000_000, "retention_percent": 5,
         "previously_certified": 600_000, "materials_on_site": 50_000},
        {"gross_to_date": 1_050_000.0, "retention_to_date": 50_000.0,
         "net_to_date": 1_000_000.0, "amount_due": 400_000.0},
        "work_value_to_date", None),
    # Cantilever, UDL: d = wL^4/(8EI). w = 10 kN/m = 10 N/mm, L = 2000 mm,
    # E = 200000 MPa, I = 1e8 mm4 -> 10 * 2000^4 / (8 * 2e5 * 1e8)
    # = 1.6e14 / 1.6e14 = 1.00 mm.
    "beam_deflection_cantilever_udl": Case(
        {"w_kn_m": 10, "span_m": 2, **_DEFL}, {"value": 1.0}, "w_kn_m",
        ({"w_kn_m": 10, "span_m": "2000 mm", **_DEFL}, {"value": 1.0})),
    # SS, central point load: d = PL^3/(48EI). P = 10000 N, L = 4000 mm
    # -> 1e4 * 6.4e10 / (48 * 2e13) = 6.4e14 / 9.6e14 = 0.667 -> 0.67 mm.
    "beam_deflection_ss_point_load_midspan": Case(
        {"p_kn": 10, "span_m": 4, **_DEFL}, {"value": 0.67}, "p_kn",
        ({"p_kn": 10, "span_m": "4000 mm", **_DEFL}, {"value": 0.67})),
    # SS, UDL: d = 5wL^4/(384EI). w = 10 N/mm, L = 4000 mm
    # -> 5 * 10 * 2.56e14 / (384 * 2e13) = 1.28e16 / 7.68e15 = 1.667 -> 1.67 mm.
    "beam_deflection_ss_udl": Case(
        {"w_kn_m": 10, "span_m": 4, **_DEFL}, {"value": 1.67}, "w_kn_m",
        ({"w_kn_m": 10, "span_m": "4000 mm", **_DEFL}, {"value": 1.67})),
    # SS beam, UDL 10 kN/m over 6 m: M = wL^2/8 = 10*36/8 = 45 kN.m at L/2 = 3 m,
    # sagging.
    "beam_governing_moment": Case(
        {"span_m": 6, "support": "simply_supported",
         "loads": [{"kind": "udl", "w": 10}]},
        {"moment_kn_m": 45.0, "position_m": 3.0, "sense": "sagging"}, "span_m",
        ({"span_m": "6000 mm", "support": "simply_supported",
         "loads": [{"kind": "udl", "w": 10}]},
         {"moment_kn_m": 45.0, "position_m": 3.0})),
    # Fixed-fixed, UDL 12 kN/m over 6 m: support = wL^2/12 = 12*36/12 = 36;
    # midspan = wL^2/24 = 18 kN.m; max is the support moment, 36.
    "beam_moment_fixed_udl": Case(
        {"udl_w_kn_m": 12, "span_m": 6},
        {"support_moment_kn_m": 36.0, "midspan_moment_kn_m": 18.0,
         "max_moment_kn_m": 36.0}, "udl_w_kn_m",
        ({"udl_w_kn_m": 12, "span_m": "6000 mm"}, {"max_moment_kn_m": 36.0})),
    # SS, UDL 10 kN/m over 6 m: M = wL^2/8 = 360/8 = 45 kN.m.
    "beam_moment_simple": Case(
        {"udl_w_kn_m": 10, "span_m": 6}, {"max_moment_kn_m": 45.0}, "udl_w_kn_m",
        ({"udl_w_kn_m": 10, "span_m": "6000 mm"}, {"max_moment_kn_m": 45.0})),
    # SS 6 m, point load 12 kN at a = 2 m: R_right = P*a/L = 24/6 = 4 kN,
    # R_left = P - R_right = 8 kN; no end moments on a simple support.
    "beam_reactions": Case(
        {"span_m": 6, "support": "simply_supported",
         "loads": [{"kind": "point", "P": 12, "a": 2}]},
        {"reaction_left_kn": 8.0, "reaction_right_kn": 4.0,
         "moment_left_kn_m": 0.0, "moment_right_kn_m": 0.0}, "span_m",
        ({"span_m": "600 cm", "support": "simply_supported",
         "loads": [{"kind": "point", "P": 12, "a": 2}]},
         {"reaction_left_kn": 8.0, "reaction_right_kn": 4.0})),
    # (60 x 80 + 40 x 70) / 100 = 76 and (60 x 60 + 40 x 90) / 100 = 72; the
    # weights are in percent and sum to 100. Weights are required (no
    # default): dropped, they are asked for by their label. Scores and
    # weights have no unit: no unit case.
    "bid_weighted_totals": Case(
        {"bidders": [{"name": "X", "technical": 80, "commercial": 70},
                     {"name": "Y", "technical": 60, "commercial": 90}],
         "weights": {"technical": 60, "commercial": 40}},
        {"weight_sum": 100.0}, "weights", None),
    # Reference table, not arithmetic: the BEP convention the calculator
    # documents gives LOD 300 -> 25 mm hard-clash tolerance (LOD 200 50 mm,
    # 350 12 mm, 400 6 mm, 500 3 mm). LOD is a count: no unit case.
    "bim_clash_tolerance": Case(
        {"lod": 300}, {"lod": 300, "clash_tolerance_mm": 25.0}, None, None),
    # 3 cases x 200,000 base hours / 240,000 hours worked = 2.5. The base is
    # required (no default): dropped, it is asked for by its label. Unit case:
    # 14,400,000 min / 60 = 240,000 h -> the same 2.5.
    "case_rate_per_hours_worked": Case(
        {"cases": 3, "hours_worked": 240_000, "base_hours": 200_000},
        {"rate": 2.5, "cases": 3, "hours_worked": 240_000.0}, "base_hours",
        ({"cases": 3, "hours_worked": "14400000 min", "base_hours": 200_000},
         {"rate": 2.5, "hours_worked": 240_000.0})),
    # V = [100, 100], C = [80, 80], advance 10 %, retention 5 %, lag 15 d
    # -> ceil(15/30) = 1 month. Contract = 200; advance = 20; retention = 10.
    # Certified = [100-10-5, 100-10-5+10] = [85, 95]; cash in = [0, 85];
    # net = [-80, 5]; running from the advance: 20-80 = -60, -60+5 = -55
    # -> peak funding 60.
    # The advance, the retention (percents) and the lag are required (owner's
    # 12 Dec policy, P1/P4): the case passes the figures once assumed.
    "cash_flow": Case(
        {"monthly_value": [100, 100], "monthly_cost": [80, 80],
         "advance_percent": 10, "retention_percent": 5, "payment_lag_days": 15},
        {"contract_value": 200.0, "advance_payment": 20.0,
         "retention_total": 10.0, "peak_funding_requirement": 60.0},
        "monthly_value",
        # A 6-week lag = 42 days -> ceil(42/30) = 2 months: cash in = [0, 0],
        # net = [-80, -80], running 20-80 = -60, -140 -> peak 140.
        ({"monthly_value": [100, 100], "monthly_cost": [80, 80],
          "advance_percent": 10, "retention_percent": 5,
          "payment_lag_days": "6 weeks"},
         {"peak_funding_requirement": 140.0})),
    # ACI tied, Ag = 400x400 = 160000 mm2, Ast = 2000, fc 30, fy 420:
    # P0 = 0.85*30*(160000-2000) + 420*2000 = 4029000 + 840000 = 4869000 N;
    # Pn,max = 0.80*P0 = 3895200; phi.Pn = 0.65*3895200 = 2531880 N = 2531.9 kN.
    "column_axial_capacity": Case(
        {"gross_area_mm2": 160000, "steel_area_mm2": 2000, "fc_mpa": 30,
         "fy_mpa": 420}, {"axial_capacity_kn": 2531.9}, "gross_area_mm2",
        ({"gross_area_mm2": "0.16 m2", "steel_area_mm2": 2000, "fc_mpa": 30,
          "fy_mpa": 420}, {"axial_capacity_kn": 2531.9})),
    # ACI 209 inverse: t = a*f/(1 - b*f), a = 4, b = 0.85, f = 0.6
    # -> 2.4/(1 - 0.51) = 2.4/0.49 = 4.898 -> 4.90 days. No required input;
    # its inputs are a fraction and two constants: no unit case.
    "concrete_curing_time": Case(
        {"target_strength_fraction": 0.6}, {"days_to_target": 4.9}, None, None),
    # f = P/A, A = pi/4 * 150^2 = 17671.5 mm2; P = 700 kN = 700000 N
    # -> 700000/17671.5 = 39.61 MPa.
    "concrete_cylinders": Case(
        {"failure_load_kn": 700, "cylinder_diameter_mm": 150},
        {"compressive_strength_mpa": 39.61, "cylinder_area_mm2": 17671.5},
        "failure_load_kn",
        ({"failure_load_kn": 700, "cylinder_diameter_mm": "0.15 m"},
         {"compressive_strength_mpa": 39.61})),
    # Documented slip-form mix: 1:2:2.6 at w/c 0.42, slump 150 +/- 30 mm,
    # max concrete temperature 32 C. It declares no input at all.
    "concrete_mix_slip_form": Case(
        {}, {"w_c_ratio": 0.42, "proportions": "1:2:2.6",
             "slump_mm": "150 +/- 30", "max_concrete_temp_c": 32}, None, None),
    # Core 65 C (<= 70 ok), surface 40 C: dT = 25 C > 20 -> delta fails -> risk.
    "concrete_thermal_cracking_check": Case(
        {"core_temp_c": 65, "surface_temp_c": 40},
        {"delta_t_c": 25, "core_ok": True, "delta_ok": False,
         "thermal_cracking_risk": True}, "surface_temp_c",
        # 338.15 K = 65 C; with 50 C at the surface dT = 15 -> no risk.
        ({"core_temp_c": "338.15 K", "surface_temp_c": 50},
         {"delta_t_c": 15.0, "thermal_cracking_risk": False})),
    # Per m2: shuttering 60/6 uses = 10; scaffolding 2/day * 10 days = 20;
    # material 30; labour 9 h * 10 = 90; crane 300/30 m2/h = 10; direct 130;
    # selling = 130 * 1.18 / (1 - 0.15) = 153.4/0.85 = 180.47; x 100 m2 = 18047.
    # Uses, cycle, man-hours, crane output, indirect and margin percents are
    # the project's (owner's 12 Dec policy, P1): passed, at the old figures.
    "cost_buildup_formwork": Case(
        {"area_m2": 100, "shuttering_supply_per_m2": 60, "shuttering_uses": 6,
         "scaffolding_per_m2_day": 2, "cycle_days": 10, "labour_mhr_m2": 9,
         "labour_rate_per_hr": 10, "crane_rate_per_hr": 300, "crane_output_m2_hr": 30,
         "indirect_percent": 18, "margin_percent": 15},
        {"material_per_m2": 30.0, "labour_per_m2": 90.0,
         "selling_price_per_m2": 180.47, "total_for_area": 18047.0},
        "labour_rate_per_hr",
        # 1,000,000 cm2 = 100 m2 -> same total.
        ({"area_m2": "1000000 cm2", "shuttering_supply_per_m2": 60, "shuttering_uses": 6,
          "scaffolding_per_m2_day": 2, "cycle_days": 10, "labour_mhr_m2": 9,
          "labour_rate_per_hr": 10, "crane_rate_per_hr": 300, "crane_output_m2_hr": 30,
          "indirect_percent": 18, "margin_percent": 15}, {"total_for_area": 18047.0})),
    # A(3) -> B(2), C(4) -> D(1): paths A-B-D = 6, A-C-D = 8 -> duration 8,
    # critical path A, C, D (B has 2 days of float). Durations are whole
    # working days in a table. The near-critical band is the input with a
    # unit: 1 working week at 5 working days per week = 5 working days, and
    # B's float of 2 <= 5 names B near-critical.
    # 1,000,000 compounding 10% then 5%: 1,100,000 then + 55,000 = 1,155,000
    # (on cost 1,150,000). The basis has no default: dropped, it is asked for
    # by its label. No unit case: the cost is money and the rates are
    # percentages, so no input takes a physical unit.
    "cost_plus_additions": Case(
        {"cost": 1_000_000, "rates_percent": [10, 5], "basis": "compounding"},
        {"price": 1_155_000.0, "price_other_basis": 1_150_000.0}, "basis", None),
    "cpm_network": Case(
        {"activities": _CPM_ACTIVITIES},
        {"project_duration": 8, "critical_path": ["A", "C", "D"]},
        "activities",
        ({"activities": _CPM_ACTIVITIES, "near_critical_band_days": "1 working week",
          "days_per_week": 5},
         {"project_duration": 8, "near_critical": ["B"], "near_critical_band_days": 5})),
    # The planner template's blockwork row: 12 m2 per crew-day, so 600 m2
    # takes 600 / 12 = 50 crew-days. The quantity is a bare number with its
    # unit beside it, so there is no unit case.
    "crew_days_from_rate_row": Case(
        {"work_item": "blockwork walls", "quantity": 600, "quantity_unit": "m2"},
        {"duration_crew_days": 50.0, "rate_per_crew_day": 12.0}, "quantity", None),
    # 2 cranes x 6 months; per crane per month 10000 + 2000 + 3000 = 15000;
    # hire 2*6*15000 = 180000; mobilisation 5000 per crane (the quoted lump
    # sum, now an input; the old built-in 50 % of a month's dry hire) =
    # 2*5000 = 10000; demobilisation 3750 per crane = 7500; grand total 197500.
    # The remote area factor is required (no default): 1 for no uplift.
    "crane_cost_estimate": Case(
        {"num_cranes": 2, "crane_capacity_tons": 50, "duration_months": 6,
         "dry_hire_rate_per_month": 10000, "operator_rate_per_month": 2000,
         "riggers_rate_per_month": 3000, "include_operator": True, "include_riggers": True,
         "mobilization_per_crane": 5000, "demobilization_per_crane": 3750,
         "remote_area_factor": 1},
        {"per_crane_monthly": 15000.0, "total_project_cost": 180000.0,
         "mobilization": 10000.0, "demobilization": 7500.0,
         "grand_total": 197500.0}, "num_cranes",
        ({"num_cranes": 2, "crane_capacity_tons": "50000 kg",
          "duration_months": 6, "dry_hire_rate_per_month": 10000,
          "operator_rate_per_month": 2000, "riggers_rate_per_month": 3000,
          "include_operator": True, "include_riggers": True,
          "mobilization_per_crane": 5000, "demobilization_per_crane": 3750,
          "remote_area_factor": 1},
         {"crane_capacity_tons": 50.0, "grand_total": 197500.0})),
    # Net = 50 - 2 = 48 t; utilisation = 30/48 = 62.5 % (<= 85 % default) -> pass.
    "crane_lift_capacity": Case(
        {"chart_capacity_t": 50, "deductions_t": 2, "load_t": 30},
        {"net_capacity_t": 48.0, "utilization_percent": 62.5, "passed": True},
        "load_t",
        ({"chart_capacity_t": "50000 kg", "deductions_t": 2, "load_t": 30},
         {"net_capacity_t": 48.0, "utilization_percent": 62.5})),
    # 60/20 min = 3 lifts/h; per crane per day 10 t * 0.65 * 3 * 9.5 h * 2 shifts
    # = 370.5 t; per month * 26 = 9633 t; ceil(10000/9633) = 2 cranes. The plan
    # (utilisation percent, shifts, hours, cycle, working days) is required.
    "crane_planning": Case(
        {"total_lift_demand_tons": 10000, "crane_capacity_tons": 10, **_CRANE_PLAN},
        {"lifts_per_hour_per_crane": 3.0, "daily_tonnage_per_crane": 370.5,
         "cranes_required": 2}, "total_lift_demand_tons",
        ({"total_lift_demand_tons": 10000, "crane_capacity_tons": "10000 kg", **_CRANE_PLAN},
         {"daily_tonnage_per_crane": 370.5, "cranes_required": 2})),
    # Weights 45/45/7/3 percent. X: 36 + 31.5 + 6.3 + 1.5 = 75.3;
    # Y: 31.5 + 40.5 + 5.6 + 1.8 = 79.4 -> Y ranks first. Scores carry no unit.
    # Items with no spread: every trial total is 3 + 4 = 7, so P50 = P90 = 7.
    # Durations are days: one item of "1 week" = 7 days with no spread, so
    # every trial total is 7.
    "monte_carlo_percentiles": Case(
        {"low": [3, 4], "most_likely": [3, 4], "high": [3, 4], "iterations": 200},
        {"p50": 7.0, "p90": 7.0}, "low",
        ({"low": "1 week", "most_likely": 7, "high": "1 week", "iterations": 200},
         {"p50": 7.0, "p90": 7.0})),
    # Costs carry no physical unit: 1,000 + 2,500 = 3,500 on every trial.
    "monte_carlo_cost_percentiles": Case(
        {"low": [1000, 2500], "most_likely": [1000, 2500], "high": [1000, 2500],
         "iterations": 200},
        {"p50": 3500.0, "p90": 3500.0}, "high", None),
    "evaluate_tender": Case(
        {"tenderers": [
            {"name": "X", "technical": 80, "commercial": 70, "hse": 90,
             "local_content": 50},
            {"name": "Y", "technical": 70, "commercial": 90, "hse": 80,
             "local_content": 60}],
         "weights": {"technical": 45, "commercial": 45, "hse": 7,
                     "local_content": 3}},
        {}, "tenderers", None),
    # F = m g (1 + H/d) = 80 * 9.81 * (1 + 1.8/1.2) = 784.8 * 2.5 = 1962 N
    # = 1.96 kN, within the 8 kN limit. No required input.
    "fall_arrest_force": Case(
        {"worker_mass_kg": 80, "free_fall_m": 1.8, "deceleration_distance_m": 1.2},
        {"max_arrest_force_kn": 1.96, "within_osha_limit": True}, None,
        # 120 cm = 1.2 m -> same force.
        ({"worker_mass_kg": 80, "free_fall_m": 1.8,
          "deceleration_distance_m": "120 cm"},
         {"max_arrest_force_kn": 1.96})),
    # Down from the anchor: 1.5 + 1.0 + 1.5 = 4.0 m to the feet; 8 - 4 = 4 m left.
    "fall_clearance": Case(
        {"anchor_height_above_lower_level_m": 8, "lanyard_length_m": 1.5,
         "deceleration_distance_m": 1.0, "harness_ring_height_above_feet_m": 1.5},
        {"distance_needed_below_anchor_m": 4.0, "clearance_left_m": 4.0,
         "reaches_lower_level": False}, "lanyard_length_m",
        # 150 cm = 1.5 m -> same distances.
        ({"anchor_height_above_lower_level_m": 8, "lanyard_length_m": "150 cm",
          "deceleration_distance_m": 1.0, "harness_ring_height_above_feet_m": 1.5},
         {"clearance_left_m": 4.0})),
    # Contribution per unit = 50 - 30 = 20; break-even = 12,000 / 20 = 600
    # units; revenue = 600 x 50 = 30,000. Money and counts carry no physical
    # unit, so there is no unit case.
    "break_even_point": Case(
        {"fixed_costs": 12_000, "price_per_unit": 50, "variable_cost_per_unit": 30},
        {"contribution_per_unit": 20.0, "break_even_units": 600.0,
         "break_even_revenue": 30_000.0}, "fixed_costs", None),
    # Crew 4 x 8 h a day / 16 units a day = 32 / 16 = 2 man-hours a unit.
    # No input is required (a stated figure or the crew working is enough).
    # 480 min/d = 8 h/d -> the same 2.
    "manhours_per_unit_from_source": Case(
        {"crew_size": 4, "hours_per_day": 8, "output_per_day": 16},
        {"manhours_per_unit": 2.0}, None,
        ({"crew_size": 4, "hours_per_day": "480 min/d", "output_per_day": 16},
         {"manhours_per_unit": 2.0})),
    # A states 2 man-hours a unit; B works 5 x 10 / 20 = 2.5. Same unit and
    # crew basis, so lowest 2, highest 2.5, 2.5 / 2 = 1.25 apart.
    "rate_sources_side_by_side": Case(
        {"sources": {
            "A": {"stated_manhours_per_unit": 2, "unit": "m2", "crew_basis": "whole gang"},
            "B": {"output_per_day": 20, "crew_size": 5, "hours_per_day": 10,
                  "unit": "m2", "crew_basis": "whole gang"}}},
        {"lowest_manhours_per_unit": 2.0, "highest_manhours_per_unit": 2.5,
         "highest_over_lowest": 1.25}, "sources", None),
    # Budget 1.2 MH a unit. To date 500 (previous 300), so 200 this period;
    # hours 330 + 250 = 580. Allowance to date 500 x 1.2 = 600, variance
    # 600 - 580 = 20, factor 580 / 600 = 0.967. This period: allowance
    # 200 x 1.2 = 240, variance 240 - 250 = -10. Complete 500 / 1000 = 50 %.
    # 15000 min = 250 man-hours -> the same line.
    "labour_productivity_report_line": Case(
        {"quantity_to_date": 500, "quantity_to_date_previous": 300,
         "hours_this_period": 250, "hours_to_date_previous": 330,
         "forecast_quantity": 1000, "budget_manhours_per_unit": 1.2},
        {"budget_allowance_to_date": 600.0, "variance_to_date": 20.0,
         "productivity_factor_to_date": 0.97, "variance_this_period": -10.0,
         "percent_complete_to_date": 50.0}, "quantity_to_date",
        ({"quantity_to_date": 500, "quantity_to_date_previous": 300,
          "hours_this_period": "15000 min", "hours_to_date_previous": 330,
          "forecast_quantity": 1000, "budget_manhours_per_unit": 1.2},
         {"variance_to_date": 20.0, "variance_this_period": -10.0})),
    # (1030 - 1000) / 1000 x 100 = 3 %. Counts only, so no unit case.
    "material_wastage_percent": Case(
        {"theoretical_production": 1030, "agreed_production": 1000},
        {"difference": 30.0, "wastage_percent": 3.0}, "agreed_production", None),
    # 200 + 800 = 1000; less 150 closing = 850 used; less 820 accounted for
    # = 30 wasted; 30 / 820 x 100 = 3.66 %; over an allowed 2 % by 1.66.
    "material_stock_reconciliation": Case(
        {"opening_stock": 200, "receipts": 800, "closing_stock": 150,
         "accounted_for": 820, "allowed_wastage_percent": 2},
        {"sub_total": 1000.0, "consumption": 850.0, "wastage": 30.0,
         "wastage_percent": 3.66, "excess_wastage_percent": 1.66},
        "opening_stock", None),
}


# ── registry guard ─────────────────────────────────────────────────────────
_CHAT_MARKERS = ("handle_construction_calc", '"construction_calc"', "'construction_calc'")
_THIS = pathlib.Path(__file__).resolve()


def _ids_driven_through_chat_elsewhere(ids):
    """Calculation ids that another test file names (quoted) next to the chat
    entry. Same rule the 19 Nov route audit used to find the untested ones."""
    found = set()
    for path in _THIS.parent.rglob("*.py"):
        if path.resolve() == _THIS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not any(m in text for m in _CHAT_MARKERS):
            continue
        for name in ids - found:
            if re.search(r"[\"']" + re.escape(name) + r"[\"']", text):
                found.add(name)
    return found


def test_every_registered_calculation_has_a_chat_entry_case():
    registered = {s.name for s in fr.all_specs()}
    assert registered, "the formula registry is empty"
    uncovered = registered - set(CASES)
    uncovered -= _ids_driven_through_chat_elsewhere(uncovered)
    assert not uncovered, (
        "registered calculations with no test through the chat entry "
        f"(add a Case to CASES): {sorted(uncovered)}")


def test_cases_name_registered_calculations():
    registered = {s.name for s in fr.all_specs()}
    assert set(CASES) <= registered, sorted(set(CASES) - registered)
    assert set(_UNIT_GAPS) <= {n for n, c in CASES.items() if c.unit}, _UNIT_GAPS


@pytest.mark.parametrize("name", sorted(CASES))
def test_case_shape_matches_the_registry(name):
    params = fr.parameters(fr.get(name))
    case = CASES[name]
    required = {k for k, p in params.items() if p.required}
    if case.missing is None:
        assert not required, f"{name} declares required inputs {sorted(required)}"
    else:
        assert case.missing in required, (name, case.missing, sorted(required))
    physical = {k for k, p in params.items()
                if p.kind in ("number", "integer", "series")
                and (p.unit or "").strip() not in _NON_PHYSICAL_UNITS
                and "currency" not in (p.unit or "")}
    if case.unit is None:
        assert not physical, f"{name} takes physical units on {sorted(physical)}"
    else:
        given = {k for k, v in case.unit[0].items() if isinstance(v, str) and k in physical}
        assert given, f"{name}: the unit case gives no physical input as a unit string"


@pytest.mark.parametrize("name", sorted(CASES))
def test_typical_case_through_chat(name):
    case = CASES[name]
    result = _dispatch(name, case.params)
    _check(result, case.expect)
    if name == "evaluate_tender":
        body = result["result"]
        assert body["recommended"]["name"] == "Y", body
        totals = {t["name"]: t["weighted_total"] for t in body["ranked_tenderers"]}
        assert totals == {"Y": pytest.approx(79.4), "X": pytest.approx(75.3)}, totals


@pytest.mark.parametrize("name", sorted(n for n, c in CASES.items() if c.missing))
def test_missing_input_asks_by_label(name):
    case = CASES[name]
    params = {k: v for k, v in case.params.items() if k != case.missing}
    result = _dispatch(name, params)
    assert result.get("status") == "needs_input", result
    assert case.missing in (result.get("missing") or []), result
    label = fr.parameters(fr.get(name))[case.missing].label
    assert label, f"{name}.{case.missing} declares no label"
    assert label.lower() in str(result.get("question") or "").lower(), result


# Unit cases that fail on main today. Each is a reported defect, not a
# skipped case: strict xfail turns RED the moment the gap is fixed, so the
# entry must then be removed. Never add an entry to make a new case pass.
_UNIT_GAPS = {
    "concrete_thermal_cracking_check": (
        "temperature in K or F is not converted to degC: the calculator asks "
        "again ('I do not recognise the unit') instead of converting"),
}


@pytest.mark.parametrize("name", [
    pytest.param(n, marks=pytest.mark.xfail(strict=True, reason=_UNIT_GAPS[n]))
    if n in _UNIT_GAPS else n
    for n in sorted(n for n, c in CASES.items() if c.unit)
])
def test_unit_case_converts(name):
    params, expect = CASES[name].unit
    result = _dispatch(name, params)
    _check(result, expect)
    converted = {c.get("parameter") for c in result.get("conversions") or []}
    strings = {k for k, v in params.items() if isinstance(v, str)}
    assert strings & converted, result
