"""Kernel packs: the shipped packs agree with the code, and each check of
``kernel_packs`` refuses what it must (every test builds its own input from
the shipped pack and breaks one thing; two inputs per decision)."""
from __future__ import annotations

import copy
import json
import os

import pytest

from app.agents.driver import kernel_packs as kp
from tests import design_review_procedures as _drp


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


@pytest.fixture()
def pack(shipped):
    return copy.deepcopy(shipped["kernel:quantities"])


def _chain(pack, chain_id):
    return next(c for c in pack["chains"] if c["id"] == chain_id)


def _write_root(tmp_path, packs):
    """A packs directory of its own: the shipped schema and ``packs``."""
    with open(os.path.join(kp.packs_dir(), kp.SCHEMA_FILE), encoding="utf-8") as f:
        (tmp_path / kp.SCHEMA_FILE).write_text(f.read(), encoding="utf-8")
    for pack in packs:
        name = pack["kernel"].split(":", 1)[1] + ".json"
        (tmp_path / name).write_text(json.dumps(pack), encoding="utf-8")
    return str(tmp_path)


@pytest.mark.parametrize("root", ["shipped", "copy"])
def test_shipped_packs_agree_with_the_code(tmp_path, shipped, root):
    where = None if root == "shipped" else _write_root(tmp_path, shipped.values())
    assert kp.check(where) == []


@pytest.mark.parametrize("break_it,expect", [
    ("stale", "formulas/formula:rebar_weight: stale"),
    ("example", "chains/slab_concrete_to_price/example: step"),
])
def test_check_reports_a_stale_line_and_a_wrong_figure(tmp_path, pack, break_it, expect):
    # both are faults ``problems`` does not see: only ``check`` finds them
    if break_it == "stale":
        line = next(x for x in pack["formulas"] if x["id"] == "formula:rebar_weight")
        line["fingerprint"] = "sha256:" + "0" * 16
    else:
        figure = _chain(pack, "slab_concrete_to_price")["example"][-1]
        figure["value"] = round(figure["value"] * 1.5, 2)
    assert kp.problems(pack) == []
    found = kp.check(_write_root(tmp_path, [pack]))
    assert any(p.startswith("kernel:quantities: " + expect) for p in found), found


#: Pack lines the owner approved, per pack and part: stage 1 (5 Dec), and
#: the 35 lines of sheet 1 (tests/fixtures/sheet1_owner_final_35.md) with the
#: two formulas they wait on, monte_carlo_cost_percentiles and
#: validate_design_status (owner, 11 Dec), and sheet 2's 20 ready lines in the
#: planning and procurement packs (owner, 12 Dec rulings), and the lines that
#: meet the owner's standing policy of 12 Dec (POLICY P1 to P10, calls C1 to
#: C3): every line of the quantities pack (sheet 3), and crane_planning with the
#: chain whose steps are now all on; and, on the owner's word of 15 Dec ("do it all in one go"),
#: every line whose own check passed: each formula's example run through the calculator, each
#: chain run step by step, each knowledge and skill line's content found in the product. Kept off:
#: KEPT_OFF below. A line not listed here is not approved.
#: 26 Dec: a line whose stamp changed because the code under it was repaired left the set,
#: its words unchanged or not, and comes back on the owner's word only.
APPROVED_LINES = {
    "kernel:base": {
        "formulas": {"formula:arithmetic_step", "formula:backfill_volume", "formula:calendar_date_step",
            "formula:concrete_volume", "formula:cost_per_area", "formula:diaphragm_wall_panel_volume",
            "formula:excavation_volume", "formula:pe_unit_convert", "formula:productivity_rate",
            "formula:tolerance_check", "formula:unit_cost_total"},
        "knowledge": {"knowledge:construction_kb", "knowledge:cost_buildup_norms",
            "knowledge:iso_management_systems_risk_assets", "knowledge:market_prices_ksa",
            "knowledge:market_prices_uae", "knowledge:where_to_find_it"},
        "skills": set(),
        "chains": {"pit_dig_place_backfill"},
    },
    "kernel:commercial": {
        "formulas": {"formula:break_even_point", "formula:calculate_evm", "formula:calculate_interim_payment",
            "formula:calculate_payment", "formula:cost_plus_additions", "formula:interim_payment_to_date",
            "formula:roi_calculator",
            # the owner's word, 22 Dec
            "formula:labour_productivity_report_line", "formula:material_wastage_percent"},
        "knowledge": {"knowledge:boq_rate_card_reference", "knowledge:construction_catalog_rates_ksa_2025",
            "knowledge:construction_rates_gulf_ksa_2025", "knowledge:evm_thresholds_and_traffic_lights",
            "knowledge:indicative_rates_au_uk", "knowledge:procurement.interim_payment_flow"},
        "skills": {"skill:commercial.q1", "skill:commercial.q3", "skill:commercial.q4"},
        "chains": {"measured_quantity_to_productivity_line", "measured_work_to_certificate",
            "measured_work_to_payment_due", "risk_cost_to_return"},
    },
    "kernel:contracts": {
        # formula:enforce_critical_rules left the set 19 Dec (Job 4b) when its
        # words changed; back on the owner's word, 22 Dec.
        "formulas": {"formula:delay_damages_daily", "formula:enforce_critical_rules",
            "formula:generate_doc_number",
            "formula:next_ncr_status", "formula:score_risk"},
        "knowledge": {"knowledge:fidic_2017_administration", "knowledge:fidic_contracts_red_white",
            "knowledge:fidic_golden_principles", "knowledge:ksa_construction_authorities",
            "knowledge:procurement.change_management", "knowledge:supervision_proposal_structure",
            "knowledge:uae_authority_noc_workflow", "knowledge:wbdg_operations_maintenance"},
        "skills": {"skill:contracts.c1", "skill:contracts.c2", "skill:contracts.c3", "skill:contracts.c4",
            "skill:contracts.c5", "skill:contracts.c6", "skill:contracts.c7"},
        "chains": {"delay_range_to_damages_exposure"},
    },
    "kernel:planning": {
        "formulas": {"formula:cash_flow", "formula:cpm_network", "formula:crew_days_from_rate_row",
            "formula:crew_sizing", "formula:critical_path_float",
            "formula:electrical_installation_sequence", "formula:floor_cycle_progress",
            "formula:manhours_per_unit_from_source", "formula:manhours_scurve",
            "formula:monte_carlo_cost_percentiles", "formula:monte_carlo_percentiles", "formula:plumbing_flow_programme",
            "formula:productivity_benchmark", "formula:productivity_manpower_duration",
            "formula:progress_kpi", "formula:progress_quantity", "formula:rate_sources_side_by_side",
            "formula:supervision_ratio"},
        "knowledge": {"knowledge:diaphragm_wall.panel_sequence", "knowledge:earthworks.equipment_by_haul",
            "knowledge:earthworks.grader_volume_rate", "knowledge:earthworks.grading_area_rate",
            "knowledge:earthworks.loader_buckets_per_truck",
            "knowledge:earthworks.method_correction_lesson", "knowledge:earthworks.production_rates",
            "knowledge:equipment.cycle_production", "knowledge:equipment.fleet_study_hourly_rate",
            "knowledge:equipment.fleet_study_machines", "knowledge:equipment.machines_required",
            "knowledge:equipment.required_daily_rate", "knowledge:equipment.required_hourly_rate",
            "knowledge:equipment.shift_quantity", "knowledge:equipment.truck_cycle_time",
            "knowledge:highrise.pt_floor_five_day_cycle_chart", "knowledge:mep.commissioning_sequence",
            "knowledge:posttension.five_day_cycle", "knowledge:productivity.acrylic_emulsion_ceilings",
            "knowledge:productivity.blockwork_walls",
            "knowledge:productivity.ceiling_finishes_false_ceiling",
            "knowledge:productivity.ceiling_painting_common_areas",
            "knowledge:productivity.ceiling_plaster", "knowledge:productivity.ceramic_tiles_floors",
            "knowledge:productivity.ceramic_tiles_walls",
            "knowledge:productivity.emulsion_paint_walls_final_coat",
            "knowledge:productivity.epoxy_paint_ceilings", "knowledge:productivity.epoxy_paint_floors",
            "knowledge:productivity.floor_finishes_common_areas",
            "knowledge:productivity.internal_wall_plaster",
            "knowledge:productivity.wall_finishes_common_areas",
            "knowledge:productivity.wall_paint_primer_and_stucco",
            "knowledge:productivity_norms_planning_defaults", "knowledge:wbdg_project_management"},
        "skills": {"skill:planning.l1", "skill:planning.l2", "skill:planning.l3", "skill:planning.l4",
            "skill:planning.l5"},
        "chains": {"benchmark_rate_to_crews", "crew_plan_to_productivity", "programme_to_crew_productivity"},
    },
    "kernel:procurement": {
        "formulas": {"formula:bid_weighted_totals", "formula:crane_planning", "formula:evaluate_tender"},
        "knowledge": {"knowledge:procurement.tender_lifecycle", "knowledge:roads.heavy_lift_feasibility"},
        "skills": set(),
        "chains": {"rebar_mass_to_cranes_and_hire"},
    },
    "kernel:qaqc": {
        # formula:check_review_timeline and formula:validate_design_status left
        # the set 19 Dec (Job 4c) when their words changed; validate_design_status
        # is back on the owner's word, 22 Dec; check_review_timeline stays off.
        "formulas": {"formula:bim_clash_tolerance", "formula:compaction_control",
            "formula:concrete_curing_time", "formula:concrete_cylinders",
            "formula:concrete_maturity_strength", "formula:concrete_shrinkage",
            "formula:concrete_thermal_cracking_check", "formula:fineness_modulus",
            "formula:formwork_striking_time", "formula:grout_pressure_calc", "formula:laser_scan_accuracy",
            "formula:validate_design_status"},
        "knowledge": {"knowledge:compaction.aashto_t180_ref", "knowledge:compaction.acceptance",
            "knowledge:compaction.field_density", "knowledge:concrete.modulus_of_rupture_beam",
            "knowledge:concrete.split_cylinder_tensile", "knowledge:concrete.target_mean_strength",
            "knowledge:concrete.workability_water", "knowledge:design_review_procedure",
            "knowledge:earthworks.dry_density", "knowledge:earthworks.moisture_content",
            "knowledge:earthworks.sand_bulk_density", "knowledge:earthworks.sand_cone_hole_volume",
            "knowledge:earthworks.wet_density", "knowledge:iso_protective_coatings_corrosion",
            "knowledge:posttension.storage_checklist", "knowledge:rcc.compaction_95spd",
            "knowledge:rcc.mix_design", "knowledge:thermal.core_temp_limit",
            "knowledge:thermal.equilibrium_time", "knowledge:thermal.gradient_limit",
            "knowledge:thermal.ice_cost_coeff", "knowledge:thermal.mass_pour_mockup_peak_temperatures",
            "knowledge:thermal.monitoring_protocol", "knowledge:us_astm_construction_standards",
            "knowledge:wbdg_building_commissioning"},
        "skills": {"skill:qaqc.s1", "skill:qaqc.s2", "skill:qaqc.s3"},
        "chains": {"maturity_strength_to_striking"},
    },
    "kernel:safety": {
        "formulas": {"formula:case_rate_per_hours_worked", "formula:fall_arrest_force",
            "formula:guardrail_top_rail_height",
            "formula:scaffold_load_capacity"},
        "knowledge": {"knowledge:equipment.crane_rating_check",
            "knowledge:ground_improvement.dynamic_compaction_vibration_radius",
            "knowledge:osha_1926_crane_power_line_clearance", "knowledge:osha_1926_excavations",
            "knowledge:osha_1926_fall_protection", "knowledge:osha_1926_scaffolds",
            "knowledge:osha_1926_stairways_ladders", "knowledge:osha_focus_four_hazards",
            "knowledge:uae_fire_life_safety_code", "knowledge:us_ifc", "knowledge:us_nfpa_30_497_499",
            "knowledge:us_osha_1910"},
        "skills": {"skill:safety.s4", "skill:safety.s5", "skill:safety.s6"},
        "chains": {"ceiling_works_scaffold"},
    },
    "kernel:design": {
        # Seven formula lines left the set 26 Dec when the calculators stopped doing what
        # their words describe (a division by zero, an assumed soil weight, a unit declared
        # as currency); new words wait for the owner: dewatering_uplift_check,
        # foundation_bearing_pressure, modulus_of_elasticity_concrete, post_tensioning_force,
        # precast_beam_erection_check, slope_fos_simple, thermal_shrinkage_equivalence.
        # The chain support_reaction_to_pad_bearing is off with its bearing step.
        "formulas": {"formula:beam_deflection_cantilever_point_load",
                     "formula:beam_deflection_cantilever_udl",
                     "formula:beam_deflection_ss_point_load_midspan", "formula:beam_deflection_ss_udl",
                     "formula:beam_moment_fixed_udl", "formula:beam_moment_point_load",
                     "formula:carbon_footprint_concrete",
                     # Back on the owner's word, 26 Dec ("switch all the formulas on"): the lines
                     # whose words are still what the calculator does.
                     "formula:beam_moment_simple", "formula:beam_shear_simple",
                     "formula:concrete_mix_design_sg", "formula:concrete_mix_slip_form",
                     "formula:dewatering_well_point_spacing", "formula:shear_stress_check",
                     "formula:unit_weight_concrete"},
        "knowledge": {"knowledge:aci_318_metric_design_values", "knowledge:columns.coupler_rule",
            "knowledge:columns.high_strength", "knowledge:columns.value_engineering_grade_up",
            "knowledge:concrete.equivalent_temperature_drop", "knowledge:concrete.grade_selection",
            "knowledge:dewatering.method_selection", "knowledge:enabling.tech_limits",
            "knowledge:eu_eurocodes_basis_and_actions", "knowledge:eu_eurocodes_concrete_steel_composite",
            "knowledge:eu_eurocodes_geotechnical_seismic",
            "knowledge:eu_eurocodes_timber_masonry_aluminium", "knowledge:facade.sealant_joint_rules",
            "knowledge:foundation.dewatering_stop_floors", "knowledge:foundation.floor_counterweight",
            "knowledge:foundation.shrinkage_strip_1200mm", "knowledge:foundation.uplift_fos",
            "knowledge:foundation.uplift_pressure",
            "knowledge:foundation.uplift_remediation_tension_piles",
            "knowledge:ground_improvement.dynamic_compaction", "knowledge:ground_improvement.taxonomy",
            "knowledge:highrise.definition_contextual", "knowledge:iso_bim_information_management",
            "knowledge:iso_building_sustainability_service_life", "knowledge:ksa_saudi_building_code",
            "knowledge:roads.precast_ibeam_type4", "knowledge:roads.tunnel_cross_section",
            "knowledge:slabs.flat_vs_drophead", "knowledge:stabilization.taxonomy",
            "knowledge:steelwork.temporary_truss_min_fillet_weld", "knowledge:structure.axial_shortening",
            "knowledge:uae_abu_dhabi_building_code", "knowledge:uae_al_safat",
            "knowledge:uae_dubai_building_code", "knowledge:uae_estidama_pbrs_pcrs",
            "knowledge:us_ada_icc_a117_1", "knowledge:us_aisc_360", "knowledge:us_api_standards",
            "knowledge:us_asce_7", "knowledge:us_ashrae_90_1_62_1", "knowledge:us_fm_global",
            "knowledge:us_ibc_irc", "knowledge:us_iecc", "knowledge:us_ipc_imc_ifgc",
            "knowledge:us_nfpa_101", "knowledge:us_nfpa_13_72_70", "knowledge:wbdg_bim",
            "knowledge:wbdg_building_systems", "knowledge:wbdg_building_types_civilian",
            "knowledge:wbdg_design_objectives"},
        "skills": set(),
        "chains": {"poured_volume_to_embodied_carbon", "support_shear_to_section_shear_stress"},
    },
    "kernel:quantities": {
        "formulas": {"formula:concrete_mix_proportions", "formula:cost_buildup_concrete",
            "formula:cost_buildup_formwork", "formula:cost_buildup_rebar", "formula:crane_cost_estimate",
            "formula:cut_fill_balance", "formula:interior_finishes_takeoff",
            "formula:material_consumption", "formula:mobilization_cost_estimate", "formula:rebar_by_area",
            "formula:rebar_weight", "formula:resource_line_cost"},
        "knowledge": {"knowledge:asphalt.bitumen_budget", "knowledge:asphalt.bitumen_content",
            "knowledge:asphalt.compaction_trial_30m", "knowledge:asphalt.haul_ton_km",
            "knowledge:asphalt.marshall_stiffness", "knowledge:asphalt.material_overconsumption",
            "knowledge:asphalt.material_stock", "knowledge:asphalt.paving_hours",
            "knowledge:asphalt.plant_layout", "knowledge:asphalt.rolling_rules",
            "knowledge:asphalt.theoretical_bitumen", "knowledge:boq_units_of_measurement",
            "knowledge:cesmm4_classification_guide", "knowledge:earthworks.compacted_material",
            "knowledge:earthworks.compaction_water", "knowledge:earthworks.fill_layers",
            "knowledge:earthworks.material_properties_table", "knowledge:earthworks.swelling_factor",
            "knowledge:interior_finishes_process"},
        "skills": {"skill:quantities.q2", "skill:quantities.q5"},
        "chains": {"slab_concrete_to_certificate_due", "slab_concrete_to_price", "slab_rebar_to_price"},
    },
}


#: Owner, 26 Dec ("Switch all the formulas on by subject and related teaching"): the
#: lines switched off on 26 Dec whose words still hold against their calculators, every figure
#: in them run (twelve of them came on with #1096 too). A line with a sentence the calculator no
#: longer bears (a refusal, a default or a division by zero it no longer has), a chain with such
#: a step, formula:modulus_of_rupture, the never-approved lines and the three dropped from sheet 1
#: stay off here.
APPROVED_26_DEC = {
    "kernel:design": {
        "formulas": {"formula:beam_moment_simple", "formula:composite_column_design",
                     "formula:concrete_mix_design_sg", "formula:concrete_mix_slip_form",
                     "formula:dewatering_well_point_spacing", "formula:shear_stress_check",
                     "formula:unit_weight_concrete"},
        "knowledge": {"knowledge:concrete.equivalent_temperature_drop", "knowledge:foundation.dewatering_stop_floors",
                      "knowledge:foundation.uplift_fos"}},
    "kernel:procurement": {"chains": {"net_chart_capacity_to_cranes_needed"}},
    "kernel:qaqc": {"formulas": {"formula:concrete_shrinkage"},
                    "knowledge": {"knowledge:concrete.modulus_of_rupture_beam",
                                  "knowledge:concrete.split_cylinder_tensile"}},
    "kernel:safety": {"formulas": {"formula:crane_lift_capacity", "formula:wind_load_on_formwork"},
                      "chains": {"rebar_bundle_to_crane_lift"}},
}
for _kernel, _parts in APPROVED_26_DEC.items():
    for _part, _ids in _parts.items():
        APPROVED_LINES.setdefault(_kernel, {}).setdefault(_part, set()).update(_ids)


#: Owner, 26 Dec ("Switch all the formulas on by subject and related teaching"): the lines
#: whose words were written again to what the calculator returns (every figure run), the two
#: chains that run two of them, and the lines never
#: approved before whose words were run and hold.
APPROVED_26_DEC_TRUE_WORDS = {
    "kernel:design": {"formulas": {f"formula:{f}" for f in (
        "wind_pressure", "seismic_base_shear", "live_load_reduction", "rc_beam_moment_capacity",
        "rc_beam_shear_capacity", "slab_thickness_min", "column_axial_capacity", "masonry_wall_capacity",
        "steel_tension_capacity", "weld_capacity", "beam_reactions", "beam_governing_moment",
        "post_tensioning_force", "precast_beam_erection_check", "foundation_bearing_pressure",
        "dewatering_uplift_check", "beam_shear_simple", "thermal_shrinkage_equivalence", "slope_fos_simple")},
        "chains": {"support_reaction_to_pad_bearing", "support_shear_to_section_shear_stress"}},
    "kernel:qaqc": {"formulas": {"formula:modulus_of_rupture", "formula:check_review_timeline"},
                    "chains": {"maturity_strength_to_early_flexural"}},
    "kernel:commercial": {"formulas": {"formula:leed_points_estimate", "formula:material_stock_reconciliation"},
                          "chains": {"stock_reconciliation_to_wastage"}},
    "kernel:safety": {"formulas": {"formula:fall_clearance"}},
}
for _kernel, _parts in APPROVED_26_DEC_TRUE_WORDS.items():
    for _part, _ids in _parts.items():
        APPROVED_LINES.setdefault(_kernel, {}).setdefault(_part, set()).update(_ids)

#: Owner, 26 Dec: the three calculators rebuilt (the lap's rule of thumb with no code and both
#: ACI confinement ends, the AISC bolt body area, the concrete modulus in MPa with EC2) and
#: their lines written to what they now return.
for _id in ("formula:rebar_lap_length", "formula:bolt_shear_capacity", "formula:modulus_of_elasticity_concrete"):
    APPROVED_LINES["kernel:design"]["formulas"].add(_id)

#: Owner, 27 Dec ("these too"): the two chains he had dropped from sheet 1 are on, each
#: figure of their examples run on two sets; with workflow:cde_post_rfi nothing is left off.
APPROVED_LINES["kernel:base"].setdefault("chains", set()).add("package_cost_per_area")
APPROVED_LINES["kernel:contracts"].setdefault("chains", set()).add("monthly_values_to_delay_damages")


_P7 = "Packages are distributed at least 7 calendar days before the workshop."


@pytest.mark.parametrize("kernel,line_id,formula,inputs,want,words", [
    # never approved before 26 Dec: each sentence of the words, run on two sets of figures
    ("kernel:commercial", "formula:leed_points_estimate", "leed_points_estimate", {"points": 39},
     {"certification_level": "Not certified"}, "not certified below 40"),
    ("kernel:commercial", "formula:leed_points_estimate", "leed_points_estimate", {"points": 40},
     {"certification_level": "Certified"}, "Certified from 40 points"),
    ("kernel:commercial", "formula:leed_points_estimate", "leed_points_estimate", {"points": 59},
     {"certification_level": "Silver"}, "Silver from 50"),
    ("kernel:commercial", "formula:leed_points_estimate", "leed_points_estimate", {"points": 60},
     {"certification_level": "Gold"}, "Gold from 60"),
    ("kernel:commercial", "formula:leed_points_estimate", "leed_points_estimate", {"points": 80},
     {"certification_level": "Platinum"}, "Platinum from 80"),
    ("kernel:commercial", "formula:material_stock_reconciliation", "material_stock_reconciliation",
     {"opening_stock": 45, "receipts": 260, "closing_stock": 38, "accounted_for": 255, "allowed_wastage_percent": 2.5},
     {"sub_total": 305.0, "consumption": 267.0, "wastage": 12.0}, "less the closing stock is the consumption"),
    ("kernel:commercial", "formula:material_stock_reconciliation", "material_stock_reconciliation",
     {"opening_stock": 120, "receipts": 500, "closing_stock": 100, "accounted_for": 510, "allowed_wastage_percent": 3},
     {"sub_total": 620.0, "consumption": 520.0, "wastage": 10.0}, "the excess over it"),
    ("kernel:commercial", "formula:material_stock_reconciliation", "material_stock_reconciliation",
     {"opening_stock": 45, "receipts": 260, "closing_stock": 38, "accounted_for": 255},
     {"excess_wastage_percent": None}, "none is ever assumed"),
    ("kernel:qaqc", "formula:check_review_timeline", "check_review_timeline",
     {"distribution_date": "20261101", "workshop_date": "2026-11-05", "procedure_text": _P7},
     {"distribution_period_days": 4, "compliant": False}, "20261101 and the week date 2026-W44-7 are read as the same day"),
    ("kernel:qaqc", "formula:check_review_timeline", "check_review_timeline",
     {"distribution_date": "2026-W44-7", "workshop_date": "2026-11-05", "procedure_text": _P7},
     {"distribution_period_days": 4}, "20261101 and the week date 2026-W44-7 are read as the same day"),
    ("kernel:qaqc", "formula:check_review_timeline", "check_review_timeline",
     {"distribution_date": "2026-W44", "workshop_date": "2026-11-05", "procedure_text": _P7},
     {"distribution_period_days": 10, "compliant": True}, "2026-W44, is read as the Monday of that week"),
    ("kernel:qaqc", "formula:check_review_timeline", "check_review_timeline",
     {"distribution_date": "2026110199", "workshop_date": "2026-11-05", "procedure_text": _P7},
     {"distribution_period_days": 4}, "such as 2026110199, which is read as 2026-11-01"),
    ("kernel:safety", "formula:fall_clearance", "fall_clearance",
     {"anchor_height_above_lower_level_m": 8, "lanyard_length_m": 1.5, "deceleration_distance_m": 1.0,
      "harness_ring_height_above_feet_m": 1.5}, {"clearance_left_m": 4.0, "reaches_lower_level": False},
     "less the lanyard, the deceleration distance and the height of the harness ring above the feet"),
    ("kernel:safety", "formula:fall_clearance", "fall_clearance",
     {"anchor_height_above_lower_level_m": 5, "lanyard_length_m": 1.8, "deceleration_distance_m": 1.75,
      "harness_ring_height_above_feet_m": 1.5, "safety_margin_m": 1.0},
     {"distance_needed_below_anchor_m": 6.05, "reaches_lower_level": True}, "with any harness stretch and safety margin given"),
])
def test_a_line_never_approved_before_says_what_its_calculator_returns(shipped, kernel, line_id, formula, inputs,
                                                                       want, words):
    assert words in _purpose(shipped[kernel], line_id)
    status, result = _calc(formula, dict(inputs))
    assert status == "success", result
    assert {k: result[k] for k in want} == pytest.approx(want), result


@pytest.mark.parametrize("inputs,refused", [
    ({"distribution_date": "2026-305"}, True), ({"distribution_date": "01/11/2026"}, True),
    ({"procedure_text": "Packages are distributed at least 5 working days before the workshop."}, True),
    ({"procedure_text": "Packages are distributed at least 3 calendar days before the workshop."}, False),
])
def test_the_review_timeline_refuses_and_judges_what_its_words_say(shipped, inputs, refused):
    words = _purpose(shipped["kernel:qaqc"], "formula:check_review_timeline")
    assert "such as 2026-305 and 01/11/2026" in words and "a period in working days is not judged" in words
    status, result = _calc("check_review_timeline", dict({"distribution_date": "2026-11-01", "workshop_date": "2026-11-05",
                                                          "procedure_text": _P7}, **inputs))
    assert (status != "success") is refused, result
    if not refused:
        assert result["compliant"] is True and result["distribution_period_days"] == 4


_COMPOSITE = {"column_diameter_mm": 600, "steel_area_mm2": 10000, "rebar_area_mm2": 3000,
              "concrete_grade_n_mm2": 60, "steel_fy_mpa": 355, "rebar_fy_mpa": 500}


@pytest.mark.parametrize("load,carries", [(8000, "A or B"), (12000, "A"), (20000, "NEITHER")])
def test_the_composite_column_figures_of_its_words_are_what_it_returns(design, load, carries):
    # A line back on by the owner's word of 26 Dec: each figure in its words is a run.
    words = _purpose(design, "formula:composite_column_design")
    status, result = _calc("composite_column_design", dict(_COMPOSITE, axial_load_kn=load))
    assert status == "success", result
    assert result["option_a"]["capacity_kn"] == _signed_after(words, "A is ")
    assert result["option_b"]["capacity_kn"] == _signed_after(words, "kN and B ")
    assert result["sections_carrying_the_load"] == carries and f"at {load} kN {carries}" in words


@pytest.mark.parametrize("part", ["formulas", "skills", "knowledge", "chains"])
def test_exactly_the_owner_approved_pack_lines_are_approved(shipped, part):
    # Every part of every pack: the approved lines are exactly the pinned set
    # (owner approved, 5 Dec, stage 1, plus the two chains approved earlier).
    for kernel, pack in shipped.items():
        approved = {line["id"] for line in pack[part] if line["approved"]}
        assert approved == APPROVED_LINES.get(kernel, {}).get(part, set()), kernel


@pytest.mark.parametrize("part", ["formulas", "skills"])
def test_shipped_pack_has_every_formula_and_skill_of_its_kernel(shipped, entries, part):
    for kernel, pack in shipped.items():
        owned = kp.owned_ids(kernel, entries)[part]
        # every discipline kernel owns formulas; a skill only where its manifest declares
        # one (the base pack owns none, its own test below; a kernel may declare none)
        if kernel in entries and part == "formulas":
            assert owned, f"{kernel} owns no {part}"
        assert sorted(line["id"] for line in pack[part]) == sorted(owned)


@pytest.mark.parametrize("part,index", [("formulas", 0), ("formulas", 5), ("skills", 1)])
def test_a_missing_line_of_an_owned_id_is_refused(pack, entries, part, index):
    gone = pack[part].pop(index)["id"]
    assert any(f"no line for {gone}" in p for p in kp.problems(pack, entries))


@pytest.mark.parametrize("part,stranger", [("formulas", "formula:concrete_volume"),
                                           ("skills", "skill:planning.p1")])
def test_a_line_for_an_id_the_kernel_does_not_own_is_refused(pack, entries, part, stranger):
    if stranger not in entries:
        stranger = next(i for i, e in entries.items() if e["kind"] == part[:-1]
                        and i not in [line["id"] for line in pack[part]])
    pack[part].append(dict(copy.deepcopy(pack[part][0]), id=stranger))
    assert any(f"a line for {stranger}" in p for p in kp.problems(pack, entries))


@pytest.mark.parametrize("where", ["knowledge", "neighbour", "step"])
def test_every_id_a_pack_names_must_exist(pack, entries, where):
    ghost = "formula:no_such_formula_x" if where != "knowledge" else "knowledge:no_such_entry_x"
    if where == "knowledge":
        pack["knowledge"][0]["id"] = ghost
    elif where == "neighbour":
        pack["formulas"][1]["not_to_be_confused_with"][0]["id"] = ghost
    else:
        pack["chains"][1]["steps"][1]["formula"] = ghost
    assert any(ghost in p for p in kp.problems(pack, entries))


@pytest.mark.parametrize("harmless", ["none", "lines_reordered", "all_approved"])
def test_the_shipped_pack_has_no_problem_before_it_is_broken(pack, entries, harmless):
    # the negative of every refusal above: the unbroken input passes, and so
    # do changes no check is about (line order, the approved flag)
    if harmless == "lines_reordered":
        for part in kp.LINE_PARTS:
            pack[part].reverse()
    elif harmless == "all_approved":
        for _part, line in kp._lines(pack):
            line["approved"] = True
    assert kp.problems(pack, entries) == []


@pytest.mark.parametrize("break_it,where", [
    ("extra_key", "pack: Additional properties"),
    ("approved_word", "formulas/0/approved: "),
])
def test_a_pack_off_the_schema_gives_the_schema_fault_alone(pack, entries, break_it, where):
    # a pack off the schema is not read further: a later fault it also has
    # (a missing line of an owned formula) is not reported until the schema
    # fault is put right
    gone = pack["formulas"].pop(3)["id"]
    assert any(f"no line for {gone}" in p for p in kp.problems(pack, entries))
    if break_it == "extra_key":
        pack["notes"] = "free text"
    else:
        pack["formulas"][0]["approved"] = "yes"
    found = kp.problems(pack, entries)
    assert found == kp.schema_problems(pack) and found, found
    assert any(p.startswith(where) for p in found), found
    assert not any(gone in p for p in found), found


@pytest.mark.parametrize("chain_id,step,name,output", [
    ("slab_concrete_to_price", 1, "quantity_m3", "net_volume_m3"),         # m3 -> m3: still agrees
    ("slab_rebar_to_price", 2, "quantity_kg", "total_mass_kg"),             # kg -> kg: agrees
    ("slab_concrete_to_price", 1, "quantity_m3", "value"),                 # value is declared m3
])
def test_linked_units_that_agree_pass(pack, entries, chain_id, step, name, output):
    chain = _chain(pack, chain_id)
    chain["steps"][step]["inputs"][name] = {"from": {"step": step - 1, "output": output}}
    assert kp._chain_problems(chain, entries) == []


@pytest.mark.parametrize("chain_id,step,name,output,unit_out", [
    ("slab_rebar_to_price", 2, "quantity_kg", "total_mass_t", "t"),        # t into kg
    ("slab_concrete_to_price", 1, "cement_price_per_t", "volume_m3", "m3"),  # a volume into a price
])
def test_linked_units_that_disagree_are_refused(pack, entries, chain_id, step, name, output, unit_out):
    chain = _chain(pack, chain_id)
    chain["steps"][step]["inputs"][name] = {"from": {"step": step - 1, "output": output}}
    found = kp._chain_problems(chain, entries)
    assert any(f"unit {unit_out!r} of {output} does not agree" in p for p in found), found


@pytest.mark.parametrize("chain_id,step,name,output", [
    ("slab_rebar_to_price", 2, "quantity_kg", "quantity"),                 # output with no unit
    ("slab_concrete_to_price", 1, "quantity_m3", "waste_not_given"),       # output with no unit
])
def test_a_link_with_an_undeclared_unit_cannot_be_checked(pack, entries, chain_id, step, name, output):
    chain = _chain(pack, chain_id)
    chain["steps"][step]["inputs"][name] = {"from": {"step": step - 1, "output": output}}
    assert any("not declared on both sides" in p for p in kp._chain_problems(chain, entries))


@pytest.mark.parametrize("chain_id,src", [("slab_rebar_to_price", 2), ("slab_concrete_to_price", 1)])
def test_a_link_from_the_same_or_a_later_step_is_refused(pack, entries, chain_id, src):
    chain = _chain(pack, chain_id)
    last = len(chain["steps"]) - 1
    name = next(k for k, v in chain["steps"][last]["inputs"].items() if isinstance(v, dict))
    chain["steps"][last]["inputs"][name]["from"]["step"] = src
    assert any("not an earlier step" in p for p in kp._chain_problems(chain, entries))


@pytest.mark.parametrize("chain_id,bad_input", [("slab_rebar_to_price", "area_mm2"),
                                                ("slab_concrete_to_price", "length_ft")])
def test_an_input_the_formula_does_not_take_is_refused(pack, entries, chain_id, bad_input):
    chain = _chain(pack, chain_id)
    chain["steps"][0]["inputs"][bad_input] = 1
    assert any(f"takes no input {bad_input!r}" in p for p in kp._chain_problems(chain, entries))


@pytest.mark.parametrize("chain_id", ["slab_concrete_to_price", "slab_rebar_to_price"])
def test_a_chain_of_one_formula_is_refused_by_the_schema(pack, chain_id):
    index = [c["id"] for c in pack["chains"]].index(chain_id)
    pack["chains"][index]["steps"] = pack["chains"][index]["steps"][:1]
    found = kp.schema_problems(pack)
    assert [p for p in found if p.startswith("chains/")] and         all(p.startswith(f"chains/{index}/steps") for p in found if p.startswith("chains/")), found


@pytest.mark.parametrize("keep", [0, 1])
def test_a_pack_with_fewer_than_two_chains_is_refused(pack, entries, keep):
    # the design: two or three worked chains per pack; the shipped two pass
    assert kp.schema_problems(pack) == []
    pack["chains"] = pack["chains"][:keep]
    found = kp.problems(pack, entries)
    assert any(p.startswith("chains: ") for p in found), found


@pytest.mark.parametrize("ghost", ["formula:no_such_formula_x", "knowledge:"])
def test_running_a_chain_with_a_step_that_is_not_a_formula_raises(pack, entries, ghost):
    if ghost == "knowledge:":
        ghost = pack["knowledge"][0]["id"]                     # exists, but not a formula
    chain = copy.deepcopy(_chain(pack, "slab_rebar_to_price"))
    chain["steps"][0]["formula"] = ghost
    with pytest.raises(kp.KernelPackError, match=r"steps/0: .* is not a catalogue formula"):
        kp.run_chain(chain, entries)


@pytest.mark.parametrize("kind", ["missing", "a_file"])
def test_load_without_a_packs_directory_raises(tmp_path, kind):
    root = tmp_path / "nowhere"
    if kind == "a_file":
        root.write_text("{}", encoding="utf-8")
    with pytest.raises(kp.KernelPackError, match="no kernel packs directory"):
        kp.load(str(root))


@pytest.mark.parametrize("chain_id", ["slab_concrete_to_price", "slab_rebar_to_price"])
def test_example_figures_are_what_the_formulas_give(pack, entries, chain_id):
    chain = _chain(pack, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 2)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0]


@pytest.mark.parametrize("chain_id,figure,factor", [("slab_concrete_to_price", 0, 2.0),
                                                     ("slab_rebar_to_price", 1, 0.5)])
def test_a_changed_input_changes_the_figures(pack, entries, chain_id, figure, factor):
    chain = _chain(pack, chain_id)
    first = chain["steps"][0]["inputs"]
    key = next(k for k, v in first.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
               and k not in ("waste_percent", "bar_diameter_mm"))
    first[key] = first[key] * factor
    found = kp.example_problems(chain, entries)
    assert any(f"step {chain['example'][figure]['step']} {chain['example'][figure]['output']}" in p
               for p in found), found


def test_a_refused_step_names_the_step(pack, entries):
    chain = _chain(pack, "slab_rebar_to_price")
    chain["steps"][0]["inputs"]["spacing_mm"] = -5
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and "steps/0" in found[0]


@pytest.mark.parametrize("written,computed,agrees", [
    (6094.0, 6094.35, True),     # rounded to four significant digits
    (6096.0, 6094.35, False),    # off by more than half the fourth digit
    (1065.38, 1065.38, True),
    (1066.0, 1065.38, False),
    (0.0, 0.0, True),
    (0.1, 0.0, False),
])
def test_rounding_of_a_written_figure(written, computed, agrees):
    assert kp._agrees(written, computed) is agrees


def test_a_figure_that_is_not_a_number_never_agrees():
    assert kp._agrees(1.0, True) is False
    assert kp._agrees(1.0, None) is False


def _changed_facts(entries, target):
    changed = dict(entries)
    entry = copy.deepcopy(entries[target])
    entry["name"] = entry["name"] + " (renamed in code)"
    changed[target] = entry
    return changed


@pytest.mark.parametrize("target,stale_line", [
    ("formula:rebar_weight", "formulas/formula:rebar_weight"),
    ("skill:quantities.q5", "skills/skill:quantities.q5"),
])
def test_a_line_whose_facts_changed_is_stale_and_drops_back(pack, entries, target, stale_line):
    assert kp.stale(pack, entries) == []
    for _part, line in kp._lines(pack):
        line["approved"] = True
    changed = _changed_facts(entries, target)
    gone = kp.stale(pack, changed)
    assert stale_line in gone
    assert stale_line not in kp.approved_lines(pack, changed)
    assert stale_line in kp.approved_lines(pack, entries)
    restamped = kp.stamp(pack, changed)
    assert stale_line in restamped and kp.stale(pack, changed) == []
    assert stale_line not in kp.approved_lines(pack, changed), "a re-stamp clears approved"


def _changed_field(entries, target, field, value):
    changed = dict(entries)
    entry = copy.deepcopy(entries[target])
    entry[field] = value
    changed[target] = entry
    return changed


@pytest.mark.parametrize("target,field,value,stale_line", [
    # what a skill line restates: when the skill is not to be used
    ("skill:quantities.q2", "when_not", "nothing; it re-measures every quantity itself.",
     "skills/skill:quantities.q2"),
    ("skill:quantities.q5", "when_to_use", "another use.", "skills/skill:quantities.q5"),
    # the same fields of a formula and of a knowledge entry
    ("formula:rebar_weight", "when_not", "never.", "formulas/formula:rebar_weight"),
    ("formula:rebar_weight", "when_to_use", "another use.", "formulas/formula:rebar_weight"),
    ("formula:rebar_weight", "standard", "another standard", "formulas/formula:rebar_weight"),
    ("formula:rebar_weight", "examples", [{"said": "x"}], "formulas/formula:rebar_weight"),
    ("knowledge:boq_units_of_measurement", "when_not", "never.", "knowledge/knowledge:boq_units_of_measurement"),
    # what feeds what is a fact of the id, for a skill as it already is for a formula
    ("skill:quantities.q2", "fed_by", ["formula:a_new_formula"], "skills/skill:quantities.q2"),
    ("skill:quantities.q5", "feeds", ["formula:a_new_formula"], "skills/skill:quantities.q5"),
])
def test_a_line_goes_stale_when_anything_the_catalogue_shows_for_its_id_changes(pack, entries, target, field,
                                                                                value, stale_line):
    _approve_all(pack)
    assert entries[target][field] != value
    changed = _changed_field(entries, target, field, value)
    assert stale_line in kp.stale(pack, changed)
    assert stale_line not in kp.approved_lines(pack, changed)
    assert stale_line in kp.approved_lines(pack, entries)
    assert stale_line in kp.stamp(pack, changed), "a re-stamp clears approved"
    assert stale_line not in kp.approved_lines(pack, changed)


@pytest.mark.parametrize("target,field,value", [
    # kept ABOUT the entry: a line is not unapproved by them
    ("formula:rebar_weight", "stamps", {"verified": "x", "tested": "y", "approved": "z"}),
    ("formula:rebar_weight", "gaps", ["another gap"]),
    ("skill:quantities.q2", "stamps", {"verified": "x", "tested": None, "approved": None}),
    ("skill:quantities.q5", "gaps", []),
])
def test_a_line_stays_approved_when_only_what_is_kept_about_its_id_changes(pack, entries, target, field, value):
    _approve_all(pack)
    assert entries[target][field] != value
    changed = _changed_field(entries, target, field, value)
    assert kp.stale(pack, changed) == []
    assert kp.approved_lines(pack, changed) == kp.approved_lines(pack, entries)


def _procedure(hat_name, proc_id):
    from app.agents import catalog

    for hat in catalog.list_hats():
        if hat.discipline.value == hat_name:
            for proc in hat.playbook.procedures:
                if proc.id == proc_id:
                    return proc
    raise AssertionError((hat_name, proc_id))


@pytest.mark.parametrize("skill,field,value", [
    ("q2", "steps", ["re-measure every item from the drawings"]),
    ("q2", "done_when", "never."),
    ("q5", "steps", []),
    ("q5", "refusals", "nothing; it corrects every row itself."),
])
def test_a_skill_line_goes_stale_when_the_procedure_behind_it_changes(monkeypatch, pack, entries, skill, field,
                                                                     value):
    """The manifest's procedure holds more than the catalogue entry shows
    (its steps, when it is done); a skill line restates them."""
    _approve_all(pack)
    where = f"skills/skill:quantities.{skill}"
    proc = _procedure("quantities", skill)
    assert getattr(proc, field) != value and kp.stale(pack, entries) == []
    monkeypatch.setattr(proc, field, value)
    assert kp.stale(pack, entries) == [where]
    assert where not in kp.approved_lines(pack, entries)
    assert kp.stamp(pack, entries) == [where]
    assert where not in kp.approved_lines(pack, entries), "a re-stamp clears approved"


@pytest.mark.parametrize("entry,behind", [
    ({"id": "skill:quantities.q2", "code": {"hat": "quantities", "procedure": "q2"}}, "q2"),
    ({"id": "skill:quantities.q5", "code": {"hat": "quantities", "procedure": "q5"}}, "q5"),
    ({"id": "formula:rebar_weight", "code": {"tool": "construction_calc"}}, None),
    ({"id": "x", "code": None}, None),
    ({"id": "x"}, None),
])
def test_procedure_behind_is_the_manifests_procedure_whole_or_none(entry, behind):
    found = kp.procedure_behind(entry)
    if behind is None:
        assert found is None
    else:
        proc = _procedure("quantities", behind)
        # Whole but runs_on and example, which the catalogue shows as the
        # entry's own fed_by and examples.
        assert found == proc.model_dump(mode="json", exclude={"runs_on", "example"})
        assert "runs_on" not in found and "example" not in found
        assert found["id"] == behind and found["steps"] and found["refusals"]


@pytest.mark.parametrize("code", [{"hat": "quantities", "procedure": "no_such_procedure"},
                                  {"hat": "no_such_hat", "procedure": "q2"},
                                  {"procedure": "q2"}])
def test_procedure_behind_refuses_a_procedure_the_hats_do_not_hold(code):
    with pytest.raises(kp.KernelPackError, match="the hats hold no procedure"):
        kp.procedure_behind({"id": "skill:x", "code": code})


@pytest.mark.parametrize("target", ["formula:rebar_weight", "skill:quantities.q2",
                                    "knowledge:boq_units_of_measurement", "kernel:quantities"])
def test_code_facts_hold_everything_the_catalogue_shows_for_the_id(entries, target):
    entry = entries[target]
    facts = kp.code_facts(entry)
    assert set(facts["catalogue"]) == set(entry) - set(kp.NOT_FACTS)
    assert all(facts["catalogue"][k] == json.loads(json.dumps(entry[k])) for k in facts["catalogue"])
    assert ("procedure" in facts) == (entry["kind"] == "skill")
    assert facts["inputs"] == json.loads(json.dumps(entry["inputs"]))


def test_a_chain_goes_stale_when_any_of_its_formulas_changes(pack, entries):
    changed = _changed_facts(entries, "formula:cost_buildup_rebar")
    gone = kp.stale(pack, changed)
    assert "chains/slab_rebar_to_price" in gone
    assert "chains/slab_concrete_to_price" not in gone


@pytest.mark.parametrize("ids", [["formula:rebar_weight"], ["formula:rebar_by_area", "formula:rebar_weight"]])
def test_fingerprint_follows_the_facts(entries, ids):
    first = kp.fingerprint(entries, ids)
    assert first == kp.fingerprint(entries, ids)
    assert first != kp.fingerprint(_changed_facts(entries, ids[-1]), ids)


def test_fingerprint_of_an_unknown_id_raises(entries):
    with pytest.raises(kp.KernelPackError):
        kp.fingerprint(entries, ["formula:no_such_formula_x"])


@pytest.mark.parametrize("name,body", [("quantities.json", {"schema": "kernel-pack/1"}),
                                       ("planning.json", None)])
def test_load_refuses_a_broken_or_misplaced_pack(tmp_path, shipped, name, body):
    shutil_src = kp.packs_dir()
    with open(os.path.join(shutil_src, kp.SCHEMA_FILE), encoding="utf-8") as f:
        (tmp_path / kp.SCHEMA_FILE).write_text(f.read(), encoding="utf-8")
    doc = body if body is not None else shipped["kernel:quantities"]
    (tmp_path / name).write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(kp.KernelPackError) as err:
        kp.load(str(tmp_path))
    assert name in str(err.value)


# -- the commercial pack ---------------------------------------------------------------

@pytest.fixture()
def commercial(shipped):
    return copy.deepcopy(shipped["kernel:commercial"])


@pytest.mark.parametrize("chain_id", ["measured_work_to_certificate", "risk_cost_to_return"])
def test_commercial_example_figures_are_what_the_formulas_give(commercial, entries, chain_id):
    chain = _chain(commercial, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


@pytest.mark.parametrize("quantity,limit,retention,due,capped", [
    (1850, 7500, 7500.0, 27125.0, True),      # the shipped example: 10% of the work is over the limit
    (1850, 9000, 7862.5, 26762.5, False),     # a higher limit: 10% of the work, materials carry none
    (1850, None, 7862.5, 26762.5, False),     # no limit given: the full rate
    (1000, 7500, 4250.0, -5750.0, False),     # earlier certificates paid more than is now due
])
def test_commercial_measured_value_feeds_the_certificate(commercial, entries, quantity, limit, retention, due, capped):
    chain = _chain(commercial, "measured_work_to_certificate")
    chain["steps"][0]["inputs"]["quantity"] = quantity
    if limit is None:
        del chain["steps"][1]["inputs"]["retention_limit"]
    else:
        chain["steps"][1]["inputs"]["retention_limit"] = limit
    first, second = kp.run_chain(chain, entries)
    assert first["total_cost"] == quantity * 42.5
    assert second["gross_to_date"] == first["total_cost"] + 6000
    assert second["retention_to_date"] == retention
    assert second["amount_due"] == due
    assert second["retention_limit_reached"] is capped


@pytest.mark.parametrize("gain", [560000, 500000])          # a gain above and one below the cost
def test_commercial_return_is_taken_against_the_80th_percentile(commercial, entries, gain):
    chain = _chain(commercial, "risk_cost_to_return")
    chain["steps"][1]["inputs"]["gain"] = gain
    first, second = kp.run_chain(chain, entries)
    p80 = first["p80"]
    assert first["p50"] < p80 < first["p90"]
    assert second["net_profit"] == round(gain - p80, 2)
    assert second["roi_percent"] == round((gain - p80) / p80 * 100, 2)
    assert (second["roi_percent"] < 0) is (gain < p80)


@pytest.mark.parametrize("seed", [7, 8])
def test_commercial_risk_step_gives_the_same_percentile_for_the_same_seed(commercial, entries, seed):
    chain = _chain(commercial, "risk_cost_to_return")
    chain["steps"][0]["inputs"]["seed"] = seed
    once, again = kp.run_chain(chain, entries)[0], kp.run_chain(chain, entries)[0]
    assert once["p80"] == again["p80"]
    other = copy.deepcopy(chain)
    other["steps"][0]["inputs"]["seed"] = seed + 100
    assert kp.run_chain(other, entries)[0]["p80"] != once["p80"]


@pytest.mark.parametrize("chain_id,step,name,output,expect", [
    ("measured_work_to_certificate", 1, "retention_percent", "total_cost",
     "unit 'currency' of total_cost does not agree with unit '%'"),          # money into a rate
    ("risk_cost_to_return", 1, "gain", "probability_within_most_likely_percent",
     "gives no output 'probability_within_most_likely_percent'"),            # a percent the code returns, off the card
    ("risk_cost_to_return", 1, "cost", "min_trial",
     "gives no output 'min_trial'"),                                         # returned, but not on the card
])
def test_commercial_a_link_the_cards_do_not_bear_is_refused(commercial, entries, chain_id, step, name, output, expect):
    chain = _chain(commercial, chain_id)
    assert kp._chain_problems(chain, entries) == []
    chain["steps"][step]["inputs"][name] = {"from": {"step": step - 1, "output": output}}
    found = kp._chain_problems(chain, entries)
    assert any(expect in p for p in found), found


# -- the safety pack -------------------------------------------------------------------

@pytest.fixture()
def safety(shipped):
    return copy.deepcopy(shipped["kernel:safety"])


@pytest.mark.parametrize("dropped", ["formula:crane_lift_capacity", "formula:wind_load_on_formwork"])
def test_safety_pack_holds_a_line_for_every_formula_its_kernel_owns(safety, entries, dropped):
    assert kp.problems(safety, entries) == []
    safety["formulas"] = [line for line in safety["formulas"] if line["id"] != dropped]
    found = kp.problems(safety, entries)
    assert found == [f"formulas: no line for {dropped}, which the kernel owns"], found


@pytest.mark.parametrize("chain_id", ["rebar_bundle_to_crane_lift", "ceiling_works_scaffold"])
def test_safety_example_figures_are_what_the_formulas_give(safety, entries, chain_id):
    chain = _chain(safety, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


@pytest.mark.parametrize("quantity,passed,over_net", [
    (100, True, False),       # the shipped example: well inside the default limit
    (200, False, False),      # inside the net capacity, above the 85% default limit
    (250, False, True),       # above the net capacity: fails with the reason
])
def test_safety_bundle_mass_is_the_crane_load(safety, entries, quantity, passed, over_net):
    chain = _chain(safety, "rebar_bundle_to_crane_lift")
    chain["steps"][0]["inputs"]["quantity"] = quantity
    first, second = kp.run_chain(chain, entries)
    assert first["total_mass_t"] == round(first["total_mass_kg"] / 1000, 4)
    assert second["net_capacity_t"] == 12 - 1.5
    assert second["utilization_percent"] == round(first["total_mass_t"] / 10.5 * 100, 2)
    assert second["passed"] is passed
    assert ("reason" in second) is over_net


@pytest.mark.parametrize("area,perimeter,duty,kpa", [
    (120, 46, "light", 1.2),  # the shipped example
    (60, 32, "heavy", 3.6),   # another room set and duty
])
def test_safety_ceiling_area_is_the_scaffold_platform(safety, entries, area, perimeter, duty, kpa):
    chain = _chain(safety, "ceiling_works_scaffold")
    chain["steps"][0]["inputs"].update(floor_area_m2=area, perimeter_m=perimeter)
    chain["steps"][1]["inputs"]["duty"] = duty
    first, second = kp.run_chain(chain, entries)
    assert first["ceiling_finish_m2"] == area
    assert second["intended_load_kn"] == round(kpa * area, 2)
    assert second["required_capacity_kn"] == round(kpa * area * 4, 2)


@pytest.mark.parametrize("duty", ["extra", ""])
def test_safety_scaffold_step_refusal_stops_the_chain(safety, entries, duty):
    chain = _chain(safety, "ceiling_works_scaffold")
    chain["steps"][1]["inputs"]["duty"] = duty
    with pytest.raises(kp.KernelPackError) as err:
        kp.run_chain(chain, entries)
    assert "scaffold_load_capacity did not run" in str(err.value)


@pytest.mark.parametrize("chain_id,name,output,expect", [
    ("rebar_bundle_to_crane_lift", "load_t", "total_mass_kg",
     "unit 'kg' of total_mass_kg does not agree with unit 't'"),             # kilograms into tonnes
    ("ceiling_works_scaffold", "platform_area_m2", "skirting_m",
     "unit 'm' of skirting_m does not agree with unit 'm2'"),                # a length into an area
])
def test_safety_a_link_of_another_unit_is_refused(safety, entries, chain_id, name, output, expect):
    chain = _chain(safety, chain_id)
    assert kp._chain_problems(chain, entries) == []
    chain["steps"][1]["inputs"][name] = {"from": {"step": 0, "output": output}}
    found = kp._chain_problems(chain, entries)
    assert any(expect in p for p in found), found


def _wind_line(safety):
    return next(line for line in safety["formulas"] if line["id"] == "formula:wind_load_on_formwork")


def _run(name, params):
    from app.lib.construction_formulas import run_calculation
    return run_calculation(name, dict(params))


@pytest.mark.parametrize("given", [
    {"wind_velocity_m_s": 20, "formwork_width_m": 2},     # a width, no height, no area
    {"wind_velocity_m_s": 35, "formwork_height_m": 3},    # a height, no width, no area
    {"wind_velocity_m_s": 20},                            # neither, no area
])
def test_safety_wind_line_says_a_call_without_the_area_needs_both_sides(safety, given):
    assert "the call is refused" in _wind_line(safety)["purpose"]
    out = _run("wind_load_on_formwork", given)
    assert out.get("status") != "success" and "area" in str(out.get("error")), out


@pytest.mark.parametrize("given,zero", [
    ({"wind_velocity_m_s": 20, "formwork_area_m2": 6, "formwork_width_m": 2}, "overturning_moment_kn_m"),
    ({"wind_velocity_m_s": 35, "formwork_area_m2": 9, "formwork_height_m": 3}, "bending_stress_n_m2"),
])
def test_safety_wind_line_with_the_area_a_missing_side_gives_0_and_runs(safety, given, zero):
    assert "With the area given" in _wind_line(safety)["purpose"]
    out = _run("wind_load_on_formwork", given)
    assert out["status"] == "success", out
    assert out["result"][zero] == 0
    assert out["result"]["wind_force_kn"] == round(0.613 * given["wind_velocity_m_s"] ** 2
                                                   * given["formwork_area_m2"] / 1000, 3)


@pytest.mark.parametrize("speed,kz", [(40, 2.0), (25, 1.5)])
def test_safety_wind_pressure_neighbour_names_both_codes(safety, speed, kz):
    words = _wind_line(safety)["not_to_be_confused_with"][0]["difference"]
    assert "ASCE 7" in words and "EN 1991-1-4" in words and "play no part" in words
    asce = _run("wind_pressure", {"wind_speed_m_s": speed, "kz": kz})["result"]
    en = _run("wind_pressure", {"wind_speed_m_s": speed, "code": "EC", "kz": kz})["result"]
    assert asce["velocity_pressure_pa"] == round(0.613 * kz * speed ** 2, 1)      # the K factors apply
    assert en["velocity_pressure_pa"] == round(0.5 * 1.25 * speed ** 2, 1)        # and here they do not


# -- a neighbour is any catalogue entry but the line itself --------------------------------

def _line(pack, line_id):
    return next(l for part in kp.LINE_PARTS for l in pack[part] if l["id"] == line_id)


@pytest.mark.parametrize("kernel,line_id,neighbour", [
    ("kernel:contracts", "formula:score_risk", "skill:contracts.c6"),
    ("kernel:contracts", "skill:contracts.c6", "formula:score_risk"),
    ("kernel:quantities", "formula:rebar_weight", "skill:quantities.q2"),
    ("kernel:quantities", "knowledge:boq_units_of_measurement", "formula:rebar_weight"),
    ("kernel:quantities", "skill:quantities.q5", "knowledge:boq_units_of_measurement"),
])
def test_a_neighbour_of_another_kind_passes(shipped, entries, kernel, line_id, neighbour):
    pack = copy.deepcopy(shipped[kernel])
    line = _line(pack, line_id)
    assert entries[neighbour]["kind"] != entries[line_id]["kind"]
    line["not_to_be_confused_with"] = [{"id": neighbour, "difference": "one difference."}]
    assert kp.problems(pack, entries) == []


@pytest.mark.parametrize("part,index,ghost", [
    ("formulas", 0, "skill:quantities.no_such_step"),
    ("skills", 1, "formula:no_such_formula_x"),
    ("knowledge", 0, "knowledge:no_such_entry_x"),
])
def test_a_neighbour_that_is_no_catalogue_entry_is_refused(pack, entries, part, index, ghost):
    line = pack[part][index]
    line["not_to_be_confused_with"] = [{"id": ghost, "difference": "one difference."}]
    found = kp.problems(pack, entries)
    assert found == [f"{part}/{line['id']}: neighbour {ghost!r} is not a catalogue entry"], found


@pytest.mark.parametrize("kernel,line_id,same,other", [
    ("kernel:contracts", "formula:score_risk", "formula:monte_carlo_cost_percentiles", "skill:contracts.c6"),
    ("kernel:quantities", "formula:rebar_weight", "formula:rebar_by_area", "skill:quantities.q2"),
])
def test_a_cross_kind_neighbour_reaches_the_model_as_a_same_kind_one_does(
        monkeypatch, shipped, entries, kernel, line_id, same, other):
    # The lines here are staged for the 50% stage, whose teaching goes on a
    # subject sheet; with no sheets it is every-turn teaching, which is the
    # text this test reads. Sheets are tested in tests/test_teaching_sheets.py.
    from app.agents.driver import sheets
    layout = dict(sheets.load(), sheets=[])
    monkeypatch.setattr(sheets, "load", lambda *a, **k: layout)
    # the kernel's own teaching as a lookup of it returns it (kernel_teaching;
    # a formula line opens on lookup and is in no turn's message), not
    # line_text alone: stamped, approved, then rendered in the same row form
    rendered = {}
    for neighbour in (same, other):
        pack = copy.deepcopy(shipped[kernel])
        _line(pack, line_id)["not_to_be_confused_with"] = [
            {"id": neighbour, "difference": f"apart from {neighbour}."}]
        kp.stamp(pack, entries)
        _line(pack, line_id)["approved"] = True
        block = "\n".join(kp.kernel_teaching(pack, entries)).splitlines()
        # the rows of this line only: from its own row to the next item's
        start = block.index(next(r for r in block if r.startswith(f"- {line_id}: ")))
        end = next((i for i in range(start + 1, len(block)) if not block[i].startswith(" ")), len(block))
        rendered[neighbour] = [r for r in block[start:end] if "not to be confused with" in r]
    for neighbour in (same, other):
        assert rendered[neighbour] == [f"  not to be confused with {neighbour}: apart from {neighbour}."]
    assert entries[same]["kind"] != entries[other]["kind"]


@pytest.mark.parametrize("part,index,neighbour", [
    ("knowledge", 0, "knowledge:earthworks.swelling_factor"),
    ("skills", 0, "skill:quantities.q5"),
    ("formulas", 2, "formula:rebar_weight"),
])
def test_a_neighbour_of_the_lines_kind_passes(pack, entries, part, index, neighbour):
    pack[part][index]["not_to_be_confused_with"] = [{"id": neighbour, "difference": "one difference."}]
    assert kp.problems(pack, entries) == []


@pytest.mark.parametrize("part,index", [("formulas", 4), ("knowledge", 1)])
def test_a_line_naming_itself_as_a_neighbour_is_refused(pack, entries, part, index):
    line = pack[part][index]
    line["not_to_be_confused_with"] = [{"id": line["id"], "difference": "one difference."}]
    assert f"{part}/{line['id']}: names itself as a neighbour" in kp.problems(pack, entries)


# -- what a line was approved as: its words and every id it names ------------------------

def _approve_all(pack):
    for _part, line in kp._lines(pack):
        line["approved"] = True


@pytest.mark.parametrize("changed_id,line_id,untouched", [
    ("formula:rebar_weight", "formulas/formula:cost_buildup_rebar", "formulas/formula:crane_cost_estimate"),
    ("formula:crane_cost_estimate", "formulas/formula:mobilization_cost_estimate",
     "formulas/formula:cost_buildup_rebar"),
])
def test_a_line_drops_back_when_a_neighbour_it_names_changes(pack, entries, changed_id, line_id, untouched):
    _approve_all(pack)
    changed = _changed_facts(entries, changed_id)
    assert line_id in kp.stale(pack, changed)
    assert line_id not in kp.approved_lines(pack, changed)
    # a line that does not name the changed formula stays approved
    assert untouched in kp.approved_lines(pack, changed)


def _edit(pack, what):
    if what == "purpose":
        pack["formulas"][2]["purpose"] += " Edited."
        return "formulas/" + pack["formulas"][2]["id"]
    if what == "difference":
        pack["formulas"][0]["not_to_be_confused_with"][0]["difference"] += " Edited."
        return "formulas/" + pack["formulas"][0]["id"]
    if what == "skill_purpose":
        pack["skills"][0]["purpose"] = "Another purpose."
        return "skills/" + pack["skills"][0]["id"]
    chain = _chain(pack, "slab_rebar_to_price")
    if what == "chain_input":
        # a real edit: another input, and the example re-worked to what the formulas give for it
        chain["steps"][0]["inputs"]["area_m2"] = 121
        results = kp.run_chain(chain)
        for figure in chain["example"]:
            figure["value"] = round(results[figure["step"]][figure["output"]], 4)
    else:
        # the figure re-written, still what the formulas give to SIGNIFICANT_DIGITS
        chain["example"][0]["value"] = 1200.2
    return "chains/slab_rebar_to_price"


@pytest.mark.parametrize("what", ["purpose", "difference", "skill_purpose", "chain_input", "chain_example"])
def test_an_approved_line_whose_words_change_drops_back_until_re_stamped(pack, entries, what):
    _approve_all(pack)
    assert kp.stale(pack, entries) == [], "approving alone changes no fingerprint"
    where = _edit(pack, what)
    assert kp.stale(pack, entries) == [where]
    assert where not in kp.approved_lines(pack, entries)
    assert kp.stamp(pack, entries) == [where]
    assert kp.stale(pack, entries) == [] and where not in kp.approved_lines(pack, entries)
    for part, line in kp._lines(pack):
        if f"{part}/{line['id']}" == where:
            line["approved"] = True
    assert where in kp.approved_lines(pack, entries), "re-approved after it was read again"


@pytest.mark.parametrize("what", ["purpose", "difference"])
def test_check_names_a_line_whose_words_changed(tmp_path, pack, what):
    where = _edit(pack, what)
    found = kp.check(_write_root(tmp_path, [pack]))
    assert found == [f"kernel:quantities: {where}: stale (its words or the code facts it names "
                     "changed since it was stamped; read it again and re-stamp)"], found


@pytest.mark.parametrize("ghost_part,ghost", [("knowledge", "knowledge:no_such_x"),
                                              ("formulas", "formula:no_such_x")])
def test_stale_lists_a_line_naming_an_id_the_code_lacks_without_raising(pack, entries, ghost_part, ghost):
    pack[ghost_part][0]["id"] = ghost
    assert f"{ghost_part}/{ghost}" in kp.stale(pack, entries)


def test_a_formula_gone_from_the_code_takes_its_line_its_neighbours_and_chain(pack, entries):
    fewer = {i: e for i, e in entries.items() if i != "formula:rebar_weight"}
    gone = kp.stale(pack, fewer)
    for where in ("formulas/formula:rebar_weight", "formulas/formula:cost_buildup_rebar",
                  "formulas/formula:rebar_by_area", "chains/slab_rebar_to_price"):
        assert where in gone
    assert "chains/slab_concrete_to_price" not in gone


# -- stamp writes nothing for a pack with a fault ------------------------------------------

@pytest.mark.parametrize("ghost_at", ["step", "neighbour"])
def test_stamp_refuses_a_pack_with_a_fault_and_leaves_it_as_it_was(pack, entries, ghost_at):
    if ghost_at == "step":
        _chain(pack, "slab_rebar_to_price")["steps"][1]["formula"] = "formula:rebar_weight_gone"
    else:
        pack["formulas"][1]["not_to_be_confused_with"][0]["id"] = "formula:rebar_weight_gone"
    pack["formulas"][0]["fingerprint"] = "sha256:" + "0" * 16
    before = copy.deepcopy(pack)
    with pytest.raises(kp.KernelPackError) as err:
        kp.stamp(pack, entries)
    assert "formula:rebar_weight_gone" in str(err.value)
    assert pack == before


def _run_cli(monkeypatch, root, argv):
    import importlib.util

    script = os.path.join(os.path.dirname(kp.packs_dir()), "scripts", "check_kernel_packs.py")
    spec = importlib.util.spec_from_file_location("check_kernel_packs_under_test", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(kp, "packs_dir", lambda: root)
    return mod.main(argv)


@pytest.mark.parametrize("broken", ["wrong_kernel", "ghost_step"])
def test_cli_stamp_lists_faults_and_writes_no_pack(tmp_path, monkeypatch, capsys, pack, broken):
    good = copy.deepcopy(pack)
    good["formulas"][0]["fingerprint"] = "sha256:" + "0" * 16      # would be re-stamped
    bad = copy.deepcopy(pack)
    bad["kernel"] = "kernel:safety"                                # its file sorts after quantities
    if broken == "ghost_step":
        _chain(bad, "slab_rebar_to_price")["steps"][1]["formula"] = "formula:rebar_weight_gone"
    root = _write_root(tmp_path, [good, bad])
    before = {n: (tmp_path / n).read_bytes() for n in ("quantities.json", "safety.json")}
    assert _run_cli(monkeypatch, root, ["--stamp"]) == 1
    out = capsys.readouterr().out
    assert "kernel:safety: " in out and "no pack was stamped" in out and "Traceback" not in out
    assert {n: (tmp_path / n).read_bytes() for n in before} == before


@pytest.mark.parametrize("index", [0, 6])
def test_cli_stamp_rewrites_a_clean_pack(tmp_path, monkeypatch, capsys, pack, index):
    pack["formulas"][index]["fingerprint"] = "sha256:" + "0" * 16
    pack["formulas"][index]["approved"] = True
    root = _write_root(tmp_path, [pack])
    assert _run_cli(monkeypatch, root, ["--stamp"]) == 0
    written = json.loads((tmp_path / "quantities.json").read_text(encoding="utf-8"))
    assert written["formulas"][index]["approved"] is False
    assert kp.check(root) == []


@pytest.mark.parametrize("body", ["{not json", "[]"])
def test_cli_stamp_on_a_pack_it_cannot_load_exits_1_without_a_traceback(tmp_path, monkeypatch, capsys, body):
    root = _write_root(tmp_path, [])
    (tmp_path / "quantities.json").write_text(body, encoding="utf-8")
    assert _run_cli(monkeypatch, root, ["--stamp"]) == 1
    out = capsys.readouterr().out
    assert "quantities.json" in out and "not stamped" in out


# -- an example figure the formulas no longer give: stamp, --stamp and approved_lines -------

def _off_by_one_percent(chain):
    figure = chain["example"][-1]
    figure["value"] = round(figure["value"] * 1.01, 4)
    return figure["output"]


@pytest.mark.parametrize("chain_id", ["slab_concrete_to_price", "slab_rebar_to_price"])
def test_faults_holds_a_wrong_example_figure_and_a_clean_pack_has_none(pack, entries, chain_id):
    assert kp.faults(pack, entries) == []
    output = _off_by_one_percent(_chain(pack, chain_id))
    found = kp.faults(pack, entries)
    assert len(found) == 1 and f"chains/{chain_id}/example: step" in found[0] and output in found[0], found


@pytest.mark.parametrize("ghost_at", ["step", "neighbour"])
def test_faults_of_a_pack_with_problems_are_the_problems_only(pack, entries, ghost_at):
    if ghost_at == "step":
        _chain(pack, "slab_rebar_to_price")["steps"][1]["formula"] = "formula:rebar_weight_gone"
    else:
        pack["formulas"][1]["not_to_be_confused_with"][0]["id"] = "formula:rebar_weight_gone"
    assert kp.faults(pack, entries) == kp.problems(pack, entries) != []


@pytest.mark.parametrize("chain_id", ["slab_concrete_to_price", "slab_rebar_to_price"])
def test_stamp_refuses_a_wrong_example_figure_and_leaves_the_pack_as_it_was(pack, entries, chain_id):
    pack["formulas"][0]["fingerprint"] = "sha256:" + "0" * 16       # would be re-stamped
    _off_by_one_percent(_chain(pack, chain_id))
    before = copy.deepcopy(pack)
    with pytest.raises(kp.KernelPackError) as err:
        kp.stamp(pack, entries)
    assert f"chains/{chain_id}/example" in str(err.value)
    assert pack == before


@pytest.mark.parametrize("chain_id", ["slab_concrete_to_price", "slab_rebar_to_price"])
def test_cli_stamp_with_a_wrong_example_figure_exits_1_and_writes_nothing(tmp_path, monkeypatch, capsys,
                                                                         pack, chain_id):
    pack["formulas"][0]["fingerprint"] = "sha256:" + "0" * 16
    _off_by_one_percent(_chain(pack, chain_id))
    root = _write_root(tmp_path, [pack])
    before = (tmp_path / "quantities.json").read_bytes()
    assert _run_cli(monkeypatch, root, ["--stamp"]) == 1
    out = capsys.readouterr().out
    assert f"chains/{chain_id}/example" in out and "no pack was stamped" in out
    assert (tmp_path / "quantities.json").read_bytes() == before


def _scale_output(monkeypatch, entries, formula, output, factor):
    """The calculation behind ``formula`` gives ``output`` times ``factor``;
    its catalogue facts (and so every fingerprint) stay as they were."""
    from app.lib import construction_formulas

    real = construction_formulas.run_calculation
    name = entries[formula]["code"]["calculation"]

    def changed(calc, params, *a, **kw):
        envelope = real(calc, params, *a, **kw)
        if calc == name and isinstance(envelope.get("result"), dict) and output in envelope["result"]:
            envelope["result"][output] = envelope["result"][output] * factor
        return envelope

    monkeypatch.setattr(construction_formulas, "run_calculation", changed)


@pytest.mark.parametrize("formula,output,dropped,kept,line", [
    ("formula:rebar_weight", "total_mass_kg", "chains/slab_rebar_to_price", "chains/slab_concrete_to_price",
     "formulas/formula:rebar_weight"),
    ("formula:concrete_volume", "net_volume_m3", "chains/slab_concrete_to_price", "chains/slab_rebar_to_price",
     "formulas/formula:cost_buildup_concrete"),
])
def test_a_chain_whose_calculation_changed_is_no_longer_approved_and_is_not_stamped(
        monkeypatch, pack, entries, formula, output, dropped, kept, line):
    for _, each in kp._lines(pack):
        each["approved"] = True
    assert dropped in kp.approved_lines(pack, entries)
    _scale_output(monkeypatch, entries, formula, output, 1.10)
    assert kp.stale(pack, entries) == []                # the facts did not change ...
    approved = kp.approved_lines(pack, entries)
    assert dropped not in approved and kept in approved  # ... but the figures did
    assert line in approved                              # a formula line carries no figure
    with pytest.raises(kp.KernelPackError) as err:
        kp.stamp(pack, entries)
    assert dropped + "/example" in str(err.value)


@pytest.mark.parametrize("part,line,ids", [
    ("chains", {"id": "c", "steps": [{"formula": "formula:a"}, {"formula": "formula:b"},
                                     {"formula": "formula:a"}]}, ["formula:a", "formula:b"]),
    ("formulas", {"id": "formula:a", "not_to_be_confused_with": [{"id": "formula:b"}, {"id": "formula:b"},
                                                                 {"id": "formula:a"}]},
     ["formula:a", "formula:b"]),
])
def test_a_line_names_each_id_once_in_the_order_first_named(part, line, ids):
    assert kp._line_ids(part, line) == ids


# -- check reports a directory it cannot read, never raises, never passes empty -----------

@pytest.mark.parametrize("name,body,expect", [
    ("quantities.json", "{not json", "packs: quantities.json: unreadable"),
    ("README.md", "notes", "packs: README.md: not a pack"),
    ("notes.txt", "notes", "packs: notes.txt: not a pack"),
])
def test_check_reports_an_unreadable_or_stray_file(tmp_path, shipped, name, body, expect):
    root = _write_root(tmp_path, [] if name == "quantities.json" else shipped.values())
    (tmp_path / name).write_text(body, encoding="utf-8")
    found = kp.check(root)
    assert any(p.startswith(expect) for p in found), found
    with pytest.raises(kp.KernelPackError, match=name.replace(".", r"\.")):
        kp.load(root)


@pytest.mark.parametrize("with_schema", [True, False])
def test_check_of_a_directory_with_no_pack_is_a_fault(tmp_path, shipped, with_schema):
    empty, full = tmp_path / "empty", tmp_path / "full"
    empty.mkdir()
    full.mkdir()
    root = _write_root(empty, []) if with_schema else str(empty)
    assert kp.check(root) == [f"packs: no kernel pack in {root}"]
    assert kp.check(_write_root(full, shipped.values())) == []


# -- each refusal of ``problems`` and ``_chain_problems``, two inputs each ---------------

@pytest.mark.parametrize("part,stranger,kind", [
    ("knowledge", "formula:rebar_weight", "knowledge"),
    ("knowledge", "skill:quantities.q5", "knowledge"),
    ("skills", "knowledge:boq_units_of_measurement", "skill"),
])
def test_a_line_of_another_kind_is_refused(pack, entries, part, stranger, kind):
    pack[part].append(dict(copy.deepcopy(pack[part][0]), id=stranger, not_to_be_confused_with=[]))
    assert f"{part}/{stranger}: not a catalogue {kind}" in kp.problems(pack, entries)


@pytest.mark.parametrize("part,index", [("formulas", 0), ("skills", 1)])
def test_a_line_given_twice_is_refused(pack, entries, part, index):
    pack[part].append(copy.deepcopy(pack[part][index]))
    assert f"{part}: more than one line for {pack[part][index]['id']}" in kp.problems(pack, entries)


@pytest.mark.parametrize("keep", [0, 1])
def test_two_chains_sharing_an_id_are_refused(pack, entries, keep):
    pack["chains"][1 - keep]["id"] = pack["chains"][keep]["id"]
    assert "chains: two chains share an id" in kp.problems(pack, entries)


@pytest.mark.parametrize("kernel", ["formula:rebar_weight", "kernel:nope"])
def test_a_pack_for_something_that_is_not_a_kernel_is_refused(pack, entries, kernel):
    pack["kernel"] = kernel
    assert kp.problems(pack, entries) == [f"kernel: {kernel!r} is not a discipline kernel"]


@pytest.mark.parametrize("chain_id,step", [("slab_rebar_to_price", 3), ("slab_concrete_to_price", 2),
                                           ("slab_rebar_to_price", 7)])
def test_an_example_naming_a_step_the_chain_lacks_is_refused(pack, entries, chain_id, step):
    _chain(pack, chain_id)["example"][0]["step"] = step
    assert (f"chains/{chain_id}/example: names step {step}, which the chain does not have"
            in kp.problems(pack, entries))


@pytest.mark.parametrize("chain_id,output", [("slab_rebar_to_price", "nope"),
                                             ("slab_concrete_to_price", "bars_per_mm")])
def test_an_example_naming_an_output_its_step_lacks_is_refused(pack, entries, chain_id, output):
    _chain(pack, chain_id)["example"][0]["output"] = output
    assert f"chains/{chain_id}/example: step 0 gives no output {output!r}" in kp.problems(pack, entries)


@pytest.mark.parametrize("chain_id,step,name,formula", [
    ("slab_rebar_to_price", 1, "total_length_m", "formula:rebar_weight"),
    ("slab_concrete_to_price", 1, "quantity_m3", "formula:cost_buildup_concrete"),
])
def test_a_link_into_an_input_with_no_declared_unit_cannot_be_checked(monkeypatch, pack, entries,
                                                                     chain_id, step, name, formula):
    real = kp.code_facts

    def blank_input_unit(entry):
        facts = real(entry)
        if entry["id"] == formula:
            for item in facts["inputs"]:
                if item["name"] == name:
                    item["unit"] = ""
        return facts

    monkeypatch.setattr(kp, "code_facts", blank_input_unit)
    found = kp.problems(pack, entries)
    assert any(p.startswith(f"chains/{chain_id}/steps/{step}/{name}: the unit is not declared on both sides")
               for p in found), found


@pytest.mark.parametrize("chain_id,step", [("slab_rebar_to_price", 1), ("slab_concrete_to_price", 1)])
def test_running_a_link_from_an_output_the_step_did_not_give_raises(pack, entries, chain_id, step):
    chain = _chain(pack, chain_id)
    for value in chain["steps"][step]["inputs"].values():
        if isinstance(value, dict):
            value["from"]["output"] = "nope"
    with pytest.raises(kp.KernelPackError, match=r"step 0 gave no 'nope'"):
        kp.run_chain(chain, entries)


@pytest.mark.parametrize("written,computed,agrees", [
    (6094.85, 6094.35, True),       # exactly half a unit of the fourth digit
    (6094.86, 6094.35, False),
    (6094.5, 6094.0, True),
    (6094.5001, 6094.0, False),
    (float("inf"), float("inf"), False),
    (float("nan"), float("nan"), False),
    (1.0, float("nan"), False),
    (1.0, float("inf"), False),
])
def test_rounding_boundary_and_figures_that_are_not_finite(written, computed, agrees):
    assert kp._agrees(written, computed) is agrees


# -- the planning pack ---------------------------------------------------------------

@pytest.fixture()
def planning(shipped):
    return copy.deepcopy(shipped["kernel:planning"])


@pytest.mark.parametrize("chain_id", ["benchmark_rate_to_crews", "crew_plan_to_productivity"])
def test_planning_example_figures_are_what_the_formulas_give(planning, entries, chain_id):
    chain = _chain(planning, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


@pytest.mark.parametrize("work_item,rate,crews", [
    ("internal wall plaster", 20.0, 6.25),      # the shipped example
    ("ceramic tiles floors", 40.0, 3.125),      # another template rate halves the crews
])
def test_planning_benchmark_rate_feeds_the_crews(planning, entries, work_item, rate, crews):
    chain = _chain(planning, "benchmark_rate_to_crews")
    chain["steps"][0]["inputs"]["work_item"] = work_item
    first, second = kp.run_chain(chain, entries)
    assert first["rate_per_crew_day"] == rate
    assert second["crews_required"] == pytest.approx(crews)


@pytest.mark.parametrize("work_item,refused", [
    ("no such trade in the template", "steps/1: formula:crew_sizing did not run"),
    ("external render", "steps/1: formula:crew_sizing did not run"),
    ("", "steps/0: formula:productivity_benchmark did not run"),     # degenerate: no work item
])
def test_planning_a_work_item_with_no_template_rate_stops_the_chain(planning, entries, work_item, refused):
    # the template gives no rate, so the crew step is refused: no figure is made up
    chain = _chain(planning, "benchmark_rate_to_crews")
    chain["steps"][0]["inputs"]["work_item"] = work_item
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and refused in found[0], found


@pytest.mark.parametrize("chain_id,step,name,output,unit_out", [
    ("benchmark_rate_to_crews", 1, "rate_per_crew_day", "unit", ""),          # no declared unit
    ("crew_plan_to_productivity", 1, "man_hours", "duration_for_crews", "days"),  # days into man-hours
])
def test_planning_a_link_of_another_unit_is_refused(planning, entries, chain_id, step, name, output, unit_out):
    chain = _chain(planning, chain_id)
    assert kp._chain_problems(chain, entries) == []
    chain["steps"][step]["inputs"][name] = {"from": {"step": step - 1, "output": output}}
    found = kp._chain_problems(chain, entries)
    expect = (f"unit {unit_out!r} of {output} does not agree" if unit_out
              else "not declared on both sides")
    assert any(expect in p for p in found), found


# -- the base pack: the formulas every kernel is offered and no kernel owns ----------

def _base_id():
    from app.lib import formula_registry

    return f"kernel:{formula_registry.BASE}"


@pytest.fixture()
def base_pack(shipped):
    return copy.deepcopy(shipped[_base_id()])


@pytest.mark.parametrize("kernel_id", ["base", "kernel:quantities"])
def test_a_pack_has_a_line_for_every_formula_its_owner_has_and_no_other(shipped, entries, kernel_id):
    from app.lib import formula_registry

    if kernel_id == "base":
        kernel_id = _base_id()
        want_formulas = sorted(f"formula:{s.name}" for s in formula_registry.all_specs()
                               if s.owner == formula_registry.BASE)
        want_skills = []
    else:
        want_formulas = sorted(entries[kernel_id]["source"]["formulas"])
        want_skills = sorted(entries[kernel_id]["source"]["skills"])
    others = {i for k, e in entries.items() if e["kind"] == "kernel" and k != kernel_id
              for i in e["source"]["formulas"]}
    pack = shipped[kernel_id]
    assert len(want_formulas) >= 2 and not set(want_formulas) & others
    assert sorted(line["id"] for line in pack["formulas"]) == want_formulas
    assert sorted(line["id"] for line in pack["skills"]) == want_skills
    assert kp.problems(pack, entries) == []


@pytest.mark.parametrize("index", [0, -1])
def test_a_base_pack_missing_a_base_formula_is_refused(base_pack, entries, index):
    gone = base_pack["formulas"].pop(index)["id"]
    assert f"formulas: no line for {gone}, which the kernel owns" in kp.problems(base_pack, entries)


@pytest.mark.parametrize("kernel", ["kernel:quantities", "kernel:design"])
def test_a_base_pack_line_for_a_formula_a_kernel_owns_is_refused(base_pack, entries, kernel):
    stranger = entries[kernel]["source"]["formulas"][0]
    base_pack["formulas"].append(dict(copy.deepcopy(base_pack["formulas"][0]), id=stranger))
    assert (f"formulas: a line for {stranger}, which the kernel does not own"
            in kp.problems(base_pack, entries))


@pytest.mark.parametrize("kernel", ["kernel:quantities", "kernel:planning"])
def test_the_base_pack_takes_no_skill_line(base_pack, entries, kernel):
    skill = entries[kernel]["source"]["skills"][0]
    base_pack["skills"].append({"id": skill, "fingerprint": "sha256:" + "0" * 16, "approved": False,
                                "purpose": "a procedure", "not_to_be_confused_with": []})
    assert f"skills: a line for {skill}, which the kernel does not own" in kp.problems(base_pack, entries)


@pytest.mark.parametrize("suffix", ["s", "_x"])
def test_a_pack_keyed_to_an_owner_near_base_is_still_refused(base_pack, entries, suffix):
    base_pack["kernel"] = _base_id() + suffix
    assert kp.problems(base_pack, entries) == [f"kernel: {base_pack['kernel']!r} is not a discipline kernel"]


@pytest.mark.parametrize("kernel", ["kernel:quantities", "kernel:contracts"])
def test_owned_ids_of_a_discipline_kernel_is_its_source(entries, kernel):
    src = entries[kernel]["source"]
    assert kp.owned_ids(kernel, entries) == {"formulas": src["formulas"], "skills": src["skills"]}


@pytest.mark.parametrize("other", ["formula:concrete_volume", "knowledge:boq_units_of_measurement"])
def test_owned_ids_of_an_entry_that_is_not_a_kernel_is_none(entries, other):
    assert other in entries
    assert kp.owned_ids(other, entries) is None


@pytest.mark.parametrize("kind,expect", [("kernel", "own"), ("formula", None)])
def test_an_entry_under_the_base_id_decides_before_the_registry(entries, kind, expect):
    # ownership is read from the code: were the base id ever a catalogue
    # entry, that entry (not the registry owner) would say what it owns
    one = next(i for i, e in entries.items() if e["kind"] == "formula")
    faked = dict(entries, **{_base_id(): {"id": _base_id(), "kind": kind,
                                          "source": {"formulas": [one], "skills": []}}})
    got = kp.owned_ids(_base_id(), faked)
    assert got == ({"formulas": [one], "skills": []} if expect else None)


@pytest.mark.parametrize("field", ["purpose", "not_to_be_confused_with"])
def test_the_approved_hints_are_carried_into_the_base_pack_unchanged(base_pack, field):
    carried = 0
    for line in base_pack["formulas"]:
        path = os.path.join(os.path.dirname(kp.packs_dir()), "catalogue", "formulas",
                            line["id"].split(":", 1)[1] + ".json")
        with open(path, encoding="utf-8") as f:
            hints = json.load(f).get("hints") or {}
        if hints.get("approved"):
            carried += 1
            assert line[field] == hints[field], line["id"]
            # approving a pack line is the owner's step: only the lines he approved are
            assert line["approved"] is (line["id"] in APPROVED_LINES["kernel:base"]["formulas"])
    assert carried >= 2


@pytest.mark.parametrize("chain_index,factor", [(0, 1.5), (1, 0.5)])
def test_a_wrong_example_figure_in_the_base_pack_is_a_fault(base_pack, entries, chain_index, factor):
    chain = base_pack["chains"][chain_index]
    assert kp.example_problems(chain, entries) == []
    chain["example"][-1]["value"] = round(chain["example"][-1]["value"] * factor, 2)
    assert any(p.startswith(f"chains/{chain['id']}/example: step") for p in kp.faults(base_pack, entries))


# -- the qaqc pack ---------------------------------------------------------------------

@pytest.fixture()
def qaqc(shipped):
    return copy.deepcopy(shipped["kernel:qaqc"])


@pytest.mark.parametrize("part,dropped", [("formulas", "formula:grout_pressure_calc"),
                                          ("skills", "skill:qaqc.s2")])
def test_qaqc_pack_holds_a_line_for_every_formula_and_skill_its_kernel_owns(qaqc, entries, part, dropped):
    assert kp.problems(qaqc, entries) == []
    qaqc[part] = [line for line in qaqc[part] if line["id"] != dropped]
    found = kp.problems(qaqc, entries)
    assert found == [f"{part}: no line for {dropped}, which the kernel owns"], found


@pytest.mark.parametrize("chain_id", ["maturity_strength_to_striking", "maturity_strength_to_early_flexural"])
def test_qaqc_example_figures_are_what_the_formulas_give(qaqc, entries, chain_id):
    chain = _chain(qaqc, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


@pytest.mark.parametrize("temps,hours,proposed,based_on,recommended", [
    ("25, 30, 28", "12, 12, 12", 36, "test_data", 36),     # the shipped example: strong enough
    ("5, 8", "12, 12", 8, "insufficient", 12.0),           # a cold day: short of the 5 N/mm2 asked
])
def test_qaqc_maturity_strength_is_the_strength_at_striking(qaqc, entries, temps, hours, proposed,
                                                            based_on, recommended):
    chain = _chain(qaqc, "maturity_strength_to_striking")
    chain["steps"][0]["inputs"].update(temperature_history_c=temps, time_intervals_hours=hours)
    chain["steps"][1]["inputs"]["proposed_hours"] = proposed
    first, second = kp.run_chain(chain, entries)
    assert second["actual_early_strength_n_mm2"] == first["predicted_strength_n_mm2"]
    assert second["based_on"] == based_on
    assert second["recommended_hours"] == recommended


@pytest.mark.parametrize("temps,hours", [("20, 20, 20", "24, 24, 24"), ("30, 35", "48, 48")])
def test_qaqc_maturity_strength_is_the_flexural_fc(qaqc, entries, temps, hours):
    chain = _chain(qaqc, "maturity_strength_to_early_flexural")
    chain["steps"][0]["inputs"].update(temperature_history_c=temps, time_intervals_hours=hours)
    first, second = kp.run_chain(chain, entries)
    assert second["fck_n_mm2"] == first["predicted_strength_n_mm2"]
    assert second["modulus_of_rupture_n_mm2"] == round(0.62 * first["predicted_strength_n_mm2"] ** 0.5, 3)


@pytest.mark.parametrize("chain_id,temps,hours,refused", [
    ("maturity_strength_to_striking", "25, 30, 28", "12, 12", "concrete_maturity_strength did not run"),
    ("maturity_strength_to_early_flexural", "20, 20, 20", "24, 0, 24", "concrete_maturity_strength did not run"),
    # a strength below the rupture formula's range (5 N/mm2) stops the chain at that step
    ("maturity_strength_to_early_flexural", "5, 8", "12, 12", "modulus_of_rupture did not run"),
])
def test_qaqc_a_step_refusal_stops_the_chain(qaqc, entries, chain_id, temps, hours, refused):
    chain = _chain(qaqc, chain_id)
    chain["steps"][0]["inputs"].update(temperature_history_c=temps, time_intervals_hours=hours)
    with pytest.raises(kp.KernelPackError) as err:
        kp.run_chain(chain, entries)
    assert refused in str(err.value)


@pytest.mark.parametrize("chain_id,name,output,expect", [
    ("maturity_strength_to_striking", "concrete_strength_7h", "maturity_index_c_hrs",
     "unit 'degC.h' of maturity_index_c_hrs does not agree with unit 'N/mm2'"),   # a maturity into a strength
    ("maturity_strength_to_early_flexural", "fck_n_mm2", "equivalent_age_days",
     "unit 'days' of equivalent_age_days does not agree with unit 'N/mm2'"),      # an age into a strength
])
def test_qaqc_a_link_of_another_unit_is_refused(qaqc, entries, chain_id, name, output, expect):
    chain = _chain(qaqc, chain_id)
    assert kp._chain_problems(chain, entries) == []
    chain["steps"][1]["inputs"][name] = {"from": {"step": 0, "output": output}}
    found = kp._chain_problems(chain, entries)
    assert any(expect in p for p in found), found


# -- the qaqc pack's words against what its formulas return -----------------------------

def _purpose(pack, formula):
    return next(line for line in pack["formulas"] if line["id"] == formula)["purpose"]


def _figure_after(words, lead):
    """The number written right after ``lead`` in ``words``."""
    import re

    found = re.search(re.escape(lead) + r"\s*([0-9]+(?:\.[0-9]+)?)", words)
    assert found, (lead, words)
    return float(found.group(1))


@pytest.mark.parametrize("fraction,refused", [(1.0, False), (0.7, False), (1.01, True), (-0.1, True),
                                              (0, True), (0.01, False)])
def test_qaqc_curing_time_refuses_a_fraction_outside_0_to_1(qaqc, fraction, refused):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_curing_time")
    assert "Pass a fraction from 0 to 1" in words and "exactly 0 is refused" in words
    envelope = run_calculation("concrete_curing_time", {"target_strength_fraction": fraction})
    assert (envelope["status"] != "success") is refused, envelope
    if fraction == 1.0:                                   # the figure the words give for a fraction of 1
        assert envelope["result"]["days_to_target"] == _figure_after(words, "a fraction of 1 gives")


_QAQC_NAMED_EXAMPLES = [
    # (line, the words naming each example, the input name, other inputs, the outcome the words give);
    # "with a question" in the words means the refusal ends by asking for the figure again.
    ("bim_clash_tolerance", r"from the table: (\S+) is refused,", "lod", {}, "error"),
    ("bim_clash_tolerance", r", (\S+) is refused with a question,", "lod", {}, "error"),
    ("bim_clash_tolerance", r"and (\S+) is asked for again as a whole number", "lod", {}, "needs_input"),
    ("concrete_curing_time", r"\(0% to 100%\): (\S+) and (\S+) are refused with a question",
     "target_strength_fraction", {}, "error"),
    ("concrete_cylinders", r"give a strength, and (\S+) and (\S+) mm are refused with a question",
     "cylinder_diameter_mm", {"failure_load_kn": 500}, "error"),
    ("fineness_modulus", r"give a modulus, and (\S+) and (\S+) are refused with a question",
     "sieve_retained_percentages", {}, "error"),
    ("concrete_maturity_strength", r"or an interval of (\S+) h, is refused,",
     "time_intervals_hours", {"temperature_history_c": "20"}, "error"),
    ("concrete_maturity_strength", r"an interval of (\S+) h is refused with a question",
     "time_intervals_hours", {"temperature_history_c": "20"}, "error"),
]


@pytest.mark.parametrize("formula,pattern,name,others,outcome", _QAQC_NAMED_EXAMPLES)
def test_qaqc_named_examples_give_what_the_words_say(qaqc, formula, pattern, name, others, outcome):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, f"formula:{formula}")
    found = re.search(pattern, words)
    assert found, (pattern, words)
    for example in found.groups():
        envelope = run_calculation(formula, {**others, name: example})
        assert envelope["status"] == outcome, (example, envelope)
        if outcome == "error":
            assert str(envelope.get("error") or "").endswith("?") is ("question" in pattern), envelope


def test_qaqc_maturity_intervals_one_for_each_temperature(qaqc):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_maturity_strength")
    assert "two temperatures with one interval" in words
    one = run_calculation("concrete_maturity_strength",
                          {"temperature_history_c": "20, 20", "time_intervals_hours": "24"})
    two = run_calculation("concrete_maturity_strength",
                          {"temperature_history_c": "20, 20", "time_intervals_hours": "24, 24"})
    assert one["status"] == "error" and two["status"] == "success", (one, two)


@pytest.mark.parametrize("given,other", [({}, None), ({"surface_temp_c": 50}, "diff_limit_c")])
def test_qaqc_thermal_limit_passed_in_is_refused(qaqc, given, other):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_thermal_cracking_check")
    name = re.search(r"inputs: (\w+) passed in is refused as an unknown argument", words).group(1)
    readings = {"core_temp_c": 72, "surface_temp_c": 60, **given}
    assert run_calculation("concrete_thermal_cracking_check", readings)["status"] == "success"
    for passed in filter(None, (name, other)):     # the named limit, and a second name the words do not give
        envelope = run_calculation("concrete_thermal_cracking_check", {**readings, passed: 80})
        refusal = f"Unknown argument(s) for concrete_thermal_cracking_check: {passed}"
        assert envelope["status"] == "error" and refusal in str(envelope), envelope


@pytest.mark.parametrize("fck", [30, 40])
def test_qaqc_rupture_code_spellings_the_words_name(qaqc, fck):
    import re

    from app.lib.construction_formulas import run_calculation

    # The code input is read by the one reader: every name of ACI 318 the words
    # give is ACI 318-19, and a code it does not hold is refused by its name.
    line = next(x for x in qaqc["formulas"] if x["id"] == "formula:modulus_of_rupture")
    words = line["purpose"]
    assert line["approved"] is True
    listed = re.search(r"any name of ACI 318, (.+?) among them, gives ACI 318-19", words).group(1)
    names = [n.strip() for n in re.split(r", | and ", listed)]
    assert len(names) >= 4
    unnamed = re.search(r"such as (\S+), is refused by its own name", words).group(1)

    def fr(code):
        return run_calculation("modulus_of_rupture", {"fck_n_mm2": fck, "code": code})

    default = run_calculation("modulus_of_rupture", {"fck_n_mm2": fck})["result"]["value"]
    for name in names:
        assert fr(name)["result"]["value"] == round(0.62 * fck ** 0.5, 3) != default, name
    assert fr(unnamed)["status"] == "error" and unnamed in fr(unnamed)["error"]


@pytest.mark.parametrize("cold,index", [(-20, 720.0), (-30, 720.0)])
def test_qaqc_maturity_below_the_datum_is_taken_as_the_words_say(qaqc, cold, index):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_maturity_strength")
    assert "temperature less the datum, taken as 0 below the datum" in words
    datum = float(re.search(r"datum (-?\d+) degC", words).group(1))
    warm = 20.0

    def maturity(temps):
        envelope = run_calculation("concrete_maturity_strength",
                                   {"temperature_history_c": temps, "time_intervals_hours": [24, 24]})
        assert envelope["status"] == "success", envelope
        return envelope["result"]["maturity_index_c_hrs"]

    assert cold < datum
    assert maturity([cold, warm]) == index == (warm - datum) * 24
    above = datum + 5
    assert maturity([above, warm]) == (above - datum) * 24 + index


# 19 Dec (Job 4c): the line's words name no status set; they say the rule is
# the project's own procedure text, given by the caller. Each check gives the
# same status to two unrelated procedures and sees two verdicts.
@pytest.mark.parametrize("pad", ["", "  "])
def test_qaqc_design_status_forbidden_list_is_the_one_the_words_name(qaqc, pad):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:validate_design_status")
    assert "a status the procedure forbids is not valid" in words
    assert ("where the procedure lists the statuses a design document may carry, a status "
            "outside that list is not valid") in words

    def valid(status, procedure):
        envelope = run_calculation("validate_design_status",
                                   {"design_status": pad + status + pad, "procedure_text": procedure})
        assert envelope["status"] == "success", envelope
        return envelope["result"]["valid"]

    # forbidden by one procedure, not by another
    assert valid("APPROVED", _drp.FORBIDS_APPROVED) is False
    assert valid("APPROVED", _drp.FORBIDS_REJECTED) is True
    assert valid("REJECTED", _drp.FORBIDS_REJECTED) is False
    assert valid("REJECTED", _drp.FORBIDS_APPROVED) is True
    # outside one procedure's list, inside another's
    assert valid("IFC", _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF) is False
    assert valid("IFC", _drp.LISTS_IFC_IFR_IFI) is True
    assert valid("ACCEPTANCE", _drp.LISTS_IFC_IFR_IFI) is False
    assert valid("ACCEPTANCE", _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF) is True


@pytest.mark.parametrize("pad", ["", "  "])
def test_qaqc_design_status_examples_the_words_name(qaqc, pad):
    import re

    from app.lib.construction_formulas import run_calculation

    line = next(ln for ln in qaqc["formulas"] if ln["id"] == "formula:validate_design_status")
    words = line["purpose"]

    def valid(status, procedure):
        params = {"design_status": pad + status + pad}
        if procedure is not None:
            params["procedure_text"] = procedure
        envelope = run_calculation("validate_design_status", params)
        return envelope["status"], (envelope.get("result") or {}).get("valid")

    # "spaces, hyphens and underscores are read alike (a and b are C)": the
    # three forms get one verdict, valid under a procedure listing the status
    # and not valid under one that does not.
    read = re.search(r"\((.+?) and (.+?) are (\w+)\)", words).groups()
    lists_it = ("Design review procedure: the review statuses are "
                + read[2].replace("_", " ") + ", RELEASED and SUPERSEDED.")
    assert [valid(f, lists_it) for f in read] == [("success", True)] * 3
    assert [valid(f, _drp.LISTS_IFC_IFR_IFI) for f in read] == [("success", False)] * 3
    # "with no procedure text it asks for it"
    assert "with no procedure text it asks for it" in words
    assert valid(read[2], None) == ("needs_input", None)
    assert valid(read[2], "   ")[1] is None
    # "a procedure that states no status rule gives no verdict"
    assert "a procedure that states no status rule gives no verdict" in words
    assert valid(read[2], _drp.STATES_NO_RULE) == ("error", None)
    # The example: one status, two procedures, two verdicts.
    status, first = re.search(r"design_status (\S+), procedure_text forbidding '(\w+)'",
                              line["example"]["given"]).groups()
    second = re.search(r"forbidding only '(\w+)'", line["example"]["result"]).group(1)
    assert first != second

    def forbidding(word):
        return f"Design review procedure: do not use the word '{word}' on a design document."

    assert valid(status, forbidding(first)) == ("success", False)
    assert valid(status, forbidding(second)) == ("success", True)
    assert "An empty status is asked for." in words
    assert run_calculation("validate_design_status",
                           {"design_status": pad + " ",
                            "procedure_text": _drp.FORBIDS_APPROVED})["status"] == "needs_input"


@pytest.mark.parametrize("fraction,refused", [(1.0, True), (0.99, False), (0.5, False)])
def test_qaqc_curing_time_is_unreachable_where_the_words_say(qaqc, fraction, refused):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_curing_time")
    import re

    b, named = (float(x) for x in re.search(
        r"with b given as (\d+), a fraction of (\d+) is refused as unreachable", words).groups())
    assert (fraction == named) is refused                    # the words name one refused pair, run here
    envelope = run_calculation("concrete_curing_time", {"target_strength_fraction": fraction, "gain_b": b})
    assert (envelope["status"] != "success") is refused is (b * fraction >= 1), envelope
    if refused:
        assert "unreachable" in str(envelope), envelope
    else:                                                    # t = a f / (1 - b f), default a
        a = _figure_after(words, ", a")
        assert envelope["result"]["days_to_target"] == round(a * fraction / (1 - b * fraction), 2)


@pytest.mark.parametrize("given,strength,defaulted", [
    ({}, None, False),                                  # none given: said to be missing, never a default
    ({"proposed_hours": 10}, None, False),
    ({"concrete_strength_7h": 2}, 2, False),            # a strength given is not a default
])
def test_qaqc_striking_strength_default_is_the_one_the_words_name(qaqc, given, strength, defaulted):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:formwork_striking_time")
    assert "With no strength result given it says so and assumes none" in words
    result = run_calculation("formwork_striking_time", given)["result"]
    assert result["actual_early_strength_n_mm2"] == strength
    used = {d["parameter"]: d["value"] for d in result.get("defaults_used", [])}
    assert ("concrete_strength_7h" in used) is defaulted
    assert ("No concrete strength result at striking was given." in result["notes"]) is (strength is None)


@pytest.mark.parametrize("fck", [30, 40])
def test_qaqc_rupture_default_form_is_the_one_the_words_give(qaqc, fck):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:modulus_of_rupture")
    k = _figure_after(words, "metric-technical form")
    split_k = _figure_after(words, "split-cylinder figure (")
    # The words convert exactly, as the code does.
    assert "1 kg/cm2 being 0.0980665 N/mm2" in words
    assert next(x for x in qaqc["formulas"] if x["id"] == "formula:modulus_of_rupture")["approved"] is True
    per_n_mm2 = 1 / 0.0980665
    assert "that split-cylinder figure as a percentage of the compressive" in words
    result = run_calculation("modulus_of_rupture", {"fck_n_mm2": fck})["result"]
    root = (fck * per_n_mm2) ** 0.5
    assert result["modulus_of_rupture_n_mm2"] == round(k * root / per_n_mm2, 3)
    assert result["split_cylinder_aci_n_mm2"] == round(split_k * root / per_n_mm2, 3)
    assert result["tensile_pct_of_compressive"] == round(result["split_cylinder_aci_n_mm2"] / fck * 100, 1)


def _signed_after(words, lead):
    """The signed number written right after ``lead`` in ``words``."""
    import re

    found = re.search(re.escape(lead) + r"\s*(-?[0-9]+(?:\.[0-9]+)?)", words)
    assert found, (lead, words)
    return float(found.group(1))


#: The lines that stay off, each with its reason. None since 27 Dec: the owner switched on the
#: two chains he had dropped from sheet 1 ("these too").
KEPT_OFF: dict = {}


@pytest.mark.parametrize("part,kept_off", [
    ("formulas", set()),
    ("chains", set()),
    ("knowledge", set()),
    ("skills", set()),
])
def test_the_only_lines_off_are_the_held_and_the_owners_dropped(shipped, part, kept_off):
    # Off: the lines the owner dropped, and lines whose words changed after they
    # were approved (a re-stamp takes approval away) and that wait for the
    # advisor's seat run. Only the owner's drops are held off by name here
    # (owner, 19 Dec: only BIM is parked); a line waiting for its run is never
    # pinned off, and every off line is one the approved set does not name.
    off = {line["id"] for pack in shipped.values() for line in pack[part] if not line["approved"]}
    approved_named = {i for parts in APPROVED_LINES.values() for i in parts.get(part, set())}
    assert kept_off <= off and kept_off <= set(KEPT_OFF)
    assert not off & approved_named


@pytest.mark.parametrize("quantity,rate,area,total,per_area", [(850, 42.5, 1200, 36125.0, 30.1),
                                                              (320, 115.0, 640, 36800.0, 57.5)])
def test_the_package_cost_chain_is_on_and_gives_its_total_per_area(shipped, quantity, rate, area, total, per_area):
    chain = _chain(shipped["kernel:base"], "package_cost_per_area")
    assert chain["approved"] is True
    assert chain["steps"][1]["inputs"]["total_cost"] == {"from": {"step": 0, "output": "total_cost"}}
    first = _run("unit_cost_total", {"quantity": quantity, "unit_rate": rate})
    assert first["status"] == "success" and first["result"]["total_cost"] == total, first
    second = _run("cost_per_area", {"total_cost": first["result"]["total_cost"], "area": area})
    assert second["status"] == "success" and second["result"]["cost_per_area"] == per_area, second


@pytest.mark.parametrize("values,costs,rate,days,contract,daily,total", [
    ("400000, 600000, 500000", "380000, 560000, 470000", 0.1, 20, 1500000.0, 1500.0, 30000.0),
    ("250000, 350000", "230000, 330000", 0.05, 14, 600000.0, 300.0, 4200.0),
])
def test_the_monthly_values_chain_is_on_and_totals_delay_damages_with_no_cap(
        shipped, values, costs, rate, days, contract, daily, total):
    chain = _chain(shipped["kernel:contracts"], "monthly_values_to_delay_damages")
    assert chain["approved"] is True and "No cap is applied." in chain["purpose"]
    flow = _run("cash_flow", {"monthly_value": values, "monthly_cost": costs, "advance_percent": 10,
                              "retention_percent": 5, "payment_lag_days": 15})
    assert flow["status"] == "success" and flow["result"]["contract_value"] == contract, flow
    damages = _run("delay_damages_daily", {"contract_amount": flow["result"]["contract_value"],
                                           "rate_percent": rate, "days": days})
    assert damages["status"] == "success", damages
    assert (damages["result"]["daily_amount"], damages["result"]["total_amount"]) == (daily, total)
    assert not [key for key in damages["result"] if "cap" in key]


# The CDE post is a workflow of the construction kit: without the kit there is no such
# workflow to run, so its words are proved where it exists.
@pytest.mark.skipif(not os.environ.get("CEREBRUM_DOMAIN_KITS"), reason="requires CEREBRUM_DOMAIN_KITS=construction")
@pytest.mark.parametrize("params,says,phrase", [
    ({}, "cde_project_id is required", "without the project id it asks for it"),
    ({"cde_project_id": "P-100"}, "no question/body to post", "a draft with no question or body is refused"),
    ({"cde_project_id": "P-200", "subject": "Level 3 slab opening", "question": "Confirm the opening size."},
     "is not configured", "nothing is posted and the reply says so"),
    ({"cde_project_id": "P-300", "subject": "Grid C footing", "question": "Confirm the founding level."},
     "is not configured", "no RFI number is made up here"),
])
def test_the_cde_post_line_is_on_and_says_what_the_workflow_does(monkeypatch, params, says, phrase):
    import asyncio
    from pathlib import Path

    from app.agents.driver import routes

    # no connection to a CDE is set up here, whatever the machine's own settings
    for name in ("ACONEX_ENABLED", "ACONEX_CLIENT_ID", "ACONEX_CLIENT_SECRET", "ACONEX_ACCESS_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    path = Path(__file__).resolve().parents[1] / "catalogue_packs" / "contracts.json"
    line = next(x for x in json.loads(path.read_text(encoding="utf-8"))["rag"] if x["id"] == "workflow:cde_post_rfi")
    assert line["approved"] is True and phrase in line["purpose"]
    out = asyncio.run(routes.run({"workflow": "cde_post_rfi", "params": dict(params)},
                                 "post the RFI draft to the CDE", "proj-x", "user-x", "ws-proj-x-1"))
    assert out["ok"] is False and says in str(out.get("missing") or out.get("error")), out
    assert "register number" not in str(out) and "rfi_number" not in str(out)


@pytest.mark.parametrize("part", ["knowledge", "skills", "chains"])
def test_qaqc_lines_other_than_formulas_are_switched_on_with_how_they_were_verified(qaqc, part):
    assert qaqc[part], part
    assert all(line.get("verified_by") in ("run", "read") for line in qaqc[part])
    # a chain is on when every step is on: only one with a step that is off is off
    formulas_off = {line["id"] for line in qaqc["formulas"] if not line["approved"]}
    for line in qaqc[part]:
        waits = part == "chains" and any(step.get("formula") in formulas_off for step in line["steps"])
        assert line["approved"] is not waits, line["id"]


@pytest.mark.parametrize("workshop,period", [("2026-11-16", 15), ("2026-11-23", 22)])
def test_qaqc_review_timeline_takes_the_date_forms_the_words_name(qaqc, workshop, period):
    import datetime
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:check_review_timeline")

    def days(distribution):
        envelope = run_calculation("check_review_timeline",
                                   {"distribution_date": distribution, "workshop_date": workshop,
                                    "procedure_text": _drp.PERIOD_7_CALENDAR})
        return envelope["status"], (envelope.get("result") or {}).get("distribution_period_days")

    # The words name one calendar date to write and two forms read as the same day.
    same = re.search(r"write each date as a calendar date, (\S+); (\S+) and the week date (\S+) "
                     r"are read as the same day,", words)
    assert same, words
    for distribution in same.groups():
        assert days(distribution) == ("success", period), distribution
    # A week with no day: the words say it is read as that week's Monday.
    bare = re.search(r"a week with no day, (\S+), is read as the Monday of that week;", words)
    assert bare, words
    monday = datetime.date.fromisocalendar(int(bare.group(1)[:4]), int(bare.group(1)[-2:]), 1)
    expected = (datetime.date.fromisoformat(workshop) - monday).days
    assert expected != period and days(bare.group(1)) == ("success", expected)
    # The words tell the model to pass no other form, and name what the code does
    # with three written examples: two refused, one read as a date not written.
    other = re.search(r"pass no other form: some are refused, such as (\S+) and (\S+), and some are "
                      r"read with no warning as a date the user did not write, such as (\S+), "
                      r"which is read as (\S+?)\)", words)
    assert other, words
    *refused, loose, read_as = other.groups()
    for distribution in refused:
        assert days(distribution)[0] == "error", distribution
    assert loose != read_as and days(loose) == days(read_as) == ("success", period), loose


# 19 Dec (Job 4c): the words name no shipped minimum or maximum; the period
# is the one the caller's procedure text states. The same dates meet one
# procedure and fail another; a working-day period is not judged; no
# procedure text is asked for.
@pytest.mark.parametrize("workshop,days", [("2026-11-08", 7), ("2026-11-07", 6),
                                           ("2026-11-15", 14), ("2026-11-16", 15)])
def test_qaqc_review_timeline_minimum_is_the_one_the_words_name(qaqc, workshop, days):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:check_review_timeline")
    assert "a period in calendar days is checked in calendar days" in words
    assert "a period in working days is not judged" in words
    assert "with no procedure text it asks for it" in words
    assert "14-day" not in words and "7-day" not in words

    def run(procedure):
        params = {"distribution_date": "2026-11-01", "workshop_date": workshop}
        if procedure is not None:
            params["procedure_text"] = procedure
        return run_calculation("check_review_timeline", params)

    for procedure, need in ((_drp.PERIOD_7_CALENDAR, 7), (_drp.PERIOD_14_CALENDAR, 14)):
        result = run(procedure)["result"]
        assert result["distribution_period_days"] == days
        assert result["compliant"] is (days >= need)
    working = run(_drp.PERIOD_10_WORKING)
    assert working["status"] == "error" and "result" not in working
    asked = run(None)
    assert asked["status"] == "needs_input" and asked["missing"] == ["procedure_text"]


@pytest.mark.parametrize("core,surface,core_ok,delta_ok", [
    (70, 50, True, True), (70.5, 60, False, True), (60, 39.9, True, False), (65, 45, True, True),
])
def test_qaqc_thermal_limits_are_the_ones_the_words_name(qaqc, core, surface, core_ok, delta_ok):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_thermal_cracking_check")
    core_limit = _figure_after(words, "core temperature against a")
    delta_limit = _figure_after(words, "difference against a")
    result = run_calculation("concrete_thermal_cracking_check",
                             {"core_temp_c": core, "surface_temp_c": surface})["result"]
    assert result["core_ok"] is core_ok is (core <= core_limit)
    assert result["delta_ok"] is delta_ok is (round(core - surface, 6) <= delta_limit)
    assert result["thermal_cracking_risk"] is not (core_ok and delta_ok)


@pytest.mark.parametrize("lod", [None, 100, 200, 300, 400, 500])
def test_qaqc_bim_tolerances_are_the_table_the_words_give(qaqc, lod):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:bim_clash_tolerance")
    table = {int(level): float(mm) for level, mm in re.findall(r"(\d{3}): (\d+) mm", words)}
    assert "100: none defined" in words
    default = int(_figure_after(words, "Level"))              # "Level 350 is the labelled default"
    result = run_calculation("bim_clash_tolerance", {} if lod is None else {"lod": lod})["result"]
    assert result["lod"] == (default if lod is None else lod)
    assert result["clash_tolerance_mm"] == table.get(result["lod"])


@pytest.mark.parametrize("temps,hours,index,strength", [
    ("20", "7200", 216000.0, 40.0),          # far past 28 days: capped at the 28-day strength
    ("-20, 20", "24, 24", 720.0, None),      # below the datum counts as 0, not less
    ("-20, -15", "12, 12", 0.0, 0.0),        # all below the datum: nothing gained
])
def test_qaqc_maturity_figures_are_the_ones_the_words_name(qaqc, temps, hours, index, strength):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_maturity_strength")
    datum = _signed_after(words, "datum")
    reference = _figure_after(words, "reference")
    f28 = _figure_after(words, "28-day strength")
    result = run_calculation("concrete_maturity_strength",
                             {"temperature_history_c": temps, "time_intervals_hours": hours})["result"]
    pairs = zip((float(t) for t in temps.split(",")), (float(h) for h in hours.split(",")))
    assert result["maturity_index_c_hrs"] == index == sum(max(t - datum, 0) * h for t, h in pairs)
    assert result["equivalent_age_days"] == round(index / (reference - datum) / 24, 3)
    assert result["predicted_strength_n_mm2"] <= f28
    if strength is not None:
        assert result["predicted_strength_n_mm2"] == strength
    if index >= 100000:                                      # far past 28 days: capped at the words' 28-day figure
        assert result["predicted_strength_n_mm2"] == f28


@pytest.mark.parametrize("given,micro", [({"time_days": 35}, 390.0), ({"time_days": 70}, 520.0),
                                         ({"time_days": 70, "time_constant_days": 70}, 390.0)])
def test_qaqc_shrinkage_defaults_are_the_ones_the_words_name(qaqc, given, micro):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_shrinkage")
    ultimate = _figure_after(words, "Ultimate")
    constant = given.get("time_constant_days", _figure_after(words, "time constant"))
    result = run_calculation("concrete_shrinkage", given)["result"]
    t = given["time_days"]
    assert result["shrinkage_microstrain"] == micro == round(t / (constant + t) * ultimate, 1)


@pytest.mark.parametrize("field,required,passed", [(1.9, None, True), (1.88, None, False),
                                                    (1.8, 90, True), (1.79, 90, False)])
def test_qaqc_compaction_default_is_the_one_the_words_name(qaqc, field, required, passed):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:compaction_control")
    default = _figure_after(words, "required percentage,")
    given = {"field_dry_density": field, "max_dry_density": 2.0}
    if required is not None:
        given["required_compaction_percent"] = required
    result = run_calculation("compaction_control", given)["result"]
    assert result["required_percent"] == (default if required is None else required)
    assert result["passed"] is passed


@pytest.mark.parametrize("pressure,kgf,psi", [(None, 5.1, 72.5), (1, 10.2, 145.0)])
def test_qaqc_grout_pressure_default_is_the_one_the_words_name(qaqc, pressure, kgf, psi):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:grout_pressure_calc")
    default = _figure_after(words, "grout pressure (")
    given = {"tendon_duct_diameter_mm": 50}
    if pressure is not None:
        given["required_pressure_n_mm2"] = pressure
    result = run_calculation("grout_pressure_calc", given)["result"]
    assert result["pressure_n_mm2"] == (default if pressure is None else pressure)
    assert (result["pressure_kg_cm2"], result["pressure_psi"]) == (kgf, psi)
    assert result["strength_28d_n_mm2"] == _figure_after(words, "labelled defaults (")


@pytest.mark.parametrize("strength,design,proposed,hours,based_on", [
    (2.9, None, None, 12.0, "insufficient"),      # just short of the CIRIA minimum
    (3, None, None, 12.0, "test_data"),           # exactly the CIRIA minimum: the time is still 12 h
    (3, None, 8, 12.0, "test_data"),              # a shorter proposed time without the Engineer's approval
    (4, 5, 20, 20, "insufficient"),               # short of design: the longer is the proposed time
    (4, 5, 6, 12.0, "insufficient"),              # short of design: the longer is the BS 8110 minimum
])
def test_qaqc_striking_minima_are_the_ones_the_words_name(qaqc, strength, design, proposed, hours, based_on):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:formwork_striking_time")
    ciria = _figure_after(words, "CIRIA surface minimum (")
    bs8110 = _figure_after(words, "BS 8110 minimum (")
    default_design = _figure_after(words, "design required strength (")
    with_approval = _figure_after(words, "which lowers the minimum to")
    given = {"concrete_strength_7h": strength}
    if design is not None:
        given["design_required_strength"] = design
    if proposed is not None:
        given["proposed_hours"] = proposed
    result = run_calculation("formwork_striking_time", given)["result"]
    assert result["ciria_minimum_strength_n_mm2"] == ciria
    assert result["bs8110_minimum_hours"] == bs8110
    assert result["design_required_strength_n_mm2"] == (default_design if design is None else design)
    meets = strength >= ciria and strength >= result["design_required_strength_n_mm2"]
    assert result["recommended_hours"] == hours == max(proposed or 0, bs8110)
    approved = run_calculation("formwork_striking_time", {**given, "engineer_special_approval": True})["result"]
    assert approved["recommended_hours"] == max(proposed or 0, with_approval if meets else bs8110)
    assert result["based_on"] == based_on


@pytest.mark.parametrize("fck", [30, 40])
def test_qaqc_rupture_aci_form_is_the_one_the_words_give(qaqc, fck):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:modulus_of_rupture")
    k = _figure_after(words, "ACI 318-19")
    result = run_calculation("modulus_of_rupture", {"fck_n_mm2": fck, "code": "ACI 318-19"})["result"]
    assert result["modulus_of_rupture_n_mm2"] == round(k * fck ** 0.5, 3)
    assert "split_cylinder_aci_n_mm2" not in result


# -- each bound a line states: the bound and one step either side, read out of the words --------------


@pytest.mark.parametrize("distribution", ["2026-11-01", "2026-11-20"])
def test_qaqc_review_timeline_bounds_are_the_ones_the_words_name(qaqc, distribution):
    # 19 Dec (Job 4c): the bounds are the periods the line's example gives its
    # two procedures; each is met on its own figure and one day past it, and
    # not one day short of it.
    import datetime
    import re

    from app.lib.construction_formulas import run_calculation

    line = next(ln for ln in qaqc["formulas"] if ln["id"] == "formula:check_review_timeline")
    example = line["example"]
    given_dist, given_work = re.search(r"distribution_date (\S+), workshop_date (\S+),",
                                       example["given"]).groups()
    strict = int(re.search(r"stating at least (\d+) calendar days", example["given"]).group(1))
    loose = int(re.search(r"stating at least (\d+) calendar days", example["result"]).group(1))
    period = int(re.search(r"distribution_period_days (\d+)", example["result"]).group(1))
    assert strict != loose

    def procedure(n):
        return ("Design review procedure: the package shall be distributed at least "
                f"{n} calendar days before the workshop.")

    def result(start, workshop, n):
        out = run_calculation("check_review_timeline", {"distribution_date": start,
                                                        "workshop_date": workshop,
                                                        "procedure_text": procedure(n)})
        assert out["status"] == "success", out
        return out["result"]

    # the example as written: the same dates, two procedures, two verdicts
    assert result(given_dist, given_work, strict)["distribution_period_days"] == period
    assert result(given_dist, given_work, strict)["compliant"] is (period >= strict) is False
    assert result(given_dist, given_work, loose)["compliant"] is (period >= loose) is True
    start = datetime.date.fromisoformat(distribution)
    for n in (strict, loose):
        verdicts = []
        for days in (n - 1, n, n + 1):
            workshop = (start + datetime.timedelta(days=days)).isoformat()
            out = result(distribution, workshop, n)
            assert out["distribution_period_days"] == days, out
            verdicts.append(out["compliant"])
        assert verdicts == [False, True, True], n


@pytest.mark.parametrize("load", [500, 320])
def test_qaqc_cylinder_diameter_ends_are_accepted_as_the_words_say(qaqc, load):
    import math
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_cylinders")
    low, high = re.search(r"from (\d+) to (\d+) mm, both ends accepted: (\d+) and (\d+) mm give a strength",
                          words).groups()[2:]
    assert (low, high) == re.search(r"from (\d+) to (\d+) mm, both ends", words).groups()
    for d in (low, high):
        out = run_calculation("concrete_cylinders", {"failure_load_kn": load, "cylinder_diameter_mm": d})
        assert out["status"] == "success", out
        assert out["result"]["compressive_strength_mpa"] == round(load * 1000 / (math.pi / 4 * float(d) ** 2), 2)


@pytest.mark.parametrize("companion", [5, 30])
def test_qaqc_fineness_ends_are_accepted_as_the_words_say(qaqc, companion):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:fineness_modulus")
    ends = re.search(r"both ends accepted: (\S+) and (\S+) give a modulus", words).groups()
    for end in ends:
        out = run_calculation("fineness_modulus", {"sieve_retained_percentages": [companion, float(end)]})
        assert out["status"] == "success", out
        assert out["result"]["value"] == round((companion + float(end)) / 100, 2)


@pytest.mark.parametrize("surface_for_core", [55, 60])
def test_qaqc_thermal_limits_at_the_bound_are_as_the_words_say(qaqc, surface_for_core):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_thermal_cracking_check")
    core, over = (float(x) for x in re.search(
        r"a core of exactly (\S+) degC is not flagged and (\S+) degC is;", words).groups())
    quiet = [float(x) for x in re.search(r"readings of (\S+) and (\S+) degC are not flagged", words).groups()]
    *loud, shown = (float(x) for x in re.search(
        r"and (\S+) and (\S+) degC, shown as a difference of (\S+) degC, are flagged", words).groups())

    def result(c, s):
        return run_calculation("concrete_thermal_cracking_check", {"core_temp_c": c, "surface_temp_c": s})["result"]

    assert result(core, surface_for_core)["thermal_cracking_risk"] is False
    assert result(over, surface_for_core)["thermal_cracking_risk"] is True
    assert result(*quiet)["thermal_cracking_risk"] is False and result(*quiet)["delta_t_c"] == shown
    assert result(*loud)["thermal_cracking_risk"] is True and result(*loud)["delta_t_c"] == shown
    assert result(quiet[0], quiet[1] - 0.01)["thermal_cracking_risk"] is True     # one step past the bound


@pytest.mark.parametrize("design", [None, 1])
def test_qaqc_striking_at_the_minimum_meets_as_the_words_say(qaqc, design):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:formwork_striking_time")
    assert "at or above both it meets them" in words
    meets, short = (float(x) for x in re.search(r"so (\S+) N/mm2 meets the CIRIA minimum and (\S+) does not",
                                                words).groups())
    given = {} if design is None else {"design_required_strength": design}

    def based_on(strength, **more):
        return run_calculation("formwork_striking_time",
                               {**given, "concrete_strength_7h": strength, **more})["result"]["based_on"]

    assert based_on(meets) == "test_data" and based_on(short) == "insufficient"
    level = 5.0 if design is None else 4.0                   # a strength exactly at the design required strength
    assert based_on(level, design_required_strength=level) == "test_data"
    assert based_on(level, design_required_strength=level + 0.01) == "insufficient"


@pytest.mark.parametrize("max_dd", [2.0, 2.5])
def test_qaqc_compaction_at_the_required_percentage_passes_as_the_words_say(qaqc, max_dd):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:compaction_control")
    assert "passed when it is at or above the required percentage" in words
    found = re.search(r"with (\d+)% required, (\S+) over (\S+) passes, and (\S+) over (\S+), shown as (\S+)%, fails",
                      words).groups()
    required, shown = float(found[0]), float(found[5])

    def result(field, maximum):
        given = {"field_dry_density": field, "max_dry_density": maximum, "required_compaction_percent": required}
        return run_calculation("compaction_control", given)["result"]

    def passed(pct):
        return result(round(max_dd * pct / 100, 6), max_dd)["passed"]

    assert (passed(required - 0.05), passed(required), passed(required + 0.05)) == (False, True, True)
    passes, fails = result(float(found[1]), float(found[2])), result(float(found[3]), float(found[4]))
    assert passes["passed"] is True and fails["passed"] is False
    assert passes["compaction_percent"] == fails["compaction_percent"] == shown == required


@pytest.mark.parametrize("f28", [None, 50])
def test_qaqc_maturity_cap_and_datum_are_as_the_words_say(qaqc, f28):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:concrete_maturity_strength")
    exact, age, past = re.search(r"20 degC for (\d+) h \(an equivalent age of (\S+) days\) gives exactly the 28-day "
                                 r"strength, and 20 degC for (\d+) h is capped at it", words).groups()
    strength = float(f28 or _figure_after(words, "28-day strength"))
    a, b = _figure_after(words, ", a"), _figure_after(words, ", b")
    given = {} if f28 is None else {"strength_28d_n_mm2": f28}

    def run(temps, hours):
        return run_calculation("concrete_maturity_strength",
                               {**given, "temperature_history_c": temps, "time_intervals_hours": hours})["result"]

    at = run([20], [float(exact)])
    assert at["equivalent_age_days"] == float(age) and at["predicted_strength_n_mm2"] == strength
    te = float(exact) / 24                             # at 20 degC the equivalent age is the hours over 24
    assert round(te, 3) == float(age)
    assert abs(te / (a + b * te) - 1) < 1e-12          # "exactly": the unrounded ratio is 1, not only the shown figure
    before = (float(exact) - 1) / 24
    assert before / (a + b * before) < 1 - 1e-6        # one hour less is below the 28-day strength before rounding
    beyond = run([20], [float(past)])
    days = beyond["equivalent_age_days"]
    assert days / (a + b * days) > 1 and beyond["predicted_strength_n_mm2"] == strength
    assert run([20], [600])["predicted_strength_n_mm2"] < strength
    assert "so a temperature at the datum adds 0" in words
    datum = _signed_after(words, "datum")
    assert run([datum, 20], [24, 24])["maturity_index_c_hrs"] == run([20], [24])["maturity_index_c_hrs"]
    assert run([datum + 1, 20], [24, 24])["maturity_index_c_hrs"] == run([20], [24])["maturity_index_c_hrs"] + 24

# -- the contracts pack ----------------------------------------------------------------

@pytest.fixture()
def contracts(shipped):
    return copy.deepcopy(shipped["kernel:contracts"])


@pytest.mark.parametrize("part,dropped", [("formulas", "formula:next_ncr_status"),
                                          ("skills", "skill:contracts.c4")])
def test_contracts_pack_holds_a_line_for_every_formula_and_skill_its_kernel_owns(contracts, entries, part, dropped):
    assert kp.problems(contracts, entries) == []
    contracts[part] = [line for line in contracts[part] if line["id"] != dropped]
    found = kp.problems(contracts, entries)
    assert found == [f"{part}: no line for {dropped}, which the kernel owns"], found


@pytest.mark.parametrize("chain_id", ["monthly_values_to_delay_damages", "delay_range_to_damages_exposure"])
def test_contracts_example_figures_are_what_the_formulas_give(contracts, entries, chain_id):
    chain = _chain(contracts, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


@pytest.mark.parametrize("values,costs,rate,days,daily,total", [
    ("400000, 600000, 500000", "380000, 560000, 470000", 0.1, 20, 1500.0, 30000.0),   # the shipped example
    ("250000, 750000", "200000, 700000", 0.05, 7, 500.0, 3500.0),
])
def test_contracts_contract_value_is_the_delay_damages_contract_amount(contracts, entries, values, costs,
                                                                       rate, days, daily, total):
    chain = _chain(contracts, "monthly_values_to_delay_damages")
    chain["steps"][0]["inputs"].update(monthly_value=values, monthly_cost=costs)
    chain["steps"][1]["inputs"].update(rate_percent=rate, days=days)
    first, second = kp.run_chain(chain, entries)
    assert second["contract_amount"] == first["contract_value"]
    assert second["daily_amount"] == daily
    assert second["total_amount"] == total


@pytest.mark.parametrize("per_day,days", [(5000, (10, 25, 60)), (800, (3, 4, 30))])
def test_contracts_three_delay_totals_are_the_three_point_range(contracts, entries, per_day, days):
    chain = _chain(contracts, "delay_range_to_damages_exposure")
    for step, n in zip(chain["steps"][:3], days):
        step["inputs"].update(amount_per_day=per_day, days=n)
    low, likely, high, risk = kp.run_chain(chain, entries)
    assert [low["total_amount"], likely["total_amount"], high["total_amount"]] == [per_day * n for n in days]
    assert risk["most_likely_total"] == likely["total_amount"]
    assert low["total_amount"] <= risk["min_trial"] <= risk["p50"] <= risk["p80"] <= risk["max_trial"] <= high["total_amount"]


@pytest.mark.parametrize("chain_id,step,change,refused", [
    ("monthly_values_to_delay_damages", 0, {"monthly_cost": "380000, 560000"}, "cash_flow did not run"),
    ("monthly_values_to_delay_damages", 1, {"rate_percent": 150}, "delay_damages_daily did not run"),
    ("delay_range_to_damages_exposure", 2, {"days": -5}, "steps/2: formula:delay_damages_daily did not run"),
])
def test_contracts_a_step_refusal_stops_the_chain(contracts, entries, chain_id, step, change, refused):
    chain = _chain(contracts, chain_id)
    chain["steps"][step]["inputs"].update(change)
    with pytest.raises(kp.KernelPackError) as err:
        kp.run_chain(chain, entries)
    assert refused in str(err.value)


@pytest.mark.parametrize("chain_id,step,name,src,output,expect", [
    ("monthly_values_to_delay_damages", 1, "amount_per_day", 0, "contract_value",
     "unit 'currency' of contract_value does not agree with unit 'currency/day'"),   # a sum into a daily rate
    ("delay_range_to_damages_exposure", 3, "low", 0, "days",
     "unit 'day' of days does not agree with unit 'currency'"),                    # days into a cost
])
def test_contracts_a_link_of_another_unit_is_refused(contracts, entries, chain_id, step, name, src, output, expect):
    chain = _chain(contracts, chain_id)
    assert kp._chain_problems(chain, entries) == []
    chain["steps"][step]["inputs"][name] = {"from": {"step": src, "output": output}}
    found = kp._chain_problems(chain, entries)
    assert any(expect in p for p in found), found


# 19 Dec, Job 4b: the line says the check reads the caller's procedure text and
# checks only what it states. Two unrelated procedures, written here.
_CR_PROC_A = ("Design review procedure. The status word 'APPROVED' is not permitted on "
              "design documents.")
_CR_PROC_B = "Design drawing review: do not use the word 'REJECTED' on a drawing status."


@pytest.mark.parametrize("text,procedure,flagged", [
    ("The engineer APPROVED the drawing.", _CR_PROC_A, ["APPROVED"]),
    ("The engineer APPROVED the drawing.", _CR_PROC_B, []),
    ("The drawing is rejected.", _CR_PROC_B, ["REJECTED"]),
    ("The drawing is rejected.", _CR_PROC_A, []),
])
def test_contracts_critical_rules_check_only_what_the_given_procedure_states(
        contracts, text, procedure, flagged):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(contracts, "formula:enforce_critical_rules")
    for form in ("the project's own design-review procedure text, which the caller gives",
                 "checks only what the given procedure states",
                 "with no procedure text it asks for it"):
        assert form in words, form
    envelope = run_calculation("enforce_critical_rules",
                               {"document_text": text, "procedure_text": procedure})
    assert envelope["status"] == "success", envelope
    assert [v["status"] for v in envelope["result"]["violations"]] == flagged


@pytest.mark.parametrize("params", [
    {"document_text": "The engineer APPROVED the drawing."},
    {"document_text": "The drawing is rejected.", "procedure_text": ""},
])
def test_contracts_critical_rules_with_no_procedure_asks_for_it(contracts, params):
    from app.lib.construction_formulas import run_calculation

    envelope = run_calculation("enforce_critical_rules", params)
    assert envelope["status"] == "needs_input", envelope
    assert "procedure_text" in envelope.get("missing", []), envelope


@pytest.mark.parametrize("seq", [42, 7])
def test_contracts_doc_number_templates_are_what_the_formula_gives(contracts, seq):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(contracts, "formula:generate_doc_number")

    def number(doc_type, n, year=None):
        inputs = {"doc_type": doc_type, "sequence": n}
        if year is not None:
            inputs["year"] = year
        envelope = run_calculation("generate_doc_number", inputs)
        return envelope["status"], (envelope.get("result") or {}).get("document_number")

    four = re.search(r"per type: ([A-Z, and]+?) with 4 digits; ([A-Z, and]+?) with 3; ([A-Z, and]+?) with 3 and the year", words).groups()
    types = [re.findall(r"[A-Z]+", g) for g in four]
    assert [len(t) for t in types] == [5, 3, 2], types
    for t in types[0]:
        assert number(t, seq) == ("success", f"{t}-{seq:04d}")
    for t in types[1]:
        assert number(t, seq, 2024) == ("success", f"{t}-{seq:03d}")
    for t in types[2]:
        assert number(t, seq, 2024) == ("success", f"{t}-2024-{seq:03d}")
        assert number(t, seq) == ("success", f"{t}-{seq:03d}")
    assert "a type outside the list still gives a number" in words
    assert number("xyz", seq) == ("success", f"XYZ-{seq:04d}")


@pytest.mark.parametrize("pad", ["", "  "])
def test_contracts_ncr_status_sequence_is_the_one_the_words_name(contracts, pad):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(contracts, "formula:next_ncr_status")
    sequence = re.search(r"fixed sequence ([A-Z_, ]+?); after", words).group(1).split(", ")
    assert len(sequence) == 8, sequence

    def step(status):
        envelope = run_calculation("next_ncr_status", {"ncr_status": pad + status + pad})
        return envelope["status"], envelope.get("result") or {}

    for here, there in zip(sequence, sequence[1:]):
        status, result = step(here)
        assert status == "success" and result["next_status"] == there, (here, result)
    status, result = step(sequence[-1])
    assert result["next_status"] is None and result["workflow_complete"] is True


@pytest.mark.parametrize("days", [3, 10])
def test_contracts_delay_damages_examples_are_what_the_formula_gives(contracts, days):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(contracts, "formula:delay_damages_daily")
    flat, days_w, total, zero_days = re.search(
        r"(\d+) per day over (\d+) days gives a total of ([\d.]+), while \d+ per day over (\d+) days gives the daily amount and no total",
        words).groups()
    assert float(total) == float(flat) * int(days_w)
    result = run_calculation("delay_damages_daily", {"amount_per_day": float(flat), "days": int(days_w)})["result"]
    assert result["total_amount"] == float(total)
    result = run_calculation("delay_damages_daily", {"amount_per_day": float(flat), "days": int(zero_days)})["result"]
    assert result["daily_amount"] == float(flat) and "total_amount" not in result
    result = run_calculation("delay_damages_daily", {"amount_per_day": float(flat), "days": days})["result"]
    assert result["total_amount"] == round(float(flat) * days, 2)


@pytest.mark.parametrize("swap", [False, True])
def test_contracts_risk_score_band_edges_read_from_the_words(contracts, swap):
    import re

    from app.lib.construction_formulas import run_calculation

    words = _purpose(contracts, "formula:score_risk")
    assert "each a whole-number rating from 1 to 5, out of 25" in words
    green, amber_lo, amber_hi, red = re.search(
        r"GREEN up to (\d+), AMBER (\d+) to (\d+), RED (\d+) and above", words).groups()
    assert (int(green) + 1, int(amber_hi) + 1) == (int(amber_lo), int(red))

    def run(p, i):
        if swap:
            p, i = i, p
        envelope = run_calculation("score_risk", {"probability": p, "impact": i})
        return envelope["status"], envelope.get("result") or {}

    for p, i, score in ((2, 2, 4), (1, 5, 5), (3, 3, 9), (2, 5, 10), (1, 1, 1), (5, 5, 25)):
        band = "GREEN" if score <= int(green) else "AMBER" if score <= int(amber_hi) else "RED"
        status, result = run(p, i)
        assert status == "success" and result["score"] == score and result["band"] == band, (p, i, result)
        assert result["requires_action"] is (band != "GREEN")
    assert run(0, 3)[0] == run(6, 3)[0] == "error"


# -- the procurement pack --------------------------------------------------------------

@pytest.fixture()
def procurement(shipped):
    return copy.deepcopy(shipped["kernel:procurement"])


def _calc(name, inputs):
    from app.lib.construction_formulas import run_calculation

    envelope = run_calculation(name, inputs)
    return envelope["status"], envelope.get("result") or {}


@pytest.mark.parametrize("dropped", ["formula:crane_planning", "formula:evaluate_tender"])
def test_procurement_pack_holds_a_line_for_every_formula_its_kernel_owns(procurement, entries, dropped):
    assert kp.problems(procurement, entries) == []
    procurement["formulas"] = [line for line in procurement["formulas"] if line["id"] != dropped]
    found = kp.problems(procurement, entries)
    assert found == [f"formulas: no line for {dropped}, which the kernel owns"], found


@pytest.mark.parametrize("chain_id", ["net_chart_capacity_to_cranes_needed", "rebar_mass_to_cranes_and_hire"])
def test_procurement_example_figures_are_what_the_formulas_give(procurement, entries, chain_id):
    chain = _chain(procurement, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


@pytest.mark.parametrize("chart,deduct,demand,net,cranes", [
    (12, 0.5, 15000, 11.5, 2),       # the shipped example
    (25, 1.0, 30000, 24.0, 2),       # 24 t at 65 % lifts 889.2 t a day, 23119.2 t a month
])
def test_procurement_net_chart_capacity_is_the_crane_capacity_of_the_count(procurement, entries, chart, deduct,
                                                                         demand, net, cranes):
    chain = _chain(procurement, "net_chart_capacity_to_cranes_needed")
    chain["steps"][0]["inputs"].update(chart_capacity_t=chart, deductions_t=deduct)
    chain["steps"][1]["inputs"].update(total_lift_demand_tons=demand)
    first, second = kp.run_chain(chain, entries)
    assert first["net_capacity_t"] == net
    assert second["crane_capacity_tons"] == first["net_capacity_t"]
    assert second["cranes_required"] == cranes


@pytest.mark.parametrize("length,capacity,rate,cranes,cost", [
    (2500000, 3, 45000, 2, 90000.0),     # the shipped example: 3945.8 t against 2889.9 t a crane
    (1000000, 3, 30000, 1, 30000.0),     # 1578.3 t: one crane
])
def test_procurement_rebar_mass_is_the_month_lift_demand(procurement, entries, length, capacity, rate, cranes, cost):
    chain = _chain(procurement, "rebar_mass_to_cranes_and_hire")
    chain["steps"][0]["inputs"].update(total_length_m=length)
    chain["steps"][1]["inputs"].update(crane_capacity_tons=capacity, dry_hire_rate_per_month=rate)
    first, second = kp.run_chain(chain, entries)
    assert second["total_lift_demand_tons"] == first["total_mass_t"]
    assert second["cranes_required"] == cranes
    assert second["total_monthly_cost"] == cost == cranes * rate


@pytest.mark.parametrize("chain_id,step,change,refused", [
    ("net_chart_capacity_to_cranes_needed", 0, {"deductions_t": 13}, "crane_lift_capacity did not run"),
    ("net_chart_capacity_to_cranes_needed", 1, {"utilization_pct": 100.5}, "crane_planning did not run"),
    ("rebar_mass_to_cranes_and_hire", 0, {"bar_diameter_mm": 2}, "steps/0: formula:rebar_weight did not run"),
])
def test_procurement_a_step_refusal_stops_the_chain(procurement, entries, chain_id, step, change, refused):
    chain = _chain(procurement, chain_id)
    chain["steps"][step]["inputs"].update(change)
    with pytest.raises(kp.KernelPackError) as err:
        kp.run_chain(chain, entries)
    assert refused in str(err.value)


@pytest.mark.parametrize("chain_id,name,output,expect", [
    ("net_chart_capacity_to_cranes_needed", "crane_capacity_tons", "utilization_percent",
     "unit '%' of utilization_percent does not agree with unit 't'"),       # a percentage into a capacity
    ("rebar_mass_to_cranes_and_hire", "total_lift_demand_tons", "total_mass_kg",
     "unit 'kg' of total_mass_kg does not agree with unit 't'"),            # kilograms into tonnes
])
def test_procurement_a_link_of_another_unit_is_refused(procurement, entries, chain_id, name, output, expect):
    chain = _chain(procurement, chain_id)
    assert kp._chain_problems(chain, entries) == []
    chain["steps"][1]["inputs"][name] = {"from": {"step": 0, "output": output}}
    found = kp._chain_problems(chain, entries)
    assert any(expect in p for p in found), found


#: The crane plan the words use: utilisation 65 percent, 2 shifts of 9.5 hours,
#: a 20-minute cycle, 26 working days. None of it is assumed by the code.
_CRANE_PLAN = {"utilization_pct": 65, "shifts_per_day": 2, "hours_per_shift": 9.5,
               "cycle_time_minutes": 20, "working_days": 26}


@pytest.mark.parametrize("scale", [1, 3])
def test_procurement_crane_count_edges_are_the_ones_the_words_name(procurement, scale):
    import re

    words = _purpose(procurement, "formula:crane_planning")
    assert "At 65 percent, 2 shifts of 9.5 hours, a 20-minute cycle and 26 working days" in words
    cap, daily, one, two = re.search(
        r"a (\d+) t crane lifts ([\d.]+) t a day, so (\d+) t in a month needs 1 crane and (\d+) t needs 2", words).groups()
    cap, daily, one, two = float(cap), float(daily), float(one), float(two)
    assert one == daily * 26 and two == one + 1
    # the same edge at another size: scale the crane and the tonnage together
    status, result = _calc("crane_planning", {**_CRANE_PLAN, "total_lift_demand_tons": one * scale,
                                             "crane_capacity_tons": cap * scale})
    assert status == "success" and result["cranes_required"] == 1 and result["daily_tonnage_per_crane"] == daily * scale
    status, result = _calc("crane_planning", {**_CRANE_PLAN, "total_lift_demand_tons": two * scale,
                                             "crane_capacity_tons": cap * scale})
    assert status == "success" and result["cranes_required"] == 2


@pytest.mark.parametrize("demand", [5000, 9633])
def test_procurement_crane_bounds_and_plan_inputs_are_as_the_words_say(procurement, demand):
    words = _purpose(procurement, "formula:crane_planning")
    for said in ("A crane capacity or utilisation of 0 is refused",
                 "a utilisation written as a fraction (0.65) is refused", "100 is taken and 100.5 is refused",
                 "31 working days are taken and 32 are refused", "required: none is assumed"):
        assert said in words, said
    base = {**_CRANE_PLAN, "total_lift_demand_tons": demand, "crane_capacity_tons": 10}
    assert _calc("crane_planning", {**base, "utilization_pct": 0})[0] == "error"
    assert _calc("crane_planning", {**base, "utilization_pct": 0.65})[0] in ("error", "needs_input")
    assert _calc("crane_planning", {**base, "crane_capacity_tons": 0})[0] == "error"
    assert _calc("crane_planning", {**base, "utilization_pct": 100})[0] == "success"
    assert _calc("crane_planning", {**base, "utilization_pct": 100.5})[0] == "error"
    assert _calc("crane_planning", {**base, "working_days": 31})[0] == "success"
    assert _calc("crane_planning", {**base, "working_days": 32})[0] == "error"
    for name in _CRANE_PLAN:
        plan = {k: v for k, v in base.items() if k != name}
        assert _calc("crane_planning", plan)[0] == "needs_input", name


@pytest.mark.parametrize("demand,capacity", [(20000, 8), (10000, 4)])
def test_procurement_crane_cost_is_count_times_the_rate_passed(procurement, demand, capacity):
    import re

    words = _purpose(procurement, "formula:crane_planning")
    assert "without a rate the count is given and the cost is reported not computed" in words
    n, rate, total = (float(x) for x in re.search(r"(\d+) cranes at (\d+) give (\d+) a month", words).groups())
    assert n * rate == total
    base = {**_CRANE_PLAN, "total_lift_demand_tons": demand, "crane_capacity_tons": capacity}
    status, result = _calc("crane_planning", {**base, "dry_hire_rate_per_month": rate})
    assert status == "success" and result["cranes_required"] == n
    assert result["total_monthly_cost"] == total
    status, result = _calc("crane_planning", base)
    assert result["cranes_required"] == n and result["total_monthly_cost"] is None
    assert result["needs_input"] == ["dry_hire_rate_per_month"]


def _tender(tenderers, weights=None):
    inputs = {"tenderers": tenderers}
    if weights is not None:
        inputs["weights"] = weights
    return _calc("evaluate_tender", inputs)


def _totals(result):
    return [(t["name"], t["weighted_total"]) for t in result["ranked_tenderers"]]


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")])
def test_procurement_tender_weights_are_given_never_built_in(procurement, order):
    import re

    words = _purpose(procurement, "formula:evaluate_tender")
    assert "no weights are built in, and without weights it asks for them" in words
    named = re.search(r"Weighted technical ([\d.]+), commercial ([\d.]+), hse ([\d.]+) and local_content ([\d.]+)",
                      words).groups()
    weights = dict(zip(("technical", "commercial", "hse", "local_content"), map(float, named)))
    rows = {}
    for who, scores, total in re.findall(r"(A|B) at (\d+, \d+, \d+ and \d+) totals ([\d.]+)", words):
        rows[who] = (dict(zip(weights, map(float, re.split(r", | and ", scores)))), float(total))
    assert set(rows) == {"A", "B"}
    tenderers = [{"name": who, **rows[who][0]} for who in order]
    status, result = _tender(tenderers)
    assert status == "needs_input"
    status, result = _tender(tenderers, weights)
    assert status == "success"
    assert dict(_totals(result)) == {who: rows[who][1] for who in rows}
    assert result["recommended"]["name"] == "B"


@pytest.mark.parametrize("score", [80, 60])
def test_procurement_tender_weights_add_to_exactly_100_and_are_never_rescaled(procurement, score):
    words = _purpose(procurement, "formula:evaluate_tender")
    assert "Weights are percents and must add to exactly 100" in words
    assert "weights adding to 1 are refused as fractions, with the percent form named" in words
    assert "any other sum is refused, and none is rescaled" in words
    status, result = _tender([{"name": "A", "technical": score, "commercial": 50}], {"technical": 60, "commercial": 40})
    assert status == "success" and _totals(result) == [("A", round(score * 0.6 + 50 * 0.4, 2))]
    # 99.5 was once taken as 100 within a tolerance: it is refused, never rescaled
    status, _ = _tender([{"name": "A", "technical": score, "commercial": 50}], {"technical": 60, "commercial": 39.5})
    assert status == "error"
    # fractions adding to 1 are refused, and the refusal names the percent form
    from app.lib.construction_formulas import run_calculation
    envelope = run_calculation("evaluate_tender", {"tenderers": [{"name": "A", "technical": score, "commercial": 50}],
                                                   "weights": {"technical": 0.6, "commercial": 0.4}})
    assert envelope["status"] == "error" and "technical 60, commercial 40" in str(envelope)
    status, _ = _tender([{"name": "A", "technical": score, "commercial": 50}], {"technical": 60, "commercial": 39.4})
    assert status == "error"


@pytest.mark.parametrize("criterion", ["price", "tender_price"])
def test_procurement_tender_amount_rule_is_as_the_words_say(procurement, criterion):
    words = _purpose(procurement, "formula:evaluate_tender")
    assert "prices 1000000 and 800000 score 80 and 100" in words and "total 80.0 and 76.0 and A is recommended" in words
    rows = [{"name": "A", "technical": 80, criterion: 1000000}, {"name": "B", "technical": 60, criterion: 800000}]
    status, result = _tender(rows, {"technical": 60, criterion: 40})
    assert status == "success" and _totals(result) == [("A", 80.0), ("B", 76.0)]
    assert result["derived_scores"][criterion]["scores"] == {"A": 80.0, "B": 100.0}
    # commercial is a score, not an amount: the same kind of figures are not converted
    rows = [{"name": "A", "technical": 80, "commercial": 70}, {"name": "B", "technical": 60, "commercial": 90}]
    status, result = _tender(rows, {"technical": 60, "commercial": 40})
    assert status == "success" and "derived_scores" not in result
    assert _totals(result) == [("A", 76.0), ("B", 72.0)]


@pytest.mark.parametrize("price_b", [800000, 500000])
def test_procurement_tender_mixed_price_score_is_refused(procurement, price_b):
    words = _purpose(procurement, "formula:evaluate_tender")
    assert "Every tenderer gives the amount or every tenderer gives the score, and a mix is refused" in words
    rows = [{"name": "A", "technical": 80, "price_score": 70, "price": 1000000},
            {"name": "B", "technical": 60, "price": price_b}]
    status, _ = _tender(rows, {"technical": 60, "price": 40})
    assert status == "error"


@pytest.mark.parametrize("first", ["A", "B"])
def test_procurement_tender_missing_score_range_and_ties_are_as_the_words_say(procurement, first):
    words = _purpose(procurement, "formula:evaluate_tender")
    for said in ("a score outside 0 to 100, is refused by name: a missing score is never counted as 0",
                 "Equal totals share a rank, and when the top total is shared no tenderer is recommended"):
        assert said in words, said
    from app.lib.construction_formulas import run_calculation

    envelope = run_calculation("evaluate_tender", {"tenderers": [{"name": "A", "technical": 80},
                                                                {"name": "B", "commercial": 90}],
                                                  "weights": {"technical": 50, "commercial": 50}})
    assert envelope["status"] == "error" and "commercial" in envelope["error"] and "A" in envelope["error"]
    status, _ = _tender([{"name": "A", "technical": 150}], {"technical": 100})
    assert status == "error"
    second = "B" if first == "A" else "A"
    status, result = _tender([{"name": first, "technical": 80}, {"name": second, "technical": 80}], {"technical": 100})
    assert [t["rank"] for t in result["ranked_tenderers"]] == [1, 1]
    assert result["recommended"] is None and result.get("tie_at_top")


@pytest.mark.parametrize("rows", [[{"name": "A", "notes": "late"}], [{"name": "A"}, {"name": "B", "hse": "n/a"}]])
def test_procurement_tender_refusals_are_as_the_words_say(procurement, rows):
    from app.lib.construction_formulas import run_calculation

    weights = {"technical": 100}
    assert run_calculation("evaluate_tender", {"tenderers": [], "weights": weights})["status"] == "error"
    envelope = run_calculation("evaluate_tender", {"tenderers": rows, "weights": weights})
    assert envelope["status"] == "error", envelope
    rows = [dict(r, technical=70) for r in rows]
    assert run_calculation("evaluate_tender", {"tenderers": rows, "weights": weights})["status"] == "success"


def _kb_entry(rule_id):
    with open(os.path.join("app", "knowledge", "construction_kb.json"), encoding="utf-8") as f:
        kb = json.load(f)
    stack = [kb]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("id") == rule_id:
                return node
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    raise AssertionError(rule_id)


def _knowledge_words(pack, kid):
    return next(line for line in pack["knowledge"] if line["id"] == kid)["purpose"]


@pytest.mark.parametrize("cranes", [3, 4])
def test_procurement_heavy_lift_example_is_the_entry_expression(procurement, cranes):
    import re

    words = _knowledge_words(procurement, "knowledge:roads.heavy_lift_feasibility")
    weight, factor, n, each = re.search(r"\(([\d.]+) t at a factor of ([\d.]+) on (\d) cranes is ([\d.]+) t each\)",
                                        words).groups()
    entry = _kb_entry("roads.heavy_lift_feasibility")
    assert entry["expression"] == "beam_wt * rigging_factor / n_cranes"
    assert round(float(weight) * float(factor) / int(n), 2) == float(each)
    assert f"{each} T per crane" in entry["statement"]
    assert round(float(weight) * float(factor) / cranes, 2) != float(each)     # another crane count, another figure
    assert "not verified against a standard" in words and entry["provenance"]["verified_against_standard"] is False


@pytest.mark.parametrize("pair", [("Job Requisition", "Request for Authority to Tender"), ("tender queries", "BAFO")])
def test_procurement_tender_lifecycle_words_follow_the_entry_states(procurement, pair):
    words = _knowledge_words(procurement, "knowledge:procurement.tender_lifecycle")
    named = {"Job Requisition": "JOB_REQUISITION", "Request for Authority to Tender": "RAT_REQUESTED",
             "RFP": "RFP_ISSUED", "tender queries": "TENDER_QUERIES", "tender analysis": "TENDER_ANALYSIS",
             "BAFO": "BAFO", "award": "AWARDED"}
    states = _kb_entry("procurement.tender_lifecycle")["states"]
    at = [words.index(step) for step in named]
    assert at == sorted(at), at
    idx = [states.index(state) for state in named.values()]
    assert idx == sorted(idx), idx
    a, b = pair
    assert words.index(a) < words.index(b) and states.index(named[a]) < states.index(named[b])


# -- the design pack -------------------------------------------------------------------

@pytest.fixture()
def design(shipped):
    return copy.deepcopy(shipped["kernel:design"])


@pytest.mark.parametrize("dropped", ["formula:rc_beam_moment_capacity", "formula:wind_pressure"])
def test_design_pack_holds_a_line_for_every_formula_its_kernel_owns(design, entries, dropped):
    assert kp.problems(design, entries) == []
    design["formulas"] = [line for line in design["formulas"] if line["id"] != dropped]
    found = kp.problems(design, entries)
    assert found == [f"formulas: no line for {dropped}, which the kernel owns"], found


@pytest.mark.parametrize("chain_id", ["support_shear_to_section_shear_stress", "poured_volume_to_embodied_carbon"])
def test_design_example_figures_are_what_the_formulas_give(design, entries, chain_id):
    chain = _chain(design, chain_id)
    assert kp.example_problems(chain, entries) == []
    last = chain["example"][-1]
    last["value"] = round(last["value"] * 1.01, 4)            # one per cent off
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and f"{last['output']} is written" in found[0], found


_COL = {"gross_area_mm2": 160000, "steel_area_mm2": 3200, "fc_mpa": 30, "fy_mpa": 420}
_COL_L = dict(_COL, unsupported_length_mm=3000, radius_gyration_mm=120)
_WALL = {"masonry_strength_mpa": 10, "net_area_mm2": 200000, "height_mm": 3000, "thickness_mm": 200}
_BEAM = {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300, "eff_depth_mm": 450, "fc_mpa": 30}
_SHEAR = {"width_mm": 300, "eff_depth_mm": 450, "fc_mpa": 30}
_DEFL = {"span_m": 6, "ec_mpa": 200000, "i_mm4": 80000000}
_FDN = {"foundation_width_m": 2, "foundation_length_m": 2, "column_load_kn": 800, "soil_bearing_capacity_kn_m2": 250}
_LIFT = {"beam_weight_t": 20, "beam_length_m": 10, "crane_capacity_t": 40, "lift_radius_m": 15}
_UDL = [{"kind": "udl", "w": 20}]
_PT50 = [{"kind": "point", "P": 50, "a": 2}]
_COMP = {"column_diameter_mm": 600, "steel_area_mm2": 10000, "rebar_area_mm2": 3000,
         "concrete_grade_n_mm2": 60, "steel_fy_mpa": 355, "rebar_fy_mpa": 500}
_UPLIFT = {"water_depth": 8, "raft_thickness": 1.5, "floor_count": 5}
_UPLIFT_B = {"water_depth": 6, "raft_thickness": 1.2, "floor_count": 4, "required_fos": 1.1}
_PT = {"span_m": 8, "slab_thickness_m": 0.25, "live_load_kn_m2": 3}
_PT_B = {"span_m": 10, "slab_thickness_m": 0.3, "live_load_kn_m2": 3, "dead_load_kn_m2": 9}

# The 23 lines written first, in the same shape: each figure read from the words.
# An output written "a.b" is the field b of the result's part a.
_ACI_C15 = {"code": "aci", "confinement_ratio": 1.5}

_DESIGN_EXAMPLES_FIRST = [
    ("beam_deflection_cantilever_point_load", dict(_DEFL, p_kn=10), "value", "mm4 deflects "),
    ("beam_deflection_cantilever_point_load", dict(_DEFL, p_kn=10, span_m=4), "value", "and on 4 m "),
    ("beam_deflection_cantilever_point_load", dict(_DEFL, p_kn=0), "value", "a load of 0 gives "),
    ("beam_deflection_cantilever_udl", dict(_DEFL, w_kn_m=10), "value", "mm4 deflects "),
    ("beam_deflection_cantilever_udl", dict(_DEFL, w_kn_m=10, span_m=4), "value", "and on 4 m "),
    ("beam_deflection_ss_point_load_midspan", dict(_DEFL, p_kn=10), "value", "mm4 deflects "),
    ("beam_deflection_ss_point_load_midspan", dict(_DEFL, p_kn=10, span_m=4), "value", "and on 4 m "),
    ("beam_deflection_ss_udl", dict(_DEFL, w_kn_m=10), "value", "mm4 deflects "),
    ("beam_deflection_ss_udl", dict(_DEFL, w_kn_m=10, span_m=4), "value", "and on 4 m "),
    ("beam_deflection_ss_udl", dict(_DEFL, w_kn_m=10, span_m=0), "value", "a load of 0 gives "),
    ("beam_moment_simple", {"udl_w_kn_m": 20, "span_m": 6}, "max_moment_kn_m", "20 kN/m on 6 m gives "),
    ("beam_moment_simple", {"udl_w_kn_m": 15, "span_m": 8}, "max_moment_kn_m", "15 kN/m on 8 m gives "),
    ("beam_moment_fixed_udl", {"udl_w_kn_m": 20, "span_m": 6}, "support_moment_kn_m", "20 kN/m on 6 m gives "),
    ("beam_moment_fixed_udl", {"udl_w_kn_m": 20, "span_m": 6}, "midspan_moment_kn_m", "60.0 and "),
    ("beam_moment_fixed_udl", {"udl_w_kn_m": 15, "span_m": 8}, "max_moment_kn_m", "15 kN/m on 8 m gives "),
    ("beam_moment_fixed_udl", {"udl_w_kn_m": 15, "span_m": 8}, "midspan_moment_kn_m", "80.0 and "),
    ("beam_moment_point_load", {"point_load_kn": 50, "span_m": 6}, "max_moment_kn_m", "50 kN on 6 m gives "),
    ("beam_moment_point_load", {"point_load_kn": 50, "span_m": 6, "distance_from_left_m": 2}, "max_moment_kn_m",
     "kN.m at midspan and "),
    ("beam_moment_point_load", {"point_load_kn": 50, "span_m": 6, "distance_from_left_m": 6}, "max_moment_kn_m",
     "6 m span) gives "),
    ("beam_shear_simple", {"udl_w_kn_m": 20, "span_m": 6}, "max_shear_kn", "20 kN/m on 6 m gives "),
    ("beam_shear_simple", {"udl_w_kn_m": 20, "span_m": 6, "central_point_load_kn": 40}, "max_shear_kn",
     "central 40 kN load "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "simply_supported"}, "reaction_left_kn", "20 kN/m gives "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "cantilever"}, "reaction_left_kn",
     "simply supported; "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "cantilever"}, "moment_left_kn_m", "120.0 kN and "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "propped_cantilever"}, "reaction_left_kn",
     "as a cantilever; "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "propped_cantilever"}, "reaction_right_kn",
     "75.0 and "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "propped_cantilever"}, "moment_left_kn_m",
     "45.0 kN and "),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "fixed_fixed"}, "moment_right_kn_m", "60.0 kN with "),
    ("beam_reactions", {"span_m": 6, "loads": _PT50, "support": "simply_supported"}, "reaction_left_kn", "50 kN at 2 m gives "),
    ("beam_reactions", {"span_m": 6, "loads": _PT50, "support": "simply_supported"}, "reaction_right_kn", "33.333 and "),
    ("beam_reactions", {"span_m": 6, "loads": _PT50, "support": "fixed_fixed"}, "reaction_left_kn",
     "kN simply supported, and "),
    ("beam_reactions", {"span_m": 6, "loads": _PT50, "support": "fixed_fixed"}, "reaction_right_kn", "37.037 and "),
    ("beam_reactions", {"span_m": 6, "loads": _PT50, "support": "fixed_fixed"}, "moment_left_kn_m",
     "12.963 kN with "),
    ("beam_reactions", {"span_m": 6, "loads": _PT50, "support": "fixed_fixed"}, "moment_right_kn_m",
     "-44.444 and "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL, "support": "simply_supported"}, "moment_kn_m", "20 kN/m gives "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL, "support": "simply_supported"}, "position_m", "kN.m sagging at "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL, "support": "cantilever"}, "moment_kn_m",
     "simply supported, "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL, "support": "propped_cantilever"}, "moment_kn_m",
     "as a cantilever, "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL, "support": "fixed_fixed"}, "moment_kn_m",
     "sagging) and "),
    ("beam_governing_moment", {"span_m": 6, "loads": _PT50, "support": "simply_supported"}, "moment_kn_m", "50 kN at 2 m gives "),
    ("beam_governing_moment", {"span_m": 6, "loads": _PT50, "support": "propped_cantilever"}, "moment_kn_m",
     "simply supported and "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL + _PT50, "support": "simply_supported"}, "moment_kn_m", "together give "),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL + _PT50, "support": "simply_supported"}, "position_m", "146.944 at "),
    ("shear_stress_check", {"v_kn": 60, "b_mm": 300, "d_mm": 500}, "shear_stress_n_mm2", "500 mm is "),
    ("shear_stress_check", {"v_kn": 80, "b_mm": 250, "d_mm": 450}, "shear_stress_n_mm2", "450 mm is "),
    ("shear_stress_check", {"v_kn": 0, "b_mm": 300, "d_mm": 500}, "shear_stress_n_mm2", "a shear of 0 gives "),
    ("carbon_footprint_concrete", {"volume_m3": 50}, "total_kgco2e", "50 m3 gives "),
    ("carbon_footprint_concrete", {"volume_m3": 50}, "total_tco2e", "kgCO2e ("),
    ("carbon_footprint_concrete", {"volume_m3": 50, "grade": "C40"}, "total_kgco2e", "with no grade, "),
    ("carbon_footprint_concrete", {"volume_m3": 50, "grade": "c20"}, "total_kgco2e", "at C40 and "),
    ("carbon_footprint_concrete", {"volume_m3": 50, "grade": "C45", "embodied_kgco2e_m3": 410}, "total_kgco2e",
     "410 passed, "),
    ("carbon_footprint_concrete", {"volume_m3": 50, "grade": "c35"}, "factor_kgco2e_m3", "c35 "),
    ("carbon_footprint_concrete", {"volume_m3": 50, "grade": "c25"}, "factor_kgco2e_m3", "c25 "),
    ("unit_weight_concrete", {}, "unit_weight_kg_m3", "concrete when none is given: "),
    ("unit_weight_concrete", {"reinforced": False}, "unit_weight_kg_m3", "is passed, and "),
    ("unit_weight_concrete", {"reinforced": "no"}, "unit_weight_kg_m3", "is passed, and "),
    ("thermal_shrinkage_equivalence", {}, "equivalent_temp_drop_c", "per degree is "),
    ("thermal_shrinkage_equivalence", {"shrinkage_strain": 0.0003, "alpha_c": 0.000012}, "equivalent_temp_drop_c",
     "0.000012 is "),
    ("precast_beam_erection_check", _LIFT, "effective_lift_weight_t", "40 t allowable is "),
    ("precast_beam_erection_check", _LIFT, "utilization_pct", "25.62 t and "),
    ("precast_beam_erection_check", dict(_LIFT, beam_weight_t=31.5), "effective_lift_weight_t", "31.5 t is "),
    ("precast_beam_erection_check", dict(_LIFT, beam_weight_t=31.5), "utilization_pct", "40.0 t and "),
    ("precast_beam_erection_check", dict(_LIFT, beam_weight_t=31.6), "utilization_pct", "31.6 t is "),
    ("precast_beam_erection_check", dict(_LIFT, rigging_weight_t=1, dynamic_factor=1.1), "effective_lift_weight_t",
     "1.1, 20 t is "),
    ("precast_beam_erection_check", dict(_LIFT, rigging_weight_t=1, dynamic_factor=1.1), "utilization_pct",
     "23.1 t and "),
    ("precast_beam_erection_check", dict(_LIFT, beam_length_m=30, lift_radius_m=40), "utilization_pct",
     "25.62 t and "),
    ("foundation_bearing_pressure", _FDN, "bearing_pressure_kn_m2", "250 kN/m2 gives "),
    ("foundation_bearing_pressure", _FDN, "fos_against_bearing", "200.0 kN/m2 and "),
    ("foundation_bearing_pressure", dict(_FDN, foundation_depth_m=1.5, soil_unit_weight_kn_m3=18), "net_pressure_kn_m2", "the net is "),
    ("foundation_bearing_pressure", dict(_FDN, foundation_depth_m=1.5, soil_unit_weight_kn_m3=18), "fos_against_bearing", "173.0 and the factor "),
    ("foundation_bearing_pressure", dict(_FDN, column_load_kn=1800, foundation_length_m=3),
     "bearing_pressure_kn_m2", "2 m by 3 m gives "),
    ("foundation_bearing_pressure", dict(_FDN, column_load_kn=1800, foundation_length_m=3), "fos_against_bearing",
     "300.0 and "),
    ("foundation_bearing_pressure", dict(_FDN, column_load_kn=1004), "fos_against_bearing", "2 m by 2 m shows "),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20}, "factor_of_safety",
     "20 degree slope gives "),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 30}, "factor_of_safety", "30 degree slope "),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20, "cohesion_kpa": 10, "depth_m": 2,
                          "unit_weight_kn_m3": 18},
     "factor_of_safety", "18 kN/m3 soil, "),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20, "cohesion_kpa": 10, "depth_m": 2,
                          "unit_weight_kn_m3": 18},
     "cohesive_term", "(cohesive term "),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 90}, "factor_of_safety",
     "90 degree slope gives "),
    ("dewatering_uplift_check", _UPLIFT, "uplift_force_t_m2", "5 floors gives "),
    ("dewatering_uplift_check", _UPLIFT, "counter_weight_t_m2", "8.0 against "),
    ("dewatering_uplift_check", _UPLIFT, "fos", "a factor of "),
    ("dewatering_uplift_check", _UPLIFT, "min_floors_for_stop", "cannot stop and needs "),
    ("dewatering_uplift_check", dict(_UPLIFT, floor_count=12), "counter_weight_t_m2", "with 12 floors "),
    ("dewatering_uplift_check", dict(_UPLIFT, floor_count=12), "fos", "12.75 and "),
    ("dewatering_uplift_check", _UPLIFT_B, "fos", "required 1.1 is "),
    ("dewatering_uplift_check", _UPLIFT_B, "min_floors_for_stop", "1.0: it cannot stop and needs "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.002, "required_drawdown_m": 5},
     "well_point_spacing_m", "coarse sand or gravel at "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.001, "required_drawdown_m": 5},
     "well_point_spacing_m", "medium sand at "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.00005, "required_drawdown_m": 5},
     "well_point_spacing_m", "fine sand at "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.00001, "required_drawdown_m": 12},
     "well_point_spacing_m", "silty sand at "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.001, "required_drawdown_m": 5}, "stages_needed",
     "5 m is "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.001, "required_drawdown_m": 5.1},
     "stages_needed", "5.1 m is "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.00001, "required_drawdown_m": 12},
     "stages_needed", "12 m at 0.00001 is "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.00001, "required_drawdown_m": 18},
     "stages_needed", "18 m is "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.00001, "required_drawdown_m": 0},
     "stages_needed", "drawdown of 0 gives "),
    ("dewatering_well_point_spacing", {"soil_permeability_m_s": 0.00001, "required_drawdown_m": 12},
     "well_point_diameter_m", "is passed back, "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.5}, "cement_kg_m3", "w/c of 0.5 gives "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.5}, "water_litres_m3", "318 kg cement, "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.5}, "fine_aggregate_kg_m3", "litres of water, "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.5}, "coarse_aggregate_kg_m3", "kg fine and "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.5}, "total_weight_kg_m3", "kg coarse, "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.45, "fine_agg_ratio": 1.5, "coarse_agg_ratio": 3},
     "cement_kg_m3", "1:1.5:3 gives "),
    ("concrete_mix_design_sg", {"w_c_ratio": 0.45, "fine_agg_ratio": 1.5, "coarse_agg_ratio": 3},
     "coarse_aggregate_kg_m3", "398, 179, 597 and "),
    ("concrete_mix_slip_form", {}, "cement_kg_m3", "which is "),
    ("concrete_mix_slip_form", {}, "water_litres_m3", "398 kg cement, "),
    ("concrete_mix_slip_form", {}, "total_weight_kg_m3", "per cubic metre ("),
    ("concrete_mix_slip_form", {"slump_mm": 100}, "retarder_20c_lit_m3", "retarder "),
    ("concrete_mix_slip_form", {"slump_mm": 100}, "retarder_10c_lit_m3", "20 degrees C and "),
    ("post_tensioning_force", _PT, "balanced_load_kn_m", "0.25 m gives "),
    ("post_tensioning_force", _PT, "eccentricity_mm", "balanced, e "),
    ("post_tensioning_force", _PT, "tendon_force_kn", "37.5 mm, "),
    ("post_tensioning_force", _PT, "tendon_area_mm2", "1000.0 kN, "),
    ("post_tensioning_force", _PT, "num_strands", "N/mm2 and "),
    ("post_tensioning_force", _PT_B, "balanced_load_kn_m", "of dead load gives "),
    ("post_tensioning_force", _PT_B, "tendon_force_kn", "45.0 mm, "),
    ("post_tensioning_force", _PT_B, "num_strands", "1875.0 kN and "),
    ("post_tensioning_force", dict(_PT, live_load_kn_m2=30), "tendon_force_kn", "gives the same "),
    # a bare call names both missing areas rather than working a column, so the
    # worked-figure examples below give a steel section and rebar
    ("composite_column_design", dict(_COMP, axial_load_kn=8000), "option_a.capacity_kn", "A is "),
    ("composite_column_design", dict(_COMP, axial_load_kn=8000), "option_b.capacity_kn", "kN and B "),
    ("composite_column_design", dict(_COMP, axial_load_kn=8000, i_beam_weight_t=2), "option_a.capacity_kn",
     "A is "),
]

# Each row: the formula, the call, the output, and the words in the formula's own
# line right before the figure that output must be. The figure is read from the
# words, so a line that misstates a result fails here.
_DESIGN_EXAMPLES = _DESIGN_EXAMPLES_FIRST + [
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600}, "yield_capacity_kn", "net give yield "),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600}, "capacity_kn", "and rupture "),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600, "fy_mpa": 345, "fu_mpa": 450,
                                "code": "EC3"}, "yield_capacity_kn",
     "to EC3 the same areas at 345 and 450 MPa give "),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600, "fy_mpa": 345, "fu_mpa": 450,
                                "code": "EC3"}, "capacity_kn",
     "690.0 and "),
    ("steel_tension_capacity", {"gross_area_mm2": 2000}, "capacity_kn", "the net is the gross: 2000 mm2 gives "),
    ("steel_tension_capacity", {"gross_area_mm2": 3000, "net_area_mm2": 2000, "fy_mpa": 355, "fu_mpa": 510,
                                "code": "Eurocode 3"}, "rupture_capacity_kn", "give 1065.0 and "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20"}, "capacity_kn", "314.2 mm2 and gives "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M24"}, "capacity_kn", "and M24 gives "),
    ("bolt_shear_capacity", {"bolt_area_mm2": 245}, "capacity_kn", "245 giving "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "n_shear_planes": 2}, "capacity_kn", "kN on one plane and "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "grade": "8.8"}, "capacity_kn", "alpha_v 0.6, "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "grade": "10.9"}, "capacity_kn", "and 0.5, "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "shear_strength_mpa": 372}, "capacity_kn",
     "372 MPa given at 0.6 gives "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "shear_strength_mpa": 1000}, "capacity_kn",
     "read as class 10.9, "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "shear_strength_mpa": 400}, "capacity_kn",
     "keeps 0.6 and gives "),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "grade": "10.9"}, "capacity_kn", "10.9 still gives "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 490}, "effective_throat_mm", "gives a "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 490}, "capacity_per_mm_kn", "mm throat, "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 490}, "capacity_kn", "kN per mm and "),
    ("weld_capacity", {"leg_size_mm": 6, "length_mm": 100, "electrode_strength_mpa": 490}, "capacity_kn",
     "100 mm long gives "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 482}, "capacity_kn",
     "electrode on the 8 by 200 weld gives "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3", "electrode_strength_mpa": 490,
                       "beta_w": 0.9}, "capacity_kn",
     "To EC3 at 490 MPa and beta_w 0.9 the 8 by 200 weld gives "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3", "steel_grade": "S275"}, "capacity_kn",
     "come from the grade, "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3", "steel_grade": "S460"}, "capacity_kn",
     "S460 gives "),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 490, "steel_grade": "S275"},
     "capacity_kn", "S275 still gives "),
    ("wind_pressure", {"wind_speed_m_s": 40}, "velocity_pressure_pa", "40 m/s gives "),
    ("wind_pressure", {"wind_speed_m_s": 40}, "velocity_pressure_kn_m2", "Pa ("),
    ("wind_pressure", {"wind_speed_m_s": 30}, "velocity_pressure_pa", "and 30 m/s "),
    ("wind_pressure", {"wind_speed_m_s": 40, "kz": 0.85, "kd": 0.85}, "velocity_pressure_pa", "Kd 0.85 gives "),
    ("wind_pressure", {"wind_speed_m_s": 40, "code": "eurocode"}, "velocity_pressure_pa", "To Eurocode 40 m/s gives "),
    ("wind_pressure", {"wind_speed_m_s": 30, "code": "EN"}, "velocity_pressure_pa", "1000.0 Pa and 30 m/s "),
    ("wind_pressure", {"wind_speed_m_s": 0}, "velocity_pressure_pa", ". 0 m/s gives "),
    # seismic site/system values are refused when not given, so the no-value
    # Cs/base-shear examples are gone; the examples below pass the site values.
    ("seismic_base_shear", {"seismic_weight_kn": 5000, "sds": 0.8, "r": 5, "ie": 1.25},
     "seismic_response_coefficient_cs", "Ie 1.25 gives "),
    ("seismic_base_shear", {"seismic_weight_kn": 5000, "sds": 0.8, "r": 5, "ie": 1.25}, "base_shear_kn",
     "gives 0.2 and "),
    ("seismic_base_shear", {"seismic_weight_kn": 10000, "code": "ec", "ag_g": 0.2, "soil_factor_s": 1.0,
                            "behaviour_factor_q": 3.0, "lambda_factor": 1.0}, "base_shear_kn", "0.1667 and "),
    ("seismic_base_shear", {"seismic_weight_kn": 10000, "code": "ec", "seismic_coefficient": 0.1}, "base_shear_kn",
     "0.1 on 10000 kN gives "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50}, "reduction_factor",
     "on 50 m2 gives factor "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50}, "reduced_live_load_kn_m2",
     "0.573 and "),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400, "floors_supported": 1},
     "reduced_live_load_kn_m2",
     "floor: 0.5 and "),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400, "min_factor": 0.4},
     "reduced_live_load_kn_m2", "for one floor, 0.4 and "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 9}, "reduced_live_load_kn_m2",
     "9 m2 (36 m2 with KLL) gives "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 9.3}, "reduction_factor",
     "(37.2) gives "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 9.3}, "reduced_live_load_kn_m2",
     "0.999 and "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50, "code": "ec"}, "reduction_factor",
     "on 50 m2 gives "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50, "code": "ec"},
     "reduced_live_load_kn_m2", "gives 0.7 and "),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 20, "code": "eurocode"},
     "reduced_live_load_kn_m2", "gives 1.0 and "),
    ("rc_beam_moment_capacity", _BEAM, "moment_capacity_kn_m", "at 30 MPa gives "),
    ("rc_beam_moment_capacity", {"steel_area_mm2": 2000, "fy_mpa": 500, "width_mm": 350, "eff_depth_mm": 550,
                                 "fc_mpa": 40}, "moment_capacity_kn_m", "at 40 MPa gives "),
    ("rc_beam_moment_capacity", dict(_BEAM, code="eurocode"), "moment_capacity_kn_m", "To Eurocode the first gives "),
    ("rc_beam_moment_capacity", dict(_BEAM, steel_area_mm2=0), "moment_capacity_kn_m", " 0 mm2 gives "),
    ("rc_beam_moment_capacity", dict(_BEAM, steel_area_mm2=20000), "moment_capacity_kn_m", "section gives "),
    ("rc_beam_moment_capacity", dict(_BEAM, steel_area_mm2=20000, code="en1992"), "moment_capacity_kn_m",
     "(to Eurocode "),
    ("rc_beam_shear_capacity", _SHEAR, "shear_capacity_kn", "at 30 MPa gives "),
    ("rc_beam_shear_capacity", dict(_SHEAR, fc_mpa=100), "shear_capacity_kn", "at 100 MPa "),
    ("rc_beam_shear_capacity", {"width_mm": 400, "eff_depth_mm": 600, "fc_mpa": 40, "rho_l": 0.02},
     "shear_capacity_kn", "rho 0.02 gives "),
    ("rc_beam_shear_capacity", dict(_SHEAR, code="ec"), "shear_capacity_kn",
     "To Eurocode 300 by 450 mm at 30 MPa gives "),
    ("rc_beam_shear_capacity", dict(_SHEAR, code="ec", rho_l=0.03), "shear_capacity_kn", "held at 0.02, "),
    ("rc_beam_shear_capacity", dict(_SHEAR, code="ec", rho_l=0), "shear_capacity_kn", "the minimum, "),
    ("rc_beam_shear_capacity", dict(_SHEAR, rho_l=0), "shear_capacity_kn", "To ACI rho 0 gives "),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "simply_supported"}, "min_thickness_mm", "A 4800 mm span gives "),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "one_end_continuous"}, "min_thickness_mm",
     "240.0, "),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "both_ends_continuous"}, "min_thickness_mm",
     "200.0, "),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "cantilever"}, "min_thickness_mm", "171.4 and "),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "simply_supported", "fy_mpa": 280}, "min_thickness_mm", "480.0 mm, and "),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "simply_supported", "code": "ec"}, "min_thickness_mm", "simply supported gives "),
    ("slab_thickness_min", {"span_mm": 4800, "code": "ec", "support_condition": "cantilever",
                            "bar_diameter_mm": 12}, "min_thickness_mm", "12 mm bars "),
    ("rebar_lap_length", {"bar_diameter_mm": 16}, "lap_length_mm", "16 mm gives "),
    ("rebar_lap_length", {"bar_diameter_mm": 20}, "lap_length_mm", "800.0 mm and 20 mm "),
    ("rebar_lap_length", dict(_ACI_C15, bar_diameter_mm=16, fy_mpa=420, fc_mpa=30), "lap_length_mm",
     "420 MPa bar: 16 mm gives "),
    ("rebar_lap_length", dict(_ACI_C15, bar_diameter_mm=19, fy_mpa=420, fc_mpa=30), "lap_length_mm", "773.3 mm, 19 mm "),
    ("rebar_lap_length", dict(_ACI_C15, bar_diameter_mm=20, fy_mpa=420, fc_mpa=30), "lap_length_mm", "918.3 mm, 20 mm "),
    ("rebar_lap_length", dict(_ACI_C15, bar_diameter_mm=25, fy_mpa=420, fc_mpa=30), "lap_length_mm", "and 25 mm "),
    ("rebar_lap_length", dict(_ACI_C15, bar_diameter_mm=25, fy_mpa=500, fc_mpa=30), "lap_length_mm",
     "25 mm at 500 MPa gives "),
    ("rebar_lap_length", dict(_ACI_C15, bar_diameter_mm=25, fy_mpa=600, fc_mpa=30), "lap_length_mm", "at 600 MPa "),
    ("rebar_lap_length", {"bar_diameter_mm": 25, "fy_mpa": 420, "fc_mpa": 30, "code": "aci", "confinement_ratio": 2.5},
     "lap_length_mm", "c at 2.5 gives "),
    ("rebar_lap_length", {"bar_diameter_mm": 20, "fy_mpa": 500, "fc_mpa": 30, "code": "EC2"}, "lap_length_mm",
     "30 MPa giving "),
    ("rebar_lap_length", {"bar_diameter_mm": 20, "fy_mpa": 500, "fc_mpa": 30, "code": "EC2"}, "lap_in_bar_diameters",
     "1072.2 mm, "),
    ("rebar_lap_length", {"bar_diameter_mm": 16, "fy_mpa": 500, "fc_mpa": 30, "code": "ec"}, "lap_length_mm",
     "500 MPa bar, 16 mm gives "),
    ("rebar_lap_length", {"bar_diameter_mm": 32, "fy_mpa": 500, "fc_mpa": 30, "code": "ec"}, "lap_length_mm",
     "32 mm "),
    ("rebar_lap_length", {"bar_diameter_mm": 40, "fy_mpa": 500, "fc_mpa": 30, "code": "ec"}, "lap_length_mm",
     "and 40 mm "),
    ("column_axial_capacity", _COL, "axial_capacity_kn", "at 30 MPa gives "),
    ("column_axial_capacity", dict(_COL, tie_type="spiral"), "axial_capacity_kn", "tied, "),
    ("column_axial_capacity", dict(_COL, code="ec"), "axial_capacity_kn", "spiral and "),
    ("column_axial_capacity", {"gross_area_mm2": 250000, "steel_area_mm2": 5000, "fc_mpa": 40, "fy_mpa": 500},
     "axial_capacity_kn", "at 40 MPa gives "),
    ("column_axial_capacity", dict(_COL, steel_area_mm2=0), "axial_capacity_kn", "the first gives "),
    ("column_axial_capacity", _COL_L, "slenderness_ratio", "3000 mm on 120 mm giving "),
    ("column_axial_capacity", _COL_L, "euler_critical_load_kn", "Euler load of "),
    ("column_axial_capacity", _COL_L, "axial_capacity_kn", "at 30 MPa gives "),
    ("column_axial_capacity", dict(_COL_L, unsupported_length_mm=2640), "slenderness_ratio", "2640 mm gives "),
    ("column_axial_capacity", dict(_COL_L, unsupported_length_mm=2650), "slenderness_ratio", "2650 mm "),
    ("column_axial_capacity", dict(_COL_L, applied_load_kn=1500), "moment_magnifier_delta_ns", "Pc)) is "),
    ("column_axial_capacity", dict(_COL_L, applied_load_kn=1500, code="ec"), "slenderness_limit", "sqrt(n), "),
    ("masonry_wall_capacity", _WALL, "h_over_r", "thick gives h / r "),
    ("masonry_wall_capacity", _WALL, "slenderness_reduction_R", "51.96, R "),
    ("masonry_wall_capacity", _WALL, "capacity_kn", "0.8622 and "),
    ("masonry_wall_capacity", dict(_WALL, steel_area_mm2=500, steel_stress_mpa=200), "capacity_kn", "at 200 MPa "),
    ("masonry_wall_capacity", dict(_WALL, height_mm=8000), "h_over_r", "8000 mm high gives h / r "),
    ("masonry_wall_capacity", dict(_WALL, height_mm=8000), "capacity_kn", "0.2552 and "),
    ("masonry_wall_capacity", {"masonry_strength_mpa": 15, "net_area_mm2": 300000, "height_mm": 4000,
                               "thickness_mm": 250}, "capacity_kn", "250 mm thick gives "),
    ("masonry_wall_capacity", dict(_WALL, code="ec6"), "slenderness_lambda_c", "gives lambda_c "),
    ("masonry_wall_capacity", dict(_WALL, code="ec6"), "phi_reduction", "0.4743, Phi_m "),
    ("masonry_wall_capacity", dict(_WALL, code="en1996"), "capacity_kn", "0.746 and "),
    ("masonry_wall_capacity", dict(_WALL, code="ec", eccentricity_mm=0), "capacity_kn", "552.6 kN, and "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30}, "value", "30 N/mm2 giving "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 35}, "value", "and 35 giving "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30, "code": "ACI 318-19"}, "value", "30 N/mm2 giving "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 35, "code": "ACI"}, "value", "and 35 giving "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30, "code": "EC2"}, "value", "GPa: 30 gives "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 35, "code": "EN 1992-1-1"}, "value", "32837 MPa and 35 gives "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30, "code": "metric_technical"}, "value",
     "with its MPa conversion: 30 gives "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30, "code": "metric_technical"}, "value_mpa", "262354 kg/cm2 ("),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 35, "code": "metric technical"}, "value", "(25728 MPa) and 35 gives "),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 35, "code": "metric technical"}, "value_mpa", "283375 kg/cm2 ("),
]


@pytest.mark.parametrize("formula,inputs,output,lead", _DESIGN_EXAMPLES,
                         ids=[f"{row[0]}-{i}" for i, row in enumerate(_DESIGN_EXAMPLES)])
def test_design_line_figures_are_what_the_formula_gives(design, formula, inputs, output, lead):
    words = _purpose(design, f"formula:{formula}")
    status, result = _calc(formula, dict(inputs))
    assert status == "success", result
    value = result
    for part in output.split("."):
        value = value[part]
    assert value == pytest.approx(_signed_after(words, lead), abs=1e-9), (output, result)


@pytest.mark.parametrize("formula,inputs,asks", [
    # a cohesion with no depth was left out of the sum; no drape gave 0 kN and 0 strands
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20, "cohesion_kpa": 10}, "depth"),
    ("post_tensioning_force", dict(_PT, eccentricity_ratio=0), "eccentricity ratio"),
    ("foundation_bearing_pressure", dict(_FDN, foundation_depth_m=1.5), "soil unit weight"),
])
def test_design_lines_ask_where_they_used_to_assume(formula, inputs, asks):
    from app.lib.construction_formulas import run_calculation

    envelope = run_calculation(formula, dict(inputs))
    assert envelope["status"] != "success" and asks in envelope["question"], envelope


@pytest.mark.parametrize("formula,inputs,phrase", [
    ("bolt_shear_capacity", {"bolt_area_mm2": "M21"}, "M21 and class 9.9 are refused"),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "grade": "9.9"}, "M21 and class 9.9 are refused"),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3", "steel_grade": "S999"},
     "S999 to EC3 is refused"),
    ("column_axial_capacity", dict(_COL, steel_area_mm2=160000), "Steel equal to the gross area is refused"),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 0, "code": "ec"},
     "An area of 0 is refused to either code"),
    ("rebar_lap_length", {"bar_diameter_mm": 25, "fy_mpa": 420, "fc_mpa": 30, "confinement_ratio": 3},
     "c 3 is refused"),
])
def test_design_line_refusals_are_what_the_formula_refuses(design, formula, inputs, phrase):
    assert phrase in _purpose(design, f"formula:{formula}")
    status, _ = _calc(formula, dict(inputs))
    assert status != "success"


_SITE = {"ag_g": 0.2, "soil_factor_s": 1.0, "behaviour_factor_q": 3.0}


# The design lines whose words were written again on 26 Dec to what each calculator now
# returns (owner, 26 Dec: "Switch all the formulas on by subject and related teaching").
# A row: a phrase of the line's words and what the calculator does with those inputs.
_OVERHANG_8 = {"span_m": 8, "support": "overhang", "support_positions_m": [2, 6], "loads": _UDL}
_OVERHANG_6 = {"span_m": 6, "support": "overhang", "support_positions_m": [1, 5], "loads": _UDL}


@pytest.mark.parametrize("formula,inputs,phrase,runs", [
    ("wind_pressure", {"wind_speed_m_s": 40, "code": "EC1"}, "EC1 and EN 1991-1-4 are computed to EN 1991-1-4", True),
    ("wind_pressure", {"wind_speed_m_s": 30, "code": "EN 1991-1-4"}, "EC1 and EN 1991-1-4 are computed to EN 1991-1-4", True),
    ("wind_pressure", {"wind_speed_m_s": 30, "code": "EC2"}, "another Eurocode part included, is refused by its own name", False),
    ("seismic_base_shear", dict(_SITE, seismic_weight_kn=10000, code="EC8"), "EC8 and EN 1998-1 are computed to EN 1998-1", True),
    ("seismic_base_shear", {"seismic_weight_kn": 10000, "code": "EN 1998-1", "seismic_coefficient": 0.1},
     "EC8 and EN 1998-1 are computed to EN 1998-1", True),
    ("seismic_base_shear", {"seismic_weight_kn": 10000, "code": "UBC 97", "seismic_coefficient": 0.1},
     "is refused by its own name, not computed to ASCE", False),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50, "code": "EC1"},
     "EC1 and EN 1991-1-1 are computed to EN 1991-1-1", True),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400, "code": "EN 1991-1-1"},
     "EC1 and EN 1991-1-1 are computed to EN 1991-1-1", True),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 0}, "An area of 0 is refused to either code", False),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400},
     "neither floors_supported nor min_factor is given, they are asked for, not assumed", False),
    ("rc_beam_moment_capacity", dict(_BEAM, code="EN 1992-1-1"), "EC2, Eurocode 2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("rc_beam_moment_capacity", dict(_BEAM, code="Eurocode 2"), "EC2, Eurocode 2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("rc_beam_moment_capacity", dict(_BEAM, code="BS 8110"), "is refused by its own name, not computed to ACI", False),
    ("rc_beam_shear_capacity", dict(_SHEAR, code="EC2"), "EC2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("rc_beam_shear_capacity", dict(_SHEAR, code="EN 1992-1-1"), "EC2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("slab_thickness_min", {"span_mm": 4800, "code": "EC2", "support_condition": "simply_supported"},
     "EC2 and Eurocode 2 are computed to EN 1992-1-1", True),
    ("slab_thickness_min", {"span_mm": 6000, "code": "Eurocode 2", "support_condition": "simply_supported"},
     "EC2 and Eurocode 2 are computed to EN 1992-1-1", True),
    ("slab_thickness_min", {"span_mm": 4800, "support_condition": "fixed"}, "The support word fixed is refused", False),
    ("slab_thickness_min", {"span_mm": 4800}, "with no support passed the support is asked for", False),
    ("column_axial_capacity", dict(_COL, code="EC2"), "EC2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("column_axial_capacity", dict(_COL, code="EN 1992-1-1"), "EC2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("masonry_wall_capacity", dict(_WALL, code="Eurocode 6"), "EC 6 and Eurocode 6 are computed to EN 1996-1-1", True),
    ("masonry_wall_capacity", dict(_WALL, code="EC 6"), "EC 6 and Eurocode 6 are computed to EN 1996-1-1", True),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600, "code": "BS 5950"},
     "BS 5950 is refused by its own name, not computed to AISC", False),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600, "code": "EC3"},
     "to Eurocode fy and fu are asked for, not assumed", False),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200}, "to AISC the electrode strength is asked for", False),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3"},
     "to Eurocode the steel grade, or the electrode strength and beta_w", False),
    ("beam_reactions", {"span_m": 6, "support": "simply_supported", "loads": []},
     "No load list is not taken as no load: the loads are asked for", False),
    ("beam_reactions", {"span_m": 6, "loads": _UDL}, "with none passed it is asked for, not assumed", False),
    ("beam_reactions", {"span_m": 6, "support": "overhang", "loads": _UDL}, "overhang without support_positions_m is refused", False),
    ("beam_reactions", _OVERHANG_8, "On 8 m with supports at 2 and 6 m, 20 kN/m gives 80.0 and 80.0 kN", True),
    ("beam_governing_moment", {"span_m": 6, "loads": _UDL}, "with none passed the support is asked for", False),
    ("beam_governing_moment", _OVERHANG_6, "On 6 m with supports at 1 and 5 m, 20 kN/m gives 30.0 kN.m sagging", True),
    ("post_tensioning_force", {"span_m": 8, "slab_thickness_m": 0.25, "live_load_kn_m2": 3, "eccentricity_ratio": 0},
     "An eccentricity ratio of 0 is refused", False),
    ("post_tensioning_force", {"span_m": 10, "slab_thickness_m": 0.3, "dead_load_kn_m2": 9, "live_load_kn_m2": 3,
                               "eccentricity_ratio": 0}, "An eccentricity ratio of 0 is refused", False),
])
def test_a_design_lines_words_are_what_the_calculator_does(design, formula, inputs, phrase, runs):
    line = next(x for x in design["formulas"] if x["id"] == f"formula:{formula}")
    assert phrase in line["purpose"] and line["approved"] is True
    status, result = _calc(formula, dict(inputs))
    assert (status == "success") is runs, result


_BEAM_SHEAR_RULE = ("It needs the span and at least one load: with only a central point load the uniform load is "
                    "taken as 0 and said so")


@pytest.mark.parametrize("given,shear", [({"span_m": 8, "central_point_load_kn": 40}, 20.0),
                                         ({"span_m": 6, "central_point_load_kn": 25}, 12.5)])
def test_the_beam_shear_with_only_a_point_load_takes_the_uniform_load_as_0_and_says_so(design, given, shear):
    assert _BEAM_SHEAR_RULE in _purpose(design, "formula:beam_shear_simple")
    status, result = _calc("beam_shear_simple", dict(given))
    assert status == "success", result
    assert result["max_shear_kn"] == shear == given["central_point_load_kn"] / 2
    assert [(d["parameter"], d["value"]) for d in result["defaults_used"]] == [("udl_w_kn_m", 0.0)]


@pytest.mark.parametrize("given,asked", [({"span_m": 6}, "udl_w_kn_m"), ({"span_m": 8}, "udl_w_kn_m"),
                                         ({"central_point_load_kn": 40}, "span_m"), ({"udl_w_kn_m": 20}, "span_m")])
def test_the_beam_shear_asks_for_what_its_words_say_it_needs(design, given, asked):
    words = _purpose(design, "formula:beam_shear_simple")
    assert "with neither load it asks for the uniform load" in words and "It needs the span" in words
    env = _run("beam_shear_simple", given)
    assert env["status"] == "needs_input" and f"missing required {asked}" in env["error"], env


@pytest.mark.parametrize("load,section,shear,stress", [
    ({"udl_w_kn_m": 20, "span_m": 6, "central_point_load_kn": 40}, {"b_mm": 300, "d_mm": 500}, 80.0, 0.533),
    ({"udl_w_kn_m": 15, "span_m": 8, "central_point_load_kn": 30}, {"b_mm": 250, "d_mm": 450}, 75.0, 0.667),
])
def test_the_support_shear_chain_runs_its_beam_shear_into_the_section(design, load, section, shear, stress):
    # the chain re-run with the beam shear's words of 27 Dec: step 0's shear is step 1's force
    chain = _chain(design, "support_shear_to_section_shear_stress")
    assert [step["formula"] for step in chain["steps"]] == ["formula:beam_shear_simple", "formula:shear_stress_check"]
    assert chain["steps"][1]["inputs"]["v_kn"] == {"from": {"step": 0, "output": "max_shear_kn"}}
    first = _run("beam_shear_simple", load)
    assert first["status"] == "success" and first["result"]["max_shear_kn"] == shear, first
    second = _run("shear_stress_check", dict(section, v_kn=first["result"]["max_shear_kn"]))
    assert second["status"] == "success" and second["result"]["shear_stress_n_mm2"] == stress, second


# Each figure the new words give, on two sets of figures a line: the words hold it and
# the calculator returns it.
@pytest.mark.parametrize("formula,inputs,output,figure,words", [
    ("wind_pressure", {"wind_speed_m_s": 30, "code": "EC1"}, "velocity_pressure_pa", 562.5, "30 m/s gives 562.5 Pa"),
    # every figure the audit of 26 Dec found the words state with no run of their own
    ("beam_shear_simple", {"udl_w_kn_m": 15, "span_m": 8}, "max_shear_kn", 60.0, "15 kN/m on 8 m gives 60.0 kN"),
    ("beam_shear_simple", {"udl_w_kn_m": 15, "span_m": 8, "central_point_load_kn": 30}, "max_shear_kn", 75.0,
     "with a central 30 kN load 75.0 kN"),
    ("beam_shear_simple", {"span_m": 8, "central_point_load_kn": 40}, "max_shear_kn", 20.0,
     "(40 kN on 8 m gives 20.0 kN)"),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20, "cohesion_kpa": 10, "depth_m": 3,
                          "unit_weight_kn_m3": 20}, "factor_of_safety", 2.105, "at 3 m in 20 kN/m3 soil 2.105"),
    ("slope_fos_simple", {"friction_angle_deg": 30, "slope_angle_deg": 20, "cohesion_kpa": 10, "depth_m": 3,
                          "unit_weight_kn_m3": 20}, "cohesive_term", 0.519, "(cohesive term 0.519)"),
    ("masonry_wall_capacity", dict(_WALL, height_mm=8000), "slenderness_reduction_R", 0.2552, "R 0.2552 and 127.6"),
    ("masonry_wall_capacity", dict(_WALL, height_mm=8000), "capacity_kn", 127.6, "R 0.2552 and 127.6"),
    ("post_tensioning_force", _PT_B, "eccentricity_mm", 45.0, "gives 6.75, 45.0 mm, 1875.0"),
    ("post_tensioning_force", _PT_B, "balanced_load_kn_m", 6.75, "gives 6.75, 45.0 mm, 1875.0"),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "simply_supported"}, "reaction_right_kn", 60.0,
     "20 kN/m gives 60.0 and 60.0 kN"),
    ("beam_reactions", {"span_m": 8, "loads": _UDL, "support": "overhang", "support_positions_m": [2, 6]},
     "reaction_right_kn", 80.0, "gives 80.0 and 80.0 kN with -40.0"),
    ("beam_reactions", {"span_m": 6, "loads": _UDL, "support": "overhang", "support_positions_m": [1, 5]},
     "reaction_right_kn", 60.0, "1 and 5 m 60.0 and 60.0 kN"),
    ("seismic_base_shear", dict(_SITE, seismic_weight_kn=10000, code="ec", lambda_factor=1.0),
     "seismic_response_coefficient_cs", 0.1667, "gives 0.1667 and 1666.67"),
    ("wind_pressure", {"wind_speed_m_s": 40, "code": "EN 1991-1-4"}, "velocity_pressure_pa", 1000.0, "40 m/s gives 1000.0 Pa"),
    ("seismic_base_shear", dict(_SITE, seismic_weight_kn=10000, code="EC8"), "base_shear_kn", 1416.67, "10000 kN gives 1416.67 kN"),
    ("seismic_base_shear", dict(_SITE, seismic_weight_kn=5000, code="EN 1998-1"), "base_shear_kn", 708.33, "5000 kN gives 708.33 kN"),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50, "code": "EC1"},
     "reduced_live_load_kn_m2", 3.36, "4.8 kN/m2 on 50 m2 gives 3.36"),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400, "code": "EN 1991-1-1"},
     "reduced_live_load_kn_m2", 2.625, "5 kN/m2 on 400 m2 gives 2.625"),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400, "floors_supported": 1},
     "reduced_live_load_kn_m2", 2.5, "0.5 and 2.5 kN/m2 for one floor"),
    ("live_load_reduction", {"base_live_load_kn_m2": 5, "tributary_area_m2": 400, "floors_supported": 2},
     "reduced_live_load_kn_m2", 2.0, "0.4 and 2.0 for two or more"),
    ("rc_beam_moment_capacity", dict(_BEAM, code="EC2"), "moment_capacity_kn_m", 221.51, "the first beam gives 221.51 kN.m"),
    ("rc_beam_moment_capacity", {"steel_area_mm2": 2000, "fy_mpa": 500, "width_mm": 350, "eff_depth_mm": 550, "fc_mpa": 40,
                                 "code": "EC2"}, "moment_capacity_kn_m", 437.75, "the second 437.75 kN.m"),
    ("rc_beam_shear_capacity", dict(_SHEAR, code="EC2"), "shear_capacity_kn", 83.9, "300 by 450 mm at 30 MPa gives 83.9 kN"),
    ("rc_beam_shear_capacity", {"width_mm": 400, "eff_depth_mm": 600, "fc_mpa": 40, "rho_l": 0.02, "code": "EC2"},
     "shear_capacity_kn", 195.74, "with rho 0.02 gives 195.74 kN"),
    ("slab_thickness_min", {"span_mm": 4800, "code": "EC2", "support_condition": "simply_supported"},
     "min_thickness_mm", 265.0, "4800 mm gives 265.0 mm"),
    ("slab_thickness_min", {"span_mm": 6000, "code": "EC2", "support_condition": "simply_supported"},
     "min_thickness_mm", 325.0, "6000 mm gives 325.0 mm"),
    ("column_axial_capacity", dict(_COL, code="EC2"), "axial_capacity_kn", 4304.7, "the first column gives 4304.7 kN"),
    ("column_axial_capacity", {"gross_area_mm2": 250000, "steel_area_mm2": 5000, "fc_mpa": 40, "fy_mpa": 500, "code": "EC2"},
     "axial_capacity_kn", 8707.2, "at 40 MPa gives 8707.2 kN"),
    ("masonry_wall_capacity", dict(_WALL, code="EC 6"), "capacity_kn", 552.6, "the 3000 by 200 mm wall gives 552.6 kN and"),
    ("masonry_wall_capacity", {"masonry_strength_mpa": 15, "net_area_mm2": 300000, "height_mm": 4000, "thickness_mm": 250,
                               "code": "EC 6"}, "capacity_kn", 1206.7, "250 mm thick gives 1206.7 kN"),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600, "code": "EC3", "fy_mpa": 345, "fu_mpa": 450},
     "capacity_kn", 518.4, "at 345 and 450 MPa give 690.0 and 518.4 kN"),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3", "electrode_strength_mpa": 490, "beta_w": 0.9},
     "capacity_kn", 284.46, "To EC3 at 490 MPa and beta_w 0.9 the 8 by 200 weld gives 284.46 kN"),
    ("weld_capacity", {"leg_size_mm": 6, "length_mm": 100, "electrode_strength_mpa": 490}, "capacity_kn", 93.54,
     "a 6 mm leg 100 mm long gives 93.54 kN"),
    ("beam_reactions", _OVERHANG_8, "moment_left_kn_m", -40.0, "80.0 and 80.0 kN with -40.0 kN.m over each support"),
    ("beam_reactions", _OVERHANG_6, "moment_left_kn_m", -10.0, "60.0 and 60.0 kN with -10.0 kN.m"),
    ("beam_governing_moment", _OVERHANG_6, "moment_kn_m", 30.0, "30.0 kN.m sagging at 3.0 m"),
    ("beam_governing_moment", _OVERHANG_8, "moment_kn_m", -40.0, "-40.0 kN.m hogging at 2.0 m"),
])
def test_each_figure_of_the_new_words_is_what_the_calculator_returns(design, formula, inputs, output, figure, words):
    assert words in _purpose(design, f"formula:{formula}")
    status, result = _calc(formula, dict(inputs))
    assert status == "success", result
    assert result[output] == pytest.approx(figure, abs=0.01), result


@pytest.mark.parametrize("fck,default,split,pct,aci", [(30, 4.117, 3.053, 10.2, 3.396), (40, 4.753, 3.525, 8.8, 3.921)])
def test_the_rupture_figures_of_the_new_words_are_what_the_calculator_returns(qaqc, fck, default, split, pct, aci):
    from app.lib.construction_formulas import run_calculation

    words = _purpose(qaqc, "formula:modulus_of_rupture")
    lead = "At 30 MPa the default gives" if fck == 30 else "at 40 MPa"
    assert f"{lead} {default}" in words and f"{aci} MPa" in words
    got = run_calculation("modulus_of_rupture", {"fck_n_mm2": fck})["result"]
    assert (got["modulus_of_rupture_n_mm2"], got["split_cylinder_aci_n_mm2"], got["tensile_pct_of_compressive"]) == (
        default, split, pct)
    assert run_calculation("modulus_of_rupture", {"fck_n_mm2": fck, "code": "ACI 318-19"})["result"]["value"] == aci


# The three lines rebuilt with their calculators (owner, 26 Dec: "Cross check all these
# formulas and delete and build the messed up one"): on, with words that say what each does.
@pytest.mark.parametrize("formula,inputs,phrase,runs", [
    ("rebar_lap_length", {"bar_diameter_mm": 20}, "said as a rule of thumb and not a code check", True),
    ("rebar_lap_length", {"bar_diameter_mm": 20, "code": "aci"}, "fy and fc are asked for when missing, not assumed", False),
    ("rebar_lap_length", {"bar_diameter_mm": 20, "fy_mpa": 500, "fc_mpa": 30, "code": "ACI 318-19"},
     "With no c given none is assumed: the lap is given at c 1.5 and at c 2.5", True),
    ("rebar_lap_length", {"bar_diameter_mm": 16, "fy_mpa": 500, "fc_mpa": 30, "code": "EC2"},
     "EC2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("rebar_lap_length", {"bar_diameter_mm": 20, "fy_mpa": 420, "fc_mpa": 30, "code": "EN 1992-1-1"},
     "EC2 and EN 1992-1-1 are computed to EN 1992-1-1", True),
    ("rebar_lap_length", {"bar_diameter_mm": 20, "fy_mpa": 500, "fc_mpa": 30, "code": "BS 8110"},
     "Another code is refused by its own name, not computed to ACI", False),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3"}, "the class or fub is asked for, not assumed", False),
    ("bolt_shear_capacity", {"bolt_area_mm2": 314.16}, "an area given as a number is used as given", True),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30, "code": "EC2"},
     "Any name of Eurocode 2 gives EN 1992-1-1 Table 3.1", True),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 35, "code": "eurocode"},
     "Any name of Eurocode 2 gives EN 1992-1-1 Table 3.1", True),
    ("modulus_of_elasticity_concrete", {"fck_n_mm2": 30, "code": "BS 8110"},
     "Another code, such as BS 8110, is refused by its own name", False),
])
def test_a_rebuilt_calculators_line_says_what_it_does(design, formula, inputs, phrase, runs):
    line = next(x for x in design["formulas"] if x["id"] == f"formula:{formula}")
    assert phrase in line["purpose"] and line["approved"] is True
    status, result = _calc(formula, dict(inputs))
    assert (status == "success") is runs, result


@pytest.mark.parametrize("db,fy,ends", [(20, 500, (1654.2, 992.5)), (16, 420, (773.3, 464.0))])
def test_the_lap_at_both_ends_of_the_confinement_term_is_what_the_words_give(design, db, fy, ends):
    words = _purpose(design, "formula:rebar_lap_length")
    status, result = _calc("rebar_lap_length", {"bar_diameter_mm": db, "fy_mpa": fy, "fc_mpa": 30, "code": "aci"})
    assert status == "success", result
    assert tuple(e["lap_length_mm"] for e in result["laps_by_confinement"]) == ends
    if db == 20:
        assert "gives 1654.2 mm (82.7 bar diameters) at 1.5 and 992.5 mm (49.6) at 2.5" in words


@pytest.mark.parametrize("formula,inputs", [
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20", "code": "EC3", "grade": "8.8"}),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200, "code": "EC3", "steel_grade": "S999",
                       "electrode_strength_mpa": 510, "beta_w": 0.9}),
    ("column_axial_capacity", dict(_COL, steel_area_mm2=159999)),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 0.01, "code": "ec"}),
])
def test_design_next_to_a_refusal_the_formula_runs(formula, inputs):
    status, result = _calc(formula, dict(inputs))
    assert status == "success", result


@pytest.mark.parametrize("load,finite", [(1500, True), (100000, False)])
def test_design_column_magnifier_past_the_euler_bound_is_inf_not_a_refusal(design, load, finite):
    import math

    assert "it is inf, not a refusal" in _purpose(design, "formula:column_axial_capacity")
    status, result = _calc("column_axial_capacity", dict(_COL_L, applied_load_kn=load))
    assert status == "success", result
    assert math.isfinite(result["moment_magnifier_delta_ns"]) is finite


@pytest.mark.parametrize("code", ["aci", "eurocode"])
@pytest.mark.parametrize("length,slender", [(2640, False), (2650, True)])
def test_design_column_slenderness_limit_is_the_one_the_words_name(design, code, length, slender):
    # with no applied load both codes hold the ratio against the one limit the words name
    limit = _figure_after(_purpose(design, "formula:column_axial_capacity"), "against a limit of ")
    status, result = _calc("column_axial_capacity", dict(_COL_L, unsupported_length_mm=length, code=code))
    assert status == "success", result
    assert result["is_slender"] is slender
    assert (result["slenderness_ratio"] > limit) is slender


@pytest.mark.parametrize("formula,output,unit", [
    ("modulus_of_elasticity_concrete", "value", "currency"),
])
def test_design_line_names_the_declared_unit_it_says_is_wrong(design, formula, output, unit):
    import app.lib.construction_formulas  # noqa: F401  (registers the formulas)
    from app.lib import formula_registry as fr

    words = _purpose(design, f"formula:{formula}")
    if f"declared in {unit}" in words or f"declared as {unit}" in words:
        # a line may say so only while it is true: once the declaration is
        # right the line is off until the owner approves its new words
        line = next(row for row in design["formulas"] if row["id"] == f"formula:{formula}")
        assert fr.get(formula).outputs[output] == unit or line["approved"] is False
    else:
        assert fr.get(formula).outputs[output] != unit


# The critical-path pass (hat procedure l2, pack line skill:planning.l2)
# computes from the durations and logic it is given and assumes none itself
# (owner, 10 Dec: "for critical path it stays"); a duration that had to be
# estimated is estimated BEFORE the pass and stated there as an ASSUMPTION.
CPM_PASS = ("hat l2 ", "skill:planning.l2 ")


def _assumption_lines(hat, pack):
    """Every planning line that speaks of assuming or estimating: the hat's
    rules, guidance and each procedure's fields, and the pack's skill lines."""
    texts = [("hat rules", hat["playbook"]["rules"]), ("hat guidance", hat["system_prompt_guidance"])]
    for proc in hat["playbook"]["procedures"]:
        texts += [(f"hat {proc['id']} {k}", v) for k, v in proc.items() if isinstance(v, str)]
    texts += [("pack guidance", pack["guidance"])] + [("pack rule", r) for r in pack["rules"]]
    for line in pack["skills"]:
        for key in ("purpose", "when_not", "done_when"):
            texts.append((f"{line['id']} {key}", line.get(key) or ""))
        texts += [(f"{line['id']} refusal", r) for r in line.get("refusals") or []]
    return [(where, t) for where, t in texts if "assum" in t.lower() or "estimat" in t.lower()]


def _forbidding(lines):
    """The lines, outside the critical-path pass, that forbid an assumption
    outright instead of stating it as one."""
    return [w for w, t in lines if not w.startswith(CPM_PASS) and "as an assumption" not in t.lower()]


def _planning_hat():
    path = os.path.join(os.path.dirname(kp.packs_dir()), "app", "agents", "manifests", "fork.hat.planning.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("source", ["hat", "pack"])
def test_planning_lines_state_an_assumption_and_never_forbid_one(shipped, source):
    # Owner, 10 Dec: a rate or duration no document or encoded item gives is
    # estimated and stated as an ASSUMPTION with its reason; no planning line
    # outside the critical-path pass may forbid that outright.
    hat, pack = _planning_hat(), copy.deepcopy(shipped["kernel:planning"])
    lines = [x for x in _assumption_lines(hat, pack) if x[0].startswith(source) or
             (source == "pack" and x[0].startswith("skill:"))]
    assert [w for w, _ in lines if not w.startswith(CPM_PASS)], source
    assert _forbidding(lines) == []


@pytest.mark.parametrize("source", ["hat", "pack"])
def test_the_critical_path_pass_assumes_none_itself(shipped, source):
    # Owner, 10 Dec: "for critical path it stays": its lines say it assumes
    # no durations, and none of them lets the pass state its own assumption.
    hat, pack = _planning_hat(), copy.deepcopy(shipped["kernel:planning"])
    cpm = [(w, t) for w, t in _assumption_lines(hat, pack)
           if w.startswith(CPM_PASS) and
           (w.startswith("hat") if source == "hat" else w.startswith("skill"))]
    assert cpm, source
    assert any("assuming durations" in t or "assumes no durations" in t for _, t in cpm)
    assert [w for w, t in cpm if "as an assumption" in t.lower()] == []


@pytest.mark.parametrize("old", ["no assumption was introduced.", "estimating rates."])
def test_a_line_that_forbids_any_assumption_is_found(shipped, old):
    hat, pack = _planning_hat(), copy.deepcopy(shipped["kernel:planning"])
    if old.startswith("no"):
        proc = next(p for p in hat["playbook"]["procedures"] if not f"hat {p['id']} ".startswith(CPM_PASS))
        proc["done_when"] = "the work is done, " + old
    else:
        next(s for s in pack["skills"] if s.get("refusals"))["refusals"].append(old)
    assert len(_forbidding(_assumption_lines(hat, pack))) == 1


@pytest.mark.parametrize("field", ["purpose", "output"])
def test_the_same_words_inside_the_critical_path_pass_are_not_flagged(shipped, field):
    hat, pack = _planning_hat(), copy.deepcopy(shipped["kernel:planning"])
    before = _forbidding(_assumption_lines(hat, pack))
    next(p for p in hat["playbook"]["procedures"] if f"hat {p['id']} ".startswith(CPM_PASS))[field] +=         " and no assumption was introduced."
    assert _forbidding(_assumption_lines(hat, pack)) == before == []


# -- the owner's standing policy (12 Dec): P8 and P9 ---------------------------------

#: The packs the policy has been applied to: sheet 3 (quantities) and sheet 2
#: (planning and procurement).
_POLICY_KERNELS = ("kernel:quantities", "kernel:planning", "kernel:procurement")


@pytest.mark.parametrize("kernel", _POLICY_KERNELS)
def test_every_switched_on_line_says_how_it_was_verified(shipped, kernel):
    # P9: each switched-on line carries verified_by, run or read; a chain is
    # always run, and so is a line whose example says it was run. A craft
    # item taught on the sheet is a line too.
    pack = shipped[kernel]
    for part in ("formulas", "knowledge", "skills", "chains", "craft"):
        for line in pack.get(part) or []:
            if not line["approved"]:
                continue
            assert line.get("verified_by") in ("run", "read"), (kernel, line["id"])
            example = line.get("example")
            result = str(example.get("result", "")) if isinstance(example, dict) else ""
            if part == "chains" or "(calculator run)" in result or "evaluator run)" in result:
                assert line["verified_by"] == "run", (kernel, line["id"])


def test_verified_by_is_shown_on_the_sheet(shipped, entries):
    text = "\n".join(kp.kernel_teaching(shipped["kernel:quantities"], entries))
    assert "  verified by: run" in text and "  verified by: read" in text


#: Every shipped kernel pack; each is checked with all packs loaded, so a step
#: whose formula lives in another pack is still judged.
_SHIPPED_KERNELS = ["kernel:base", "kernel:commercial", "kernel:contracts", "kernel:design", "kernel:planning",
                    "kernel:procurement", "kernel:qaqc", "kernel:quantities", "kernel:safety"]


@pytest.mark.parametrize("kernel", _SHIPPED_KERNELS)
def test_no_shipped_chain_is_on_with_a_step_that_is_off(shipped, entries, kernel):
    assert set(shipped) <= set(_SHIPPED_KERNELS), sorted(shipped)
    held = kp.chains_off_steps(shipped, entries)
    assert {key: off for key, off in held.items() if key[0] == kernel} == {}


@pytest.mark.parametrize("formula, chain_id, off_step, also_held, kept", [
    # cost_buildup_concrete is step 1 of both concrete chains
    ("formula:cost_buildup_concrete", "slab_concrete_to_certificate_due", "step 1 formula:cost_buildup_concrete",
     ("slab_concrete_to_price",), "slab_rebar_to_price"),
    # cost_buildup_rebar is step 2 of the rebar chain only
    ("formula:cost_buildup_rebar", "slab_rebar_to_price", "step 2 formula:cost_buildup_rebar",
     (), "slab_concrete_to_price"),
])
def test_a_chain_with_a_step_that_is_off_is_held_and_reported(tmp_path, shipped, entries,
                                                               formula, chain_id, off_step, also_held, kept):
    # P8: switching a step off holds every chain that runs it, by name, and the
    # check says so; the chain is not taught while it is held.
    packs = copy.deepcopy(shipped)
    for line in packs["kernel:quantities"]["formulas"]:
        if line["id"] == formula:
            line["approved"] = False
    held = kp.chains_off_steps(packs, entries)
    assert held[("kernel:quantities", chain_id)] == [off_step]
    for other in also_held:
        assert ("kernel:quantities", other) in held
    found = kp.check(_write_root(tmp_path, list(packs.values())))
    assert any(p.startswith(f"kernel:quantities: chains/{chain_id}: switched on with a step "
                            f"that is off ({off_step})") for p in found), found
    teaching = "\n".join(kp.kernel_teaching(packs["kernel:quantities"], entries,
                                            held={chain_id, *also_held}))
    assert chain_id not in teaching
    assert kept in teaching


@pytest.mark.parametrize("stage, word", [("first_fix", "forty"), ("testing_commissioning", "fifty")])
def test_a_chain_input_may_be_a_table_of_numbers(planning, stage, word):
    chain = _chain(planning, "programme_to_crew_productivity")
    assert kp.problems(planning) == []
    chain["steps"][0]["inputs"]["stage_output_rates"][stage] = word
    assert any("stage_output_rates" in p for p in kp.problems(planning))
