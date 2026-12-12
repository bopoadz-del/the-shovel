"""Plumbing programme, tender weights and approved-chain text: the guard each
one runs first, held to what it prints."""
import pytest

from app.agents.driver.kernel_packs import chain_text
from app.agents.hats.planning.formulas.construction_formulas import plumbing_flow_programme
from app.agents.hats.procurement.formulas.construction_knowledge import _fraction_weights

_RATES = {"1st_fix_marking_piping": 100, "2nd_fix_sanitary_fittings": 100,
          "final_fix_pumps_tanks": 100, "testing_commissioning": 100}
_DAYS = {"material_submittal": 5, "procurement": 10, "water_connection": 2, "handover": 1}


@pytest.mark.parametrize("floor_area_m2, num_floors", [(0, 5), (1000, 0), (-10, 3)])
def test_plumbing_flow_programme_refuses_no_area_or_no_floors(floor_area_m2, num_floors):
    out = plumbing_flow_programme(floor_area_m2, num_floors,
                                  stage_output_rates=_RATES, fixed_stage_days=_DAYS)
    assert out == {"error": "floor_area_m2 and num_floors must be > 0"}


@pytest.mark.parametrize("floor_area_m2, num_floors, rate_days, total_days", [
    # 1000 m2 x 5 floors = 5000 m2; 5000 / 100 m2/day = 50 days a rated stage;
    # 4 rated stages x 50 + 5 + 10 + 2 + 1 = 218.
    (1000, 5, 50, 218),
    # 150 m2 x 2 floors = 300 m2; 300 / 100 = 3 days; 4 x 3 + 18 = 30.
    (150, 2, 3, 30),
])
def test_plumbing_flow_programme_sizes_the_rated_stages(floor_area_m2, num_floors, rate_days, total_days):
    out = plumbing_flow_programme(floor_area_m2, num_floors,
                                  stage_output_rates=_RATES, fixed_stage_days=_DAYS)
    assert out["stages"]["1st_fix_marking_piping"]["days"] == rate_days
    assert out["total_days"] == total_days


@pytest.mark.parametrize("weights", [{}, {1: 50, 2: 50}])
def test_fraction_weights_refuses_when_no_criterion_is_named(weights):
    assert _fraction_weights(weights) == (weights, False, "no criterion weights given")


@pytest.mark.parametrize("weights, fractions", [
    ({"price": 60, "quality": 40}, {"price": 0.6, "quality": 0.4}),
    ({"price": 45, "technical": 35, "programme": 20},
     {"price": 0.45, "technical": 0.35, "programme": 0.2}),
])
def test_fraction_weights_reads_percent_weights(weights, fractions):
    assert _fraction_weights(weights) == (fractions, True, None)


_CHAIN = {
    "id": "benchmark_rate_to_crews",
    "purpose": "Crews for a finishing quantity.",
    "steps": [
        {"formula": "formula:productivity_benchmark", "inputs": {"work_item": "internal wall plaster"}},
        {"formula": "formula:crew_sizing",
         "inputs": {"quantity": 5000, "rate_per_crew_day": {"from": {"step": 0, "output": "rate_per_crew_day"}}}},
    ],
}
_STEPS = ('  step 0: formula:productivity_benchmark(work_item="internal wall plaster")\n'
          "  step 1: formula:crew_sizing(quantity=5000, rate_per_crew_day=step 0's rate_per_crew_day)")


@pytest.mark.parametrize("when_not, text", [
    ("When the project's own rate per crew-day is known: use crew_sizing on that rate.",
     "- benchmark_rate_to_crews: Crews for a finishing quantity.\n"
     "  not for: When the project's own rate per crew-day is known: use crew_sizing on that rate.\n"
     + _STEPS),
    ("When the work item is not a template row.",
     "- benchmark_rate_to_crews: Crews for a finishing quantity.\n"
     "  not for: When the work item is not a template row.\n"
     + _STEPS),
    ("",
     "- benchmark_rate_to_crews: Crews for a finishing quantity.\n" + _STEPS),
])
def test_chain_text_names_when_the_chain_is_not_for(when_not, text):
    assert chain_text({**_CHAIN, "when_not": when_not}) == text
