"""Worked examples on planning pack lines against their sources: a calculation
line's figures are what ``run_calculation`` gives, a knowledge line's figures
are what its cited document states."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.lib.construction_formulas import run_calculation

ROOT = Path(__file__).resolve().parents[1]


def _example(line_id: str) -> dict:
    pack = json.loads((ROOT / "catalogue_packs" / "planning.json").read_text(encoding="utf-8"))
    return next(x for x in pack["formulas"] + pack["knowledge"] if x["id"] == line_id)["example"]


def _network(result: dict) -> str:
    floats = {a["id"]: (a["total_float"], a["free_float"]) for a in result["activities"]}
    assert floats["C"][0] == floats["C"][1]
    return (f"project duration {result['project_duration']} working days; critical path "
            f"{', '.join(result['critical_path'])}; total and free float of C {floats['C'][0]} days")


def _staff(result: dict) -> str:
    return (f"{result['total_supervisors']} supervisors; {result['hse_officers']} HSE officer; "
            f"{result['document_controllers']} document controller; "
            f"{result['total_supervision_staff']} supervision staff in all")


@pytest.mark.parametrize("name,params,words", [
    ("cpm_network", {"activities": [
        {"id": "A", "duration": 5}, {"id": "B", "duration": 8, "predecessors": ["A"]},
        {"id": "C", "duration": 3, "predecessors": ["A"]},
        {"id": "D", "duration": 4, "predecessors": ["B", "C"]}]}, _network),
    ("supervision_ratio", {"concrete_m3": 6000, "concrete_m3_per_supervisor": 2000,
                           "supervisors_per_hse_officer": 3,
                           "staff_per_document_controller": 10}, _staff),
])
def test_calculation_example_is_what_run_calculation_gives(name, params, words):
    ran = run_calculation(name, params)
    assert ran["status"] == "success"
    assert _example(f"formula:{name}")["result"] == f"{words(ran['result'])} (calculator run)"


@pytest.mark.parametrize("name,source_lines,said", [
    ("productivity_norms_planning_defaults",
     ["| Internal plaster, 2 coats | m² | 14 | 18 | 24 |"],
     ["14 m2 a day low", "18 typical", "24 high"]),
    ("evm_thresholds_and_traffic_lights",
     ["CPI of 0.85 → RED", "CPI of 0.95 → AMBER", "CPI of 1.05 → GREEN"],
     ["0.85 is red", "0.95 is amber", "1.05 is green"]),
])
def test_knowledge_example_figures_are_in_the_cited_document(name, source_lines, said):
    document = (ROOT / "docs" / "knowledge" / f"{name}.md").read_text(encoding="utf-8")
    result = _example(f"knowledge:{name}")["result"]
    for line in source_lines:
        assert line in document
    for words in said:
        assert words in result
