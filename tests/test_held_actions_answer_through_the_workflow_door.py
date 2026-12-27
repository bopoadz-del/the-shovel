"""The container actions offered as workflows on 27 Dec answer through the
door the model calls (``run_workflow``: ``routes.run``), on a project this
test builds, with inputs keyed as their cards declare them. Two inputs each;
the files are written here and stored as documents of the project, and a file
input is given as the document's id, as the model gives it."""
from __future__ import annotations

import asyncio

import fitz
import pytest

from app.agents.driver import routes
from tests.conftest import requires_construction_kit

SPEC = ("SECTION 03 30 00 CAST-IN-PLACE CONCRETE\nConcrete shall be grade C30/37 to BS EN 206.\n"
        "Reinforcement: high yield steel B500B to BS 4449.\nSubmit shop drawings for approval. "
        "Test cubes at 7 and 28 days.\nSECTION 05 12 00 STRUCTURAL STEEL\nSteel grade S355 to "
        "BS EN 10025. Hold point inspection before casting.")
CONTRACT = ("CONDITIONS OF CONTRACT\nClause 8.7 Delay damages: the Contractor shall pay delay damages "
            "of 0.1% of the Contract Price per day.\nClause 14.9 Retention: 5% of each interim payment, "
            "half released at taking over.\nClause 4.2 Insurance required shall cover the Works.")
REPORT = "DAILY SITE REPORT\nConcrete pour slab level 2: 120 m3. Rebar fixed 9 t. Weather dry."


def _pdf(folder, name: str, text: str) -> str:
    path = str(folder / name)
    doc = fitz.open()
    doc.new_page().insert_text((50, 72), text, fontsize=9)
    doc.save(path)
    doc.close()
    return path


def _document(pid: str, folder, name: str, text: str) -> str:
    """A PDF of ``text`` stored as a document of the project: its id."""
    from app.core import projects

    path = _pdf(folder, name, text)
    return projects.add_document(project_id=pid, original_name=name, stored_as=name, file_path=path)["id"]


CASES = [
    ("benchmark_lookup", {"item": "concrete C30/37", "unit": "m3"}),
    ("benchmark_lookup", {"item": "rebar B500B", "unit": "t", "quantity": 9}),
    ("estimate_costs", {"boq": [{"description": "concrete C30/37", "quantity": 120, "unit": "m3"}]}),
    ("estimate_costs", {"quantities": {"concrete_m3": 120, "formwork_m2": 300}}),
    ("generate_construction_report", {"file_path": ("report.pdf", REPORT)}),
    ("generate_construction_report", {"file_path": ("spec.pdf", SPEC)}),
    ("procurement_analysis", {"line_items": [{"description": "concrete C30/37", "quantity": 120, "unit": "m3"},
                                             {"description": "rebar B500B", "quantity": 9, "unit": "t"}]}),
    ("procurement_analysis", {"quantities": {"concrete_m3": 120}}),
    ("progress_tracker", {"planned_percent": 40, "actual_percent": 35, "contract_value": 1000000}),
    ("progress_tracker", {"activities": [{"name": "Slab L2", "planned_percent": 60, "actual_percent": 50}]}),
    ("safety_briefing", {"text": "Excavation 3 m deep beside a live road, then crane lifts of precast units"}),
    ("safety_briefing", {"text": "Hot works on the roof membrane and work at height on scaffold"}),
    ("spec_analyze", {"text": SPEC}),
    ("spec_analyze", {"file_path": ("spec.pdf", SPEC)}),
    ("process_specification_full", {"extracted_text": SPEC}),
    ("process_specification_full", {"file_path": ("spec.pdf", SPEC), "division": "03"}),
    ("process_contract", {"file_path": ("contract.pdf", CONTRACT)}),
    ("process_contract", {"file_path": ("contract.pdf", CONTRACT), "contract_type": "fidic"}),
]


@requires_construction_kit
@pytest.mark.parametrize("workflow, given", CASES)
def test_an_offered_action_answers_through_run_workflow(tmp_path, workflow, given):
    from app.core import projects

    pid = projects.create_project(f"reach {workflow} {tmp_path.name}")["id"]
    params = {k: _document(pid, tmp_path, *v) if isinstance(v, tuple) else v for k, v in given.items()}
    assert workflow in routes.catalogue()
    out = asyncio.run(routes.run({"workflow": workflow, "params": params},
                                 f"run {workflow.replace('_', ' ')}", pid, "system", None))
    assert out["ok"] is True, out
    assert out["answer"]
    assert "not_its_inputs" not in out


@requires_construction_kit
@pytest.mark.parametrize("workflow, given", [
    ("spec_analyze", ("spec.pdf", SPEC)),
    ("process_contract", ("contract.pdf", CONTRACT)),
])
def test_a_path_given_for_a_file_is_refused_at_the_door(tmp_path, workflow, given):
    from app.core import projects

    pid = projects.create_project(f"path {workflow} {tmp_path.name}")["id"]
    path = _pdf(tmp_path, *given)
    out = asyncio.run(routes.run({"workflow": workflow, "params": {"file_path": path}},
                                 f"run {workflow.replace('_', ' ')}", pid, "system", None))
    assert out == {"ok": False, "workflow": workflow, "inputs": routes.card_inputs(workflow),
                   "missing": (f"file_path: {path!r} is not a document of this project held on this "
                               "platform. Give the document's id from list_project_documents.")}


@requires_construction_kit
@pytest.mark.parametrize("given, said", [
    ({}, "overhead 10% (assumed: not given)"),
    ({"overhead_percent": 12, "profit_percent": 6, "contingency_percent": 0}, "overhead 12% (given)"),
])
def test_the_estimate_answer_says_which_percentages_were_given(tmp_path, given, said):
    from app.core import projects

    pid = projects.create_project(f"estimate {tmp_path.name}")["id"]
    out = asyncio.run(routes.run({"workflow": "estimate_costs", "params": {
        "boq": [{"description": "concrete C30/37", "quantity": 120, "unit": "m3"}], **given}},
        "estimate it", pid, "system", None))
    assert out["ok"] is True, out
    assert said in out["answer"]
