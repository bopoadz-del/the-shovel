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


# -- door (schedule export): each export writes a workbook of its own -------------------

@pytest.mark.parametrize("first, second", [
    (("Piling", "Pile caps"), ("Roofing",)),
    (("Survey",), ("Kerbs", "Paving", "Marking")),
])
def test_a_schedule_exported_before_another_still_reads_back_as_its_own(first, second):
    # The finding: the main branch's own run read back a broken workbook. Every
    # export wrote one fixed file in the shared temporary folder, so an export
    # made while another was being read replaced it under the reader.
    import openpyxl

    from app.blocks.schedule_excel_writer import ScheduleExcelWriterBlock

    def export(names):
        rows = [{"id": str(i), "wbs": f"1.{i}", "name": name, "duration": 3,
                 "predecessors": [str(i - 1)] if i > 1 else [], "manpower": 4}
                for i, name in enumerate(names, 1)]
        out = asyncio.new_event_loop().run_until_complete(
            ScheduleExcelWriterBlock().process({"activities": rows, "meta": {"project": "P"}}))
        assert out["status"] == "success", out
        return out["file_path"]

    def texts(path):
        sheet = openpyxl.load_workbook(path)["L2 Schedule"]
        return {cell.value for row in sheet.iter_rows() for cell in row if isinstance(cell.value, str)}

    one = export(first)
    two = export(second)  # written after the first, before the first is read back
    assert one != two
    # the second step is fed by the first: its path, read only now, still holds its own rows
    assert set(first) <= texts(one) and not set(second) & texts(one)
    assert set(second) <= texts(two) and not set(first) & texts(two)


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
