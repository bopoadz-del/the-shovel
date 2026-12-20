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


# -- teaching (base pack craft): the working sheet and a block's band ---------------------

def _base_craft(kind_word):
    """The base pack's craft note whose text opens with ``kind_word``. The note
    is the fix; deleting it turns the test that reads it red."""
    import json
    import os

    from app.agents.driver import kernel_packs as kp

    with open(os.path.join(kp.packs_dir(), "base.json"), encoding="utf-8") as f:
        pack = json.load(f)
    found = [e for e in pack.get("craft") or [] if e["text"].startswith(kind_word)]
    assert len(found) == 1, kind_word
    assert kp.schema_problems(pack) == []
    return found[0]["text"]


def _sheet(givens, plan):
    from app.agents.driver import sheet as ws

    s, problems = ws.apply_update(ws.new_sheet("seat", "q"), {"givens": givens, "plan": plan})
    assert problems == []
    return s


@pytest.mark.parametrize("dims, factor", [((12, 1.5, 2), 1.25), ((6, 4, 1.5), 1.3)])
def test_a_step_named_by_the_sheets_own_answer_runs_and_feeds_the_next(dims, factor):
    # The seat turn: run_step on an id the plan did not hold, and a plan step on a
    # formula of several outputs that named none. The note teaches the repair the
    # sheet itself names: an id the plan holds, and an output from its list.
    from app.agents.driver import sheet as ws
    from app.agents.driver import tools

    note = _base_craft("Working sheet")
    for word in (tools.SHEET_UPDATE, tools.RUN_STEP, "'Gives'", "output"):
        assert word in note, word
    step_doc = next(t for t in tools.sheet_schemas() if t["function"]["name"] == tools.SHEET_UPDATE)
    assert "after 'Gives'" in str(step_doc), "the note and the schema name the same list"

    keys = ("length_m", "width_m", "depth_m")
    givens = [{"id": f"g{i + 1}", "value": v, "unit": "m"} for i, v in enumerate(dims)]
    givens.append({"id": "g4", "value": factor, "unit": "-"})
    inputs = {**{k: f"g{i + 1}" for i, k in enumerate(keys)}, "bulking_factor": "g4"}
    s = _sheet(givens, [{"id": "s1", "entry": "formula:excavation_volume", "inputs": inputs}])
    s = ws.run_step(s, "s2", "c0")
    assert "s2 is not a plan step" in s["steps"][-1]["error"]
    s = ws.run_step(s, "s1", "c1")
    error = next(x for x in s["steps"] if x["id"] == "s1")["error"]
    listed = error.split("set the step's output to one of: ", 1)[1].split(", ")
    assert "loose_volume_m3" in listed and "bank_volume_m3" in listed
    # second step, fed by the first: the output is taken from the first answer's own list
    s, problems = ws.apply_update(s, {"plan": [
        {"id": "s1", "entry": "formula:excavation_volume", "inputs": inputs, "output": "loose_volume_m3"},
        {"id": "s2", "entry": "formula:arithmetic_step", "inputs": {"a": "s1", "b": "g4", "operator": "divide"}}]})
    assert problems == []
    s = ws.run_step(ws.run_step(s, "s1", "c2"), "s2", "c3")
    done = {x["id"]: x for x in s["steps"]}
    bank = dims[0] * dims[1] * dims[2]
    assert done["s1"]["status"] == "done" and done["s1"]["result"]["value"] == pytest.approx(bank * factor)
    assert done["s2"]["status"] == "done" and done["s2"]["result"]["value"] == pytest.approx(bank)


@pytest.mark.parametrize("probability, impact, project_limit", [(3, 4, 15), (2, 2, 3)])
def test_the_blocks_band_is_its_own_and_the_projects_limit_judges_the_score(probability, impact, project_limit):
    # The seat turn: score_risk handed back its fixed band and 'requires action'.
    # The note: say the band is the block's, and judge by the project's own limit.
    from app.agents.driver import sheet as ws

    note = _base_craft("A block's band")
    for word in ("band", "requires action", "block's", "project's own", "own judgement"):
        assert word in note, word
    givens = [{"id": "g1", "value": probability, "unit": "-"}, {"id": "g2", "value": impact, "unit": "-"},
              {"id": "g3", "value": project_limit, "unit": "-", "source": "the project's risk matrix"}]
    s = _sheet(givens, [
        {"id": "s1", "entry": "formula:score_risk", "inputs": {"probability": "g1", "impact": "g2"},
         "output": "score"},
        {"id": "s2", "entry": "formula:arithmetic_step", "inputs": {"a": "s1", "b": "g3", "operator": "subtract"}}])
    s = ws.run_step(ws.run_step(s, "s1", "c1"), "s2", "c2")
    done = {x["id"]: x for x in s["steps"]}
    score = probability * impact
    assert done["s1"]["status"] == "done" and done["s1"]["result"]["value"] == pytest.approx(score)
    # the second step is fed by the first: the project's limit, not the block's band, sets the side
    assert done["s2"]["status"] == "done" and done["s2"]["result"]["value"] == pytest.approx(score - project_limit)
    from app.lib import formula_registry
    band = formula_registry.get("score_risk").fn(probability=probability, impact=impact)["band"]
    assert (band == "RED") != (score - project_limit > 0), "the block's band and the project's limit part ways here"


@pytest.mark.parametrize("items, carried", [
    ((("4,000", "12", "48,000.00"), ("2,500", "30", "75,000.00")), "190,000.00"),
    ((("120", "55", "6,600.00"), ("80", "40", "3,200.00"), ("15", "300", "4,500.00")), "31,250.00"),
])
def test_a_carried_line_the_reader_marks_item_is_read_and_left_out_of_the_items_sum(items, carried):
    # The seat turn: a section's page total, carried to collection, came back
    # with kind item (its figure covers lines of the page that sit in another
    # piece, so the arithmetic cannot call it a collection), and naming every id
    # of the section summed it into the items. The note: read the description,
    # never pass such a line to the aggregate, and never give a sum of rows as
    # the bill's printed total.
    from app.core import bill_aggregate as agg

    note = _base_craft("Reading a bill of quantities")
    for word in ("carried to collection", "kind column says item", "bill_rows_aggregate", "rate-only",
                 "provisional sum", "Never add up a total yourself", "printed total"):
        assert word in note, word
    path = ("BILL 1 - GENERAL ITEMS",)
    rows = [agg.SheetRow(path, f"A{n}", f"measured item {n}", "m2", q, r, a, [1])
            for n, (q, r, a) in enumerate(items, start=1)]
    rows.append(agg.SheetRow(path, "", "Carried to Collection", "", "", "", carried, [1]))
    read = agg.read_section(rows, 1)
    lines = [line.split(" | ") for line in read["rows"]]
    assert lines[-1][3] == "Carried to Collection" and lines[-1][-1] == agg.ROW_ITEM, "the seat turn's reader kind"
    everything = agg.aggregate_ids(rows, [line[0] for line in lines], measure=agg.MEASURE_AMOUNT)
    # second step, fed by the first: the ids the read printed, carried line left out by its description
    named = [line[0] for line in lines if "carried" not in line[3].lower()]
    kept = agg.aggregate_ids(rows, named, measure=agg.MEASURE_AMOUNT)
    item_total = sum(float(a.replace(",", "")) for _, _, a in items)
    assert kept["count"] == len(items) and kept["sum"] == pytest.approx(item_total)
    assert everything["sum"] - kept["sum"] == pytest.approx(float(carried.replace(",", ""))), "the double count"
    left = kept["not_named"][0]
    assert left["items_not_named"] == 1 and left["not_named_ids"] == [lines[-1][0]]
