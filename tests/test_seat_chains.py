"""Seat chains: one test per fix made from the seat, two inputs each, the
second step fed by the first. Every test here began as a turn that came out
wrong through the door the model uses."""
import asyncio

import pytest

from app.agents.core import tool_registry
from app.agents.driver import routes
from tests.conftest import requires_construction_kit


@pytest.fixture
def workflow(monkeypatch):
    """Run a workflow through the door the model calls. The write-up step has
    no model here, so the answer is the workflow's own result, rendered."""
    from app.core import llm_client

    async def no_model(*_a, **_k):
        raise RuntimeError("no model in this test")

    monkeypatch.setattr(llm_client, "complete", no_model)
    tool_registry.load()

    def run(name, params, message=""):
        return asyncio.new_event_loop().run_until_complete(routes.run(
            {"workflow": name, "deliverable": False, "params": params}, message, None, None, None))
    return run


# -- teaching (base pack craft): the answer writes a result as the working sheet holds it --

@pytest.mark.parametrize("budget, planned, done, spent", [
    (48_000_000, 0.55, 0.46, 24_500_000),
    (125_000_000, 0.4, 0.31, 43_000_000),
])
def test_a_result_written_as_the_sheet_holds_it_stays_in_the_answer_and_one_from_nowhere_does_not(
        budget, planned, done, spent):
    # The finding: a live turn worked planned value, earned value and the
    # forecast at completion on the working sheet, in full; the answer wrote
    # them shortened to millions and the check on the answer cut every one of
    # them. The note teaches the model to write a result as the sheet holds it.
    assert "22,080,000, never 22.08 M" in _base_craft("Figures in the answer")
    # the notes of the same sitting on the subject sheets are found by name in the list of contents
    from app.agents.driver import kernel_packs as kp

    turn = kp.teaching_block()
    contents = turn[turn.index("Teaching sheets by subject"):]
    assert "quantities.craft.bulking_of_cut_and_swelling_of_fill" in contents
    assert "planning.craft.a_milestone_and_the_completion_date_against_the_data_date" in contents
    import json

    from app.agents.driver import loop
    from app.agents.driver import sheet as ws

    ask = (f"Budget {budget:,}. We planned {planned} of it by now, have done {done} "
           f"and spent {spent:,}. Where are we, and where do we end?")
    s = _sheet([{"id": "g1", "value": budget, "unit": "currency", "source": "user"},
                {"id": "g2", "value": planned, "unit": "-", "source": "user"},
                {"id": "g3", "value": done, "unit": "-", "source": "user"},
                {"id": "g4", "value": spent, "unit": "currency", "source": "user"}],
               [{"id": "s1", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "g1", "b": "g2", "operator": "multiply"}},
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "g1", "b": "g3", "operator": "multiply"}},
                # the second step is fed by the first: the forecast rests on the two values above
                {"id": "s3", "entry": "formula:calculate_evm", "output": "EAC",
                 "inputs": {"bac": "g1", "pv": "s1", "ev": "s2", "ac": "g4"}}])
    for n, step in enumerate(("s1", "s2", "s3")):
        s = ws.run_step(s, step, f"c{n}")
    held = {row["id"]: row["result"]["value"] for row in s["steps"]}
    assert all(row["status"] == "done" for row in s["steps"]), s["steps"]
    planned_value, earned_value, forecast = held["s1"], held["s2"], held["s3"]
    assert forecast > budget
    msgs = [{"role": "user", "content": ask},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c9", "type": "function", "function": {"name": "run_step", "arguments": json.dumps({"step": "s3"})}}]},
            {"role": "tool", "name": "run_step", "tool_call_id": "c9",
             "content": json.dumps({"ok": True, "sheet": s}, default=str)}]

    def millions(value):
        return f"{value:,.2f}"

    answer = (f"Earned value is {millions(earned_value)} against a planned {millions(planned_value)}. "
              f"The forecast at completion is {millions(forecast)}.")
    out, _trail, report = loop.exit_check(answer, msgs)
    assert report["figures_removed"] == []
    assert all(millions(v) in out for v in (earned_value, planned_value, forecast))

    # a quantity that nothing on the sheet holds is still taken out, with its sentence
    invented = f"{round(forecast / spent * 7.3, 1)} months"
    out, _trail, report = loop.exit_check(answer + f" The overrun will take {invented} to recover.", msgs)
    assert report["figures_removed"] == [invented] and invented not in out
    assert all(millions(v) in out for v in (earned_value, planned_value, forecast))


@pytest.mark.parametrize("data_date, completion, total, done", [
    ("2025-03-02", "2025-11-30", 6400.0, 2150.0),
    ("2026-01-10", "2026-06-27", 1890.5, 402.5),
])
def test_a_rate_to_finish_runs_from_the_data_date_to_the_contracts_date_and_stays_in_the_answer(
        data_date, completion, total, done):
    # The finding: live turns asked for the weekly output "to finish by the
    # completion date" took one activity's finish from a tracker, never looked
    # for the contract's date or the milestone, and one of them ran out of
    # rounds. The same sitting read a certificate valued in a unit the bill does
    # not pay in, and a capacity answer with no figure before the loss.
    assert "not the finish of one activity" in _base_craft("A date the question names")
    assert "go out together in one round" in _base_craft("Rounds are few")
    assert "never offer a rate in a unit the bill does not hold" in _base_craft("A bill pays in its own unit")
    assert "the full figure before the change" in _base_craft("The whole, then the change")
    import json
    from datetime import date

    from app.agents.driver import loop
    from app.agents.driver import sheet as ws

    ask = (f"We have laid {done:,} m of {total:,} m at {data_date}. "
           f"What must we lay each week to finish by {completion}?")
    s = _sheet([{"id": "g1", "value": data_date, "unit": "date", "source": "user"},
                {"id": "g2", "value": completion, "unit": "date", "source": "user"},
                {"id": "g3", "value": total, "unit": "m", "source": "user"},
                {"id": "g4", "value": done, "unit": "m", "source": "user"}],
               [{"id": "s1", "entry": "formula:calendar_date_step",
                 "inputs": {"start_date": "g1", "end_date": "g2"}},
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "g3", "a_unit": "m", "b": "g4", "b_unit": "m", "operator": "subtract"}},
                # each step is fed by the one before: days become weeks, and the weeks divide what is left
                {"id": "s3", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "s1", "b": 7, "operator": "divide"}},
                {"id": "s4", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "s2", "a_unit": "m", "b": "s3", "operator": "divide"}}])
    for n, step in enumerate(("s1", "s2", "s3", "s4")):
        s = ws.run_step(s, step, f"c{n}")
    assert all(row["status"] == "done" for row in s["steps"]), s["steps"]
    held = {row["id"]: row["result"]["value"] for row in s["steps"]}
    days = (date.fromisoformat(completion) - date.fromisoformat(data_date)).days
    assert held["s1"] == days and held["s2"] == total - done
    assert held["s4"] == pytest.approx((total - done) / (days / 7))

    msgs = [{"role": "user", "content": ask},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c9", "type": "function", "function": {"name": "run_step", "arguments": json.dumps({"step": "s4"})}}]},
            {"role": "tool", "name": "run_step", "tool_call_id": "c9",
             "content": json.dumps({"ok": True, "sheet": s}, default=str)}]
    left = f"{held['s2']:,.1f} m"
    answer = f"There is {left} still to lay over the {days} days to {completion}."
    out, _trail, report = loop.exit_check(answer, msgs)
    assert report["figures_removed"] == [] and left in out

    # a length that neither the user nor the sheet holds is taken out, with its sentence
    invented = f"{round(held['s2'] * 1.37 + 11, 1):,} m"
    out, _trail, report = loop.exit_check(answer + f" The tracker shows {invented} more.", msgs)
    assert report["figures_removed"] == [invented] and invented not in out and left in out


# -- door (schedule export): each export writes a workbook of its own -------------------

@pytest.mark.parametrize("first, second", [
    (("Piling", "Pile caps"), ("Roofing",)),
    (("Survey",), ("Kerbs", "Paving", "Marking")),
])
def test_a_schedule_exported_before_another_still_reads_back_as_its_own(
        monkeypatch, tmp_path, first, second):
    # The finding: the main branch's own run read back a broken workbook. Every
    # export wrote one fixed file in the shared temporary folder, so an export
    # made while another was being read replaced it under the reader.
    import os

    import openpyxl

    from app.blocks.schedule_excel_writer import ScheduleExcelWriterBlock

    def rows(names):
        return [{"id": str(i), "wbs": f"1.{i}", "name": name, "duration": 3,
                 "predecessors": [str(i - 1)] if i > 1 else [], "manpower": 4}
                for i, name in enumerate(names, 1)]

    def call(data):
        block = ScheduleExcelWriterBlock(config={"output_dir": str(tmp_path)})
        return asyncio.new_event_loop().run_until_complete(block.process(data))

    def export(names):
        out = call({"activities": rows(names), "meta": {"project": "P"}})
        assert out["status"] == "success", out
        return out["file_path"]

    def texts(path):
        sheet = openpyxl.load_workbook(path)["L2 Schedule"]
        return {cell.value for row in sheet.iter_rows() for cell in row if isinstance(cell.value, str)}

    # an export that is refused writes nothing and leaves nothing behind
    assert call({"meta": {"project": "P"}})["status"] == "error"
    assert os.listdir(tmp_path) == []
    one = export(first)
    two = export(second)  # written after the first, before the first is read back
    assert one != two and len(os.listdir(tmp_path)) == 2
    # the second step is fed by the first: its path, read only now, still holds its own rows
    assert set(first) <= texts(one) and not set(second) & texts(one)
    assert set(second) <= texts(two) and not set(first) & texts(two)

    # a write that fails part way takes its own folder with it, and no other export's
    def fails(_self, _path):
        raise OSError("the disk refused the write")

    monkeypatch.setattr(openpyxl.Workbook, "save", fails)
    failed = call({"activities": rows(first), "meta": {"project": "P"}})
    assert failed["status"] == "error" and "the disk refused the write" in failed["error"]
    assert sorted(os.listdir(tmp_path)) == sorted(os.path.basename(os.path.dirname(p)) for p in (one, two))


@requires_construction_kit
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


# -- switch (drawing reader): a drawing's measured area feeds the working sheet -----------

@requires_construction_kit
@pytest.mark.parametrize("width, depth, thickness", [(12, 8, 0.25), (30.5, 4, 0.15)])
def test_a_slab_measured_from_its_drawing_becomes_a_volume_on_the_working_sheet(
        monkeypatch, tmp_path, width, depth, thickness):
    # The finding: the drawing reader's line promised a file kind the reader
    # refuses, so the line stayed off. It now says what the reader reads, the
    # seat turn came right, and the line is switched on.
    import uuid

    import ezdxf

    from app.agents.base.project_files import DRAWING, handle_drawing_measures_read
    from app.agents.driver import catalogue, sheet as ws
    from app.core import projects as store, users

    assert f"tool:{DRAWING}" not in catalogue.switched_off()
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    store.init_db()
    users.init_db()
    users.ensure_user_exists("u1", email="u1@test.local")
    project_id = f"p-{uuid.uuid4().hex[:8]}"
    store.create_project("A project", user_id="u1", project_id=project_id)
    path = tmp_path / "slab.dxf"
    drawing = ezdxf.new()
    drawing.units = 6  # drawn in metres
    drawing.modelspace().add_lwpolyline([(0, 0), (width, 0), (width, depth), (0, depth)], close=True,
                                        dxfattribs={"layer": "SLAB"})
    drawing.saveas(str(path))
    doc = store.add_document(project_id=project_id, original_name="slab.dxf", stored_as="slab.dxf",
                             file_path=str(path))
    tool_registry.load()
    out = asyncio.new_event_loop().run_until_complete(handle_drawing_measures_read(
        tool_registry.ToolCall(agent=None, name=DRAWING, args={"document_id": doc["id"]},
                               project_id=project_id)))
    assert out["ok"] is True, out
    area = out["result"]["reading"]["total_area_m2"]
    assert area == pytest.approx(width * depth)
    # the second step is fed by the first: the area the reader gave, times a thickness the user states
    s = _sheet([{"id": "g1", "value": area, "unit": "m2", "source": "the drawing reader"},
                {"id": "g2", "value": thickness, "unit": "m", "source": "the user"}],
               [{"id": "s1", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "g1", "b": "g2", "operator": "multiply"}}])
    done = ws.run_step(s, "s1", "c1")["steps"][0]
    assert done["status"] == "done"
    assert done["result"]["value"] == pytest.approx(width * depth * thickness)


# -- teaching (base pack craft): the working sheet and a block's band ---------------------

def _base_craft(kind_word):
    """The base pack's craft note whose text opens with ``kind_word``. The note
    is the fix; deleting it turns the test that reads it red."""
    return _pack_craft("base", kind_word)


def _pack_craft(pack_name, kind_word):
    """The craft note of one pack whose text opens with ``kind_word``."""
    import json
    import os

    from app.agents.driver import kernel_packs as kp

    with open(os.path.join(kp.packs_dir(), f"{pack_name}.json"), encoding="utf-8") as f:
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


@requires_construction_kit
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


@requires_construction_kit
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


@requires_construction_kit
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


# -- teaching (commercial pack craft): the productivity report and the reconciliation ----

@requires_construction_kit
@pytest.mark.parametrize("agreed, site_reported, last_actual", [(1180, 1250, 310), (642.5, 600, 75)])
def test_the_agreed_production_corrects_the_plans_last_actual(agreed, site_reported, last_actual):
    # The finding: the platform taught nothing on who reports labour productivity,
    # when, or how production is reconciled after a certificate. The notes carry
    # the practice as words; the figures are worked on the sheet, never in text.
    from app.agents.driver import sheet as ws

    report = _pack_craft("commercial", "Labour productivity report")
    for word in ("weekly", "two to three days", "cost control engineer", "labour-only", "project's own procedures"):
        assert word in report, word
    note = _pack_craft("commercial", "Production and material reconciliation")
    for word in ("four to five days", "agreed less site-reported", "last day of each month", "land surveyor",
                 "offcuts are not counted", "basis for costing", "project control manager", "project's own procedures"):
        assert word in note, word
    givens = [{"id": "g1", "value": agreed, "unit": "m3", "source": "the agreed production"},
              {"id": "g2", "value": site_reported, "unit": "m3", "source": "the site record"},
              {"id": "g3", "value": last_actual, "unit": "m3", "source": "the production plan"}]
    s = _sheet(givens, [
        {"id": "s1", "entry": "formula:arithmetic_step", "inputs": {"a": "g1", "b": "g2", "operator": "subtract"}},
        {"id": "s2", "entry": "formula:arithmetic_step", "inputs": {"a": "g3", "b": "s1", "operator": "add"}}])
    s = ws.run_step(ws.run_step(s, "s1", "c1"), "s2", "c2")
    done = {x["id"]: x for x in s["steps"]}
    assert done["s1"]["status"] == "done" and done["s1"]["result"]["value"] == pytest.approx(agreed - site_reported)
    # the second step is fed by the first: the difference, with its sign, corrects the last actual
    assert done["s2"]["status"] == "done"
    assert done["s2"]["result"]["value"] == pytest.approx(last_actual + agreed - site_reported)
    assert (done["s2"]["result"]["value"] < last_actual) == (agreed < site_reported)


# -- teaching (planning pack craft): production rates from several sources ---------------

@requires_construction_kit
@pytest.mark.parametrize("crew, day_hours, stage_outputs", [(2, 8, (40, 16)), (5, 10, (125, 62.5))])
def test_a_gangs_daily_outputs_become_man_hours_a_unit_and_the_stages_add_up(crew, day_hours, stage_outputs):
    # The finding: one stage's rate was given as the whole item's, on an assumed
    # day, with the gang not told from one man. The note: the crew and the day
    # are stated, each stage is worked apart, and the item is their sum.
    from app.agents.driver import sheet as ws

    note = _pack_craft("planning", "Production rates from several sources")
    for word in ("never assumed", "whole gang or the skilled men only", "sum of its stages", "never zero",
                 "never averaged", "the user chooses", "same quantity of work"):
        assert word in note, word
    givens = [{"id": "g1", "value": crew, "unit": "-", "source": "the source's crew"},
              {"id": "g2", "value": day_hours, "unit": "-", "source": "the source's working day"},
              {"id": "g3", "value": stage_outputs[0], "unit": "-"}, {"id": "g4", "value": stage_outputs[1], "unit": "-"}]
    step = lambda sid, a, b, op: {"id": sid, "entry": "formula:arithmetic_step",
                                  "inputs": {"a": a, "b": b, "operator": op}}
    s = _sheet(givens, [step("s1", "g1", "g2", "multiply"), step("s2", "s1", "g3", "divide"),
                        step("s3", "s1", "g4", "divide"), step("s4", "s2", "s3", "add")])
    for n, sid in enumerate(("s1", "s2", "s3", "s4")):
        s = ws.run_step(s, sid, f"c{n}")
    done = {x["id"]: x for x in s["steps"]}
    assert all(done[sid]["status"] == "done" for sid in ("s1", "s2", "s3", "s4"))
    man_hours_a_day = crew * day_hours
    assert done["s1"]["result"]["value"] == pytest.approx(man_hours_a_day)
    # each later step is fed by the one before: the day's man-hours, then each stage, then their sum
    stages = [man_hours_a_day / out for out in stage_outputs]
    assert done["s2"]["result"]["value"] == pytest.approx(stages[0])
    assert done["s4"]["result"]["value"] == pytest.approx(sum(stages))
    assert done["s4"]["result"]["value"] > max(stages), "one stage alone is less than the item"


# -- teaching (craft notes, every subject pack): what a matter touches elsewhere, orders of work --

@requires_construction_kit
@pytest.mark.parametrize("pack_name", ["commercial", "contracts", "design", "planning", "procurement",
                                       "qaqc", "safety"])
def test_a_note_is_found_by_its_name_and_every_door_it_names_is_open(pack_name):
    # The finding: the links between subjects and the orders of work sat in code
    # the model never reads. They are notes now, each on its subject's sheet,
    # and a note is only as good as the doors it points to.
    import re

    from app.agents.driver import catalogue, kernel_packs as kp

    packs = kp.load()
    notes = [e for e in packs[f"kernel:{pack_name}"].get("craft") or [] if e.get("approved") is True]
    touches = [e for e in notes if "touches in other subjects." in e["text"][:120]]
    orders = [e for e in notes if e["text"].startswith("Order of work:")]
    assert touches and orders
    turn = kp.teaching_block()
    contents = turn[turn.index("Teaching sheets by subject"):]
    known = {e["id"] for e in catalogue.entries()} | set(packs)
    off = catalogue.switched_off()
    for note in notes:
        # found by name: the id says its subject in words and is in the list of contents every turn carries
        assert not re.search(r"\.craft\.\d+$", note["id"]) and note["id"] in contents, note["id"]
        named = sorted(set(re.findall(r"\b(?:tool|workflow|formula|kernel):[a-z_0-9]+", note["text"])))
        # the second step is fed by the first: each door the note names is looked for, and must be there and on
        for door in named:
            assert door in known and door not in off, (note["id"], door)
    for note in touches:
        assert set(re.findall(r"\bkernel:[a-z]+", note["text"])) - {f"kernel:{pack_name}"}, note["id"]
    for note in orders:
        assert re.search(r"\b(?:tool|workflow|formula):", note["text"]), note["id"]


@pytest.mark.parametrize("rows", [
    [("A", 5, []), ("B", 3, ["A"]), ("C", 4, ["A"]), ("D", 2, ["B", "C"])],
    [("P", 2, []), ("Q", 6, ["P"]), ("R", 1, ["P"]), ("S", 3, ["Q", "R"])],
])
def test_bar_chart_then_compression_fed_by_its_critical_bars(workflow, rows):
    import re
    acts = [{"id": i, "name": f"activity {i}", "duration": d, "predecessors": p} for i, d, p in rows]
    bar = workflow("bar_chart", {"activities": acts})["answer"]
    # no working week given: working days only, and the answer says dates need the week
    assert "no working week is assumed" in bar and " 20" not in bar
    total = int(re.search(r"over (\d+) working days", bar).group(1))
    critical = re.findall(r"^- (\w+) activity \w+: day \d+ to day \d+, critical$", bar, re.M)
    assert critical and len(critical) < len(rows)
    # the second step is fed by the first: one day off the longest critical bar
    longest = max(critical, key=lambda i: next(d for j, d, _ in rows if j == i))
    out = workflow("compress_schedule", {
        "activities": acts, "reductions": {longest: 1},
        "work_weekdays": [0, 1, 2, 3, 4], "start_date": "2027-03-01"})["answer"]
    assert f"Cuts as given: {longest} by 1 days." in out
    assert f"Duration {total} working days before, {total - 1} after (1 saved)" in out
    assert "finishes 2027-03-" in out and "no working week" not in out
    # a cut the caller did not give whole is refused by its row, never rounded
    refused = str(workflow("compress_schedule", {"activities": acts, "reductions": {longest: 1.5}}))
    assert f"reduction for {longest}" in refused and "Cuts as given" not in refused
    # the same bars dated on the project's own week; a week with no start, a start that
    # is not a date, and a network that loops are each said, never filled in
    week = {"activities": acts, "work_weekdays": [0, 1, 2, 3, 4]}
    dated = workflow("bar_chart", {**week, "start_date": "2027-03-01"})["answer"]
    assert f"(2027-03-01 to " in dated and "working days from the start" not in dated
    assert "need the project start date" in workflow("bar_chart", week)["answer"]
    assert "is not YYYY-MM-DD" in str(workflow("bar_chart", {**week, "start_date": "2027-13-01"}))
    assert "not weekday numbers" in str(workflow("bar_chart", {**week, "work_weekdays": "weekdays"}))
    uncut = str(workflow("compress_schedule", {"activities": acts}))
    assert "compression needs reductions" in uncut and "Cuts as given" not in uncut
    loop = [dict(a, predecessors=[acts[-1]["id"]]) if n == 0 else a for n, a in enumerate(acts)]
    looped = str(workflow("bar_chart", {"activities": loop}))
    assert "Bar chart:" not in looped and "ircular" in looped
    # the doors the model calls are these plans, run by these steps, written by these renderers
    from app.core import plan_executor, predefined_reasoning as pr
    assert (pr.WORKFLOW_REGISTRY["bar_chart"], pr.DELIVER_REGISTRY["bar_chart"]) == (
        pr.build_bar_chart_plan, pr.deliver_bar_chart)
    assert (pr.WORKFLOW_REGISTRY["compress_schedule"], pr.DELIVER_REGISTRY["compress_schedule"]) == (
        pr.build_compress_plan, pr.deliver_compress)
    steps = [s.type for b in (pr.build_bar_chart_plan, pr.build_compress_plan)
             for s in b({"params": {"activities": acts}}).steps]
    assert steps == ["gantt", "compress"] and all(
        callable(h) for h in (plan_executor.PlanExecutor._step_gantt, plan_executor.PlanExecutor._step_compress))
    assert pr._network_args({"params": week})["work_weekdays"] == [0, 1, 2, 3, 4]
    assert pr._dates_line(type("S", (), {"data": {"dates_missing": None}})()) == []


# -- door (generate_wbs): a bill row with no duration is named, never 0 working days --

@pytest.mark.parametrize("rated, rows, days", [
    (("D10", "Topsoil strip", "m2", 2000, "500 m2/day", 4),
     [("E10", "General excavation", "m3", 800), ("F20", "Reinforced concrete in foundations", "m3", 240),
      ("U10", "Blockwork walls", "m2", 2200)], [6, 9, 12]),
    (("A1", "Site clearance", "m2", 3000, "1000 m2/day", 3), [("B2", "Paving slabs", "m2", 450)], [7]),
])
def test_bill_rows_with_no_duration_are_named_then_scheduled_on_the_durations_given(workflow, rated, rows, days):
    # The finding: four measured bill rows with no output rate came back as
    # "Schedule built: 4 activities over 0 working days (0 on the critical
    # path)". The door had left them unscheduled and said so; the answer
    # dropped that and printed the empty network's 0 as the programme.
    key, desc, unit, qty, rate, rated_days = rated
    items = [{"item_key": key, "description": desc, "unit": unit, "quantity": qty, "productivity_rate": rate}]
    items += [{"item_key": k, "description": d, "unit": u, "quantity": q} for k, d, u, q in rows]
    first = str(workflow("generate_wbs", {"boq_items": items}))
    assert "0 working days" not in first and f"{len(rows)} have no duration" in first, first
    # the row with its own rate is scheduled on it, and only that row
    assert f"The other 1 run over {rated_days} working days (1 on the critical path)" in first, first
    named = [n for n in (f"{k} {d}" for k, d, _u, _q in rows) if n in first]
    assert len(named) == len(rows) and f"{key} {desc}" not in first.split("have no duration")[1].split(" run over ")[0], first
    # the second step is fed by the first: the rows it named get their durations, and only then run
    overrides = [{"match": n, "days": d} for n, d in zip(named, days)]
    second = str(workflow("generate_wbs", {"boq_items": items, "duration_overrides": overrides}))
    assert "have no duration" not in second, second
    assert f"over {rated_days + sum(days)} working days ({len(items)} on the critical path)" in second, second


# -- door (generate_wbs): a crew not given is stated missing, never a crew of 4 --

@pytest.mark.parametrize("rows, crew", [
    ([("D10", "Topsoil strip", "m2", 2000, "500 m2/day", 4), ("E10", "General excavation", "m3", 800, "100 m3/day", 8)], 3),
    ([("A1", "Site clearance", "m2", 3000, "1000 m2/day", 3)], 5),
])
def test_a_schedule_with_no_crew_names_its_rows_then_counts_man_days_on_the_crew_given(workflow, rows, crew):
    # The finding: with no crew given, the plan filled in 4 heads per trade and
    # printed man-days the caller never supplied a figure for.
    items = [{"item_key": k, "description": d, "unit": u, "quantity": q, "productivity_rate": r}
             for k, d, u, q, r, _days in rows]
    first = str(workflow("generate_wbs", {"boq_items": items}))
    assert "man-days." not in first and f"no crew was given for {len(rows)} activities" in first, first
    named = [f"{k} {d}" for k, d, *_ in rows if f"{k} {d}" in first.split("no crew was given")[1]]
    assert len(named) == len(rows), first
    # the second step is fed by the first: the crew the answer asked for is given, and only then counted
    second = str(workflow("generate_wbs", {"boq_items": items, "crew_per_trade": crew}))
    assert "no crew was given" not in second, second
    assert f"Total effort is about {crew * sum(r[-1] for r in rows):,} man-days." in second, second


# -- door (generate_wbs): the S-curve the workbook draws is in the answer, as figures --

@pytest.mark.parametrize("rows, crew, week", [
    ([("D10", "Topsoil strip", "m2", 2000, "500 m2/day", 4), ("E10", "General excavation", "m3", 800, "100 m3/day", 8)], 3,
     [0, 1, 2, 3, 4]),
    ([("A1", "Site clearance", "m2", 3000, "1000 m2/day", 3), ("B2", "Paving slabs", "m2", 450, "50 m2/day", 9)], 2,
     [6, 0, 1, 2, 3, 4]),
])
def test_a_schedule_gives_its_s_curve_by_working_day_then_by_the_week_given(workflow, rows, crew, week):
    # The finding: the cost-loaded workbook held the S-curve (man-days per
    # period, cumulative) and the answer dropped it.
    import re
    items = [{"item_key": k, "description": d, "unit": u, "quantity": q, "productivity_rate": r}
             for k, d, u, q, r, _days in rows]
    first = str(workflow("generate_wbs", {"boq_items": items, "crew_per_trade": crew}))
    total = crew * sum(r[-1] for r in rows)
    daily = re.findall(r"Working day (\d+) \(days [\d-]+\): ([\d,]+), cumulative ([\d,]+)", first)
    assert "S-curve (man-days per working day, cumulative)" in first and daily, first
    assert len(daily) == sum(r[-1] for r in rows) and int(daily[-1][2].replace(",", "")) == total, first
    assert sum(int(m.replace(",", "")) for _p, m, _c in daily) == total, first
    # the second step is fed by the first: the working week it needs for weekly rows is given
    second = str(workflow("generate_wbs", {"boq_items": items, "crew_per_trade": crew, "work_weekdays": week}))
    weekly = re.findall(r"Week (\d+) \(days [\d-]+\): ([\d,]+), cumulative ([\d,]+)", second)
    assert "S-curve (man-days per week, cumulative)" in second, second
    assert len(weekly) == -(-len(daily) // len(week)), second
    assert weekly[-1][2] == daily[-1][2], second


# -- door (resource_histogram): planned from bill rows, a crew not given is stated missing --

@pytest.mark.parametrize("rows, crew", [
    ([("E10", "General excavation", "m3", 800, "100 m3/day", 8), ("U10", "Blockwork walls", "m2", 2200, "200 m2/day", 11)], 3),
    ([("A1", "Site clearance", "m2", 3000, "1000 m2/day", 3)], 6),
])
def test_a_histogram_from_bill_rows_names_rows_with_no_crew_then_counts_the_crew_given(workflow, rows, crew):
    # The finding: with no crew given, the histogram from bill rows filled in
    # 4 heads per trade and printed "W1: 4 workers" nobody had supplied.
    items = [{"item_key": k, "description": d, "unit": u, "quantity": q, "productivity_rate": r}
             for k, d, u, q, r, _days in rows]
    week = [0, 1, 2, 3, 4]
    first = str(workflow("resource_histogram", {"boq_items": items, "work_weekdays": week}))
    assert "workers" not in first.split("no crew was given")[0] and f"no crew was given for {len(rows)} activities" in first, first
    assert all(f"{k} {d}" in first for k, d, *_ in rows), first
    # the second step is fed by the first: the crew it asked for is given, and only then counted
    second = str(workflow("resource_histogram", {"boq_items": items, "work_weekdays": week, "crew_per_trade": crew}))
    assert "no crew was given" not in second, second
    assert f"Peak manpower {crew} on one day, in W1" in second, second


# -- door (resource_histogram): the period comes from the caller, never from the wording --

@pytest.mark.parametrize("message, acts", [
    ("How many workers per week? We are not counting by the month.",
     [("A1", "Formwork", 12, [], {"Carpenter": 4}), ("A2", "Rebar", 10, ["A1"], {"Steel fixer": 3})]),
    ("Workers needed, a monthly view is not wanted here",
     [("B1", "Excavation", 25, [], {"Labour": 5})]),
])
def test_a_histogram_counts_in_the_period_given_not_in_a_word_of_the_message(workflow, message, acts):
    # The finding: a message holding the word "month" turned the histogram to
    # months although no period was asked for ("M1: 6 workers").
    import re
    rows = [{"id": i, "name": n, "duration": d, "predecessors": pr, "resources": r}
            for i, n, d, pr, r in acts]
    base = {"activities": rows, "work_weekdays": [0, 1, 2, 3, 4], "start_date": "2027-02-01"}
    first = str(workflow("resource_histogram", base, message))
    assert re.search(r"\bW1: \d+", first) and not re.search(r"\bM1:", first), first
    days = re.search(r"([\d,]+) man-days overall", first).group(1)
    # the second step is fed by the first: the same rows, counted in the month the caller now asks for
    second = str(workflow("resource_histogram", {**base, "period_unit": "month"}, message))
    assert re.search(r"\bM1: \d+", second) and not re.search(r"\bW1:", second), second
    assert f"{days} man-days overall" in second, second


# -- door (resource_histogram): man-hours rest on the project's own working day, never an assumed one --

@pytest.mark.parametrize("acts, day_hours", [
    ([("A1", "Formwork", 6, [], {"Carpenter": 4}), ("A2", "Rebar", 5, ["A1"], {"Steel fixer": 3})], 10),
    ([("B1", "Excavation", 7, [], {"Labour": 5}), ("B2", "Blinding", 2, ["B1"], {"Labour": 2})], 9.5),
])
def test_a_histogram_gives_man_days_then_man_hours_only_on_the_working_day_given(workflow, acts, day_hours):
    # The finding: "about N man-hours overall" was crew x days x a built-in
    # 8-hour day nobody had declared.
    import re
    rows = [{"id": i, "name": n, "duration": d, "predecessors": pr, "resources": r}
            for i, n, d, pr, r in acts]
    base = {"activities": rows, "work_weekdays": [0, 1, 2, 3, 4], "start_date": "2027-02-01"}
    first = str(workflow("resource_histogram", base))
    man_days = float(re.search(r"([\d,.]+) man-days overall", first).group(1).replace(",", ""))
    assert man_days == sum(d * sum(r.values()) for _i, _n, d, _p, r in acts), first
    assert "man-hours overall" not in first and "need the project's working hours per day" in first, first
    # the second step is fed by the first: its man-days, on the working day now given, are the man-hours
    second = str(workflow("resource_histogram", {**base, "hours_per_day": day_hours}))
    assert f"{man_days * day_hours:,g} man-hours overall" in second, second
    assert "need the project's working hours per day" not in second, second


# -- door (resource_histogram): each period's figure and the peak are the same measure --

@pytest.mark.parametrize("acts", [
    [("A1", "Formwork", 2, [], {"Carpenter": 4}), ("A2", "Rebar", 2, ["A1"], {"Steel fixer": 3})],
    [("B1", "Excavation", 3, [], {"Labour": 5}), ("B2", "Blinding", 1, ["B1"], {"Labour": 2}),
     ("B3", "Shuttering", 1, ["B2"], {"Carpenter": 2})],
])
def test_a_histogram_period_figure_is_the_busiest_day_the_peak_is_taken_from(workflow, acts):
    # The finding: "W1: 6 workers" sat above "Peak manpower 3 in W1"; each
    # period added the crews of every activity touching it, the peak counted
    # one day, and both were printed as workers.
    import re
    rows = [{"id": i, "name": n, "duration": d, "predecessors": pr, "resources": r}
            for i, n, d, pr, r in acts]
    base = {"activities": rows, "work_weekdays": [0, 1, 2, 3, 4], "start_date": "2027-02-01"}
    first = str(workflow("resource_histogram", base))
    w1 = int(re.search(r"- W1: (\d+)", first).group(1))
    peak = int(re.search(r"Peak manpower (\d+) on one day, in W1", first).group(1))
    assert w1 == peak == max(sum(r.values()) for *_x, r in acts), first
    # the second step is fed by the first: a crew of the first peak's size working alongside doubles that day
    extra = {"id": "X1", "name": "Alongside", "duration": 1, "predecessors": [], "resources": {"Labour": peak}}
    second = str(workflow("resource_histogram", {**base, "activities": rows + [extra]}))
    assert f"- W1: {2 * peak}" in second and f"Peak manpower {2 * peak} on one day, in W1" in second, second


# -- export routes: a crew not given is not filled in as 4 heads per trade --

@pytest.mark.parametrize("acts, crew, rate", [
    ([("A", "Strip and excavate", 5, ["earthworks", "plant"], None), ("B", "Blinding", 2, ["concrete"], 6)], 3, 250),
    ([("P1", "Pile caps", 4, ["formwork", "rebar", "concrete"], None)], 2, 410),
])
def test_an_exported_schedule_with_no_crew_leaves_heads_blank_then_counts_the_crew_given(acts, crew, rate):
    # The finding: the export request models and the workbook helper the chat
    # downloads go through defaulted to 4 heads per trade, so a downloaded
    # workbook carried a headcount nobody declared.
    from app.lib.schedule_bridge import bridge_assumptions
    from app.routers.exports import CostScheduleExportRequest, _workbook_from_wbs_activities
    rows = [{"id": i, "name": n, "duration_days": d, "resources": r,
             **({"crew_size": c} if c else {})} for i, n, d, r, c in acts]
    wb = _workbook_from_wbs_activities(rows, "Seat")  # the conversation export's call: no crew
    sheet = wb["Manpower Histogram"]
    heads = {sheet.cell(r, 1).value: sheet.cell(r, 4).value for r in range(4, 4 + len(rows))}
    blank = [i for i, *_rest in acts if heads.get(i) is None]
    assert blank == [i for i, _n, _d, _r, c in acts if not c], heads
    assert all(heads[i] == c for i, _n, _d, _r, c in acts if c), heads
    assert "its man-days are not counted" in bridge_assumptions()[0], bridge_assumptions()
    assert bridge_assumptions()[-1].startswith("No day-rate supplied"), bridge_assumptions()
    # the second step is fed by the first: the crew is given for the rows left blank, and only then counted
    req = CostScheduleExportRequest(activities=[r for r in rows if r["id"] in blank], crew_per_trade=crew,
                                    day_rate=rate)
    assert CostScheduleExportRequest(activities=rows).crew_per_trade is None
    wb2 = _workbook_from_wbs_activities(req.activities, "Seat", crew_per_trade=req.crew_per_trade)
    sheet2 = wb2["Manpower Histogram"]
    counted = {sheet2.cell(r, 1).value: sheet2.cell(r, 4).value for r in range(4, 4 + len(blank))}
    assert counted == {i: len(r) * crew for i, _n, _d, r, _c in acts if i in blank}, counted
    basis = bridge_assumptions(req.crew_per_trade, req.day_rate)
    assert f"x {crew} heads/trade, the caller's figure" in basis[0], basis
    assert f"man-days x {rate:,.0f}/day" in basis[-1], basis
