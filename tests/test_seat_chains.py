"""Seat chains: one test per fix made from the seat, two inputs each, the
second step fed by the first. Every test here began as a turn that came out
wrong through the door the model uses."""
import asyncio

import pytest

from app.agents.core import tool_registry
from app.agents.driver import routes
from tests.conftest import requires_construction_kit
from tests.test_project_file_readers import _call, project, stand_in  # noqa: F401  (fixtures)

# A seat test runs under both profiles unless it needs the construction kit;
# those carry the mark themselves, so the virgin mutation gate can run the rest.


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


# -- door (answer check): a result written as the sheet holds it, or at a stated scale, stays --

@pytest.mark.parametrize("budget, planned, done, spent", [
    (48_000_000, 0.55, 0.46, 24_500_000),
    (125_000_000, 0.4, 0.31, 43_000_000),
])
def test_a_sheet_result_written_in_full_or_with_a_scale_word_stays_and_one_from_nowhere_does_not(
        budget, planned, done, spent):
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

    # the same results shortened with a scale word are the same quantities at that scale
    def shortened(scale, word):
        return (f"Earned value is {earned_value / scale:,.2f} {word} against a planned "
                f"{planned_value / scale:,.2f} {word}. The forecast at completion is "
                f"{forecast / scale:,.2f} {word}.")

    from app.agents.citation_provenance import figure_provenance

    for scale, word in ((1e6, "M"), (1e6, "million"), (1e3, "thousand")):
        out, _trail, report = loop.exit_check(shortened(scale, word), msgs)
        assert report["figures_removed"] == [] and out.strip() == shortened(scale, word)
        # each shortened figure is credited to the step whose result it is
        _out, record = figure_provenance(shortened(scale, word), None, msgs, enforce=True)
        assert [e.get("step") for e in record] == ["s2", "s1", "s3"], record
    # a result shortened at the wrong scale (thousands written for millions) is another quantity
    out, _trail, report = loop.exit_check(shortened(1e6, "thousand"), msgs)
    assert len(report["figures_removed"]) == 3 and "thousand" not in out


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


# -- teaching (commercial pack craft): the productivity report and the reconciliation ----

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


# -- door (progress tracker): planned against actual comes back as figures, no fixed reading --

@requires_construction_kit
@pytest.mark.parametrize("planned, actual, value, spent, rows", [
    (42.0, 34.0, 1_200_000, 470_000, [("Piling", 100, 96), ("Pile caps", 60, 41)]),
    (30.0, 29.0, 860_000, 240_000, [("Blockwork", 35, 36), ("Screed", 20, 18.5)]),
])
def test_progress_is_planned_against_actual_with_no_fixed_reading_and_its_values_feed_earned_value(
        workflow, planned, actual, value, spent, rows):
    import re

    from app.agents.driver import catalogue

    # The door: the workflow is in the catalogue with its card naming the rows it takes.
    assert "workflow:progress_tracker" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["progress_tracker"]["inputs"]["activities"]
    out = workflow("progress_tracker", {
        "planned_percent": planned, "actual_percent": actual, "contract_value": value,
        "actual_cost": spent,
        "activities": [{"name": n, "planned_percent": p, "actual_percent": a} for n, p, a in rows]})
    assert out["ok"] is True
    answer = out["answer"]
    assert f"'variance_percent': {round(actual - planned, 2)}" in answer
    for name, p, a in rows:
        assert (f"'activity': '{name}', 'planned': {float(p)}, 'actual': {float(a)}, "
                f"'variance': {round(a - p, 1)}") in answer
    # no fixed band, no days from an assumed rate of progress, no advice, no month filled in
    for judged in ("'status': 'on_track'", "'status': 'delayed'", "'status': 'ahead'",
                   "estimated_delay_days", "key_risks", "recommendations"):
        assert judged not in answer, judged
    assert "**reporting_period:** None" in answer
    # the second step is fed by the first: the earned and planned values it wrote
    # give the schedule index the percentages give, and the cost index on the actual cost
    ev = float(re.search(r"'earned_value': ([0-9.]+)", answer).group(1))
    pv = float(re.search(r"'planned_value': ([0-9.]+)", answer).group(1))
    assert (ev, pv) == (round(value * actual / 100, 2), round(value * planned / 100, 2))
    evm = workflow("evm_calculate", {"pv": pv, "ev": ev, "ac": spent})["answer"]
    assert f"'SPI': {round(ev / pv, 3)}" in evm and f"'CPI': {round(ev / spent, 3)}" in evm


# -- door (inspection register): the defects a photograph shows, with no band, verdict or advice --

@requires_construction_kit
@pytest.mark.parametrize("trade, reads, detected, words", [
    ("concrete", "Soffit shows a crack by the column and a cold joint at the bay edge.",
     [{"class": "concrete_honeycomb", "confidence": 0.81}], ["crack", "cold joint"]),
    ("masonry", "Wall panel: a crack along the bed joint and efflorescence low down.",
     [], ["crack", "efflorescence"]),
])
def test_inspection_lists_what_the_photo_shows_once_with_no_fixed_reading_and_feeds_the_request(
        workflow, monkeypatch, trade, reads, detected, words):
    import ast
    import re

    from app.agents.driver import catalogue
    from app.containers.construction import ConstructionContainer

    class PhotoReader:  # the image block's result, as the reader and detector return it
        async def execute(self, _input, _params=None):
            return {"status": "success", "result": {
                "description": reads, "safety_qaqc": detected, "safety_qaqc_ran": True}}

    real_dep = ConstructionContainer.get_dep
    monkeypatch.setattr(ConstructionContainer, "get_dep",
                        lambda self, name: PhotoReader() if name == "image" else real_dep(self, name))
    assert "workflow:qa_qc_inspection" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["qa_qc_inspection"]["inputs"]["file_path"]
    out = workflow("qa_qc_inspection", {"file_path": f"{trade}_bay.jpg", "type": trade})
    assert out["ok"] is True
    answer = out["answer"]
    found = [ast.literal_eval(d) for d in re.findall(r"\{'keyword': [^{}]*\}", answer)]
    # each word the reading holds is one defect, a word two trades share counted once,
    # and what the detector found is added
    assert sorted(d["keyword"] for d in found) == sorted(words + [r["class"] for r in detected])
    assert f"**defects_found:** {len(found)}" in answer
    # the door renders what the reading and the detector give, nothing more
    reader = ConstructionContainer()
    assert found == reader._parse_defects(reads, trade) + reader._classes_to_defects(detected)
    for judged in ("severity", "pass_fail", "compliance", "recommendations", "PASS", "FAIL"):
        assert judged not in answer, judged
    # the second step is fed by the first: the defects found go into the request
    # to inspect the work again once put right
    scope = "; ".join(d["description"] for d in found)
    form = workflow("wir_form", {"activity": f"Re-inspection after rectification: {scope}",
                                 "location": f"{trade} bay"})
    assert form["ok"] is True and scope in form["answer"]


# -- door (contract clauses): each clause quoted whole with its page, no score, warning or advice --

@requires_construction_kit
@pytest.mark.parametrize("rate, retention, days", [(2_000, 5, 12), (750.5, 10, 40)])
def test_a_contract_is_quoted_whole_with_its_page_and_a_quoted_rate_feeds_the_damages(
        workflow, tmp_path, rate, retention, days):
    import ast
    import re

    import fitz

    from app.agents.driver import catalogue
    from app.agents.driver import sheet as ws

    pages = [["Article 4 Payment.", "The Contractor shall submit an invoice each month.",
              f"Retention of {retention}% shall be held until the release on",
              "taking over.", "The Engineer shall hold the amount retained."],
             ["Article 9 Delay.", f"If the Works are late, delay damages apply at the rate of {rate:,} per day.",
              "The Employer shall give access to the site."]]
    pdf = fitz.open()
    for lines in pages:
        page = pdf.new_page()
        for n, line in enumerate(lines):
            page.insert_text((50, 72 + 14 * n), line, fontsize=9)
    path = str(tmp_path / "contract.pdf")
    pdf.save(path)
    pdf.close()

    assert "workflow:process_contract" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["process_contract"]["inputs"]["file_path"]
    out = workflow("process_contract", {"file_path": path, "contract_type": "lump sum"})
    assert out["ok"] is True
    answer = out["answer"]
    quotes = [ast.literal_eval(q) for q in re.findall(r"\{'(?:type': '[a-z_]+', ')?text': [^{}]*\}", answer)]
    # a sentence the layout wraps over two lines, and one holding a % sign, is quoted whole
    assert {"text": f"Retention of {retention}% shall be held until the release on taking over.",
            "page": 1} in quotes
    assert {"type": "employer_obligation", "text": "The Employer shall give access to the site.",
            "page": 2} in quotes
    assert "**contract_type:** lump sum" in answer
    for judged in ("risk_level", "overall_score", "warnings", "recommendations", "priority", "summary"):
        assert judged not in answer, judged
    # the second step is fed by the first: the rate the quote holds prices the delay
    damages = [q for q in quotes if "delay damages" in q["text"]]
    assert [q["page"] for q in damages] == [2]
    assert "'liquidated_damages': {'found': True, 'count': 1," in answer
    quoted_rate = float(re.search(r"rate of ([\d,.]+) per day", damages[0]["text"]).group(1).replace(",", ""))
    s = _sheet([{"id": "g1", "value": quoted_rate, "unit": "currency/day", "source": "document"},
                {"id": "g2", "value": days, "unit": "day", "source": "user"}],
               [{"id": "s1", "entry": "formula:delay_damages_daily", "output": "total_amount",
                 "inputs": {"amount_per_day": "g1", "days": "g2"}}])
    s = ws.run_step(s, "s1", "c1")
    assert s["steps"][0]["status"] == "done", s["steps"]
    assert s["steps"][0]["result"]["value"] == round(rate * days, 2)


# -- door (specification): each requirement quoted whole with its page and section, no confidence or advice --

@requires_construction_kit
@pytest.mark.parametrize("fck, cover, division", [(40, 75, "03 30 00"), (32, 50, "0330")])
def test_a_specification_is_quoted_by_section_and_a_quoted_strength_feeds_the_modulus(
        workflow, tmp_path, fck, cover, division):
    import ast
    import re

    import fitz

    from app.agents.driver import catalogue
    from app.agents.driver import sheet as ws
    from app.lib import construction_formulas as cf

    pages = [["SECTION 03 30 00 - CAST IN PLACE CONCRETE",
              f"Concrete shall be grade C{fck} with a compressive strength not less than {fck} MPa",
              "at 28 days. Cement shall conform to ASTM C150 Type I."],
             ["SECTION 03 20 00 - CONCRETE REINFORCING",
              "Reinforcing steel shall be deformed bars to ASTM A615 Grade 60.",
              f"Cover shall not exceed {cover} mm. A hold point applies before the pour."]]

    def pdf_of(sheets, name):
        pdf = fitz.open()
        for lines in sheets:
            page = pdf.new_page()
            for n, line in enumerate(lines):
                page.insert_text((50, 72 + 14 * n), line, fontsize=9)
        path = str(tmp_path / name)
        pdf.save(path)
        pdf.close()
        return path

    path = pdf_of(pages, "spec.pdf")
    assert "workflow:process_specification_full" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["process_specification_full"]["inputs"]["division"]

    whole = workflow("process_specification_full", {"file_path": path})
    assert whole["ok"] is True
    assert "{'number': '03 20 00', 'title': 'CONCRETE REINFORCING', 'page': 2}" in whole["answer"]
    assert ("{'text': 'A hold point applies before the pour.', 'page': 2, 'section': '03 20 00'}"
            in whole["answer"])
    for judged in ("confidence", "methods_specified", "spec_items"):
        assert judged not in whole["answer"], judged

    # the division the model passes arrives, and keeps the reading to that section
    out = workflow("process_specification_full", {"file_path": path, "division": division})
    answer = out["answer"]
    assert "A615" not in answer and "hold point" not in answer
    quotes = [ast.literal_eval(q) for q in re.findall(r"\{'text': [^{}]*\}", answer)]
    strength = {"text": f"Concrete shall be grade C{fck} with a compressive strength not less than "
                        f"{fck} MPa at 28 days.", "page": 1, "section": "03 30 00"}
    assert strength in quotes
    assert {"text": "Cement shall conform to ASTM C150 Type I.", "page": 1, "section": "03 30 00"} in quotes

    # a section the document does not number is said so, with the sections it does hold
    missing = workflow("process_specification_full", {"file_path": path, "division": "09 90 00"})
    assert "No section numbered 09 90 00" in str(missing)

    # a page with no text layer goes to the block whole (for its OCR) and is read, not refused
    blank = workflow("process_specification_full", {"file_path": pdf_of([[]], "scan.pdf")})
    assert blank["ok"] is True and "'pages': 1" in blank["answer"].replace("**pages:** 1", "'pages': 1")

    # the second step is fed by the first: the strength the quote holds gives the modulus
    quoted_fck = float(re.search(r"not less than ([\d.]+) MPa", strength["text"]).group(1))
    s = _sheet([{"id": "g1", "value": quoted_fck, "unit": "N/mm2", "source": "document"}],
               [{"id": "s1", "entry": "formula:modulus_of_elasticity_concrete", "output": "value_mpa",
                 "inputs": {"fck_n_mm2": "g1"}}])
    s = ws.run_step(s, "s1", "c1")
    assert s["steps"][0]["status"] == "done", s["steps"]
    direct = cf.run_calculation("modulus_of_elasticity_concrete", {"fck_n_mm2": fck})
    assert s["steps"][0]["result"]["value"] == direct["result"]["value_mpa"], direct


# -- door (cost estimate): the caller's rows at the caller's rates, each rate with its source, nothing added --

@requires_construction_kit
@pytest.mark.parametrize("currency, rows, extra_rate, overhead", [
    ("AED", [("Concrete in slabs", 120, "m3", 410, "bill item 3.2"),
             ("Reinforcement bars", 14000, "kg", 3.1, "quotation 17")], 22.5, 10),
    ("USD", [("Blockwork walls", 860, "m2", 38.75, "bill item 4.1"),
             ("Plaster", 1720, "m2", "1,250.50", "rate given by the user")], 7, 12.5),
])
def test_a_cost_estimate_prices_the_rows_at_their_own_rates_and_a_changed_rate_feeds_the_total(
        workflow, currency, rows, extra_rate, overhead):
    import ast
    import re

    from app.agents.driver import catalogue

    def field(answer, name):
        return ast.literal_eval(re.search(rf"- \*\*{name}:\*\* (.+)", answer).group(1))

    assert "workflow:estimate_costs" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["estimate_costs"]["inputs"]["rates"]

    boq = [{"item": n, "quantity": q, "unit": u, "rate": r, "rate_source": s} for n, q, u, r, s in rows]
    boq.append({"item": "Membrane", "quantity": 300, "unit": "m2"})
    first = workflow("estimate_costs", {"boq": boq, "currency": currency})
    assert first["ok"] is True
    items = field(first["answer"], "line_items")
    priced = [(li["item"], li["rate"], li["rate_source"]) for li in items if li["total"] is not None]
    assert priced == [(n, float(str(r).replace(",", "")), s) for n, _q, _u, r, s in rows]
    assert field(first["answer"], "unpriced_items") == ["Membrane"]
    assert field(first["answer"], "inputs_not_given") == ["rate for Membrane"]
    assert field(first["answer"], "additions") == []
    subtotal = field(first["answer"], "summary")["subtotal"]
    assert subtotal == field(first["answer"], "summary")["total_estimate"]
    for judged in ("confidence", "basis_warning", "indicative", "contingency", "benchmark"):
        assert judged not in first["answer"], judged

    # the rows the first step returned, the missing rate given and an addition stated
    second = workflow("estimate_costs", {
        "boq": items, "currency": currency, "additions": {"overhead": overhead},
        "rates": {"Membrane": {"rate": extra_rate, "source": "the user"}}})
    summary = field(second["answer"], "summary")
    new_sub = round(subtotal + 300 * extra_rate, 2)
    assert summary["subtotal"] == new_sub
    assert field(second["answer"], "additions") == [
        {"name": "overhead", "percent": float(overhead), "amount": round(new_sub * overhead / 100, 2)}]
    assert summary["total_estimate"] == round(new_sub * (1 + overhead / 100), 2)
    assert field(second["answer"], "inputs_not_given") == []


# -- door (safety briefing): the works and the rows read from the documents, each with its source, nothing added --

@requires_construction_kit
@pytest.mark.parametrize("scope, rows, gap", [
    ("Excavation of a drainage trench to 2.5 m",
     [("Collapse of trench sides", "Trench boxes fitted before entry", "method statement 4.2")],
     "Buried services"),
    ("Erection of steel frame at level 3",
     [("Fall from height", "Harness clipped to a static line", "risk assessment row 7"),
      ("Falling objects", "Exclusion zone below the lift", "lift plan 2")],
     "Crane overturning"),
])
def test_a_safety_briefing_holds_the_rows_given_and_a_filled_gap_feeds_the_next_briefing(
        workflow, scope, rows, gap):
    import ast
    import re

    from app.agents.driver import catalogue
    from app.agents.runtime import _format_safety_briefing

    def field(answer, name):
        return ast.literal_eval(re.search(rf"- \*\*{name}:\*\* (.+)", answer).group(1))

    assert "workflow:safety_briefing" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["safety_briefing"]["inputs"]["hazards"]

    hazards = [{"hazard": h, "control": c, "source": s} for h, c, s in rows] + [{"hazard": gap}]
    first = workflow("safety_briefing", {"scope": scope, "hazards": hazards})
    assert first["ok"] is True
    assert f"- **scope:** {scope}\n" in first["answer"]
    held = field(first["answer"], "hazards")
    assert [(h["hazard"], h["control"], h["source"]) for h in held] == [*rows, (gap, None, None)]
    assert field(first["answer"], "inputs_not_given") == [
        f"control for {gap}", f"source for {gap}", "ppe", "permits", "emergency arrangements"]
    for judged in ("brief every worker", "not a substitute", "note", "assessed on site"):
        assert judged not in first["answer"], judged

    # the rows the first step returned, the gap filled from the documents, the lists given
    for h in held:
        if h["hazard"] == gap:
            h.update(control="Permit and survey before the work", source="permit register")
    second = workflow("safety_briefing", {
        "scope": scope, "hazards": held, "ppe": ["helmet", "boots"],
        "permits": ["permit to work"], "emergency_arrangements": ["muster point at the gate"]})
    assert field(second["answer"], "inputs_not_given") == []
    assert field(second["answer"], "ppe") == ["helmet", "boots"]
    shown = _format_safety_briefing({
        "title": scope, "scope": scope, "hazards": field(second["answer"], "hazards"),
        "permits": field(second["answer"], "permits"),
        "inputs_not_given": field(first["answer"], "inputs_not_given")})
    for h, c, s in [*rows, (gap, "Permit and survey before the work", "permit register")]:
        assert f"- {h}: {c} ({s})" in shown, shown
    assert "Permits: permit to work" in shown
    assert f"Not given: control for {gap}" in shown


# -- door (symbolic maths): the working and the figures, no band, verdict or advice --

@requires_construction_kit
@pytest.mark.parametrize("rate_row, bench, qty_row, drawing_qty", [
    (("c1", "Concrete in slabs", 460, 120, "m3"), (400, 20),
     ("b1", "Blockwork walls", 55, 800, "m2"), 905),
    (("r1", "Reinforcement bars", 2700, 14, "t"), (3000, 150),
     ("p1", "Plaster", 18.5, 1720, "m2"), 1600),
])
def test_figures_are_compared_with_no_fixed_band_and_a_quantity_difference_feeds_the_expression(
        workflow, rate_row, bench, qty_row, drawing_qty):
    import ast
    import re

    from app.agents.driver import catalogue

    def field(answer, name):
        return ast.literal_eval(re.search(rf"- \*\*{name}:\*\* (.+)", answer).group(1))

    assert "workflow:sympy_reason" in {e["id"] for e in catalogue.entries()}
    assert routes.cards()["sympy_reason"]["inputs"]["drawing_data"]

    key, desc, rate, qty, unit = rate_row
    qkey, qdesc, qrate, qqty, qunit = qty_row
    rows = [{"item_key": key, "description": desc, "rate": rate, "quantity": qty, "unit": unit},
            {"item_key": qkey, "description": qdesc, "rate": qrate, "quantity": qqty, "unit": qunit},
            {"item_key": "x9", "description": "Membrane", "rate": 7, "quantity": 300, "unit": "m2"}]
    first = workflow("sympy_reason", {
        "boq_data": rows,
        "historical_benchmarks": {key: {"avg_cost": bench[0], "std_dev": bench[1]}},
        "drawing_data": {qkey: {"qty": drawing_qty}}})
    assert first["ok"] is True
    got = {v["item_key"]: v for v in field(first["answer"], "variances")}
    assert got[key]["variance_pct"] == round((rate - bench[0]) / bench[0] * 100, 2)
    assert got[key]["z_score"] == round((rate - bench[0]) / bench[1], 3)
    assert got[qkey]["qty_diff"] == drawing_qty - qqty
    assert field(first["answer"], "cost_impacts") == [
        {"item_key": key, "cost_impact": (rate - bench[0]) * qty,
         "direction": "over" if rate > bench[0] else "under"}]
    assert field(first["answer"], "items_not_compared") == ["x9"]
    for judged in ("severity", "recommendation", "action_items", "high_variance", "URGENT", "REVIEW"):
        assert judged not in first["answer"], judged

    # the quantity difference and rate the first step returned, worked out as an expression
    second = workflow("sympy_reason", {"expression": f"({got[qkey]['qty_diff']}) * {got[qkey]['rate']}"})
    assert field(second["answer"], "value") == got[qkey]["cost_impact"]

    empty = workflow("sympy_reason", {"boq_data": rows})
    assert "historical_benchmarks or drawing_data" in str(empty)


# -- design (BIM, switched off): an IFC model read through the door; the clash run takes the caller's tolerance --

def _ifc_wall_and_column(folder, column_x_m, column_side_mm):
    """A storey holding one 5 m wall along x (0.2 m thick, from y=0) and one
    square column centred on the wall's base line at column_x_m."""
    import numpy as np
    import ifcopenshell.api as api

    f = api.run("project.create_file", version="IFC4")
    project = api.run("root.create_entity", f, ifc_class="IfcProject", name="P")
    api.run("unit.assign_unit", f)
    model = api.run("context.add_context", f, context_type="Model")
    body = api.run("context.add_context", f, context_type="Model", context_identifier="Body",
                   target_view="MODEL_VIEW", parent=model)
    storey = api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name="L0")
    api.run("aggregate.assign_object", f, relating_object=project, products=[storey])
    for ifc_class, name, x in (("IfcWall", "W1", 0.0), ("IfcColumn", "C1", column_x_m)):
        element = api.run("root.create_entity", f, ifc_class=ifc_class, name=name)
        api.run("spatial.assign_container", f, relating_structure=storey, products=[element])
        if ifc_class == "IfcWall":
            rep = api.run("geometry.add_wall_representation", f, context=body, length=5, height=3, thickness=0.2)
        else:
            profile = f.create_entity("IfcRectangleProfileDef", ProfileType="AREA",
                                      XDim=column_side_mm, YDim=column_side_mm)
            rep = api.run("geometry.add_profile_representation", f, context=body, profile=profile, depth=3)
        api.run("geometry.assign_representation", f, product=element, representation=rep)
        placement = np.eye(4)
        placement[0][3] = x
        api.run("geometry.edit_object_placement", f, product=element, matrix=placement)
    path = folder / "model.ifc"
    f.write(str(path))
    return str(path)


@requires_construction_kit
@pytest.mark.parametrize("column_x_m, column_side_mm, tolerance_mm", [
    (2.0, 400, 25),
    (3.5, 300, 60),
])
def test_an_ifc_model_is_read_and_its_elements_clash_at_the_tolerance_given_with_no_agenda(
        workflow, tmp_path, column_x_m, column_side_mm, tolerance_mm):
    import ast
    import re

    from app.agents.driver import catalogue

    def field(answer, name):
        return ast.literal_eval(re.search(rf"- \*\*{name}:\*\* (.+)", answer).group(1))

    ids = {e["id"] for e in catalogue.entries()}
    for door in ("bim_analysis", "bim_clash_detection", "bim_extract"):
        assert f"workflow:{door}" in ids
    assert routes.cards()["bim_clash_detection"]["inputs"]["clash_tolerance_mm"]

    path = _ifc_wall_and_column(tmp_path, column_x_m, column_side_mm)
    first = workflow("bim_extract", {"file_path": path})
    assert first["ok"] is True
    elements = {e["name"]: e for e in field(first["answer"], "building_elements")}
    assert {elements["W1"]["ifc_type"], elements["C1"]["ifc_type"]} == {"IfcWall", "IfcColumn"}

    read = workflow("bim_analysis", {"file_path": path})
    counts = field(read["answer"], "element_counts")
    assert counts[elements["W1"]["category"]] == 1 and counts[elements["C1"]["category"]] == 1
    assert "recommendation" not in read["answer"]

    # the clash names the two elements the first step listed, at the tolerance given
    second = workflow("bim_clash_detection", {"file_path": path, "clash_tolerance_mm": tolerance_mm})
    summary = field(second["answer"], "clash_summary")
    assert summary["tolerance_mm"] == tolerance_mm
    clashes = field(second["answer"], "clashes")
    assert len(clashes) == 1
    assert {clashes[0]["element_a"], clashes[0]["element_b"]} == {elements["W1"]["id"], elements["C1"]["id"]}
    # the column runs half its side into the wall's 0.2 m thickness from its centre line
    assert clashes[0]["overlap_mm"] == min(column_side_mm / 2, 200.0)
    assert "agenda" not in second["answer"]

    # a tolerance above the overlap the second step measured finds no clash
    third = workflow("bim_clash_detection", {"file_path": path,
                                             "clash_tolerance_mm": clashes[0]["overlap_mm"] + 1})
    assert field(third["answer"], "clashes") == []


# -- drawing sheet read: a .pdf sheet's texts, its scale checked on its own
# dimensions, then a vision read of a zone checked on the text layer. The
# drawing block is the real one, reached through the stand-in registry of the
# project-file reader tests.

def _pdf_sheet(path, rect, dims, scale_text):
    """A one-page drawing: one rectangle, a dimension string on its top and on
    its right edge, a room label and the scale note."""
    import fitz

    doc = fitz.open()
    page = doc.new_page(width=842, height=595)
    x0, y0, x1, y1 = rect
    page.draw_rect(fitz.Rect(*rect), width=1)
    page.insert_text(((x0 + x1) / 2 - 12, y0 - 8), dims[0], fontsize=9)
    page.insert_text((x1 + 6, (y0 + y1) / 2 + 3), dims[1], fontsize=9)
    page.insert_text(((x0 + x1) / 2 - 12, (y0 + y1) / 2), "ROOM", fontsize=10)
    page.insert_text((600, 560), scale_text, fontsize=10)
    doc.save(str(path))


@pytest.mark.asyncio
@pytest.mark.parametrize("rect, dims, scale_text, denominator", [
    ((100, 100, 316, 244), ("12000", "8000"), "PLAN  SCALE 1:100", 100),
    ((80, 120, 230, 420), ("4000", "9000"), "SECTION SCALE 1:50", 50),
])
async def test_a_sheets_scale_is_checked_on_its_own_dimensions_and_a_vision_read_is_checked_on_its_text(
        monkeypatch, stand_in, tmp_path, rect, dims, scale_text, denominator):
    import json

    from app.agents.base.project_files import SHEET, handle_drawing_sheet_read
    from app.blocks.drawing_qto import DrawingQTOBlock
    from app.core import drawing_vision, llm_client

    (pid, add), blocks = stand_in
    blocks["drawing_qto"] = DrawingQTOBlock()
    monkeypatch.delenv(drawing_vision.SETTING, raising=False)

    async def read(name, args):
        doc = add(name, lambda path: None)
        return await _call(handle_drawing_sheet_read, SHEET, pid, {"document_id": doc["id"], **args})

    _pdf_sheet(tmp_path / "first.pdf", rect, dims, scale_text)
    first = (await read("first.pdf", {"dimension_unit": "mm"}))["result"]
    assert first["has_text_layer"] is True and first["sheet_page"] == 1
    assert {t["text"] for t in first["texts"]} >= set(dims)
    assert [s["bbox_pt"] for s in first["closed_shapes"]] == [list(rect)]
    assert first["scale"]["status"] == "unconfirmed" and first["scale"]["stated"] == [
        f"1:{denominator}"]
    assert first["vision"]["read"] is False and drawing_vision.SETTING in first["vision"]["reason"]
    x0, y0, x1, y1 = rect
    assert {p["edge"]: p["measured_mm"] for p in first["scale"]["pairs"]} == pytest.approx(
        {"top": (x1 - x0) * 25.4 / 72 * denominator, "right": (y1 - y0) * 25.4 / 72 * denominator},
        abs=0.1)
    # the scale is not confirmed, so no area in square metres is worked, and the reply says why
    assert first["areas_m2"]["worked"] is False and "unconfirmed" in first["areas_m2"]["reason"]
    assert "shapes" not in first["areas_m2"]
    # no unit given: the scale is not checked, and the reply says what is missing
    unitless = (await read("first.pdf", {}))["result"]["scale"]
    assert unitless["status"] == "not checked" and "unit" in unitless["reason"]
    # a zone that is not four numbers, or is upside down, is refused by its reason
    bad = (await read("first.pdf", {"zone": [x1, y1, x0, y0]}))["result"]["error"]
    assert "greater than" in bad
    assert "four numbers" in (await read("first.pdf", {"zone": ["a", 1, 2, 3]}))["result"]["error"]

    # the second step is fed by the first: the edges as measured become the sheet's dimensions
    measured = {p["edge"]: p["measured_mm"] for p in first["scale"]["pairs"]}
    second_dims = (f"{measured['top']:.0f}", f"{measured['right']:.0f}")
    _pdf_sheet(tmp_path / "second.pdf", rect, second_dims, scale_text)
    monkeypatch.setenv(drawing_vision.SETTING, "a-vision-model")
    seen = {}

    async def stand_in_client(messages, **kw):
        seen.update(model=kw.get("model"), image=messages[0]["content"][1]["image_url"]["url"][:22])
        return json.dumps({"items": [
            {"text": second_dims[0], "type": "dimension"},
            {"text": "3150", "type": "dimension"},
            {"text": "ROOM", "type": "label"},
            {"type": "note", "unreadable": True},
            {"text": f"SCALE 1:{denominator}", "type": "note"}]})

    monkeypatch.setattr(llm_client, "complete", stand_in_client)
    zone = [x0 - 20, y0 - 20, x1 + 40, y1 + 20]
    second = (await read("second.pdf", {"dimension_unit": "mm", "zone": zone}))["result"]
    assert second["scale"]["status"] == "confirmed"
    # the scale confirmed: the shape's area in square metres is its two measured edges multiplied
    area = second["areas_m2"]
    assert area["worked"] is True and area["metres_per_pt"] == pytest.approx(
        25.4 / 72 * denominator / 1000)
    assert [s["bbox_pt"] for s in area["shapes"]] == [list(rect)]
    assert area["shapes"][0]["area_m2"] == pytest.approx(
        measured["top"] * measured["right"] / 1e6, rel=1e-3)
    assert seen == {"model": "a-vision-model", "image": "data:image/png;base64,"}
    assert second["vision"]["zone"] == zone
    statuses = [(i.get("text"), i["status"]) for i in second["vision"]["items"]]
    assert statuses[:4] == [(second_dims[0], "confirmed"), ("3150", "unconfirmed"),
                        ("ROOM", "words only"), (None, "unread")]
    assert "numbers" not in second["vision"]["items"][3]
    # the scale note is on the page but outside the zone read: the zone's own texts are the
    # check, so its figure is not confirmed by it
    assert statuses[4] == (f"SCALE 1:{denominator}", "unconfirmed")

    # the third step reuses the second sheet's dimensions, with a second scale printed on it,
    # and the provider gives back no text: the scale is not picked, and no item list is made up
    _pdf_sheet(tmp_path / "third.pdf", rect, second_dims, f"{scale_text}  DETAIL SCALE 1:5")

    async def silent_client(messages, **kw):
        return None

    monkeypatch.setattr(llm_client, "complete", silent_client)
    third = (await read("third.pdf", {"dimension_unit": "mm"}))["result"]
    assert third["scale"]["status"] == "not checked" and "more than one" in third["scale"]["reason"]
    assert third["areas_m2"]["worked"] is False and "more than one" in third["areas_m2"]["reason"]
    assert third["scale"]["stated"] == sorted({f"1:{denominator}", "1:5"})
    assert third["vision"]["read"] is False and "no list of items" in third["vision"]["reason"]

    # the fourth step takes the module's own steps one at a time on the second sheet, each
    # fed by the one before: its text layer, the zone's texts, the scale on its shape, the
    # numbers checked, and the vision read through the provider client
    import asyncio
    import struct

    from app.core import drawing_sheet

    second_path = str(tmp_path / "second.pdf")
    layer = drawing_sheet.text_layer(second_path, 1)
    assert layer["page_size_pt"] == [842, 595]
    assert {t["text"] for t in layer["texts"]} == {*second_dims, "ROOM", scale_text}
    inside = drawing_sheet.in_zone(layer["texts"], zone)
    assert {t["text"] for t in inside} == {*second_dims, "ROOM"}
    assert len(drawing_sheet.in_zone(layer["texts"], None)) == len(layer["texts"])
    on_shape = drawing_sheet.scale_check([{"bbox_pt": list(rect)}], layer["texts"], "mm")
    assert on_shape["status"] == "confirmed" and on_shape["stated"] == [f"1:{denominator}"]
    assert {p["edge"]: p["stated_mm"] for p in on_shape["pairs"]} == {
        "top": float(second_dims[0]), "right": float(second_dims[1])}
    no_shape = drawing_sheet.scale_check([], layer["texts"], "mm")
    assert no_shape["status"] == "not checked" and no_shape["reason"] == "no shape with its position"
    # the same texts without the scale line: no scale printed; no texts at all: an image page
    unscaled = [t for t in layer["texts"] if t["text"] != scale_text]
    assert drawing_sheet.scale_check([{"bbox_pt": list(rect)}], unscaled, "mm")["reason"] == (
        "the sheet prints no scale")
    imaged = drawing_sheet.scale_check([{"bbox_pt": list(rect)}], [], "mm")
    assert imaged["status"] == "not checked" and "no text layer" in imaged["reason"]
    note = [{"text": f"SCALE 1:{denominator}", "type": "note"}]
    assert drawing_sheet.confirm_numbers(note, inside)[0]["status"] == "unconfirmed"
    assert drawing_sheet.confirm_numbers(note, layer["texts"])[0]["numbers"] == [
        {"number": "1", "status": "confirmed"}, {"number": str(denominator), "status": "confirmed"}]

    assert drawing_vision.vision_model() == "a-vision-model"
    png = drawing_vision.render_zone_png(second_path, 1, zone)
    width, height = struct.unpack(">II", png[16:24])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert (width, height) == pytest.approx(
        ((zone[2] - zone[0]) / 72 * drawing_vision.ZONE_DPI,
         (zone[3] - zone[1]) / 72 * drawing_vision.ZONE_DPI), abs=2)
    asked = {}

    async def fenced_client(messages, **kw):
        asked.update(model=kw.get("model"), image=messages[0]["content"][1]["image_url"]["url"][:22])
        return "```json\n" + json.dumps({"items": [{"text": second_dims[1], "type": "dimension"}]}) + "\n```"

    monkeypatch.setattr(llm_client, "complete", fenced_client)
    ask = drawing_vision.provider_ask(drawing_vision.vision_model())
    direct = await asyncio.to_thread(drawing_vision.read_zone, png, inside, ask)
    assert asked == {"model": "a-vision-model", "image": "data:image/png;base64,"}
    assert direct == {"read": True, "items": [
        {"text": second_dims[1], "type": "dimension", "status": "confirmed",
         "numbers": [{"number": second_dims[1], "status": "confirmed"}]}]}
    monkeypatch.delenv(drawing_vision.SETTING)
    assert drawing_vision.vision_model() == ""
    unset = drawing_vision.read_zone(png, inside, None)
    assert unset["read"] is False and drawing_vision.SETTING in unset["reason"]
