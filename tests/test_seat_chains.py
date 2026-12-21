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


def _calc(name, params):
    from app.agents.hats.commercial.formulas import labour_material_reconciliation
    from app.agents.hats.planning.formulas import rate_sources
    from app.lib import construction_formulas as cf, formula_registry
    # the calculator the registry runs is the one written in its subject's formulas file
    assert formula_registry.get(name).fn.__module__ in (rate_sources.__name__, labour_material_reconciliation.__name__)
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
    # the same budget given as hours over a quantity works the same allowance; with the quantity missing it asks
    whole = _calc("labour_productivity_report_line", {
        "budget_hours": budget * 400, "budget_quantity": 400, "quantity_to_date": q_now,
        "quantity_to_date_previous": q_prev, "hours_this_period": h_period, "hours_to_date_previous": h_prev,
        "forecast_quantity": 400})
    assert whole["budget_allowance_to_date"] == pytest.approx(line["budget_allowance_to_date"])
    from app.lib import construction_formulas as cf
    asked = cf.run_calculation("labour_productivity_report_line", {
        "budget_hours": budget * 400, "quantity_to_date": q_now, "quantity_to_date_previous": q_prev,
        "hours_this_period": h_period, "hours_to_date_previous": h_prev, "forecast_quantity": 400})
    assert asked["status"] == "needs_input" and asked["missing"] == ["budget_manhours_per_unit"]
    # nothing moved this period: the per-period figures are not worked, never zero
    still = _calc("labour_productivity_report_line", {
        "budget_manhours_per_unit": budget, "quantity_to_date": q_now, "quantity_to_date_previous": q_now,
        "hours_this_period": 10, "hours_to_date_previous": h_prev + h_period, "forecast_quantity": 400})
    assert still["productivity_factor_this_period"] is None and "not worked" in still["not_worked"]
    # no hours of the day given: the rate is not worked and says why
    from app.lib import construction_formulas as cf
    refused = cf.run_calculation("manhours_per_unit_from_source", {"output_per_day": 20, "crew_size": 5})
    assert refused["status"] == "needs_input" and "hours of the working day" in refused["error"]
    assert refused["missing"] == ["hours_per_day"]
    stock = _calc("material_stock_reconciliation", {
        "opening_stock": q_prev + 10, "receipts": q_now * 3, "closing_stock": 10, "accounted_for": q_now * 2})
    assert stock["wastage"] == pytest.approx(q_prev + q_now * 3 - q_now * 2)
    assert stock["excess_wastage_percent"] is None and "allowed wastage" in stock["not_worked"]
    allowed = _calc("material_stock_reconciliation", {
        "opening_stock": q_prev + 10, "receipts": q_now * 3, "closing_stock": 10, "accounted_for": q_now * 2,
        "allowed_wastage_percent": 2})
    assert allowed["excess_wastage_percent"] == pytest.approx(stock["wastage_percent"] - 2)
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
    from app.lib import construction_formulas as cf
    assert cf.run_calculation("rate_sources_side_by_side", {"sources": {}})["missing"] == ["sources"]
    third = {"output_per_day": 16, "crew_size": 2, "hours_per_day": hours_b, "unit": "m2", "crew_basis": "skilled only"}
    mixed = _calc("rate_sources_side_by_side", {"sources": {"first": one, "third": third}})
    assert mixed["crew_bases_agree"] is False and mixed["highest_over_lowest"] is None
    stages = _calc("rate_sources_side_by_side", {"sources": {"base coat": one, "finish coat": other},
                                                 "stages_of_one_item": True})
    assert stages["finished_item_manhours_per_unit"] == pytest.approx(stated * 3)
    # a source without its hours of the day is named with what it lacks, where the model reads it
    short = _calc("rate_sources_side_by_side", {"sources": {"first": one, "fourth": {**third, "hours_per_day": None}}})
    assert "fourth: not worked" in short["each_source"] and "hours of the working day" in short["each_source"]



@pytest.mark.parametrize("forecast_now, forecast_prev", [(400, 320), (250, 500)])
def test_this_periods_percent_says_when_it_is_worked_on_the_present_forecast(forecast_now, forecast_prev):
    budget = _calc("manhours_per_unit_from_source", {"output_per_day": 25, "crew_size": 4, "hours_per_day": 9})
    base = {"budget_manhours_per_unit": budget["manhours_per_unit"], "quantity_to_date": 150,
            "quantity_to_date_previous": 60, "hours_this_period": 120, "hours_to_date_previous": 90,
            "forecast_quantity": forecast_now}
    given = _calc("labour_productivity_report_line", {
        **base, "forecast_quantity_previous": forecast_prev, "forecast_target_manhours_per_unit": 1.5,
        "project_total_manhours_at_forecast": 40 * forecast_now, "quantity_to_date_unit": " m2 "})
    assert given["forecast_manhours"] == pytest.approx(1.5 * forecast_now) and given["quantity_unit"] == "m2"
    assert given["allowance_to_date_percent_of_project"] == pytest.approx(
        given["budget_allowance_to_date"] / (40 * forecast_now) * 100)
    assert given["allowance_this_period_percent_of_project"] == pytest.approx(
        given["budget_allowance_this_period"] / (40 * forecast_now) * 100)
    assert given["percent_complete_this_period"] == pytest.approx(150 / forecast_now * 100 - 60 / forecast_prev * 100)
    assert "percent_complete_this_period_basis" not in given
    # the previous forecast left out: the same line works the previous percent on today's forecast and says so
    bare = _calc("labour_productivity_report_line", base)
    moved = given["percent_complete_this_period"] - bare["percent_complete_this_period"]
    assert moved == pytest.approx(60 / forecast_now * 100 - 60 / forecast_prev * 100)
    assert f"present forecast quantity ({forecast_now:g})" in bare["percent_complete_this_period_basis"]
    # nothing measured yet: the to-date rate and factor are not worked, never zero
    none_yet = _calc("labour_productivity_report_line", {**base, "quantity_to_date": 0, "quantity_to_date_previous": 0})
    assert none_yet["productivity_factor_to_date"] is None and "no quantity to date" in none_yet["not_worked"]


@pytest.mark.parametrize("bad_row, what", [
    ({"output_per_day": "16 m2", "crew_size": 2, "hours_per_day": 8}, "the output in a working day is given as '16 m2'"),
    ({"stated_manhours_per_unit": "1.5 mh/m2"}, "the man-hours for one unit is given as '1.5 mh/m2'"),
])
def test_a_source_figure_typed_as_text_comes_back_as_that_sources_reason(bad_row, what):
    good = _calc("manhours_per_unit_from_source", {"output_per_day": 20, "crew_size": 3, "hours_per_day": 8})
    plain = {"stated_manhours_per_unit": good["manhours_per_unit"], "unit": "m2", "crew_basis": "whole gang"}
    side = _calc("rate_sources_side_by_side", {"sources": {
        "first": plain, "second": {**bad_row, "unit": "m2", "crew_basis": "whole gang"}}})
    assert f"second: not worked: {what}, which is not a number" in side["each_source"]
    assert side["by_source"]["first"]["manhours_per_unit"] == pytest.approx(good["manhours_per_unit"])
    assert side["highest_over_lowest"] is None and "1 source(s) give a figure" in side["not_worked"]


@pytest.mark.parametrize("basis_a, basis_b", [("whole gang", "skilled men only"), ("skilled men only", None)])
def test_stages_on_different_crew_bases_are_not_added(basis_a, basis_b):
    coat = _calc("manhours_per_unit_from_source", {"output_per_day": 30, "crew_size": 3, "hours_per_day": 10})
    row = {"stated_manhours_per_unit": coat["manhours_per_unit"], "unit": "m2", "crew_basis": basis_a}
    same = _calc("rate_sources_side_by_side", {"sources": {"first coat": row, "second coat": row},
                                               "stages_of_one_item": True})
    assert same["finished_item_manhours_per_unit"] == pytest.approx(2 * coat["manhours_per_unit"])
    apart = _calc("rate_sources_side_by_side", {"sources": {
        "first coat": row, "second coat": {**row, "crew_basis": basis_b}}, "stages_of_one_item": True})
    assert apart["finished_item_manhours_per_unit"] is None
    assert apart["crew_bases_agree"] is False and "not on the same basis" in apart["not_worked"]
    other_unit = _calc("rate_sources_side_by_side", {"sources": {
        "first coat": row, "second coat": {**row, "unit": "m3"}}, "stages_of_one_item": True})
    assert other_unit["finished_item_manhours_per_unit"] is None and "units are not the same" in other_unit["not_worked"]
    lacking = _calc("rate_sources_side_by_side", {"sources": {
        "first coat": row, "second coat": {"unit": "m2", "crew_basis": basis_a}}, "stages_of_one_item": True})
    assert lacking["finished_item_manhours_per_unit"] is None and "a stage has no figure" in lacking["not_worked"]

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


# ------------- rates of two sources -> the report line; stock -> its wastage
# Each source is worked on its own crew and day: MH/unit = crew x hours / output.
# The rate the user takes feeds the report line: allowance = qty x rate,
# variance = allowance - hours, factor = hours / allowance, % = qty / forecast.
# The stock's consumption and what it accounts for feed the wastage percent.

@pytest.mark.parametrize(
    "stated, output, crew, hours, low, high, q_prev, q_now, h_prev, h_period, forecast, "
    "target, total, period_line, to_date_line, pct_period, project_pcts, stock, wastage", [
        # 0.5 stated; 4 x 10 / 40 = 1.0 -> low 0.5, high 1.0, ratio 2, stages 1.5.
        # rate 1.0: qty 300 this period, hours to date 180 + 330 = 510; allowance
        # 300 / 500; MH/unit 330/300 = 1.1, 510/500 = 1.02; variance -30 / -10;
        # % 500/1000 = 50, less 200/1000 = 20 -> 30; forecast MH 1000 x 0.9 = 900;
        # of a 20,000 project: 300 -> 1.5 %, 500 -> 2.5 %.
        # stock 120 + 900 = 1020; less 80 = 940; less 900 = 40 -> 4.444 %; over 3 % by 1.444.
        (0.5, 40.0, 4.0, 10.0, 0.5, 1.0, 200.0, 500.0, 180.0, 330.0, 1000.0,
         0.9, 20000.0, (300.0, 1.1, -30.0, 1.1), (500.0, 1.02, -10.0, 1.02), 30.0, (1.5, 2.5),
         (120.0, 900.0, 80.0, 900.0, 3.0), (1020.0, 940.0, 40.0, 40 / 9, 40 / 9 - 3)),
        # 0.6 stated; 5 x 8 / 50 = 0.8 -> low 0.6, high 0.8, ratio 1.333, stages 1.4.
        # rate 0.8, first report: qty 250, hours 190; allowance 200; MH/unit 0.76;
        # variance +10; factor 0.95; % 250/500 = 50 both; forecast MH 500 x 0.75 = 375;
        # of a 10,000 project: 200 -> 2 %.
        # stock 50 + 500 = 550; less 30 = 520; less 500 = 20 -> 4 %; no allowed % given.
        (0.6, 50.0, 5.0, 8.0, 0.6, 0.8, 0.0, 250.0, 0.0, 190.0, 500.0,
         0.75, 10000.0, (200.0, 0.76, 10.0, 0.95), (200.0, 0.76, 10.0, 0.95), 50.0, (2.0, 2.0),
         (50.0, 500.0, 30.0, 500.0, None), (550.0, 520.0, 20.0, 4.0, None)),
    ])
def test_two_sources_rates_feed_the_report_line_and_the_stock_feeds_its_wastage(
        stated, output, crew, hours, low, high, q_prev, q_now, h_prev, h_period, forecast,
        target, total, period_line, to_date_line, pct_period, project_pcts, stock, wastage):
    from app.agents.hats.commercial.formulas.labour_material_reconciliation import (
        labour_productivity_report_line, material_stock_reconciliation, material_wastage_percent)
    from app.agents.hats.planning.formulas.rate_sources import (
        manhours_per_unit_from_source, rate_sources_side_by_side)

    gang = {"unit": "m2", "crew_basis": "whole gang"}
    first = {**gang, "stated_manhours_per_unit": stated}
    second = {**gang, "output_per_day": output, "crew_size": crew, "hours_per_day": hours}
    assert manhours_per_unit_from_source(stated_manhours_per_unit=stated)["manhours_per_unit"] == stated
    own_day = manhours_per_unit_from_source(output_per_day=output, crew_size=crew, hours_per_day=hours)
    assert own_day["manhours_per_unit"] == pytest.approx(high, rel=1e-9)
    refused = manhours_per_unit_from_source(output_per_day=output, crew_size=crew)
    assert "the hours of the working day" in refused["error"] and refused["needs_input"] == ["hours_per_day"]
    assert manhours_per_unit_from_source()["needs_input"] == ["output_per_day", "crew_size", "hours_per_day"]
    assert "needs_input" in rate_sources_side_by_side({})

    side = rate_sources_side_by_side({"first": first, "second": second})
    assert (side["units_agree"], side["crew_bases_agree"]) == (True, True)
    assert side["lowest_manhours_per_unit"] == pytest.approx(low, rel=1e-9)
    assert side["highest_manhours_per_unit"] == pytest.approx(high, rel=1e-9)
    assert side["highest_over_lowest"] == pytest.approx(high / low, rel=1e-9)
    typed = rate_sources_side_by_side({"first": first, "typed": {**second, "output_per_day": f"{output:g} m2"}})
    assert typed["by_source"]["typed"]["manhours_per_unit"] is None
    assert f"'{output:g} m2'" in typed["by_source"]["typed"]["not_worked"]
    stages = rate_sources_side_by_side({"coat 1": first, "coat 2": second}, stages_of_one_item=True)
    assert stages["finished_item_manhours_per_unit"] == pytest.approx(low + high, rel=1e-9)
    skilled = rate_sources_side_by_side({"coat 1": first, "coat 2": {**second, "crew_basis": "skilled only"}},
                                        stages_of_one_item=True)
    assert skilled["finished_item_manhours_per_unit"] is None and "not on the same basis" in skilled["not_worked"]

    # the user takes the higher source's rate; the report line is fed by it
    rate = side["highest_manhours_per_unit"]
    common = dict(quantity_to_date=q_now, quantity_to_date_previous=q_prev, hours_this_period=h_period,
                  hours_to_date_previous=h_prev, forecast_quantity=forecast,
                  forecast_target_manhours_per_unit=target, project_total_manhours_at_forecast=total)
    line = labour_productivity_report_line(budget_manhours_per_unit=rate, **common)
    from_budget = labour_productivity_report_line(budget_hours=rate * forecast, budget_quantity=forecast, **common)
    assert from_budget["budget_manhours_per_unit"] == pytest.approx(rate, rel=1e-9)
    got_period = (line["budget_allowance_this_period"], line["actual_manhours_per_unit_this_period"],
                  line["variance_this_period"], line["productivity_factor_this_period"])
    got_to_date = (line["budget_allowance_to_date"], line["actual_manhours_per_unit_to_date"],
                   line["variance_to_date"], line["productivity_factor_to_date"])
    assert got_period == pytest.approx(period_line, rel=1e-9)
    assert got_to_date == pytest.approx(to_date_line, rel=1e-9)
    assert line["percent_complete_to_date"] == pytest.approx(q_now / forecast * 100, rel=1e-9)
    assert line["percent_complete_this_period"] == pytest.approx(pct_period, rel=1e-9)
    assert ("percent_complete_this_period_basis" in line) is (q_prev > 0)
    assert line["forecast_manhours"] == pytest.approx(forecast * target, rel=1e-9)
    assert line["manhours_at_forecast_quantity_budget_rate"] == pytest.approx(forecast * rate, rel=1e-9)
    assert (line["allowance_this_period_percent_of_project"],
            line["allowance_to_date_percent_of_project"]) == pytest.approx(project_pcts, rel=1e-9)
    still = labour_productivity_report_line(budget_manhours_per_unit=rate, **{**common, "quantity_to_date_previous": q_now})
    assert still["productivity_factor_this_period"] is None and "quantity this period is 0" in still["not_worked"]

    opening, receipts, closing, accounted, allowed = stock
    rec = material_stock_reconciliation(opening, receipts, closing, accounted, allowed)
    sub_total, consumption, wasted, pct, excess = wastage
    assert (rec["sub_total"], rec["consumption"], rec["wastage"], rec["wastage_percent"]) == pytest.approx(
        (sub_total, consumption, wasted, pct), rel=1e-9)
    if excess is None:
        assert rec["excess_wastage_percent"] is None and "allowed wastage" in rec["not_worked"]
    else:
        assert rec["excess_wastage_percent"] == pytest.approx(excess, rel=1e-9)
    # the consumption it reconciles, against what it accounts for, is the wastage it reports
    item = material_wastage_percent(rec["consumption"], accounted)
    assert (item["difference"], item["wastage_percent"]) == pytest.approx((rec["wastage"], pct), rel=1e-9)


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
