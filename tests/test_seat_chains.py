"""Seat chains: one test per fix made from the seat, two inputs each, the
second step fed by the first. Every test here began as a turn that came out
wrong through the door the model uses."""
import asyncio

import pytest

from app.agents.core import tool_registry
from app.agents.driver import routes
from tests.conftest import requires_construction_kit
from tests.test_bill_derived import _bill_a as _bill4a, _bill_b as _bill4b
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

    def run(name, params, message=""):
        return asyncio.new_event_loop().run_until_complete(routes.run(
            {"workflow": name, "deliverable": False, "params": params}, message, None, None, None))
    return run


# -- door (reading a wide workbook): a deep row seen in the rows-in-view, then read & totalled --


@pytest.mark.parametrize("marker, value, at", [("zqsummaryrow", 4242.0, 13), ("qxsubtotal", 991.0, 7)])
def test_a_deep_workbook_row_is_seen_in_view_then_read_whole_and_totalled(marker, value, at):
    # The finding (seat, 21 Dec): a summary row half way down a wide sheet was
    # found only by paging to it or by already knowing a word it prints. The
    # rows-in-view lists every row compactly, so a deep row is seen at once.
    from app.core import table_rows

    rows = [["label", "amount", "note", "ref", "unit"]]  # a text header row
    for n in range(1, 18):
        rows.append([f"item{n}", str(n), "line", f"R{n}", "ea"])
    rows[at] = [marker, str(value), "carried to summary", "R-sum", "ea"]
    sheets = [("Measures", rows)]

    # Step 1: rows in view — every row once, compact, in one page; the deep
    # summary row is listed by its own label with its id.
    view = table_rows.read_table(sheets, sheet=1, view=True)
    assert view["status"] == "ok" and view["pages"] == 1
    assert view["rows_total"] == len(rows) - 1  # every data row, listed once
    hits = [ln for ln in view["rows_in_view"] if marker in ln]
    assert len(hits) == 1
    rid = hits[0].split(" | ")[0]

    # Step 2, fed by that id: the row is read whole, and aggregate_table takes
    # its figure from the same id.
    whole = table_rows.read_table(sheets, sheet=1, ids=[rid])
    assert whole["status"] == "ok" and not whole["refused"]
    assert any(marker in ln and "carried to summary" in ln for ln in whole["rows"])
    agg = table_rows.aggregate_table(sheets, ids=[rid], column="B")
    assert agg["status"] == "ok" and agg["sum"] == value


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
    assert report["figures_unsourced"] == []
    assert all(millions(v) in out for v in (earned_value, planned_value, forecast))

    # a quantity that nothing on the sheet holds is marked, and shown as written
    invented = f"{round(forecast / spent * 7.3, 1)} months"
    out, _trail, report = loop.exit_check(answer + f" The overrun will take {invented} to recover.", msgs)
    assert report["figures_unsourced"] == [invented] and invented in out
    assert all(millions(v) in out for v in (earned_value, planned_value, forecast))

    # the same results shortened with a scale word are the same quantities at that scale
    def shortened(scale, word):
        return (f"Earned value is {earned_value / scale:,.2f} {word} against a planned "
                f"{planned_value / scale:,.2f} {word}. The forecast at completion is "
                f"{forecast / scale:,.2f} {word}.")

    from app.agents.citation_provenance import figure_provenance

    for scale, word in ((1e6, "M"), (1e6, "million"), (1e3, "thousand")):
        out, _trail, report = loop.exit_check(shortened(scale, word), msgs)
        assert report["figures_unsourced"] == [] and out.strip() == shortened(scale, word)
        # each shortened figure is credited to the step whose result it is
        _out, record = figure_provenance(shortened(scale, word), None, msgs, enforce=True)
        assert [e.get("step") for e in record] == ["s2", "s1", "s3"], record
    # a result shortened at the wrong scale (thousands written for millions) is another quantity
    out, _trail, report = loop.exit_check(shortened(1e6, "thousand"), msgs)
    assert len(report["figures_unsourced"]) == 3 and out.strip() == shortened(1e6, "thousand")


# -- door (answer check): a rate written in words is the rate the sheet holds -----------

@pytest.mark.parametrize("quantity, unit, start, end", [
    (18_900, "m3", "2027-03-03", "2027-09-30"),
    (4_250, "m2", "2028-01-10", "2028-02-24"),
])
def test_a_rate_the_sheet_holds_is_that_step_written_with_per_or_a(
        quantity, unit, start, end):
    import json

    from app.agents.driver import loop
    from app.agents.driver import sheet as ws

    s = _sheet([{"id": "g1", "value": quantity, "unit": unit, "source": "user"},
                {"id": "g2", "value": start, "unit": "date", "source": "user"},
                {"id": "g3", "value": end, "unit": "date", "source": "user"}],
               [{"id": "s1", "entry": "formula:calendar_date_step", "output": "elapsed_days",
                 "inputs": {"start_date": "g2", "end_date": "g3"}},
                # the second step is fed by the first: the quantity over the days counted
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "g1", "b": "s1", "operator": "divide"}}])
    for n, step in enumerate(("s1", "s2")):
        s = ws.run_step(s, step, f"c{n}")
    assert all(row["status"] == "done" for row in s["steps"]), s["steps"]
    rate = s["steps"][1]["result"]["value"]
    msgs = [{"role": "user", "content": f"From {start} to {end} we place {quantity:,} {unit}. How much is that a day?"},
            {"role": "tool", "name": "run_step", "content": json.dumps({"ok": True, "sheet": s}, default=str)}]

    # the rate the sheet holds, its unit written with a slash or in words
    for written in (f"{unit}/day", f"{unit} per day", f"{unit} a day"):
        answer = f"That is {rate:,.2f} {written}."
        out, trail, report = loop.exit_check(answer, msgs)
        assert report["figures_unsourced"] == [] and out.strip() == answer, (written, report)
        assert [e["flag"] for e in trail] == ["traces to s2"], trail
    # a rate the sheet does not hold is marked, written in words as with a slash
    wrong = f"That is {rate + 3:,.2f} {unit} per day."
    out, trail, report = loop.exit_check(wrong, msgs)
    assert len(report["figures_unsourced"]) == 1 and out.strip() == wrong
    assert [e["flag"] for e in trail] == ["no source found"], trail


# -- door (answer check): the reply is shown as written, each figure marked with its step ---

@pytest.mark.parametrize("quantity, unit, start, end, stock, stock_unit", [
    (3_640, "m", "2027-01-12", "2027-11-27", (45, 260, 38, 255), "t"),
    (18_900, "m3", "2027-03-03", "2027-09-30", (120, 900, 95, 890), "m3"),
])
def test_a_figure_is_marked_with_the_step_its_number_came_from_and_never_taken_out(
        quantity, unit, start, end, stock, stock_unit):
    import json

    from app.agents.driver import loop
    from app.agents.driver import sheet as ws

    opening, received, closing, used = stock
    s = _sheet([{"id": "g1", "value": quantity, "unit": unit, "source": "user"},
                {"id": "g2", "value": start, "unit": "date", "source": "user"},
                {"id": "g3", "value": end, "unit": "date", "source": "user"},
                {"id": "g4", "value": opening, "unit": stock_unit, "source": "user"},
                {"id": "g5", "value": received, "unit": stock_unit, "source": "user"},
                {"id": "g6", "value": closing, "unit": stock_unit, "source": "user"},
                {"id": "g7", "value": used, "unit": stock_unit, "source": "user"}],
               [{"id": "s1", "entry": "formula:calendar_date_step", "output": "elapsed_days",
                 "inputs": {"start_date": "g2", "end_date": "g3"}},
                # each step is fed by the one before: the days in sevens, then the quantity over them
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "s1", "b": 7, "b_unit": "day", "operator": "divide"}},
                {"id": "s3", "entry": "formula:arithmetic_step",
                 "inputs": {"a": "g1", "b": "s2", "operator": "divide"}},
                {"id": "s4", "entry": "formula:material_stock_reconciliation", "output": "wastage",
                 "inputs": {"opening_stock": "g4", "receipts": "g5", "closing_stock": "g6",
                            "accounted_for": "g7"}}])
    for n, step in enumerate(("s1", "s2", "s3", "s4")):
        s = ws.run_step(s, step, f"c{n}")
    held = {row["id"]: row["result"] for row in s["steps"]}
    assert all(row["status"] == "done" for row in s["steps"]), s["steps"]
    rate, wasted = held["s3"]["value"], held["s4"]["value"]
    # the labels are wrong where the numbers are right: no week, and no tonne or cubic metre
    assert "week" not in held["s3"]["unit"] and held["s4"]["unit"] == "count"
    msgs = [{"role": "user", "content": f"{quantity:,} {unit} from {start} to {end}: what rate a week? "
                                        f"Stock {opening} {stock_unit}, in {received} {stock_unit}, left "
                                        f"{closing} {stock_unit}, used {used} {stock_unit}: what is wasted?"},
            {"role": "tool", "name": "run_step", "content": json.dumps({"ok": True, "sheet": s}, default=str)}]

    answer = f"You need {rate:,.2f} {unit} per week. The waste is {wasted:g} {stock_unit}."
    out, trail, _report = loop.exit_check(answer, msgs)
    assert out.strip() == answer
    assert [e["flag"] for e in trail] == ["traces to s3", "traces to s4"], trail

    # an invented figure, alone in the reply: shown as written, and marked
    invented = f"It will take {rate * 1.37 + 1000:,.1f} {unit}."
    out, trail, report = loop.exit_check(invented, msgs)
    assert out.strip() == invented and len(report["figures_unsourced"]) == 1
    assert [e["flag"] for e in trail] == ["no source found"], trail

    # the step's own number against another kind of quantity is not that step's figure
    money = f"It costs SAR {rate:,.2f}, and SAR {wasted:g} is lost."
    out, trail, _report = loop.exit_check(money, msgs)
    assert out.strip() == money
    assert [e["traces_to"] for e in trail] == [None, None], trail


@pytest.mark.parametrize("length, width, written, scaled", [
    (1_500, 40, "1.6 km", "64,000 m2"), (2_250, 30, "2.35 km", "70,500 m2")])
def test_a_figure_at_another_scale_and_a_calculators_own_result_are_traced(length, width, written, scaled):
    import json

    from app.agents.driver import loop
    from app.agents.driver import sheet as ws
    from app.agents.driver.sheet import input_units
    from app.lib import construction_formulas as cf

    s = _sheet([{"id": "g1", "value": length, "unit": "m", "source": "user"},
                {"id": "g2", "value": width, "unit": "m", "source": "user"},
                {"id": "g3", "value": 100, "unit": "m", "source": "user"}],
               [{"id": "s1", "entry": "formula:arithmetic_step", "inputs": {"operator": "add", "a": "g1", "b": "g3"}},
                # the second step is fed by the first: the length times the width
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "multiply", "a": "s1", "b": "g2"}}])
    for n, step in enumerate(("s1", "s2")):
        s = ws.run_step(s, step, f"c{n}")
    ask = {"role": "user", "content": f"A road {length} m long and {width} m wide."}
    msgs = [ask, {"role": "tool", "name": "run_step", "content": json.dumps({"ok": True, "sheet": s}, default=str)}]
    _out, trail, _report = loop.exit_check(f"The road is {written} long, {scaled} in all.", msgs)
    assert [(e["figure"], e["traces_to"]) for e in trail] == [(written, "s1"), (scaled, "s2")], trail
    # traced to its step even where the step rests on a number nobody gave (100 m)
    assert [e["source"] for e in trail] == [None, None]
    # what a result can be read in: the units of the quantities it was worked from
    assert input_units(s, "s2") == ["m"] and input_units(s, "none such") == []

    # a calculator run off the sheet is named by its formula
    given = {"length_m": width, "width_m": 2, "thickness_m": 0.5}
    run = {"name": "construction_calc", "ok": True, "result": cf.run_calculation("concrete_volume", given)}
    msgs = [{"role": "user", "content": f"A slab {width} m by 2 m, 0.5 m thick."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "construction_calc", "arguments": json.dumps({"calculation": "concrete_volume", **given})}}]},
            {"role": "tool", "name": "construction_calc", "tool_call_id": "c1", "content": json.dumps(run)}]
    _out, trail, _report = loop.exit_check(f"The slab takes {width} m3.", msgs)
    assert [e["flag"] for e in trail] == ["traces to concrete_volume"], trail


# -- door (calculator): a unit cancels, and is never made by joining two names -------------

@pytest.mark.parametrize("quantity, unit, start, end, shown", [
    (3_640, "m", "2027-01-12", "2027-11-27", "m/week"),
    (18_900, "m3", "2027-03-03", "2027-09-30", "m\u00b3/week"),
])
def test_a_rate_a_week_carries_its_week_and_the_days_stay_days(quantity, unit, start, end, shown):
    import json

    from app.agents.driver import loop
    from app.agents.driver import sheet as ws

    days = {"entry": "formula:calendar_date_step", "inputs": {"start_date": "g2", "end_date": "g3"}}
    s = _sheet([{"id": "g1", "value": quantity, "unit": unit, "source": "user"},
                {"id": "g2", "value": start, "unit": "date", "source": "user"},
                {"id": "g3", "value": end, "unit": "date", "source": "user"}],
               [{"id": "s1", **days},                                   # names no output: the days, as ever
                {"id": "s2", "output": "elapsed_weeks", **days},
                # fed by the weeks, then by the days: a rate, and the days it was worked over
                {"id": "s3", "entry": "formula:arithmetic_step", "inputs": {"operator": "divide", "a": "g1", "b": "s2"}},
                {"id": "s4", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "divide", "a": "s1", "b": 7}},
                {"id": "s5", "entry": "formula:arithmetic_step", "inputs": {"operator": "divide", "a": "g1", "b": "s1"}},
                {"id": "s6", "entry": "formula:arithmetic_step", "inputs": {"operator": "divide", "a": "g1", "b": "s5"}},
                {"id": "s7", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "divide", "a": "s1", "b": 1, "b_unit": "day"}}])
    for n, step in enumerate(("s1", "s2", "s3", "s4", "s5", "s6", "s7")):
        s = ws.run_step(s, step, f"c{n}")
    assert all(row["status"] == "done" for row in s["steps"]), s["steps"]
    held = {row["id"]: row["result"] for row in s["steps"]}
    span = held["s1"]["value"]
    assert held["s1"]["name"] == "elapsed_days" and held["s2"]["value"] == pytest.approx(span / 7)
    assert held["s3"]["unit"] == f"{unit}/week" and held["s3"]["value"] == pytest.approx(quantity / (span / 7))
    assert held["s4"]["unit"] == "d" and held["s4"]["value"] == pytest.approx(span / 7)     # over a plain 7: still days
    assert held["s6"]["unit"] == "d" and held["s6"]["value"] == pytest.approx(span)         # m3 over m3 a day
    assert held["s7"]["unit"] == "-"                                                        # a day over a day
    # the panel's words come beside the unit, for the panel alone
    panel = {row["id"]: row["result"]["unit_shown"] for row in ws.for_panel(s)["steps"]}
    assert (panel["s1"], panel["s3"], panel["s7"]) == ("days", shown, "")
    assert "unit_shown" not in json.dumps(s)

    msgs = [{"role": "user", "content": f"{quantity:,} {unit} from {start} to {end}: what rate a week?"},
            {"role": "tool", "name": "run_step", "content": json.dumps({"ok": True, "sheet": s}, default=str)}]
    answer = f"You need {held['s3']['value']:,.2f} {unit} per week."
    out, trail, _report = loop.exit_check(answer, msgs)
    assert out.strip() == answer
    assert [(e["traces_to"], e["source"]) for e in trail] == [("s3", "calculator")], trail


@pytest.mark.parametrize("thickness, area, volume", [(50, 6_000, 300), (75, 1_200, 90)])
def test_a_figure_the_sheet_holds_in_millimetres_converts_and_feeds_the_next_step(thickness, area, volume):
    from app.agents.driver import sheet as ws

    s = _sheet([{"id": "g1", "value": thickness, "unit": "mm", "source": "user"},
                {"id": "g2", "value": area, "unit": "m2", "source": "user"}],
               [{"id": "s1", "entry": "formula:pe_unit_convert",
                 "inputs": {"value": "g1", "from_unit": "mm", "to_unit": "m"}},
                # the second step is fed by the first: the area times the thickness in metres
                {"id": "s2", "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "multiply", "a": "g2", "b": "s1"}}])
    for n, step in enumerate(("s1", "s2")):
        s = ws.run_step(s, step, f"c{n}")
    results = [row.get("result") for row in s["steps"]]
    assert results == [{"name": "value_out", "value": pytest.approx(thickness / 1000), "unit": "m"},
                       {"name": "result", "value": pytest.approx(volume), "unit": "m3"}], s["steps"]

    # a figure of another kind than the unit it is said to be in is still refused, naming both
    s["plan"][0]["inputs"]["from_unit"] = "kN"
    refused = ws.run_step(s, "s1", "again")["steps"][0]
    assert refused["status"] == "failed" and "mm" in refused["error"] and "kN" in refused["error"], refused


# -- door (bill reader): a stored bill with no row copy is named, then read after derivation ---
# The finding: one real bill is stored as a PDF with no derived row copy, so the
# bill reader can only answer "no_derived_bill_sheet" -- a code word that names
# neither the document nor a way to read it. Now the reply states only what the
# code knows (this document has no derived bill row copy, with its stored type)
# and names the tool that still reads it whole (fetch_document). The existing
# plan-then-derive pair (bill_derived.plan_bill_sheet / derive_bill_sheet, the
# same pair the ops entry scripts.bill_plan_once.main_from_env drives) then
# builds the copy, so the same call returns the rows and aggregate_ids totals.
@pytest.mark.parametrize("make_bill", [_bill4a, _bill4b], ids=["bill-a", "bill-b"])
async def test_a_stored_bill_with_no_row_copy_is_named_then_read_after_derivation(
        monkeypatch, tmp_path, make_bill):
    from app.agents.base import bill_rows as tool
    from app.agents.core.tool_registry import ToolCall
    from app.agents.runtime import Agent
    from app.core import bill_aggregate as agg
    from app.core import bill_derived as bd
    from tests.test_bill_derived import _BILL, _Docs, _by_page, _source

    words, want, _measure = make_bill()
    pages = max(w.page for w in words)
    source = {**_source(), "doc_type": "schedule"}  # a stored PDF with no row copy
    docs = _Docs(source, pages=pages)
    docs.install(monkeypatch, tmp_path)

    def _call(name, args):
        agent = Agent(name="t", description="t", system_prompt="t", allowed_blocks=[])
        return ToolCall(agent=agent, name=name, args=args, project_id="p1")

    # Step 1: the reader names the document, its stored type, and the tool that
    # still reads it -- and never claims the rows "will be built".
    read1 = await tool.handle_bill_rows_read(_call(tool.READ, {"document_id": "src1"}))
    r1 = read1["result"]
    assert read1["ok"] is False and r1["reason"] == agg.NO_DERIVED_SHEET
    assert r1["document_id"] == "src1" and "scan.pdf" in r1["message"]
    assert r1["doc_type"] == "schedule" and "schedule" in r1["message"]
    assert "fetch_document" in r1["message"] and "not built yet" not in r1["message"]

    # The derivation, through the existing pair (the ops entry drives the same
    # plan_bill_sheet -> derive_bill_sheet with the plan's own hash), fed the
    # readers the test supplies; the live ops run takes the real readers.
    named = r1["document_id"]
    plan = bd.plan_bill_sheet("p1", named, classify=_BILL, page_source=_by_page(words))
    out = bd.derive_bill_sheet("p1", named, plan_hash=plan["plan_hash"],
                               classify=_BILL, page_source=_by_page(words))
    assert out["derived"] is True and out["rows"] > 0

    # Step 2, fed by step 1's own document id: the same read now returns rows.
    read2 = await tool.handle_bill_rows_read(_call(tool.READ, {"document_id": named, "section": 1}))
    r2 = read2["result"]
    assert read2["ok"] is True and r2["status"] == "success" and r2["rows"]
    ids = [line.split(" | ", 1)[0] for line in r2["rows"] if line.endswith("| item")]

    # aggregate_ids totals the rows the read named, over the derived copy.
    derived = agg.derived_bill_documents("p1", named)[0]
    rows = agg.read_sheet_rows(derived["file_path"])
    agg_out = agg.aggregate_ids(rows, ids)
    assert agg_out["count"] == len(ids) > 0 and agg_out["sum"] > 0


# -- door (turn loop): the model says when it is done; a ceiling ends only a loop ----------

def _long_turn(monkeypatch, conv, givens, plan, answer):
    """A sheet turn that looks things up one at a time before it works its
    steps, through the agent's own chat door. Returns (words, end event)."""
    import asyncio

    from app.agents.driver import llm
    from tests.lane5_core_support import agent, call, install_driver_stream, no_retrieval

    no_retrieval(monkeypatch)
    install_driver_stream(monkeypatch)
    rounds = [call("sheet_update", {"givens": [g]}, f"g{n}") for n, g in enumerate(givens)]
    rounds += [call("sheet_update", {"plan": plan}, "p")]
    rounds += [call("run_step", {"step": step["id"]}, step["id"]) for step in plan]

    async def model(_agent, messages, offered, model="", timeout=120.0):
        if not offered:
            return {"status": "success", "message": {"content": "Stopped before the figure."}}
        if rounds:
            return {"status": "success", "message": {"content": "", "tool_calls": [rounds.pop(0)]}}
        return {"status": "success", "message": {"content": answer}}

    monkeypatch.setattr(llm, "call", model)

    async def go():
        from app.agents.driver import loop
        return [e async for e in loop.stream(agent(), user_message=" ".join(
            f"{g['value']} {g['unit']}" for g in givens), conversation_id=conv, sheet_mode=True)]

    events = asyncio.run(go())
    return ("".join(e["content"] for e in events if e["type"] == "token"),
            [e for e in events if e["type"] == "end"][0])


@pytest.mark.parametrize("unit, pieces, share, answer", [
    ("day", [31, 28, 31, 30, 31, 30, 34], 5, "43 day"),               # seven stretches of work, in fifths
    ("m3", [410, 395, 402, 388, 420, 405, 380], 8, "350 m3"),         # seven stockpiles, in eighths
])
def test_a_chain_longer_than_twelve_rounds_ends_when_the_model_answers(monkeypatch, unit, pieces, share, answer):
    givens = [{"id": f"g{n}", "value": v, "unit": unit, "source": "user"} for n, v in enumerate(pieces, 1)]
    # each step is fed by the one before it: the running total, then its share
    plan = [{"id": f"s{n}", "entry": "formula:arithmetic_step",
             "inputs": {"operator": "add", "a": f"s{n - 1}" if n > 1 else "g1", "b": f"g{n + 1}"}}
            for n in range(1, len(pieces))]
    last = f"s{len(pieces)}"
    plan.append({"id": last, "entry": "formula:arithmetic_step",
                 "inputs": {"operator": "divide", "a": f"s{len(pieces) - 1}", "b": f"g{len(pieces) + 1}"}})
    givens.append({"id": f"g{len(pieces) + 1}", "value": share, "unit": "-", "source": "user"})
    text, end = _long_turn(monkeypatch, f"long-{unit}", givens, plan, f"Each share is {answer}.")
    assert end["steps"] > 12 and end["ended"] == "answer"
    assert f"Each share is {answer}." in text
    held = {row["id"]: row for row in end["sheet"]["steps"]}
    assert held[last]["status"] == "done" and f"{held[last]['result']['value']:g} {unit}" == answer


@pytest.mark.parametrize("rounds", ["6", "9"])
def test_a_turn_that_never_answers_ends_at_the_safety_ceiling_with_what_the_model_has(monkeypatch, rounds):
    import asyncio

    from app.agents.driver import llm, loop
    from tests.lane5_core_support import agent, call, install_driver_stream, no_retrieval

    no_retrieval(monkeypatch)
    install_driver_stream(monkeypatch)
    monkeypatch.setenv("DRIVER_SAFETY_MAX_ROUNDS", rounds)
    asked = []

    async def model(_agent, messages, offered, model="", timeout=120.0):
        asked.append(len(offered))
        if not offered:
            return {"status": "success", "message": {"content": "The trench is 12 m long; its depth was not found."}}
        return {"status": "success", "message": {"content": "", "tool_calls": [call("list_memory", {}, "same")]}}

    monkeypatch.setattr(llm, "call", model)

    async def go():
        return [e async for e in loop.stream(agent(), user_message="How deep is the 12 m trench?",
                                             conversation_id=f"loop-{rounds}", sheet_mode=True)]

    events = asyncio.run(go())
    assert len(asked) == int(rounds) + 1 and asked[-1] == 0
    assert [e["ended"] for e in events if e["type"] == "end"] == ["ceiling"]
    assert "its depth was not found" in "".join(e["content"] for e in events if e["type"] == "token")


@pytest.mark.parametrize("agent_limit", ["1", "2"])
def test_the_agents_own_clock_does_not_end_a_driver_turn_before_the_driver_does(monkeypatch, agent_limit):
    import asyncio

    from app.agents import driver
    from app.agents.driver import loop
    from tests.lane5_core_support import agent

    monkeypatch.setenv("CHAT_STREAM_TIMEOUT_SECONDS", agent_limit)
    monkeypatch.setattr(driver, "enabled", lambda: True)

    async def slow(*_args, **_kwargs):
        await asyncio.sleep(float(agent_limit) + 0.5)
        yield {"type": "token", "content": "The slab takes 57.6 m3."}
        yield {"type": "end", "complete": True}

    monkeypatch.setattr(loop, "stream", slow)

    async def go():
        return [e async for e in agent().chat_stream("How much concrete?")]

    events = asyncio.run(go())
    assert "57.6 m3" in "".join(e.get("content", "") for e in events if e.get("type") == "token")
    assert not [e for e in events if e.get("type") == "error"]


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


# -- door (model call): a round carries what the provider wants, and says why it was refused ---
# The finding: a provider in thinking mode refuses the next round of a turn
# (HTTP 400) when the reasoning of a tool call does not come back with it. The
# reply was dropped, and nothing said why.

_REFUSED = '{"error": {"message": "The `reasoning_content` in the thinking mode must be passed back to the API"}}'


def _turn_with_the_provider(monkeypatch, rounds, user, **kwargs):
    """One turn through the driver's own loop with the provider's streaming
    egress played by ``rounds``: each is the chunks of one reply, or the body
    of a refusal. Returns (events, the messages each round was sent)."""
    import asyncio
    import json

    from app.agents.driver import loop
    from app.core import llm_client
    from tests.lane5_core_support import agent, no_retrieval

    no_retrieval(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "invented-key")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    sent, left = [], list(rounds)

    async def provider_stream(url, payload, headers, **_kw):
        sent.append([dict(m) for m in payload["messages"]])
        reply = left.pop(0)
        if callable(reply):
            reply = reply(sent[-1])
        if isinstance(reply, str):
            raise llm_client.ProviderStreamError(400, reply)
        for choice in reply:
            yield "data: " + json.dumps({"choices": [choice]})

    monkeypatch.setattr(llm_client, "provider_stream", provider_stream)

    async def go():
        return [e async for e in loop.stream(agent(), user_message=user, **kwargs)]

    return asyncio.run(go()), sent


def _says(text, finish="stop"):
    return [{"delta": {"content": text}, "finish_reason": finish}]


def _calls(name, arguments, text="", thought=()):
    """The chunks of a reply that reasons, may write, and calls one tool."""
    import json

    arguments = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return [*({"delta": {"reasoning_content": part}} for part in thought),
            *([{"delta": {"content": text}}] if text else []),
            {"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                       "function": {"name": name, "arguments": arguments}}]},
             "finish_reason": "tool_calls"}]


def _words(events):
    return "".join(e.get("content", "") for e in events if e.get("type") == "token")


@pytest.mark.parametrize("thought, figure", [(("Look the slab ", "up first."), "150 mm"),
                                             ((), "275 mm")])          # a call made with no reasoning streamed
def test_a_tool_calls_reasoning_goes_back_every_round_and_is_never_shown(monkeypatch, thought, figure):
    look = {"ids": ["formula:concrete_volume"]}

    def strict(reply):
        """A provider that refuses a tool call come back without its reasoning."""
        return lambda messages: (_REFUSED if any("reasoning_content" not in m for m in messages if m.get("tool_calls"))
                                 else reply)

    events, sent = _turn_with_the_provider(monkeypatch, [
        _calls("catalogue_lookup", look, thought=thought), strict(_calls("catalogue_lookup", look, thought=("Again.",))),
        strict(_says(f"The slab is {figure} thick."))], f"Is the slab {figure}?")
    assert _words(events).startswith(f"The slab is {figure} thick.") and not [e for e in events if e["type"] == "error"]
    # each call as the model made it, with its own reasoning, on the second round and still on the third
    import json

    assert [json.loads(c["function"]["arguments"]) for m in sent[2] for c in m.get("tool_calls") or []] == [look, look]
    assert [m["reasoning_content"] for m in sent[2] if m.get("tool_calls")] == ["".join(thought), "Again."]
    assert "Again." not in _words(events) and "up first" not in _words(events)


@pytest.mark.parametrize("streamed", [True, False])
def test_the_providers_reason_for_a_refusal_is_logged_and_named_without_the_users_words(
        monkeypatch, caplog, streamed):
    import asyncio
    import logging
    import types

    from app.agents.driver import llm
    from app.core import llm_client
    from app.routers.chat_watchdog import PROVIDER_FAILURE_MESSAGE, user_safe_error
    from tests.lane5_core_support import agent

    monkeypatch.setattr(logging.getLogger(llm.__name__), "disabled", False)
    caplog.set_level(logging.WARNING, logger=llm.__name__)
    ask = "How deep is the 12.75 m trench?"
    if streamed:
        events, _sent = _turn_with_the_provider(monkeypatch, [_REFUSED], ask)
        error = [e["message"] for e in events if e["type"] == "error"][0]
    else:
        async def provider_post(*_a, **_k):
            return types.SimpleNamespace(status_code=400, text=_REFUSED), None

        monkeypatch.setenv("DEEPSEEK_API_KEY", "invented-key")
        monkeypatch.setattr(llm_client, "provider_post", provider_post)
        error = asyncio.run(llm.call(agent(), [{"role": "user", "content": ask}], None))["error"]
    said = [r.getMessage() for r in caplog.records if "refused a request" in r.getMessage()]
    assert len(said) == 1 and "HTTP 400" in said[0] and "must be passed back" in said[0] and "12.75" not in said[0]
    assert "HTTP 400" in error and "must be passed back" in error
    assert user_safe_error(error) == PROVIDER_FAILURE_MESSAGE        # what the user reads instead
    # a provider that was never reached gave no reason, and no status is named
    assert llm._refusal(0, "connection reset", {}) == "The language model could not be reached."


@pytest.mark.parametrize("length, width", [(12, 8), (20, 6)])
def test_an_answer_already_written_survives_a_refusal_that_comes_after_it(monkeypatch, caplog, length, width):
    import logging

    from app.agents.driver import loop

    monkeypatch.setattr(logging.getLogger(loop.__name__), "disabled", False)
    caplog.set_level(logging.WARNING, logger=loop.__name__)
    ask = f"What is the area of a slab {length} m by {width} m?"
    work = {"givens": [{"id": "g1", "value": length, "unit": "m", "source": "user"},
                       {"id": "g2", "value": width, "unit": "m", "source": "user"}],
            "plan": [{"id": "s1", "entry": "formula:arithmetic_step",
                      "inputs": {"operator": "multiply", "a": "g1", "b": "g2"}}]}
    answer = f"The slab is {length * width} m2, from the two sides you gave. Tell me the thickness for its volume."
    events, sent = _turn_with_the_provider(monkeypatch, [
        _calls("sheet_update", work), _calls("run_step", {"step": "s1"}),
        _calls("list_memory", {}, text=answer),                # the whole answer, beside one more call
        _REFUSED], ask, sheet_mode=True, conversation_id=f"late-{length}")
    assert len(sent) == 4 and _words(events).startswith(answer)
    assert not [e for e in events if e["type"] == "error"]
    assert [e["ended"] for e in events if e["type"] == "end"] == ["answer"]
    assert any("the answer stands" in r.getMessage() and "must be passed back" in r.getMessage() for r in caplog.records)
    # with nothing answered yet, a refusal is still an error
    events, _sent = _turn_with_the_provider(monkeypatch, [_calls("sheet_update", work), _REFUSED], ask,
                                            sheet_mode=True, conversation_id=f"early-{length}")
    assert [e["type"] for e in events if e["type"] in ("error", "end")] == ["error"]


@pytest.mark.parametrize("arguments, told", [
    ('{"a": ' * 205 + "1" + "}" * 205, "nested too deeply"), ('{"name": "si', "not complete JSON")])
def test_a_call_that_cannot_be_read_is_answered_with_why(arguments, told):
    from app.agents.driver import loop

    read, why = loop._args({"function": {"name": "read_memory", "arguments": arguments}})
    assert read == {} and told in why
    assert loop._args({"function": {"name": "read_memory", "arguments": '{"name": "site"}'}}) == ({"name": "site"}, None)


@pytest.mark.parametrize("cut_off", ['{"givens": [{"id": "g1", "value": 12, "un', '{"name": "site", "data'])
def test_arguments_cut_off_part_way_are_asked_for_again_and_never_sent_back(monkeypatch, cut_off):
    import json

    from app.agents.runtime import Agent

    ran = []
    real = Agent._run_tool_call

    async def recorded(self, call, *args, **kwargs):
        ran.append(call["function"]["name"])
        return await real(self, call, *args, **kwargs)

    monkeypatch.setattr(Agent, "_run_tool_call", recorded)
    events, sent = _turn_with_the_provider(monkeypatch, [
        _calls("read_memory", cut_off), _calls("list_memory", {}), _says("Nothing is noted for this yet.")],
        "What did I tell you about the site?")
    assert _words(events).startswith("Nothing is noted for this yet.") and "read_memory" not in ran
    told = [m["content"] for m in sent[1] if m.get("role") == "tool"][0]
    assert "read memory" in told and "Call it again once" in told
    for messages in sent[1:]:              # every later round: whole JSON, never what came
        carried = [c["function"]["arguments"] for m in messages for c in m.get("tool_calls") or []]
        assert carried and all(isinstance(json.loads(c), dict) for c in carried)
        assert cut_off not in json.dumps(messages)


# -- door (reading a long document): read on from where it stopped, search inside one doc --


@pytest.mark.parametrize("marker, page", [("qzlatermarker", 7), ("zxdeepphrase", 12)])
def test_a_long_document_is_read_on_from_where_it_stopped_and_searched_inside(
        monkeypatch, marker, page):
    # The finding (seat, 21 Dec): a long document could only be read from its
    # start, cut at the cap, with no word of how to go on, and a search could
    # not be kept to one document. Long-document chains ran out the turn.
    import app.agents.runtime as runtime
    from app.agents.base.tools import handle_fetch_document, handle_search_project_documents
    from app.core import doc_index, document_ref
    from app.core import projects as _projects
    from app.core.rag import retriever as retr

    def run(coro):
        return asyncio.new_event_loop().run_until_complete(coro)

    # A document whose text runs past one read, the marker in its later part.
    # The read window is wide, but the tool-result cap is small, so the reply
    # is trimmed to the cap -- the case the live defect skipped text over.
    import json as _json
    monkeypatch.setattr(runtime, "_effective_fetch_document_max_chars", lambda: 100_000)
    monkeypatch.setattr(runtime, "_effective_tool_result_max_chars", lambda: 600)
    text = ("x" * 400) + marker + ("y" * 400)
    doc = {"id": "d-long", "original_name": "report.txt", "file_path": "/x", "doc_type": "spec"}
    monkeypatch.setattr(_projects, "list_documents", lambda pid, **_k: [doc] if pid == "p" else [])
    monkeypatch.setattr(document_ref, "resolve", lambda docs, key: doc if docs else None)
    monkeypatch.setattr(runtime, "_fetch_corpora", lambda pid: [])
    monkeypatch.setattr(retr, "available", lambda: False)
    monkeypatch.setattr(doc_index, "extract_document_text", lambda path, name: text)

    class _Fetch:
        name = "fetch_document"
        project_id = "p"

        def __init__(self, start):
            self.args = {"document_id": "d-long", "start": start}

    # Step 1: a read from the start stops with truncated and a next. read_to
    # names the characters actually delivered (not a wider window), and the
    # whole reply fits the cap, so nothing is cut behind read_to.
    first = run(handle_fetch_document(_Fetch(0)))["result"]
    assert first["truncated"] is True and first["of"] == len(text)
    assert first["read_from"] == 0 and first["read_to"] == len(first["content"])
    assert first["content"] == text[:first["read_to"]]
    assert first["next"] and f"start={first['read_to']}" in first["next"]
    assert len(_json.dumps(first, default=str)) <= 600

    # Step 2, fed by step 1's own read_to: the read begins exactly where the
    # shown text ended -- the two reads join with no gap, so no text is skipped.
    second = run(handle_fetch_document(_Fetch(first["read_to"])))["result"]
    assert second["read_from"] == first["read_to"]
    assert second["content"] == text[first["read_to"]:second["read_to"]]
    assert text[:second["read_to"]] == first["content"] + second["content"]

    # ...and a search kept to that one document returns a passage whose page
    # lies in the later part, not another file's hit.
    monkeypatch.setattr("app.core.rag.retrieval_worker.enabled", lambda: False)
    monkeypatch.setattr(retr, "_doc_name_for_id", lambda d: "report.txt")

    class _Chunk:
        def __init__(self, cid, did, score, txt, pg):
            self.chunk_id, self.doc_id, self.score = cid, did, score
            self.text, self.page, self.layer = txt, pg, "own"

    pool = [
        _Chunk("c-late", "d-long", 0.90, f"alpha beta {marker} gamma delta", page),
        _Chunk("c-other", "d-other", 0.95, f"{marker} in another file", 1),
    ]
    monkeypatch.setattr(retr, "retrieve_with_filter", lambda q, pid, k=5, **_k: (list(pool), 0))

    class _Search:
        name = "search_project_documents"
        project_id = "p"
        args = {"query": marker, "top_k": 5, "document_id": "d-long"}

    rows = run(handle_search_project_documents(_Search()))["result"]["results"]
    assert rows and {r["document_id"] for r in rows} == {"d-long"}
    assert marker in rows[0]["snippet"]
    assert rows[0]["page"] == page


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
    # formula of several outputs that named none. That step keeps every figure; the
    # note teaches the repair the sheet itself names: an id the plan holds, and for
    # the step that reads it, a figure from the answer's list.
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
    bank = dims[0] * dims[1] * dims[2]
    first = next(x for x in s["steps"] if x["id"] == "s1")
    kept = {r["name"]: r["value"] for r in first["results"]}
    assert first["status"] == "done" and kept["loose_volume_m3"] == pytest.approx(bank * factor)
    # second step, fed by the first: told the names, then one taken from that list
    reads = {"id": "s2", "entry": "formula:arithmetic_step", "inputs": {"a": "s1", "b": "g4", "operator": "divide"}}
    s, problems = ws.apply_update(s, {"plan": [reads]})
    assert problems == []
    s = ws.run_step(s, "s2", "c2")
    error = next(x for x in s["steps"] if x["id"] == "s2")["error"]
    listed = error.split("write one of: ", 1)[1].split(", ")
    assert "s1.loose_volume_m3" in listed and "s1.bank_volume_m3" in listed
    s, problems = ws.apply_update(s, {"plan": [{**reads, "inputs": {**reads["inputs"], "a": "s1.loose_volume_m3"}}]})
    assert problems == []
    s = ws.run_step(s, "s2", "c3")
    done = {x["id"]: x for x in s["steps"]}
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
    contents = catalogue.master_table()
    known = {e["id"] for e in catalogue.entries()} | set(packs)
    off = catalogue.switched_off()
    for note in notes:
        # found by name: the id says its subject in words and is in the table of contents every turn carries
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


# -- the table of contents: each item found once, then opened by its id --

@pytest.mark.parametrize("group", ["formulas", "notes"])
def test_an_item_on_a_sheet_is_listed_once_in_the_table_and_its_id_opens_it(group):
    # The finding: a sheet's formula was listed twice (in the index and by id in
    # the sheet contents) and a note once, by id alone, and the note's id did not
    # open it. Now one table lists each item once with what it is for, and the
    # id read from that row is what the lookup takes.
    from app.agents.driver import catalogue, context

    turn = context.system_message(None, None, None)["content"]
    assert "Catalogue index (" not in turn and "Teaching sheets by subject" not in turn
    table = turn[turn.index("Table of contents"):].splitlines()
    on_sheet = in_group = False
    row = None
    for line in table:
        if not line.startswith(" "):
            on_sheet = line.startswith("Sheet ") or (on_sheet and line not in ("Every job", "kernels"))
        elif line.startswith("  ") and not line.startswith("    "):
            in_group = line.strip() == f"{group}:"
        elif on_sheet and in_group:
            row = line.strip()
            break
    assert row, group
    sep = " | " if group == "formulas" else ": "
    item_id = row.split(sep, 1)[0]
    assert sum(1 for line in table if line.startswith(f"    {item_id}{sep}")) == 1
    # the second step is fed by the first: the id read from the row opens the item
    got = catalogue.lookup([item_id])
    assert got["ok"] and got["unknown"] == [], item_id
    entry = got["entries"][0]
    if group == "formulas":
        assert row.endswith(" | " + entry["for"])
    else:
        assert row.split(sep, 1)[1] in " ".join(entry["text"].split())


# -- the table of contents: every item once whatever the packs hold; the row's id opens it --

def _packs_as_shipped(kernel_packs, real):
    return real


def _packs_unreadable(kernel_packs, real):
    def load(*_a, **_k):
        raise kernel_packs.KernelPackError("packs cannot be read in this test")
    return load


def _a_note_without_a_sentence_end(kernel_packs, real):
    import copy

    packs = copy.deepcopy(real())
    note = next(e for p in packs.values() for e in p.get("craft") or [] if e.get("approved") is True)
    note["text"] = "".join(ch for ch in note["text"] if ch not in ".!?")
    return lambda *_a, **_k: copy.deepcopy(packs)


@pytest.mark.parametrize("state", [_packs_as_shipped, _packs_unreadable, _a_note_without_a_sentence_end])
def test_the_table_lists_every_item_once_whatever_the_packs_hold_and_the_row_opens_it(monkeypatch, state):
    # The finding: the table's edge states were never sat. Every index entry,
    # chain and note is listed once; with no pack read, the entries are still
    # listed and no sheet or kernel heading stands over nothing; a note's row is
    # its opening sentence, or the whole note when it has no sentence end. The
    # id read from a row is then what the lookup opens, as the turn carries it.
    import re

    from app.agents.driver import catalogue, kernel_packs

    monkeypatch.setattr(kernel_packs, "load", state(kernel_packs, kernel_packs.load))
    table = catalogue.master_table().splitlines()
    listed = {e["id"]: e for e in catalogue.entries()}
    rows = [line.strip() for line in table if line.startswith("    ")]
    for item_id in listed:
        if listed[item_id]["kind"] != "kernel":
            assert sum(1 for r in rows if r.startswith(f"{item_id} | ")) == 1, item_id
    taught = catalogue.taught_item_entries()
    for item in taught:
        assert sum(1 for r in rows if r.startswith(f"{item['id']}: ")) == 1, item["id"]
    # a heading stands over rows: a group heading over its rows, a kernel over its groups
    for n, line in enumerate(table[:-1]):
        if line.startswith("  ") and not line.startswith("    "):
            assert table[n + 1].startswith("    "), line
        if line.startswith("Sheet "):
            assert not table[n + 1].startswith(" ") and table[n + 2].startswith("  "), line
    if state is _packs_unreadable:
        assert taught == [] and not any(line.startswith("Sheet ") for line in table)
        assert table[:2] == ["Every job", "not in a kernel"]
        row = rows[0]
        item_id, sep = row.split(" | ", 1)[0], " | "
    else:
        chains = [t for t in taught if t["kind"] == "chain"]
        assert chains and any(r.startswith(f"{chains[0]['id']}: ") for r in rows)
        notes = [e for p in kernel_packs.load().values() for e in p.get("craft") or []
                 if e.get("approved") is True]
        if state is _packs_as_shipped:
            notes = [e for e in notes if re.search(r"[.!?] \S", " ".join(e["text"].split()))]
        note = notes[0]
        item_id, sep = note["id"], ": "
        row = next(r for r in rows if r.startswith(f"{item_id}: "))
        flat = " ".join(note["text"].split())
        cut = re.search(r"[.!?](?= )", flat)
        # a note with a sentence end shows its opening sentence only; one with none, whole
        assert row.split(sep, 1)[1] == (flat[:cut.end()] if cut else flat)
        assert (state is _packs_as_shipped) == bool(cut)
    # the second step is fed by the first: the id read from the row opens the item
    got = catalogue.lookup([item_id])
    assert got["ok"] and got["unknown"] == [], item_id
    entry = got["entries"][0]
    if sep == ": ":
        assert entry["text"] == kernel_packs.craft_text(note)
    else:
        assert row.endswith(" | " + entry["for"])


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
    own = {}

    async def own_client(messages, **kw):
        own.update(model=kw.get("model"), image=messages[0]["content"][1]["image_url"]["url"][:22])
        return json.dumps({"items": [{"text": dims[0], "type": "dimension"}]})

    # no setting names a model: the platform's own configured model reads the sheet
    monkeypatch.setattr(llm_client, "complete", own_client)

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
    assert own == {"model": None, "image": "data:image/png;base64,"}
    assert first["vision"]["read"] is True
    assert [(i["text"], i["status"]) for i in first["vision"]["items"]] == [(dims[0], "confirmed")]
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
    # with the setting gone the same read goes to the platform's own model, and reads the same
    monkeypatch.delenv(drawing_vision.SETTING)
    assert drawing_vision.vision_model() == ""
    asked.clear()
    unset = await asyncio.to_thread(
        drawing_vision.read_zone, png, inside, drawing_vision.provider_ask(drawing_vision.vision_model()))
    assert asked == {"model": None, "image": "data:image/png;base64,"} and unset == direct

    # a model that does not take the image: the call fails, and the reply says so, never an empty sheet
    async def blind_client(messages, **kw):
        raise RuntimeError("this model takes no image")

    monkeypatch.setattr(llm_client, "complete", blind_client)
    blind = await asyncio.to_thread(drawing_vision.read_zone, png, inside, drawing_vision.provider_ask())
    assert blind["read"] is False and "did not read the image: RuntimeError" in blind["reason"]
    assert "takes no image" not in blind["reason"]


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


@pytest.mark.parametrize("week, start, rows", [
    ([6, 0, 1, 2, 3], "2027-03-07", [("P1", 6, []), ("P2", 8, ["P1"]), ("P3", 4, ["P2"]), ("P4", 10, ["P1"])]),
    ([0, 1, 2, 3, 4], "2027-05-03", [("K", 3, []), ("L", 7, ["K"]), ("M", 2, ["K"])]),
])
def test_a_dated_bar_ends_on_its_last_worked_day_and_the_cut_moves_it_back(workflow, week, start, rows):
    # The finding: the bar chart and compression printed the early-finish date as
    # projected, the working day AFTER the last one worked, one day late on every bar.
    import re
    from datetime import date, timedelta

    def nth_worked(n):  # the n-th worked date (1 = the start's), counted on the week given
        d, seen = date.fromisoformat(start), 0
        while True:
            if d.weekday() in week:
                seen += 1
                if seen == n:
                    return d
            d += timedelta(days=1)

    from app.lib import pm_computations
    from app.schemas.cpm import Activity, CPMInput, Dependency, WorkCalendar

    # the kernel first: both CPM passes date each activity's last worked day on the week given
    net = CPMInput(activities=[Activity(id=i, name=f"activity {i}", duration=d,
                                        predecessors=[Dependency(predecessor_id=x) for x in p])
                               for i, d, p in rows],
                   project_start=date.fromisoformat(start), calendar=WorkCalendar(work_weekdays=week))
    for cpm in (pm_computations.compute_cpm, pm_computations.run_cpm):
        for r in cpm(net).results:
            assert r.last_worked_day == nth_worked(r.early_finish_day), (cpm.__name__, r)

    acts = [{"id": i, "name": f"activity {i}", "duration": d, "predecessors": p} for i, d, p in rows]
    args = {"activities": acts, "work_weekdays": week, "start_date": start}
    bar = workflow("bar_chart", args)["answer"]
    bars = {m[0]: (int(m[1]), int(m[2]), m[3]) for m in
            re.findall(r"^- (\w+) activity \w+: day (\d+) to day (\d+) \(\S+ to (\S+)\)", bar, re.M)}
    assert set(bars) == {i for i, _, _ in rows}
    for _sd, end_day, finish in bars.values():
        # a bar ending after day N of work ends on the N-th worked date, a day of the week given
        assert finish == nth_worked(end_day).isoformat(), bar
        assert date.fromisoformat(finish).weekday() in week
    # the second step is fed by the first: a day off the bar that ends last moves its finish
    # back to the worked day before the one the chart printed
    last = max(bars, key=lambda i: bars[i][1])
    out = workflow("compress_schedule", {**args, "reductions": {last: 1}})["answer"]
    after = re.search(rf"^- {last}: \d+ days, total float \d+, finishes (\S+)$", out, re.M).group(1)
    assert after == nth_worked(bars[last][1] - 1).isoformat(), out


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
    from app.lib.formula_registry import written_in_full
    rows = [{"id": i, "name": n, "duration": d, "predecessors": pr, "resources": r}
            for i, n, d, pr, r in acts]
    base = {"activities": rows, "work_weekdays": [0, 1, 2, 3, 4], "start_date": "2027-02-01"}
    first = str(workflow("resource_histogram", base))
    man_days = float(re.search(r"([\d,.]+) man-days overall", first).group(1).replace(",", ""))
    assert man_days == sum(d * sum(r.values()) for _i, _n, d, _p, r in acts), first
    assert "man-hours overall" not in first and "need the project's working hours per day" in first, first
    # the second step is fed by the first: its man-days, on the working day now given, are the man-hours
    second = str(workflow("resource_histogram", {**base, "hours_per_day": day_hours}))
    assert f"{written_in_full(man_days * day_hours)} man-hours overall" in second, second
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


# -- door (earlier chats): what was said before leads to the document and the calculator --

@pytest.mark.parametrize("about, document, length, width, depth, said_on", [
    ("abutment trench", "Abutment Excavation Specification.pdf", 42.5, 3, 2, "trench length"),
    ("headwall footing", "Headwall General Notes.pdf", 17.25, 4, 1.5, "footing length"),
])
def test_an_earlier_chat_is_searched_read_and_its_document_opened_before_the_figure_is_worked_out(
        monkeypatch, about, document, length, width, depth, said_on):
    """Search, read, open the document the chat names, calculate: each step is
    fed by the one before, and the figure belongs to the document and the
    calculator, never to the chat."""
    import json
    import uuid

    from app.agents import provenance_trail as pt
    from app.agents.base import earlier_chats as chat_tools
    from app.agents.core.tool_registry import ToolCall
    from app.agents.driver import llm, loop
    from app.agents.runtime import Agent
    from app.core import agent_memory, earlier_chats, users
    from app.core import projects as store
    from app.core.privileges import set_caller_user
    from app.lib import construction_formulas as cf
    from tests._fixture_values import PASSWORD
    from tests.lane5_core_support import install_driver_stream

    monkeypatch.setenv(earlier_chats.FEATURE.switch, "true")
    install_driver_stream(monkeypatch)
    owner = users.create_user(f"seat-{uuid.uuid4().hex[:10]}@example.com", PASSWORD)["id"]
    pid = store.create_project(f"Seat {uuid.uuid4().hex[:6]}", user_id=owner)["id"]
    doc = store.add_document(pid, document)["id"]
    old = f"ws-{pid}-1"
    agent_memory.get_or_create_conversation(old, "project-assistant", pid, owner_id=owner)
    agent_memory.append_message(old, "user", f"How long is the {about}?")
    agent_memory.append_message(old, "assistant", f"The {about} is {length} m long.", [
        {"figure": f"{length} m", "source": pt.SOURCE_PROJECT, "doc_id": doc, "doc_name": document, "page": 2}])

    results = []

    def call(name, args, cid):
        return {"content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}

    volume = length * width * depth

    async def scripted(agent, messages, offered, model="", timeout=120.0):
        # The model's next move is read off the last result, as a model would.
        step = len(results)
        if step == 0:
            message = call("search_earlier_chats", {"query": about}, "c1")
        elif step == 1:
            message = call("read_earlier_chat", {"chat": results[0]["result"]["chats"][0]["id"]}, "c2")
        elif step == 2:
            named = results[1]["result"]["messages"][1]["documents"][0]
            assert named == {"id": doc, "name": document, "state": "in the project"}
            message = call("search_project_documents", {"query": named["name"]}, "c3")
        elif step == 3:
            message = call("construction_calc", {"calculation": "excavation_volume", "length_m": length,
                                                 "width_m": width, "depth_m": depth}, "c4")
        else:
            message = {"content": f"The {said_on} is {length} m ({document}). The volume is {volume:g} m3."}
        return {"status": "success", "message": message}

    monkeypatch.setattr(llm, "call", scripted)
    agent = Agent(name="seat-probe", description="probe", system_prompt="", allowed_blocks=[])
    set_caller_user(owner)

    async def run_tool(tool_call, api_key=None, project_id=None, conversation_id=None, **_kw):
        name, args = tool_call["function"]["name"], json.loads(tool_call["function"]["arguments"])
        if name in ("search_earlier_chats", "read_earlier_chat"):
            handler = getattr(chat_tools, f"handle_{name}")
            out = await handler(ToolCall(agent=agent, name=name, args=args, project_id=project_id,
                                         conversation_id=conversation_id))
        elif name == "search_project_documents":
            out = {"name": name, "ok": True, "result": {"results": [
                {"document_id": doc, "filename": document, "page": 2, "layer": "own",
                 "snippet": f"The {said_on} shall be {length} m."}]}}
        else:
            inputs = {k: v for k, v in args.items() if k != "calculation"}
            out = {"name": name, "ok": True, "result": cf.run_calculation(args["calculation"], inputs)}
        results.append(out)
        return out

    monkeypatch.setattr(agent, "_run_tool_call", run_tool)

    async def go():
        return [e async for e in loop.stream(
            agent, user_message=f"Dig {width} m wide and {depth} m deep over the length we found for the {about}.",
            project_id=pid, user_id=owner, conversation_id=f"ws-{pid}-2")]

    try:
        end = asyncio.run(go())[-1]
    finally:
        set_caller_user(None)
    assert len(results) == 4 and all(r["ok"] for r in results), results
    by_figure = {e["figure"]: e for e in end["provenance"]}
    read_again, worked = by_figure[f"{length} m"], by_figure[f"{volume:g} m3"]
    assert (read_again["source"], read_again["doc_id"]) == (pt.SOURCE_PROJECT, doc)
    assert worked["source"] == pt.SOURCE_CALCULATOR
    inputs = {i["name"]: i for i in worked["inputs"]}
    assert inputs["length_m"]["source"].startswith(f"document:{doc}")
    # Nothing in the trail rests on the chat, though the chat was read this turn.
    assert "said_in" not in json.dumps(end["provenance"], default=str)


# -- door (Scheduler): asked for in the chat, started by the press, answered on its own --

@pytest.mark.parametrize("question, words", [("List the late submittals.", "Late: S-104."),
                                             ("Which RFIs are open?", "Open: RFI-7 and RFI-9.")])
def test_a_question_set_in_the_chat_runs_after_the_press_and_answers_in_its_own_chat(monkeypatch, question, words):
    """The card, the press, the time, the run, the stored answer: each is made
    by the one before, and nothing runs without the press."""
    import asyncio
    import json
    import uuid
    from datetime import datetime, timedelta, timezone

    from fastapi.testclient import TestClient

    from app.agents.core import tool_registry
    from app.agents.driver import llm
    from app.core import agent_memory, confirm, timed_runner, users
    from app.core import projects as store
    from app.core.privileges import set_caller_user
    from app.main import app
    from tests._fixture_values import PASSWORD
    from tests.lane5_core_support import install_driver_stream
    from tests.timed_support import nothing_is_left, run_what_is_due

    monkeypatch.setenv("SCHEDULER_ENABLED", "true")
    monkeypatch.setattr(timed_runner, "start", lambda: None)  # the one runner here is this test's, at its own time
    monkeypatch.setenv("DRIVER_MODE", "request")
    install_driver_stream(monkeypatch)
    asked = []

    async def scripted(_agent, messages, _offered, model="", timeout=120.0):
        asked.append(messages[-1]["content"])
        return {"status": "success", "message": {"content": words}}
    monkeypatch.setattr(llm, "call", scripted)
    email = f"seat-{uuid.uuid4().hex[:10]}@example.com"
    owner = users.create_user(email, PASSWORD, email_verified=True)["id"]
    pid = store.create_project(f"Seat {uuid.uuid4().hex[:6]}", user_id=owner)["id"]
    first = (datetime.now(timezone.utc) + timedelta(days=2)).replace(second=0, microsecond=0)

    def items():
        return client.get("/v1/timed-actions", headers=head).json()["items"]

    async def chain():
        set_caller_user(owner)
        call = tool_registry.ToolCall(agent=None, name="set_timed_action", project_id=pid, conversation_id=f"ws-{pid}-1",
                                      user_message=question, args={
                                          "title": "Weekly", "question": question, "time_zone": "UTC",
                                          "first_local": f"{first:%Y-%m-%dT%H:%M}", "repeat_rule": "FREQ=WEEKLY"})
        put_up = await tool_registry.get("set_timed_action").handler(call)
        set_caller_user(None)
        assert put_up["ok"], put_up
        await run_what_is_due(first)
        assert items() == [] and asked == []
        (card,) = confirm.listing(owner, f"ws-{pid}-1")
        assert card["id"] == put_up["confirm"] and ["Question", question] in card["card"]["rows"]
        await confirm.confirm(card["id"], card["version"], {"user_id": owner, "role": "user"})
        await run_what_is_due(first)

    with TestClient(app) as client:  # the server as it starts: its catalogue and tables are up
        token = client.post("/v1/users/login", json={"email": email, "password": PASSWORD}).json()["token"]
        head = {"Authorization": f"Bearer {token}"}
        nothing_is_left()  # at this test's time every item of an earlier test is due
        asyncio.run(chain())
        (item,) = items()
        (run,) = client.get(f"/v1/timed-actions/{item['id']}/runs", headers=head).json()["runs"]
    assert (run["state"], run["reason"], len(asked)) == ("done", None, 1) and question in asked[0]
    kept = agent_memory.get_messages(run["conversation_id"])
    assert [(m["role"], m["content"]) for m in kept] == [("user", question), ("assistant", words)]
    assert item["next_run_at"] == f"{first + timedelta(days=7):%Y-%m-%dT%H:%M:%SZ}"
