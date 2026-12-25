"""A workflow uses what the caller gives it, and says so when it built nothing.

Found from the model's seat on the product loop: the manpower histogram
ignored activities passed to it and generated a WBS instead; the cash flow
dropped a duration and a start date that arrived beside the contract value;
a workflow that ran and built nothing was returned to the model as done; and
two cards did not name an input their workflow takes.
"""
from __future__ import annotations

import asyncio

import pytest

from app.agents.driver import routes
from app.core.plan_executor import PlanExecutor
from app.core.predefined_reasoning import build_histogram_plan, deliver_histogram
from app.schemas.project_session import ProjectSession

WEEK = [6, 0, 1, 2, 3]


def _histogram(params, message="how many workers a week?"):
    session = ProjectSession.new("t-given", user_id="t")
    plan = build_histogram_plan({"params": params, "message": message, "project_id": None})
    run = asyncio.run(PlanExecutor().run(plan, session))
    return plan, run, session


@pytest.mark.parametrize("rows,trade_totals", [
    ([{"id": "A", "name": "Dig", "duration": 10, "resources": {"excavation": 12}},
      {"id": "B", "name": "Blind", "duration_days": 5, "predecessors": ["A"],
       "resources": [{"trade": "concrete", "count": 8}]}],
     {"excavation", "concrete"}),
    ([{"id": "1", "name": "Fix steel", "duration": 4, "resources": {"steel fixing": 14, "carpentry": 10}}],
     {"steel fixing", "carpentry"}),
])
def test_given_activities_are_phased_as_given_and_no_wbs_is_generated(rows, trade_totals):
    plan, run, session = _histogram({"activities": rows, "work_weekdays": WEEK, "start_date": "2025-07-01"})
    assert [s.type for s in plan.steps] == ["resource_histogram"]
    assert run.status == "success"
    hist = session.data["manpower"]
    assert set(hist["by_trade_totals"]) == trade_totals
    assert "wbs" not in session.data
    text = deliver_histogram(session, False)
    assert "given in the request" in text and "norms-derived" not in text


@pytest.mark.parametrize("row,named", [
    ({"id": "A", "duration": "17 days", "resources": {"excavation": 12}}, "activity A: duration"),
    ({"id": "B7", "duration": 5, "resources": ["excavation crew"]}, "activity B7: resources"),
    ({"name": "no id", "duration": 5}, "activity 1 has no id"),
])
def test_a_given_row_that_cannot_be_read_is_refused_by_name_not_replaced(row, named):
    _plan, run, session = _histogram({"activities": [row], "work_weekdays": WEEK})
    assert run.status == "error"
    assert named in " ".join(r.error or "" for r in run.step_results)
    assert not session.data.get("manpower")


@pytest.mark.parametrize("brief,message", [
    ("Earthworks and a culvert, 300 m.", "what is coming up in the next three weeks?"),
    ("A two-storey depot.", "look ahead please"),
])
def test_without_activities_the_brief_the_caller_wrote_is_what_is_built(brief, message):
    plan = build_histogram_plan({"params": {"brief": brief}, "message": message})
    assert [s.type for s in plan.steps] == ["build_wbs", "resource_histogram"]
    assert plan.steps[0].args["brief"] == brief
    assert plan.steps[0].args["user_message"] == brief


@pytest.mark.parametrize("out,ok", [
    ({"handled": True, "status": "success", "built": False, "answer": "could not", "unbuilt_reasons": ["x: y"]}, False),
    ({"handled": True, "status": "partial", "built": False, "answer": "could not", "unbuilt_reasons": []}, False),
    ({"handled": True, "status": "success", "built": True, "answer": "done", "exports": []}, True),
    ({"handled": True, "answer": "done", "exports": []}, True),
])
def test_a_workflow_that_built_nothing_is_not_returned_as_done(monkeypatch, out, ok):
    from app.core import predefined_reasoning, projects
    from app.routers import chat

    monkeypatch.setattr(routes, "catalogue", lambda: ["resource_histogram"])
    monkeypatch.setattr(projects, "get_project_accessible", lambda pid, uid: {"id": pid, "name": "P"})
    monkeypatch.setattr(chat, "_resolve_predefined_file_params", lambda action, pid, params, msg: (params, None))

    async def fake(action, ctx, session):
        return out

    monkeypatch.setattr(predefined_reasoning, "run_workflow", fake)
    got = asyncio.run(routes.run({"workflow": "resource_histogram"}, "x", "p1", "u1", None))
    assert got["ok"] is ok
    if not ok:
        assert got["missing"] == "could not" and "activities" in got["inputs"]
        assert ("why" in got) == bool(out["unbuilt_reasons"])


@pytest.mark.parametrize("workflow,key", [("look_ahead", "activities"), ("resource_histogram", "activities"),
                                          ("resource_histogram", "boq_items")])
def test_the_card_names_the_input_the_workflow_takes(workflow, key):
    assert key in routes.card_inputs(workflow)


@pytest.mark.parametrize("given,months,start", [
    ({"contract_value": 24_000_000, "monthly_values": [2_000_000] * 12, "project_start_date": "2025-01-01"},
     12, "2025-01-01"),
    ({"contract_value": 9_500_000, "cumulative_progress_percent": [10, 60, 100], "project_start_date": "2024-03-15"},
     3, "2024-03-15"),
])
@pytest.mark.parametrize("where", ["data", "params"])
def test_cash_flow_uses_the_months_and_start_it_is_given_wherever_they_arrive(given, months, start, where):
    from app.containers.construction import ConstructionContainer

    args = (given, {}) if where == "data" else ({}, given)
    result = asyncio.run(ConstructionContainer().cash_flow_forecast(*args))
    assert result["status"] == "success"
    assert result["project_parameters"]["months"] == months
    assert result["s_curve_data"][-1]["cumulative_value"] == given["contract_value"]
    assert result["project_parameters"]["start_date"] == start
    assert len(result["s_curve_data"]) == months


@pytest.mark.parametrize("rows, wanted", [
    ([{"id": "A", "name": "Dig", "duration": 10, "resources": {"excavation": 12}},
      {"id": "B", "duration_days": 5, "predecessors": ["A"], "wbs": "1.2",
       "resources": [{"trade": " concrete ", "count": 8}]}],
     [("A", "Dig", 10, "", [], [("excavation", 12.0)]),
      ("B", "", 5, "1.2", ["A"], [("concrete", 8.0)])]),
    ([{"id": " C1 ", "name": "Pour", "duration": 3}],
     [("C1", "Pour", 3, "", [], [])]),
])
def test_given_rows_become_cpm_input_as_given(rows, wanted):
    from app.core.plan_executor import _given_cpm_input

    got = _given_cpm_input(rows)
    assert [(a.id, a.name, a.duration, a.wbs_code,
             [d.predecessor_id for d in a.predecessors],
             [(r.trade, r.count) for r in a.resources]) for a in got.activities] == wanted


@pytest.mark.parametrize("rows, said", [
    ([], "activities must be a list of rows"),
    ([{"name": "x", "duration": 1}], "activity 1 has no id"),
    ([{"id": "A", "duration": 2.5}], "activity A: duration must be a whole number"),
    ([{"id": "A", "duration": 1, "resources": {"": 2}}], "activity A: resources must give each trade"),
    ([{"id": "A", "duration": 1, "predecessors": "B"}], "activity A: predecessors must be a list"),
    ([{"id": "A", "duration": 1, "predecessors": [{"predecessor_id": "B", "type": "XX"}]}],
     "activities could not be read"),
])
def test_a_given_row_that_cannot_be_read_is_refused_by_id_and_field(rows, said):
    from app.core.plan_executor import PlanExecutionError, _given_cpm_input

    with pytest.raises(PlanExecutionError) as err:
        _given_cpm_input(rows)
    assert said in str(err.value)


@pytest.mark.parametrize("built, wanted, element", [
    ([{"type": "width", "value": 312, "unit": "mm"}, {"type": "height", "value": 600, "unit": "mm"}],
     [{"type": "height", "value": 600, "unit": "mm"}, {"type": "width", "value": 300, "unit": "mm"}],
     "width"),
    ([{"type": "cover", "value": 40, "unit": "mm"}, {"type": "depth", "value": 520, "unit": "mm"}],
     [{"type": "depth", "value": 500, "unit": "mm"}, {"type": "cover", "value": 40, "unit": "mm"}],
     "depth"),
])
def test_labelled_measurements_pair_by_type_not_by_position(built, wanted, element):
    """app.containers.construction.documents: _compare_measurement_sets pairs a
    labelled figure with the design figure of the same type."""
    from app.containers.construction import ConstructionContainer

    compared = []
    out = ConstructionContainer()._compare_measurement_sets(built, wanted, 10, compared)
    assert len(compared) == 2
    assert [d["element"] for d in out] == [element]


@pytest.mark.parametrize("built, design, tolerance, share", [
    ([1450, 1512, 900, 2000], [1450, 1500, 900, 2000], 10, 75.0),
    ([300, 300, 315], [300, 300, 300], 5, 66.7),
])
def test_as_built_conformance_is_the_share_compared_within_tolerance(built, design, tolerance, share):
    """app.containers.construction.documents: as_built_deviation_report gives
    the share of the compared figures within tolerance, over the number
    compared; with nothing compared it gives neither figure."""
    from app.containers.construction import ConstructionContainer

    box = ConstructionContainer()
    out = asyncio.new_event_loop().run_until_complete(box.as_built_deviation_report(
        {"measurements": built, "design_measurements": design, "tolerance_mm": tolerance}, {}))
    summary = out["deviation_summary"]
    assert summary["measurements_compared"] == len(built)
    assert summary["conformance_percent"] == share
    # the second step is fed by the first: with the figures it compared taken
    # away there is nothing to take a share of, and no share is made up
    bare = asyncio.new_event_loop().run_until_complete(box.as_built_deviation_report(
        {"tolerance_mm": tolerance, "text": f"{summary['measurements_compared']} points were surveyed"}, {}))
    assert "conformance_percent" not in bare.get("deviation_summary", {})
    assert "measurements_compared" not in bare.get("deviation_summary", {})


@pytest.mark.parametrize("action", ["job_requisition", "rfp_draft"])
@pytest.mark.parametrize("scope, where", [
    ("Supply and install chilled water pipework to the plant room", "params"),
    ("Blockwork partitions to levels two and three", "data"),
])
def test_a_given_scope_is_the_scope_of_the_draft(action, scope, where):
    """app.containers.construction.documents: job_requisition and rfp_draft
    read the scope the caller gives, from either channel, over the message."""
    from app.containers.construction import ConstructionContainer

    box = ConstructionContainer()
    data = {"text": "draft it for the works described"}
    params = {}
    (params if where == "params" else data)["scope"] = scope
    out = asyncio.new_event_loop().run_until_complete(getattr(box, action)(data, params))
    assert out["status"] == "success"
    assert scope in str(out)
    assert "draft it for the works described" not in str(out.get("scope", ""))
