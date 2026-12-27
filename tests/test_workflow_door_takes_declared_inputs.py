"""What a tool declares is what its same-named workflow takes: the model is
told every declared input on the run_workflow card, and run_workflow delivers
every param the call carries to the door. The rows door is reached through
the public chat path (a scripted model calling run_workflow), not only through
the tool's handler. Every row, figure and label here is invented."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.lane5_core_support import (
    agent, call, install_driver_stream, no_retrieval, run_driver, scripted,
)


def fig(value, label="read in the invented scope note"):
    return {"value": value, "basis": {"label": label}}


def row(rid, days, preds=(), basis=True, crew=None):
    out = {"id": rid, "name": f"work {rid}",
           "duration_days": fig(days) if basis else {"value": days},
           "predecessors": [{"id": p} for p in preds]}
    if crew is not None:
        out["crew"] = fig(crew)
    return out


# --- the card: card inputs plus every declared Param, by one rule ----------

def _same_named_pairs():
    from app.agents.core import tool_registry
    from app.agents.driver import routes

    return [w for w in routes.catalogue()
            if tool_registry.get(w) is not None and tool_registry.get(w).params]


def test_every_same_named_pair_lists_every_declared_input_on_its_card():
    from app.agents.core import tool_registry
    from app.agents.driver import catalogue, routes

    pairs = _same_named_pairs()
    assert len(pairs) >= 2
    for w in pairs:
        # The card the model reads is the workflow's entry, as the lookup opens it.
        entry = catalogue.lookup([f"{catalogue.WORKFLOW}:{w}"])["entries"][0]
        told = [i["name"] for i in entry["inputs"]]
        for key in tool_registry.get(w).params:
            assert key in told, (w, key)
            assert key in routes.card_inputs(w)


@pytest.mark.parametrize("declared,card,expected", [
    ({"qx_rows": "rows label", "qx_mode": "mode label"}, {"qx_start": "Start"},
     {"qx_start": "Start", "qx_rows": "rows label", "qx_mode": "mode label"}),
    # The card's own label wins for a key both carry.
    ({"qx_start": "param label"}, {"qx_start": "Card label", "qx_cur": "Currency"},
     {"qx_start": "Card label", "qx_cur": "Currency"}),
])
def test_card_inputs_are_the_card_then_the_declared_params(monkeypatch, declared, card, expected):
    from app.agents.core import tool_registry
    from app.agents.driver import routes

    spec = SimpleNamespace(params={k: SimpleNamespace(label=v) for k, v in declared.items()})
    monkeypatch.setattr(tool_registry, "get", lambda n: spec if n == "qx_flow" else None)
    monkeypatch.setattr(routes, "cards", lambda: {"qx_flow": {"inputs": card}})
    assert routes.card_inputs("qx_flow") == expected


@pytest.mark.parametrize("card", [{"qx_a": "A"}, {"qx_b": "B", "qx_c": "C"}])
def test_a_workflow_with_no_same_named_tool_lists_only_its_card(monkeypatch, card):
    from app.agents.core import tool_registry
    from app.agents.driver import routes

    monkeypatch.setattr(tool_registry, "get", lambda n: None)
    monkeypatch.setattr(routes, "cards", lambda: {"qx_flow": {"inputs": card}})
    assert routes.card_inputs("qx_flow") == card


@pytest.mark.parametrize("name", ["qx_flow", "qy_other"])
def test_a_workflow_with_no_card_gets_its_summary_line_and_no_inputs(monkeypatch, name):
    from app.agents.driver import routes

    monkeypatch.setattr(routes, "cards", lambda: {})
    monkeypatch.setattr(routes, "_summary", lambda n: f"Summary of {n}")
    line = routes._entry(name)
    assert line == f"- {name}: Summary of {name}."
    assert "Inputs:" not in line


@pytest.mark.parametrize("name", ["qx_not_a_workflow", ""])
def test_run_refuses_a_workflow_name_not_in_the_catalogue(name):
    from app.agents.driver import routes

    out = asyncio.run(routes.run({"workflow": name}, "qx", None, None, "ws-p9-1"))
    assert out == {"ok": False, "error": f"No workflow named {name!r}."}


# --- delivery: the plan forwards every param; the step forwards every arg ---

@pytest.mark.parametrize("params", [
    {"rows": [row("a", 2)], "start_date": "2027-03-01"},
    {"changes": [{"rows": ["b"], "figure": "crew", "value": 4}], "mode": "add"},
])
def test_the_schedule_plan_forwards_every_param_to_its_door(params):
    from app.core.predefined_reasoning import build_schedule_plan

    plan = build_schedule_plan({"message": "qx", "params": params, "conversation_id": "ws-p9-1"})
    step = next(s for s in plan.steps if s.type == "build_wbs")
    for key, value in params.items():
        assert step.args[key] == value
    assert step.args["conversation_id"] == "ws-p9-1"
    # What the plan works out itself still wins over a same-named param.
    assert step.args["user_message"] == "qx"


@pytest.mark.parametrize("doc_ids", [["d1"], ["d1", "d2"]])
def test_the_schedule_plan_extracts_attached_documents_first(doc_ids):
    from app.core.predefined_reasoning import build_schedule_plan

    plan = build_schedule_plan({"message": "qx", "params": {}, "document_ids": doc_ids})
    assert plan.steps[0].type == "extract_document"
    assert plan.steps[0].args == {"document_ids": doc_ids}


def test_the_schedule_plan_with_no_documents_has_no_extract_step():
    from app.core.predefined_reasoning import build_schedule_plan

    plan = build_schedule_plan({"message": "qx", "params": {}})
    assert all(s.type != "extract_document" for s in plan.steps)


@pytest.mark.parametrize("unit,msg,expected", [
    ("month", "weekly please", "month"),
    ("week", "by month please", "week"),
    (None, "by month please", None),  # a word in the message sets no period
])
def test_the_histogram_plan_takes_the_declared_period(unit, msg, expected):
    from app.core.predefined_reasoning import build_histogram_plan

    plan = build_histogram_plan({"message": msg, "params": {"period_unit": unit} if unit else {}})
    assert next(s for s in plan.steps if s.type == "resource_histogram").args["period_unit"] == expected


@pytest.mark.parametrize("extra", [{"rows": [row("a", 3)]}, {"mode": "new", "qx_other": 7}])
def test_the_build_step_hands_every_arg_to_the_container(monkeypatch, extra):
    from app.containers import construction
    from app.core.plan_executor import PlanExecutor
    from app.schemas.project_session import ProjectSession

    seen = {}

    async def fake(self, _data, params):
        seen.update(params)
        return {"status": "success", "activities": [], "summary": {}}

    monkeypatch.setattr(construction.ConstructionContainer, "generate_wbs", fake)
    step = SimpleNamespace(args={"brief": "b", **extra}, output_key=None)
    asyncio.run(PlanExecutor()._step_build_wbs(step, ProjectSession.new("qx-session", user_id="u")))
    for key, value in extra.items():
        assert seen[key] == value


# --- the bridge: a stated zero crew is zero, never the guess ----------------

@pytest.mark.parametrize("act,heads", [
    ({"manpower": 0, "resources": ["a", "b"]}, 0),
    ({"manpower": 3}, 3),
    ({"resources": ["a", "b"]}, 8),   # nothing stated: the trade guess stays
    ({"manpower": True, "resources": ["a"]}, 4),  # a bool is not a head count
])
def test_bridge_heads(act, heads):
    from app.lib.schedule_bridge import _manpower

    assert _manpower(act, 4) == heads


# --- the rows door states its own figures in the readers' keys --------------

@pytest.mark.parametrize("crew,heads", [(3, 3), (None, 0)])
def test_a_built_row_states_its_heads(crew, heads):
    from app.lib.schedule_rows import build_from_rows

    built = build_from_rows([row("a", 4, crew=crew)])["activities"][0]
    assert built["manpower"] == heads


@pytest.mark.parametrize("rows,critical", [
    ([row("a", 2), row("b", 3, preds=["a"])], 2),
    ([row("a", 2), row("b", 9)], 1),
])
def test_the_rows_summary_counts_the_critical_rows(rows, critical):
    from app.lib.schedule_rows import build_from_rows, run_network

    assert run_network(build_from_rows(rows)["activities"])["critical_count"] == critical


# --- the public path: a scripted model calls run_workflow -------------------

def _turn(monkeypatch, conv, params):
    from app.agents.driver import llm

    seen: list = []
    monkeypatch.setattr(llm, "call", scripted([
        {"content": "", "tool_calls": [call("run_workflow",
                                            {"workflow": "generate_wbs", "params": params}, "c1")]},
    ] + [{"content": "Done."}] * 4, seen))  # the loop may take more rounds after a refusal
    run_driver(agent(), user_message="a level 2 programme from my rows", conversation_id=conv)
    # The result the model read, in the first round that carries it.
    tool_msgs = [m for r in seen for m in r["messages"]
                 if m.get("role") == "tool" and m.get("name") == "run_workflow"]
    return json.loads(tool_msgs[0]["content"])


@pytest.mark.parametrize("rows,days,built", [
    ([row("a", 10), row("b", 15, preds=["a"])], 25, 2),
    ([row("a", 4), row("b", 6, preds=["a"]), row("c", 1, preds=["b"])], 11, 3),
])
def test_rows_reach_the_door_through_run_workflow(monkeypatch, tmp_path, rows, days, built):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    install_driver_stream(monkeypatch)
    no_retrieval(monkeypatch)
    out = _turn(monkeypatch, "ws-p7-1700000000001", {"rows": rows, "start_date": "2027-01-04"})
    assert out["ok"] is True, out
    assert f"Schedule built: {built} activities over {days} working days" in out["answer"]


@pytest.mark.parametrize("rows,refused", [
    ([row("q", 3, basis=False)], ["q"]),
    ([row("q", 3, basis=False), row("r", 2, basis=False)], ["q", "r"]),
])
def test_a_row_without_a_basis_is_refused_by_id_through_run_workflow(monkeypatch, tmp_path, rows, refused):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    install_driver_stream(monkeypatch)
    no_retrieval(monkeypatch)
    out = _turn(monkeypatch, "ws-p7-1700000000002", {"rows": rows})
    assert out["ok"] is False
    why = " ".join(out["why"])
    for rid in refused:
        assert f"{rid}: duration days has no basis" in why
    assert "built rows are staged" not in why


@pytest.mark.parametrize("new,finish_days", [(20, 30), (5, 15)])
def test_a_later_turn_changes_one_figure_and_says_old_and_new(monkeypatch, tmp_path, new, finish_days):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    install_driver_stream(monkeypatch)
    no_retrieval(monkeypatch)
    conv = "ws-p7-1700000000003"
    _turn(monkeypatch, conv, {"rows": [row("a", 10), row("b", 15, preds=["a"])], "start_date": "2027-01-04"})
    out = _turn(monkeypatch, conv, {"changes": [{"rows": ["b"], "figure": "duration_days", "value": new}]})
    assert out["ok"] is True, out
    assert f"Changed duration days on row b: 15 to {new}." in out["answer"]
    assert f"Total duration days: 25 before, {finish_days} now." in out["answer"]


@pytest.mark.parametrize("bad", [-3, -0.5])
def test_a_later_turn_change_the_row_cannot_take_is_refused_once_and_the_row_kept(monkeypatch, tmp_path, bad):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    install_driver_stream(monkeypatch)
    no_retrieval(monkeypatch)
    conv = "ws-p7-1700000000004"
    _turn(monkeypatch, conv, {"rows": [row("a", 10), row("b", 15, preds=["a"])], "start_date": "2027-01-04"})
    out = _turn(monkeypatch, conv, {"changes": [{"rows": ["b"], "figure": "duration_days", "value": bad}]})
    assert out["ok"] is True, out
    answer = out["answer"]
    assert "Changed" not in answer
    assert answer.count("row b") == 1
    assert f"Not changed: row b (duration days to {bad}) was refused: duration days is not a positive number" \
        in answer
    # the row is kept as staged: two activities, the same 25 days
    assert "Schedule built: 2 activities over 25 working days" in answer
    assert "rows were not built" not in answer


@pytest.mark.parametrize("project_id,offered", [(None, False), ("p-offer", True)])
@pytest.mark.parametrize("days", [4, 9])
def test_the_download_line_is_said_only_when_an_export_is_offered(monkeypatch, tmp_path, project_id, offered, days):
    import asyncio
    from app.core.predefined_reasoning import run_workflow

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    no_retrieval(monkeypatch)
    context = {"message": "qx", "project_id": project_id, "deliverable": True, "document_ids": [],
               "conversation_id": f"ws-{project_id or 'none'}-170000000000{days}",
               "params": {"rows": [row("a", days)], "start_date": "2027-01-04"}}
    session = SimpleNamespace(data={})
    out = asyncio.run(run_workflow("generate_wbs", context, session))
    assert f"Schedule built: 1 activities over {days} working days" in out["answer"]
    assert ("ready to download" in out["answer"]) is offered
    assert bool(out["exports"]) is offered


@pytest.mark.parametrize("action", ["qx_no_such_workflow", "qy_unknown_action"])
def test_an_action_with_no_plan_builder_is_not_handled(monkeypatch, tmp_path, action):
    from app.core import predefined_reasoning as pr

    async def no_container(_action, _context):
        return None

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(pr, "_run_container_action", no_container)
    out = asyncio.run(pr.run_workflow(action, {"message": "qx", "deliverable": True}, SimpleNamespace(data={})))
    assert out == {"handled": False}


# --- the planning tool's rows branch: a refused call is passed whole --------

@pytest.mark.parametrize("bad", ["qx rows", {"id": "a"}])
def test_the_tool_passes_a_malformed_call_refusal_whole(monkeypatch, tmp_path, bad):
    from app.agents.core.tool_registry import ToolCall
    from app.agents.hats.planning import tools

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = tools._generate_from_rows(ToolCall(agent=None, name="generate_wbs", args={"rows": bad},
                                             conversation_id="ws-p9-1700000000002"))
    assert out["ok"] is False
    assert "activities_sample" not in out["result"]
    assert out["result"]["status"] == "error" and out["result"]["error"]


@pytest.mark.parametrize("rows,refused", [
    ([row("q", 3, basis=False)], ["q"]),
    ([row("q", 3, basis=False), row("r", 2, basis=False)], ["q", "r"]),
])
def test_the_tool_names_unbased_rows_and_builds_nothing(monkeypatch, tmp_path, rows, refused):
    from app.agents.core.tool_registry import ToolCall
    from app.agents.hats.planning import tools

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = tools._generate_from_rows(ToolCall(agent=None, name="generate_wbs", args={"rows": rows},
                                             conversation_id="ws-p9-1700000000004"))
    assert out["ok"] is False
    assert out["result"]["activities_sample"] == []
    for rid in refused:
        assert rid in json.dumps(out["result"]["refused"])


@pytest.mark.parametrize("rows,built", [
    ([row("a", 2)], 1),
    ([row("a", 2), row("b", 3, preds=["a"])], 2),
])
def test_the_tool_answers_a_built_rows_schedule_with_a_sample(monkeypatch, tmp_path, rows, built):
    from app.agents.core.tool_registry import ToolCall
    from app.agents.hats.planning import tools

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = tools._generate_from_rows(ToolCall(agent=None, name="qx_tool", args={"rows": rows},
                                             conversation_id="ws-p9-1700000000003"))
    assert out["ok"] is True and out["name"] == "generate_wbs"
    assert len(out["result"]["activities_sample"]) == built


# --- the container's generate_wbs and deliver_schedule, called directly -----

def _container():
    from app.containers.construction import ConstructionContainer
    from app.containers.construction import schedule  # noqa: F401  (the mixin whose generate_wbs is under test)

    return ConstructionContainer()


@pytest.mark.parametrize("rows,built", [
    ([row("a", 2)], 1),
    ([row("a", 2), row("b", 3, preds=["a"])], 2),
])
def test_container_generate_wbs_with_rows_is_the_rows_door(monkeypatch, tmp_path, rows, built):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = asyncio.run(_container().generate_wbs({}, {"rows": rows, "conversation_id": "ws-p9-1700000000007"}))
    assert out["status"] == "success" and out["rows_built"] == built


@pytest.mark.parametrize("brief", ["", "   "])
def test_container_generate_wbs_without_rows_is_not_the_rows_door(monkeypatch, tmp_path, brief):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    out = asyncio.run(_container().generate_wbs({"brief": brief}, {}))
    assert "rows_built" not in out


@pytest.mark.parametrize("acts,days", [(2, 25), (7, 40)])
def test_deliver_schedule_says_what_was_built(acts, days):
    from app.core.predefined_reasoning import deliver_schedule

    session = SimpleNamespace(data={"schedule_summary": {"activities": acts, "duration_days": days,
                                                         "critical_count": 1}})
    text = deliver_schedule(session, deliverable=False, message="qx")
    assert f"Schedule built: {acts} activities over {days} working days" in text


@pytest.mark.parametrize("data", [{}, {"schedule_summary": {}}])
def test_deliver_schedule_with_nothing_staged_says_it_could_not_build(data):
    from app.core.predefined_reasoning import deliver_schedule

    text = deliver_schedule(SimpleNamespace(data=data), deliverable=False, message="qx")
    assert text == "I could not build the schedule for this request."
