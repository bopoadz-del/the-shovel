"""Fail-closed formula contract, plan-time half: a construction_calc call
naming a calculation the formula registry does not hold is answered before
anything runs with what can be called instead, and the standing rules no longer permit an
improvised formula. Every input is synthetic; two unknown names and one
registered name per decision."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import llm, loop, render, tools
from app.lib import construction_formulas as cf
from app.lib import formula_registry as fr

NAME = "syn_widget_area"
UNKNOWN_ONE = "syn_no_such_formula"
UNKNOWN_TWO = "syn_also_missing"
UNKNOWN_THREE = "syn_third_absent"
UNKNOWN_FOUR = "syn_fourth_absent"


@pytest.fixture(autouse=True)
def synthetic_formula():
    def syn_widget_area(widget_width_m: float, widget_depth_m: float):
        return {"widget_area_m2": widget_width_m * widget_depth_m}
    fr._REGISTRY.pop(NAME, None)
    fr.formula(owner="base", description="Area of a synthetic widget.",
               display_name="Synthetic widget area",
               inputs={"widget_width_m": fr.Param(unit="m", lo=0.01, hi=50, label="widget width"),
                       "widget_depth_m": fr.Param(unit="m", lo=0.01, hi=50, label="widget depth")},
               outputs={"widget_area_m2": "m2"})(syn_widget_area)
    cf.CALCULATORS[NAME] = syn_widget_area
    render._MAP.clear()
    yield
    fr._REGISTRY.pop(NAME, None)
    cf.CALCULATORS.pop(NAME, None)
    render._MAP.clear()


def test_an_unregistered_calculation_is_unsupported_and_a_registered_one_is_not():
    for unknown in (UNKNOWN_ONE, UNKNOWN_TWO):
        refusal = tools.unsupported_calculation(unknown)
        assert refusal["ok"] is False and refusal["result"]["status"] == "no_such_calculator"
        assert unknown in refusal["result"]["error"] and refusal["result"]["use"] == "run_code"
    assert tools.unsupported_calculation(NAME) is None


def test_a_missing_or_blank_calculation_name_is_not_this_refusal():
    # The calculator's own missing-input ask answers a name that is absent;
    # this refusal fires only on a name the registry does not hold.
    for blank in (None, "", "   ", 42):
        assert tools.unsupported_calculation(blank) is None


def test_the_standing_rules_run_a_calculator_that_fits_and_name_the_rest_as_own_working():
    from app.agents.driver import context

    rules = context.standing_rules()
    assert "When a platform calculator fits, run it." in rules
    assert "worked in one run_code run on the figures you hold, and shown as your own working" in rules
    assert "Never invent a figure." in rules
    assert "improvised formula —" not in rules  # the old labelled-fallback licence is gone


@pytest.mark.parametrize("unknown_a,unknown_b", [
    (UNKNOWN_ONE, UNKNOWN_TWO),
    (UNKNOWN_THREE, UNKNOWN_FOUR),
])
def test_an_unknown_calculation_is_refused_before_anything_runs(monkeypatch, unknown_a, unknown_b):
    from tests.test_driver_mode import _agent, _call, _no_retrieval, _scripted

    _no_retrieval(monkeypatch)
    seen = []
    replies = [
        {"content": "", "tool_calls": [
            _call("construction_calc", {"calculation": unknown_a, "params": {}}, "c1"),
            _call("construction_calc", {"calculation": unknown_b, "params": {}}, "c2"),
            _call("construction_calc", {"calculation": NAME,
                                        "params": {"widget_width_m": "2 m", "widget_depth_m": "3 m"}}, "c3"),
        ]},
        {"content": "No registered formula covers the first two; the widget area is 6 m2."},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            for i in range(0, len(text), 7):
                yield "content", text[i:i + 7]
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)

    agent = _agent()
    ran = []
    real_run = agent._run_tool_call

    async def watched(call, *a, **k):
        ran.append((call.get("function") or {}).get("name"))
        return await real_run(call, *a, **k)

    monkeypatch.setattr(agent, "_run_tool_call", watched)

    async def go():
        return [e async for e in loop.stream(agent, "areas please", project_id=None)]

    events = asyncio.run(go())
    # Both unknown calculations were refused plan-time: nothing ran for them.
    assert ran.count("construction_calc") == 1  # only the registered one reached the executor
    tool_msgs = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    refusals = [json.loads(m["content"]) for m in tool_msgs
                if "no_such_calculator" in str(m.get("content"))]
    assert len(refusals) == 2
    for refusal, unknown in zip(refusals, (unknown_a, unknown_b)):
        # Shaped like the calculator's own error envelope: the reason is
        # nested under "result", with what can be called instead.
        assert refusal["ok"] is False
        assert refusal["result"]["status"] == "no_such_calculator" and refusal["result"]["use"] == "run_code"
        assert unknown in refusal["result"]["error"]
    # The registered calculation ran and computed.
    assert any("6" in str(m.get("content")) for m in tool_msgs if "no_such_calculator" not in str(m.get("content")))


# --- Factory bounded-improvisation boundary (07:25Z order) ---
# A Factory Coder/Writer proposed-capability block must never become a
# capability, formula, kernel, catalogue entry, or executable step in the
# Shovel. Fail-on-revert: if a future change teaches the Shovel to parse
# these blocks, the registry/catalogue/dispatch assertions below go red.

PROPOSED_ONE = "syn_proposed_widget_load"
PROPOSED_TWO = "syn_proposed_widget_torque"


def _proposed_block(name: str, end_name: str = "") -> str:
    end = end_name or name
    return (
        f"# --- BEGIN PROPOSED_CAPABILITY: {name} ---\n"
        f"BRIEF_REFERENCE: syn_brief_{name}\n"
        "BRIEF_SPAN: lines 1-6\n"
        "CONSTANTS: widget_factor=1.7\n"
        f"def {name}(widget_span_m):\n"
        "    return widget_span_m * 1.7\n"
        f"# --- END PROPOSED_CAPABILITY: {end} ---\n"
    )


@pytest.mark.parametrize("proposed,end_name", [
    (PROPOSED_ONE, ""),                     # well-formed markers
    (PROPOSED_TWO, "syn_proposed_other"),   # mismatched BEGIN/END names
])
def test_a_factory_proposed_capability_block_never_becomes_a_capability(
        monkeypatch, proposed, end_name):
    from app.agents.driver import catalogue
    from tests.test_driver_mode import _agent, _call, _no_retrieval, _scripted

    _no_retrieval(monkeypatch)
    block = _proposed_block(proposed, end_name)
    assert fr.get(proposed) is None and proposed not in cf.CALCULATORS
    seen = []
    replies = [
        {"content": "Here is a capability I propose:\n" + block,
         "tool_calls": [
             _call("construction_calc", {"calculation": proposed,
                                         "params": {"widget_span_m": "4 m"}}, "p1"),
         ]},
        {"content": "No registered formula covers this; nothing was added or run. "
                    "What inputs should a registered formula take?"},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            for i in range(0, len(text), 7):
                yield "content", text[i:i + 7]
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)

    agent = _agent()
    ran = []
    real_run = agent._run_tool_call

    async def watched(call, *a, **k):
        ran.append((call.get("function") or {}).get("name"))
        return await real_run(call, *a, **k)

    monkeypatch.setattr(agent, "_run_tool_call", watched)

    async def go():
        return [e async for e in loop.stream(agent, "use my proposed capability", project_id=None)]

    events = asyncio.run(go())

    # Nothing executed: the call naming the proposed capability was refused
    # plan-time, before any dispatch.
    assert ran.count("construction_calc") == 0
    tool_msgs = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    refusals = [json.loads(m["content"]) for m in tool_msgs if "no_such_calculator" in str(m.get("content"))]
    assert len(refusals) == 1
    assert refusals[0]["ok"] is False and refusals[0]["result"]["use"] == "run_code"
    assert proposed in refusals[0]["result"]["error"]

    # No registry, calculator, or catalogue entry was created by the turn.
    assert fr.get(proposed) is None
    assert proposed not in cf.CALCULATORS
    found = catalogue.lookup([proposed])
    assert found.get("entries") in ([], None) and proposed in (found.get("unknown") or [])

    # The resolver still refuses the proposed name after the turn.
    assert tools.unsupported_calculation(proposed) is not None

    # The final answer does not present the block as an available capability:
    # nothing after the refusal carries the proposal markers.
    tail: list = []
    for e in reversed(events):
        if e.get("type") == "tool_result":
            break
        tail.append(e)
    final_text = "".join(e.get("content", "") for e in reversed(tail) if e.get("type") == "token")
    assert "PROPOSED_CAPABILITY" not in final_text
    assert proposed not in final_text


# --- JSONL sinks: operator queue + plan-time gate telemetry (08:08Z order) ---

import os

from app.core import jsonl_events, shovel_memory

GATE_FIELDS = {"schema", "gate_id", "role", "decision", "reason_code",
               "model_version", "brief_sha", "turn_id", "created_at"}
QUEUE_FIELDS = {"schema", "kind", "question_hash", "project_id", "user_id",
                "missing_id", "model_version", "brief_sha", "created_at"}


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _drive_turn(monkeypatch, tmp_path, calls, project_id="proj-syn", user_id="user-syn"):
    from tests.test_driver_mode import _agent, _no_retrieval, _scripted

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr(shovel_memory, "current_fingerprint", lambda pid: None)
    _no_retrieval(monkeypatch)
    seen = []
    replies = [
        {"content": "", "tool_calls": calls},
        {"content": "Done with what is registered."},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            for i in range(0, len(text), 7):
                yield "content", text[i:i + 7]
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)
    agent = _agent()

    async def go():
        return [e async for e in loop.stream(agent, "areas please",
                                             project_id=project_id, user_id=user_id)]

    return asyncio.run(go()), seen


@pytest.mark.parametrize("unknown,registered", [
    (UNKNOWN_ONE, NAME),
    (UNKNOWN_THREE, NAME),
])
def test_unsupported_writes_one_queue_record_and_gate_events(monkeypatch, tmp_path,
                                                             unknown, registered):
    from tests.test_driver_mode import _call

    events, seen = _drive_turn(monkeypatch, tmp_path, [
        _call("construction_calc", {"calculation": unknown, "params": {}}, "q1"),
        _call("construction_calc", {"calculation": registered,
                                    "params": {"widget_width_m": "2 m",
                                               "widget_depth_m": "3 m"}}, "q2"),
    ])
    # The turn answered (telemetry on the path did not break it).
    assert any(e.get("type") == "token" for e in events)

    queue = _read_jsonl(jsonl_events.operator_queue_path())
    assert len(queue) == 1  # the registered calculation wrote none
    (record,) = queue
    assert QUEUE_FIELDS <= set(record)
    assert record["schema"] == "operator_queue/unsupported_formula/v1"
    assert record["kind"] == "unsupported_formula"
    assert record["missing_id"] == unknown
    assert record["project_id"] == "proj-syn" and record["user_id"] == "user-syn"
    assert record["question_hash"] == jsonl_events.question_hash("areas please")
    assert "areas please" not in json.dumps(record)  # hash only, never the text

    gate = _read_jsonl(jsonl_events.gate_events_path())
    assert len(gate) == 2
    for event in gate:
        assert GATE_FIELDS <= set(event)
        assert event["schema"] == "gate_event/v1"
        assert event["gate_id"] == "plan_time_formula" and event["role"] == "planner"
        assert event["turn_id"] and event["created_at"]
    by_decision = {e["decision"]: e for e in gate}
    assert by_decision["refuse"]["reason_code"] == "unknown_formula"
    assert by_decision["allow"]["reason_code"] == "registered"
    assert by_decision["refuse"]["turn_id"] == by_decision["allow"]["turn_id"]


@pytest.mark.parametrize("unknown,call_id", [
    (UNKNOWN_TWO, "f1"),
    (UNKNOWN_FOUR, "f2"),
])
def test_telemetry_failure_never_blocks_the_answer(monkeypatch, tmp_path, unknown, call_id):
    from tests.test_driver_mode import _call

    def boom(path, record):
        raise OSError("syn disk full")

    monkeypatch.setattr(jsonl_events, "_append_jsonl", boom)
    events, seen = _drive_turn(monkeypatch, tmp_path, [
        _call("construction_calc", {"calculation": unknown, "params": {}}, call_id),
    ])
    assert any(e.get("type") == "token" for e in events)
    tool_msgs = [m for m in seen[1]["messages"] if m.get("role") == "tool"]
    assert any("no_such_calculator" in str(m.get("content")) for m in tool_msgs)
    assert _read_jsonl(jsonl_events.operator_queue_path()) == []
    assert _read_jsonl(jsonl_events.gate_events_path()) == []
