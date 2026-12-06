"""The trace record holds, for every tool call of a sheet turn, the args as
the model sent them (bounded), the result as the model was handed it and the
time it took; and the index ids the model's input carried and the ids a
lookup returned. Nothing new reaches the DRIVER_TURN log line, and a turn
off the sheet still writes no record. Every input below is invented for the
test; the model is scripted."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging

import pytest

from app.agents.driver import catalogue, llm, loop, trace_record, trace_store
from tests.lane5_core_support import install_driver_stream


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DRIVER_MODE", raising=False)
    install_driver_stream(monkeypatch)
    trace_store.forget_held()
    yield
    trace_store.forget_held()


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="trace-probe", description="probe", system_prompt="", allowed_blocks=[])


def _call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _scripted(monkeypatch, replies):
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)
    return seen


def _run(**kw):
    async def go():
        return [e async for e in loop.stream(_agent(), **kw)]
    return asyncio.run(go())


def _today():
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


# --- the pieces -------------------------------------------------------------

@pytest.mark.parametrize("args,depth,expected", [
    ({"a": 3, "b": "words", "flag": True, "text": "the ask"}, 2, {"a": 3, "b": "text"}),
    ({"calculation": "x", "params": {"q": 7.5, "unit": "m", "deep": {"z": 1}}}, 2,
     {"calculation": "text", "params": {"q": 7.5, "unit": "text"}}),
    ({"calculation": "x", "params": {"q": 7.5}}, 1, {"calculation": "text"}),
    ({f"k{i}": i for i in range(12)}, 2, {f"k{i}": i for i in range(10)}),
    ([1, 2], 2, {}),
])
def test_args_are_bounded_numbers_as_passed_text_as_a_word(args, depth, expected):
    assert loop._bounded(args, depth) == expected


@pytest.mark.parametrize("args,expected", [
    ({"params": {"q": 4, "label": "x", "message": "m", "nested": {"a": 1}}}, {"q": 4, "label": "text"}),
    ({"params": "not a mapping"}, {}),
    ({}, {}),
])
def test_a_calculators_given_inputs_are_bounded_as_before(args, expected):
    assert loop._given_inputs(args) == expected


@pytest.mark.parametrize("rounds,kept,expected_calls", [
    ([{"step": 1, "calls": [{"tool": "a"}, {"tool": "b"}]}, {"step": "finish"}],
     [{"ms": 1}, {"ms": 2}], [[{"tool": "a", "ms": 1}, {"tool": "b", "ms": 2}], None]),
    ([{"step": 1, "calls": [{"tool": "a"}]}, {"step": 2, "calls": [{"tool": "c"}]}],
     [{"args": {"x": 1}}], [[{"tool": "a", "args": {"x": 1}}], [{"tool": "c"}]]),
    ([], [{"ms": 5}], []),
])
def test_each_call_takes_its_own_kept_fields_in_order(rounds, kept, expected_calls):
    out = trace_record.with_calls(rounds, kept)
    assert [r.get("calls") for r in out] == expected_calls
    assert all("ms" not in c and "args" not in c for r in rounds for c in r.get("calls", []))  # a copy


@pytest.mark.parametrize("rounds,expected", [
    ([{"calls": [{"ids": ["f:a", "f:b"]}, {"tool": "x"}]}, {"calls": [{"ids": ["f:b", "t:c"]}]}],
     ["f:a", "f:b", "t:c"]),
    ([{"calls": [{"ids": ["k:z"]}]}, {"step": "finish"}], ["k:z"]),
    ([{"calls": [{"tool": "x"}]}], []),
    ([], []),
])
def test_looked_up_ids_once_each_in_order(rounds, expected):
    assert trace_record.looked_up(rounds) == expected


@pytest.mark.parametrize("a,b", [(0, -1), (1, -2)])
def test_offered_ids_are_read_from_the_input_text(a, b):
    entries = sorted(catalogue.entries(), key=catalogue.order)
    first, last = entries[a], entries[b]
    text = "lead\n" + catalogue.index_line(last) + "\n" + catalogue.index_line(first) + "\ntail"
    assert catalogue.offered_ids(text) == [first["id"], last["id"]]  # the index's order
    assert catalogue.offered_ids(catalogue.index_line(last)) == [last["id"]]
    assert catalogue.offered_ids(first["id"]) == []  # an id alone is not its index line
    assert catalogue.offered_ids("") == [] and catalogue.offered_ids(None) == []


# --- one sheet turn through the public path ---------------------------------

def _turn(monkeypatch, total, area, conversation):
    seen = _scripted(monkeypatch, [
        {"content": "", "tool_calls": [_call("sheet_update", {
            "givens": [{"id": "g1", "what": "total", "value": total, "unit": "currency", "source": "user"},
                       {"id": "g2", "what": "area", "value": area, "unit": "m2", "source": "user"}],
            "plan": [{"id": "s1", "entry": "formula:arithmetic_step",
                      "inputs": {"operator": "divide", "a": "g1", "b": "g2"}}]}, "c1")]},
        {"content": "", "tool_calls": [_call("run_step", {"step": "s1"}, "c2"),
                                       _call(catalogue.LOOKUP, {"ids": ["formula:arithmetic_step"]}, "c3")]},
        {"content": "The rate is worked out."},
    ])
    events = _run(user_message="what is the rate", conversation_id=conversation, project_id=None,
                  sheet_mode=True)
    return seen, events, trace_store.records(_today(), conversation)[0]


@pytest.mark.parametrize("total,area", [(2059200, 3000), (450000, 1200)])
def test_every_call_holds_args_the_result_the_model_got_and_ms(monkeypatch, caplog, total, area):
    caplog.set_level(logging.INFO, logger=loop._LOG.name)
    seen, _events, row = _turn(monkeypatch, total, area, f"ws-p{area}-1")
    calls = [c for r in row["rounds"] for c in r.get("calls") or []]
    assert [c["tool"] for c in calls] == ["sheet_update", "run_step", catalogue.LOOKUP]
    # The result is the text the model was handed, word for word.
    handed = [m["content"] for m in seen[2] if m["role"] == "tool"]
    assert [c["result"] for c in calls] == handed
    assert all(isinstance(c["ms"], int) and c["ms"] >= 0 for c in calls)
    assert calls[1]["args"] == {"step": "text"} and calls[2]["args"] == {}
    assert calls[0]["args"] == {}  # lists are not kept: no user words
    # The ids: what the input carried, and what the lookup returned.
    system = seen[0][0]["content"]
    assert row["index_offered"] and all(catalogue.index_line(e) in system for e in catalogue.entries()
                                        if e["id"] in row["index_offered"])
    assert row["entries_looked_up"] == ["formula:arithmetic_step"] == calls[2]["ids"]
    # The DRIVER_TURN log line carries none of it.
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith("DRIVER_TURN")]
    assert len(line) == 1 and '"result"' in line[0]  # a calculator verdict key, as before
    logged = json.loads(line[0].split(" ", 1)[1])
    assert all("args" not in c and "ms" not in c for s in logged["steps"] for c in s.get("calls", []))
    assert all(c.get("result") is None for s in logged["steps"] for c in s.get("calls", []))


@pytest.mark.parametrize("reply", ["Hello there.", "No figures today."])
def test_off_the_sheet_still_no_record(monkeypatch, reply):
    _scripted(monkeypatch, [{"content": reply}])
    _run(user_message="hello", conversation_id="ws-p9-1")
    assert trace_store.records(_today()) == []



@pytest.mark.parametrize("cap,quantity", [(40, 12), (90, 40)])
def test_a_result_longer_than_the_limit_is_kept_cut_at_the_limit(monkeypatch, cap, quantity):
    from app.agents.runtime import Agent

    async def asking(self, call, *a, **k):
        return {"ok": False, "needs_input": True,
                "result": {"calculation": "unit_cost_total", "status": "needs_input",
                           "missing": ["unit_rate"], "question": "What is the unit rate?"}}

    monkeypatch.setattr(Agent, "_run_tool_call", asking)
    monkeypatch.setattr(loop, "_TOOL_RESULT_CHARS", cap)
    seen = _scripted(monkeypatch, [
        {"content": "", "tool_calls": [_call("construction_calc", {
            "calculation": "unit_cost_total", "params": {"quantity": quantity}}, "c1")]},
        {"content": "I need the unit rate."},
    ])
    _run(user_message="cost of the items", conversation_id=f"ws-p{cap}-2", sheet_mode=True)
    row = trace_store.records(_today(), f"ws-p{cap}-2")[0]
    handed = [m["content"] for m in seen[1] if m["role"] == "tool"]
    call = row["rounds"][0]["calls"][0]
    assert len(handed) == 1 and len(handed[0]) > cap  # the model got the whole prose
    assert call["result"] == handed[0][:cap]
    assert call["args"] == {"calculation": "text", "params": {"quantity": quantity}}
    assert call["given"] == {"quantity": quantity}


@pytest.mark.parametrize("note", ["Invented note one.", "Invented note two.", ""])
def test_the_named_calculator_note_reaches_the_input_only_when_there_is_one(monkeypatch, note):
    # stream's own first rule; the record's new fields leave the input alone.
    monkeypatch.setattr(loop, "_named_calculator_note", lambda message: note)
    seen = _scripted(monkeypatch, [{"content": "Done."}])
    _run(user_message="hello", conversation_id="ws-p8-1")
    systems = [m["content"] for m in seen[0] if m["role"] == "system"]
    assert systems.count(note) == (1 if note else 0)
    assert seen[0][-1]["role"] == "user"
