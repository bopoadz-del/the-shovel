"""An answer the model has finished reaches the user at once and is kept.

Live, 24 Dec 2026: a cash flow answer the model had finished in four minutes
took more than six to appear, and a bill spread was wiped at the turn's limit.
Every sheet step handed back a copy of the whole sheet, and every line of the
answer was checked against all the copies. Every figure below is invented and
the model is scripted."""
from __future__ import annotations

import asyncio
import json
import logging

import pytest

from app.agents import citation_provenance as cp, driver
from app.agents.driver import llm, loop, trace_store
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

    return Agent(name="held-probe", description="probe", system_prompt="", allowed_blocks=[])


def _call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _run(**kw):
    async def go():
        return [e async for e in loop.stream(_agent(), **kw)]
    return asyncio.run(go())


def _text(events):
    return "".join(e.get("content", "") for e in events if e.get("type") == "token")


def _end(events):
    return [e for e in events if e.get("type") == "end"][-1]


def _chain(monkeypatch, steps):
    """A turn of ``steps`` linked steps: 7 each time, added to the last."""
    plan = [{"id": f"s{i}", "entry": "formula:arithmetic_step",
             "inputs": {"operator": "add", "a": f"s{i - 1}" if i > 1 else "g1", "b": "g2"}}
            for i in range(1, steps + 1)]
    results = [100 + 7 * i for i in range(1, steps + 1)]
    lines = "\n".join(f"Row {chr(64 + i)} comes to {r} m3 of the total." for i, r in enumerate(results, 1))
    replies = [
        {"content": "", "tool_calls": [_call("sheet_update", {
            "givens": [{"id": "g1", "what": "start", "value": 100, "unit": "m3", "source": "user"},
                       {"id": "g2", "what": "each", "value": 7, "unit": "m3", "source": "user"}],
            "plan": plan}, "c0")]},
        *[{"content": "", "tool_calls": [_call("run_step", {"step": f"s{i}"}, f"c{i}")]}
          for i in range(1, steps + 1)],
        {"content": lines}]
    seen = []

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        return {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "call", fake_call)
    return seen, results


@pytest.mark.parametrize("steps", [2, 5])
def test_a_turn_holds_one_sheet_however_many_steps_it_runs(monkeypatch, steps):
    seen, results = _chain(monkeypatch, steps)
    read = []
    marks = cp.figure_marks
    monkeypatch.setattr(cp, "figure_marks", lambda pieces, msgs, work: read.append(msgs) or marks(pieces, msgs, work))
    events = _run(user_message="start at 100 m3 and add 7 m3 each time", conversation_id=None,
                  project_id=None, sheet_mode=True)
    # The model reads each step's own result; the sheet comes once, before its reply.
    replies = [json.loads(m["content"]) for m in seen[-1] if m["role"] == "tool"]
    assert len(replies) == steps + 1 and not any("sheet" in r for r in replies)
    assert [r["step"]["result"]["value"] for r in replies[1:]] == results
    # The check reads one sheet, the newest, with every step on it.
    held = [json.loads(m["content"]).get("sheet") for m in read[-1] if m["role"] == "tool"]
    assert [bool(s) for s in held] == [False] * steps + [True]
    assert [s["result"]["value"] for s in held[-1]["steps"]] == results
    # Every figure still names the step it came from.
    traced = {e["figure"]: e["traces_to"] for e in _end(events)["provenance"]}
    assert traced == {f"{r} m3": f"s{i}" for i, r in enumerate(results, 1)}


@pytest.mark.parametrize("steps", [2, 5])
def test_the_closing_reply_at_the_round_limit_reads_the_sheet_as_it_stands(monkeypatch, steps):
    monkeypatch.setenv("DRIVER_SAFETY_MAX_ROUNDS", str(steps + 1))
    seen, results = _chain(monkeypatch, steps)
    events = _run(user_message="start at 100 m3 and add 7 m3 each time", conversation_id=None,
                  project_id=None, sheet_mode=True)
    notes = [m["content"] for m in seen[-1] if m["role"] == "system" and '"steps"' in m["content"]]
    assert len(seen) == steps + 2 and len(notes) == 1
    sheet = json.loads(notes[0][notes[0].index('{"'):])
    assert [s["result"]["value"] for s in sheet["steps"]] == results  # the last round's step too
    assert all(str(r) in _text(events) for r in results)


@pytest.mark.parametrize("steps", [2, 5])
def test_no_line_waits_for_the_marks(monkeypatch, steps):
    _seen, results = _chain(monkeypatch, steps)
    order = []
    turn_read = cp._turn_figures

    def reading(*args, **kwargs):
        order.append("marks")
        return turn_read(*args, **kwargs)

    monkeypatch.setattr(cp, "_turn_figures", reading)

    async def go():
        async for e in loop.stream(_agent(), user_message="start at 100 m3 and add 7 m3 each time",
                                   conversation_id=None, project_id=None, sheet_mode=True):
            if e.get("type") == "token" and any(str(r) in e["content"] for r in results):
                order.append("line")
    asyncio.run(go())
    assert order.count("marks") == 1 and order.count("line") >= 1
    assert order[-1] == "marks"  # after the last line, once


@pytest.mark.parametrize("length, own", [(40, 77), (65, 31)])
def test_marks_read_once_are_the_marks_read_line_by_line(length, own):
    msgs = [{"role": "user", "content": f"Length is {length} m."},
            {"role": "tool", "name": "search_project_documents", "content": json.dumps({"ok": True, "results": [
                {"text": "The bedding is 150 mm thick.", "source_name": "spec.pdf", "page": 4, "chunk_index": 1},
                {"text": "The cover is 900 mm deep.", "source_name": "notes.pdf", "page": 9, "chunk_index": 2}]})}]
    pieces = [f"The length is {length} m.", "Bedding is 150 mm [source: spec.pdf, p. 4].",
              "Cover is 900 mm [source: notes.pdf, p. 9].", f"Another {own} mm is my own.", ""]
    one_by_one = [entry for p in pieces
                  for entry in cp.figure_provenance(p, None, [dict(m) for m in msgs], tool_passages=True)[1]]
    assert cp.figure_marks(pieces, [dict(m) for m in msgs]) == one_by_one
    assert len(one_by_one) == 4 and one_by_one[-1]["source"] is None
    assert [one_by_one[0]["figure"], one_by_one[-1]["figure"]] == [f"{length} m", f"{own} mm"]


@pytest.mark.parametrize("length, own", [(40, 77), (65, 31)])
def test_the_turn_is_accounted_once_from_its_pieces(length, own):
    msgs = [{"role": "user", "content": f"Length is {length} m."}]
    pieces = [f"The length is {length} m.", f"Another {own} mm is my own."]
    trail, counts = loop._account(pieces, "\n".join(pieces), msgs)
    assert [(e["figure"], e["source"]) for e in trail] == [(f"{length} m", "user_input"), (f"{own} mm", None)]
    assert counts["figures_unsourced"] == [f"{own} mm"] and counts["passages_read"] == 0


@pytest.mark.parametrize("words, late", [(["One. ", "Two. "], False), ([], True)])
def test_a_reply_that_finished_is_passed_on_as_it_came(words, late):
    """Its own ending is the last thing read, in time or not."""
    ending = {"status": "success", "message": {"content": "".join(words)}, "finish_reason": "stop"}

    async def reply():
        for w in words:
            yield "content", w
        yield "done", ending
        yield "content", "after the end"

    async def read():
        return [e async for e in loop._in_time(reply(), 0.0 if late else float("inf"))]

    assert asyncio.run(read()) == [*(("content", w) for w in words), ("done", ending)]


def test_marks_that_cannot_be_read_never_break_the_answer(monkeypatch):
    _seen, results = _chain(monkeypatch, 2)

    def boom(*args, **kwargs):
        raise RuntimeError("reader broke")

    monkeypatch.setattr(cp, "_turn_figures", boom)
    events = _run(user_message="start at 100 m3 and add 7 m3 each time", conversation_id=None,
                  project_id=None, sheet_mode=True)
    assert all(str(r) in _text(events) for r in results)
    assert _end(events)["provenance"] == [] and _end(events)["complete"] is True


OPENING = ("You asked whether payment falls due in 45 days under the contract. I will read the payment terms in the "
           "contract first. Then I will compare them with the invoice dates. One moment please.")
STATED = ("The terms give 45 days for the payment of an invoice [source: terms.pdf, p. 4]. I will look for a later "
          "change to them now. Then I will compare the two. One moment please.")


@pytest.mark.parametrize("before, after, stands", [
    (OPENING, "", False),      # the user's own figure, said again before the search found it
    (OPENING, STATED, True),   # stated once the search had returned it
    ("", STATED, True)])
def test_an_opening_line_never_stands_for_an_answer_the_provider_refused(monkeypatch, before, after, stands):
    from app.agents.runtime import Agent

    def look(cid):
        return [_call("search_project_documents", {"query": "payment terms"}, cid)]

    replies = [{"content": before, "tool_calls": look("c1")}, {"content": after, "tool_calls": look("c2")}, None]

    async def stream(agent, messages, offered, model="", timeout=120.0):
        reply = replies.pop(0)
        if reply is None:
            yield "done", {"status": "error", "error": "The language model is overloaded."}
            return
        if reply["content"]:
            yield "content", reply["content"]
        yield "done", {"status": "success", "message": reply, "finish_reason": "tool_calls"}

    async def found(self, call, *args, **kwargs):
        return {"ok": True, "result": {"results": [{
            "filename": "terms.pdf", "snippet": "Payment falls due in 45 days.", "page": 4, "chunk_index": 1,
            "document_id": "d1", "score": 0.9}]}}

    monkeypatch.setattr(llm, "stream", stream)
    monkeypatch.setattr(Agent, "_run_tool_call", found)
    events = _run(user_message="Is payment really due in 45 days?", conversation_id=None, project_id=None)
    assert bool([e for e in events if e.get("type") == "error"]) is not stands
    assert bool([e for e in events if e.get("type") == "end" and e.get("complete")]) is stands


FIRST = "The first month is billed at 120,000 and the second at 95,000.\n"
SECOND = "The third month is billed at 88,000 and closes the account.\n"


def _slow(monkeypatch, cut):
    """The model writes two lines; the turn's time is over after the first when ``cut``."""
    closed = []

    async def stream(agent, messages, offered, model="", timeout=120.0):
        try:
            yield "content", FIRST
            yield "content", SECOND
            yield "done", {"status": "success", "message": {"content": FIRST + SECOND}, "finish_reason": "stop"}
        finally:
            closed.append(True)

    monkeypatch.setattr(llm, "stream", stream)
    monkeypatch.setattr(driver, "writing_seconds", lambda: -1.0 if cut else 600.0)
    return closed


@pytest.mark.parametrize("cut", [True, False])
def test_an_answer_out_of_time_is_kept_and_said_to_be_cut_short(monkeypatch, cut):
    from app.core import agent_memory

    closed = _slow(monkeypatch, cut)
    stored = []
    monkeypatch.setattr(agent_memory, "append_message",
                        lambda conv, role, text, *a, **k: stored.append((role, text)))
    log = logging.getLogger(loop.__name__)
    monkeypatch.setattr(log, "disabled", False)
    lines = []
    handler = logging.Handler()
    handler.emit = lambda record: lines.append(record.getMessage())
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        events = _run(user_message="spread the bill", conversation_id="held-1", project_id=None)
    finally:
        log.removeHandler(handler)
    text = _text(events)
    assert FIRST.strip() in text and (SECOND.strip() in text) is not cut
    assert ("cut short" in text) is cut and _end(events)["complete"] is not cut
    assert not [e for e in events if e.get("type") == "error"]
    assert closed  # the provider's stream was closed
    assert [r for r, _t in stored][-1] == "assistant" and FIRST.strip() in stored[-1][1]  # a reload shows it
    assert [l for l in lines if l.startswith("DRIVER_TURN ")]  # and the turn has its record


def test_the_answer_stops_being_read_before_the_outer_clock(monkeypatch):
    for seconds in ("30", "600"):
        monkeypatch.setenv("DRIVER_SAFETY_MAX_SECONDS", seconds)
        assert driver.safety_max_seconds() < driver.writing_seconds() < driver.turn_seconds()


def test_a_turn_out_of_time_is_not_told_as_a_service_that_is_down(monkeypatch):
    from app.routers.chat_watchdog import user_safe_error

    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "stub")
    monkeypatch.setenv("CHAT_STREAM_TIMEOUT_SECONDS", "1")
    agent = _agent()

    async def hang(*_a, **_k):
        await asyncio.Future()

    monkeypatch.setattr(agent, "_call_llm", hang)

    async def go():
        return [e async for e in agent.chat_stream(user_message="hello")]
    message = [e for e in asyncio.run(go()) if e["type"] == "error"][0]["message"]
    assert user_safe_error(message) == message and "timeout" in message.lower()
