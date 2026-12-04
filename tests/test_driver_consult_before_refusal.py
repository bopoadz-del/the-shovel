"""Consult-before-refusal: a declining reply earns one catalogue check.

When the driver's model ends a turn with a reply that declines for lack of
data, and the turn never called catalogue_lookup, the loop appends ONE
general nudge and gives the model one more step. A turn that consulted the
catalogue is never nudged; a second decline after the nudge is accepted as
the final answer. Synthetic tools, questions and model throughout."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import catalogue, llm, loop, tools

_DECLINE = "The asked figure is not available in anything I have seen."
_ANSWER = "All worked out from the entry."

_LOOKUP_SCHEMA = {"type": "function", "function": {
    "name": catalogue.LOOKUP, "description": "Opens catalogue entries by id.",
    "parameters": {"type": "object", "properties": {"ids": {"type": "array"}}}}}


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="driver-probe", description="probe", system_prompt="", allowed_blocks=[])


def _model(replies, requests):
    """A synthetic model: reply ``replies[n]`` to its n-th call. A reply is a
    plain string (final answer, no tool calls) or a list of tool-call names."""
    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        requests.append([m for m in messages])
        reply = replies[min(len(requests) - 1, len(replies) - 1)]
        if isinstance(reply, str):
            yield "content", reply
            yield "done", {"status": "success", "message": {"content": reply}}
            return
        calls = [{"id": f"c{i}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps({"ids": ["k1"]})}}
                 for i, name in enumerate(reply)]
        yield "done", {"status": "success", "message": {"content": "", "tool_calls": calls}}
    return fake_stream


def _run(monkeypatch, replies, offered_tools, max_steps=None, question="How many widgets?"):
    import app.agents.runtime as rt
    import app.core.rag.inject as inject

    def no_retrieval(*a, **k):
        raise AssertionError("driver mode must not retrieve automatically")

    monkeypatch.setattr(inject, "rag_inject", no_retrieval)
    monkeypatch.setattr(rt, "rag_inject", no_retrieval)
    monkeypatch.setattr(tools, "offered", lambda *a, **k: list(offered_tools))
    monkeypatch.setattr(catalogue, "lookup", lambda ids, limit=None: {"ok": True, "entries": []})
    if max_steps is not None:
        monkeypatch.setattr(loop.driver, "max_steps", lambda: max_steps)

    requests = []
    monkeypatch.setattr(llm, "stream", _model(replies, requests))
    agent = _agent()

    async def fake_tool(call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"name": call["function"]["name"]}}

    monkeypatch.setattr(agent, "_run_tool_call", fake_tool)

    async def go():
        return [e async for e in loop.stream(agent, user_message=question)]

    return asyncio.run(go()), requests


@pytest.mark.parametrize("decline", [_DECLINE, "That value was not provided in the documents I can see."])
def test_a_decline_with_the_catalogue_unconsulted_earns_one_nudge(monkeypatch, decline):
    events, requests = _run(monkeypatch, [decline, _ANSWER], [_LOOKUP_SCHEMA])
    assert len(requests) == 2  # the nudge bought exactly one more step
    nudges = [m for m in requests[1] if m.get("role") == "system"
              and m.get("content") == catalogue.CONSULT_NUDGE]
    assert len(nudges) == 1
    answer = "".join(e["content"] for e in events if e["type"] == "token")
    assert _ANSWER in answer


@pytest.mark.parametrize("decline", [_DECLINE, "That count is not contained in anything retrieved."])
def test_a_decline_after_a_catalogue_lookup_is_never_nudged(monkeypatch, decline):
    events, requests = _run(monkeypatch, [[catalogue.LOOKUP], decline], [_LOOKUP_SCHEMA])
    assert len(requests) == 2  # lookup call, then the decline is final
    assert not any(m.get("content") == catalogue.CONSULT_NUDGE for req in requests for m in req)
    answer = "".join(e["content"] for e in events if e["type"] == "token")
    assert decline in answer


@pytest.mark.parametrize("first,other", [
    (_DECLINE, "The rate was not provided, so I still cannot determine it."),
    ("That count is not contained in anything retrieved.",
     "I cannot find the figure in what was handed to me."),
])
def test_a_second_decline_after_the_nudge_is_accepted_as_final(monkeypatch, first, other):
    events, requests = _run(monkeypatch, [first, other], [_LOOKUP_SCHEMA])
    assert len(requests) == 2  # nudged once, never a loop
    assert sum(1 for m in requests[1] if m.get("content") == catalogue.CONSULT_NUDGE) == 1
    answer = "".join(e["content"] for e in events if e["type"] == "token")
    assert other in answer and first not in answer


@pytest.mark.parametrize("answer_text", [_ANSWER, "There are 40 widgets on order."])
def test_an_answer_that_does_not_decline_is_never_nudged(monkeypatch, answer_text):
    events, requests = _run(monkeypatch, [answer_text], [_LOOKUP_SCHEMA])
    assert len(requests) == 1
    assert not any(m.get("content") == catalogue.CONSULT_NUDGE for req in requests for m in req)


@pytest.mark.parametrize("decline", [_DECLINE, "That count is not contained in anything retrieved."])
def test_a_decline_on_the_last_step_is_never_nudged(monkeypatch, decline):
    # No step remains for the model to answer from the catalogue: the nudge
    # would buy nothing, so the turn ends without it (the out-of-steps path
    # still answers from the evidence).
    events, requests = _run(monkeypatch, [decline, _ANSWER], [_LOOKUP_SCHEMA], max_steps=1)
    assert not any(m.get("content") == catalogue.CONSULT_NUDGE for req in requests for m in req)
    assert len(requests) == 1  # the decline is the final answer; no nudge round


@pytest.mark.parametrize("decline", [_DECLINE, "That count is not contained in anything retrieved."])
def test_a_decline_with_no_catalogue_tool_offered_is_never_nudged(monkeypatch, decline):
    plain = {"type": "function", "function": {
        "name": "widget_cost_estimate", "description": "Works out widget costs.",
        "parameters": {"type": "object", "properties": {}}}}
    events, requests = _run(monkeypatch, [decline], [plain])
    assert len(requests) == 1
    assert not any(m.get("content") == catalogue.CONSULT_NUDGE for req in requests for m in req)


@pytest.mark.parametrize("question", [
    "What is the excavation volume for a trench 10 m long, 2 m wide, 1.5 m deep?",
    "What is the concrete volume of a slab 12 m by 8 m at 0.2 m?",
])
def test_a_named_calculator_ask_carries_the_platform_note(monkeypatch, question):
    # The note the loop inserts ahead of the model call when the ask names a
    # calculator by its declared name: the model is told a figure that
    # calculator computes comes from running it. Pins the loop's
    # named-calculator step (``if note:``) against removal.
    events, requests = _run(monkeypatch, [_ANSWER], [_LOOKUP_SCHEMA], question=question)
    notes = [m for m in requests[0] if m.get("role") == "system"
             and "This ask names the platform calculator" in str(m.get("content") or "")]
    assert len(notes) == 1
