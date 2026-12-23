"""A reply that says something is missing is the model's answer.

The loop used to read such a reply's words, hold it back and ask the model
again. In 97 recorded answers it took 8 for refusals and all 8 were full
answers (23 Dec 2026). The check of the catalogue before a decline is now a
standing line the model reads. Synthetic tools, questions and model."""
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
        monkeypatch.setattr(loop.driver, "safety_max_rounds", lambda: max_steps)

    requests = []
    monkeypatch.setattr(llm, "stream", _model(replies, requests))
    agent = _agent()

    async def fake_tool(call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"name": call["function"]["name"]}}

    monkeypatch.setattr(agent, "_run_tool_call", fake_tool)

    async def go():
        return [e async for e in loop.stream(agent, user_message=question)]

    return asyncio.run(go()), requests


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


_DECLINE3_A = ("I cannot find the rate in the retrieved documents. "
               "I cannot determine the count from what I hold. "
               "I am unable to confirm the figure from any entry I have seen.")
_DECLINE3_B = ("That value is not stated in anything I have seen. "
               "The count is not provided in the retrieved passages. "
               "I cannot locate the figure in what was handed to me.")


def _sentences(reply):
    return [s.strip() for s in reply.split(". ") if s.strip()]


@pytest.mark.parametrize("reply", [
    _DECLINE, _DECLINE3_A, _DECLINE3_B,
    "The start on site is 22 July. No record of the leak test is available. The gap is 129 days.",
])
@pytest.mark.parametrize("looked", [True, False])
def test_a_reply_that_says_something_is_missing_is_shown_as_written(monkeypatch, reply, looked):
    steps = [[catalogue.LOOKUP]] if looked else []
    events, requests = _run(monkeypatch, [*steps, reply], [_LOOKUP_SCHEMA])
    assert len(requests) == len(steps) + 1  # not asked again
    shown = "".join(e["content"] for e in events if e["type"] == "token")
    for sentence in _sentences(reply):
        assert shown.count(sentence.split(" in the ")[0].rstrip(".")) == 1  # its words for our search may be put in the reader's


def test_the_model_is_told_to_check_the_catalogue_before_it_declines():
    from pathlib import Path

    rules = Path("config/driver_standing_rules.md").read_text(encoding="utf-8")
    assert "Before you say that something cannot be worked out" in rules and catalogue.LOOKUP in rules
