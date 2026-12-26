"""An answer on the page's path is stored with where its figures came from.

The driver sends each figure's source on the end event, for "Why this answer".
The same record is stored with the answer, so a reopened chat shows it again.
Synthetic names and a scripted model.
"""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest

from app.agents.driver import llm, loop
from app.core import agent_memory

# (question, document id, file name, the passage the tool returns, the answer)
TURNS = [
    ("What slump does the specification allow?", "specdoc1", "Quay Wall Specification.pdf",
     "Slump shall be 85 mm.", "The specified slump is 85 mm (Quay Wall Specification.pdf)."),
    ("What cover does the drawing note give?", "notedoc2", "Culvert General Notes.pdf",
     "Cover to reinforcement: 45 mm.", "The cover is 45 mm (Culvert General Notes.pdf)."),
]


@pytest.fixture(autouse=True)
def _stream_through_call(monkeypatch):
    """The loop streams; these tests script the model through llm.call."""
    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        reply = await llm.call(agent, messages, offered, model=model)
        if reply.get("status") == "success":
            text = reply["message"].get("content") or ""
            for i in range(0, len(text), 7):
                yield "content", text[i:i + 7]
        yield "done", reply

    monkeypatch.setattr(llm, "stream", fake_stream)


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="driver-probe", description="probe", system_prompt="", allowed_blocks=[])


def _ask(monkeypatch, conversation_id, turn, sheet_mode):
    """One turn: the model searches, reads one passage and answers from it."""
    question, doc_id, filename, passage, answer = turn
    replies = [
        {"content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
            "name": "search_project_documents", "arguments": json.dumps({"query": question})}}]},
        {"content": answer},
    ]

    async def fake_call(agent, messages, offered, model="", timeout=120.0):
        return {"status": "success", "message": replies.pop(0)}

    async def fake_tool(call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"results": [
            {"document_id": doc_id, "filename": filename, "doc_name": filename, "text": passage, "page": 2}]}}

    monkeypatch.setattr(llm, "call", fake_call)
    agent = _agent()
    monkeypatch.setattr(agent, "_run_tool_call", fake_tool)

    async def go():
        return [e async for e in loop.stream(
            agent, user_message=question, project_id="synthetic-proj",
            conversation_id=conversation_id, sheet_mode=sheet_mode)]

    return asyncio.run(go())[-1]


def _stored_answers(conversation_id):
    return [m for m in agent_memory.get_messages(conversation_id, limit=None) if m["role"] == "assistant"]


@pytest.mark.parametrize("sheet_mode", [False, True])
def test_a_reopened_chat_has_each_answers_own_figure_sources(monkeypatch, sheet_mode):
    conversation_id = f"prov-{uuid.uuid4().hex}"
    ends = [_ask(monkeypatch, conversation_id, turn, sheet_mode) for turn in TURNS]
    stored = _stored_answers(conversation_id)
    assert len(stored) == len(TURNS)
    for turn, end, message in zip(TURNS, ends, stored):
        _question, doc_id, _filename, _passage, _answer = turn
        live = json.loads(json.dumps(end["provenance"], default=str))
        assert live, "the live answer names a source for its figure"
        assert message["provenance"] == live
        assert [entry["doc_id"] for entry in message["provenance"]] == [doc_id]


@pytest.mark.parametrize("turn", TURNS)
def test_an_answer_with_no_figure_is_stored_with_no_record_of_another_turn(monkeypatch, turn):
    """The record stored is this turn's own: an answer that states no figure
    does not pick up the record an earlier answer left in the task."""
    from app.agents.provenance_trail import LAST_PROVENANCE

    conversation_id = f"prov-{uuid.uuid4().hex}"
    question, doc_id, filename, passage, _answer = turn
    token = LAST_PROVENANCE.set([{"figure": "999 mm", "doc_id": "another-turn"}])
    try:
        end = _ask(monkeypatch, conversation_id,
                   (question, doc_id, filename, passage, "The document gives no figure for that."), False)
    finally:
        LAST_PROVENANCE.reset(token)
    assert end["provenance"] == []
    assert [m["provenance"] for m in _stored_answers(conversation_id)] == [None]
