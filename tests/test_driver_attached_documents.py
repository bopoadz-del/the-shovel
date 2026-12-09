"""The documents a user attaches to a message reach the driver turn: the
model's assembled input states them (name + id) as a fact, and a workflow
the model runs gets their ids as ``document_ids``. Nothing chooses for the
model what to do with them."""
from __future__ import annotations

import asyncio

from app.agents.driver import context, llm, loop
from tests.test_driver_mode import _agent, _call, _no_retrieval, _scripted, _stream, _stream_through_call  # noqa: F401

ATTACHED = [{"id": "doc-att-1", "original_name": "attached_request.pdf"}]


def test_no_attachment_states_nothing():
    assert context.attached_note(None) == ""
    assert context.attached_note([]) == ""
    assert context.attached_note([{"original_name": "no id"}, {"id": " "}, "doc-x", None]) == ""


def test_attached_note_states_each_document_with_an_id():
    note = context.attached_note([{"id": "doc-a", "original_name": "first.xlsx"},
                                  {"id": " ", "original_name": "blank id.pdf"},
                                  {"id": "doc-b", "filename": "second.pdf"},
                                  {"id": "doc-c"}])
    assert note.splitlines() == ["The user attached these documents to this message:",
                                 "- first.xlsx (document_id: doc-a)",
                                 "- second.pdf (document_id: doc-b)",
                                 "- (no name) (document_id: doc-c)"]


def _stub_workflow(monkeypatch):
    from app.agents.driver import routes
    from app.core import predefined_reasoning, projects
    from app.routers import chat

    monkeypatch.setattr(routes, "catalogue", lambda: ["generate_wbs"])
    monkeypatch.setattr(projects, "get_project_accessible", lambda pid, uid: {"id": pid, "name": "P"})
    monkeypatch.setattr(chat, "_resolve_predefined_file_params",
                        lambda action, pid, params, msg: (params, None))
    ran = {}

    async def fake_run_workflow(action, ctx, session):
        ran.update(action=action, document_ids=ctx["document_ids"])
        return {"handled": True, "answer": "done", "exports": []}

    monkeypatch.setattr(predefined_reasoning, "run_workflow", fake_run_workflow)
    return ran


def _turn(monkeypatch, attached):
    _no_retrieval(monkeypatch)
    monkeypatch.setenv("DRIVER_MODE", "1")
    ran = _stub_workflow(monkeypatch)
    seen = []
    replies = [
        {"content": "", "tool_calls": [_call("run_workflow", {"workflow": "generate_wbs"}, "w1")]},
        {"content": "Built."},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))
    # Through the agent's chat_stream: the door the chat route calls.
    _stream(_agent(), user_message="build it from this", project_id="proj-1",
            attached_documents=attached)
    return seen, ran


def test_the_attached_document_is_in_the_assembled_input_and_reaches_the_workflow(monkeypatch):
    seen, ran = _turn(monkeypatch, ATTACHED)
    first = seen[0]["messages"]
    stated = [m["content"] for m in first if m["role"] == "system"
              and "attached_request.pdf (document_id: doc-att-1)" in m["content"]]
    assert len(stated) == 1
    # The fact comes before the user's own message.
    assert first[-1] == {"role": "user", "content": "build it from this"}
    assert ran == {"action": "generate_wbs", "document_ids": ["doc-att-1"]}


def test_a_turn_with_nothing_attached_hands_the_workflow_no_documents(monkeypatch):
    seen, ran = _turn(monkeypatch, None)
    assert not any("document_id:" in m["content"] for m in seen[0]["messages"] if m["role"] == "system")
    assert ran == {"action": "generate_wbs", "document_ids": []}


def test_two_attachments_both_reach_the_workflow_and_a_blank_id_does_not(monkeypatch):
    two = [{"id": "doc-a", "original_name": "first.xlsx"}, {"id": " ", "original_name": "x.pdf"},
           "not-a-record", {"id": "doc-b", "original_name": "second.pdf"}]
    _seen, ran = _turn(monkeypatch, two)
    assert ran["document_ids"] == ["doc-a", "doc-b"]


def test_ids_are_not_handed_over_without_an_accessible_project(monkeypatch):
    from app.agents.driver import routes

    ran = _stub_workflow(monkeypatch)
    out = asyncio.run(routes.run({"workflow": "generate_wbs"}, "x", None, None, None,
                                 document_ids=["doc-att-1"]))
    assert out["ok"] is True
    assert ran["document_ids"] == []
