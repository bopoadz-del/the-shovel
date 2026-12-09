"""The documents a user attaches to a message reach the driver turn: the
model's assembled input states them (name + id) as a fact, and a workflow
the model runs gets their ids as ``document_ids``. Nothing chooses for the
model what to do with them.

Functions under test: ``app.agents.driver.context.attached_note``,
``app.agents.driver.loop.stream``, ``app.agents.driver.routes.run`` and the
door ``app.agents.core.loop.chat_stream`` that hands the attachments on."""
from __future__ import annotations

import asyncio

import pytest

from app.agents.core import loop as core_loop
from app.agents.driver import context, llm, loop, routes
from tests.test_driver_mode import _agent, _call, _no_retrieval, _scripted, _stream_through_call  # noqa: F401

HEAD = "The user attached these documents to this message:"


@pytest.mark.parametrize("attached,expected", [
    (None, []),
    ([], []),
    ([{"original_name": "no id"}, {"id": " "}, "doc-x", None], []),
    ([{"id": "doc-a", "original_name": "first.xlsx"}],
     [HEAD, "- first.xlsx (document_id: doc-a)"]),
    ([{"id": "doc-a", "original_name": "first.xlsx"}, {"id": " ", "original_name": "blank id.pdf"},
      {"id": "doc-b", "filename": "second.pdf"}, {"id": "doc-c"}],
     [HEAD, "- first.xlsx (document_id: doc-a)", "- second.pdf (document_id: doc-b)",
      "- (no name) (document_id: doc-c)"]),
])
def test_attached_note_states_each_document_with_an_id(attached, expected):
    assert context.attached_note(attached).splitlines() == expected


def _stub_workflow(monkeypatch, project_ok=True):
    from app.core import predefined_reasoning, projects
    from app.routers import chat

    monkeypatch.setattr(routes, "catalogue", lambda: ["generate_wbs"])
    monkeypatch.setattr(projects, "get_project_accessible",
                        lambda pid, uid: {"id": pid, "name": "P"} if project_ok else None)
    monkeypatch.setattr(chat, "_resolve_predefined_file_params",
                        lambda action, pid, params, msg: (params, None))
    ran = {}

    async def fake_run_workflow(action, ctx, session):
        ran.update(action=action, document_ids=ctx["document_ids"])
        return {"handled": True, "answer": "done", "exports": []}

    monkeypatch.setattr(predefined_reasoning, "run_workflow", fake_run_workflow)
    return ran


def _turn(monkeypatch, door, attached):
    _no_retrieval(monkeypatch)
    monkeypatch.setenv("DRIVER_MODE", "1")
    ran = _stub_workflow(monkeypatch)
    seen = []
    replies = [
        {"content": "", "tool_calls": [_call("run_workflow", {"workflow": "generate_wbs"}, "w1")]},
        {"content": "Built."},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))
    agent = _agent()
    kw = dict(user_message="build it from this", project_id="proj-1", attached_documents=attached)
    # The door the chat route calls (the agent's chat_stream), or the driver
    # loop itself.
    gen = core_loop.chat_stream(agent, **kw) if door == "chat_stream" else loop.stream(agent, **kw)

    async def go():
        return [e async for e in gen]
    asyncio.run(go())
    return seen, ran


ONE = [{"id": "doc-att-1", "original_name": "attached_request.pdf"}]
TWO = [{"id": "doc-a", "original_name": "first.xlsx"}, {"id": " ", "original_name": "x.pdf"},
       "not-a-record", {"id": "doc-b", "original_name": "second.pdf"}]


@pytest.mark.parametrize("door", ["chat_stream", "stream"])
@pytest.mark.parametrize("attached,ids,lines", [
    (ONE, ["doc-att-1"], ["- attached_request.pdf (document_id: doc-att-1)"]),
    (TWO, ["doc-a", "doc-b"], ["- first.xlsx (document_id: doc-a)", "- second.pdf (document_id: doc-b)"]),
    (None, [], []),
])
def test_the_attached_documents_are_in_the_assembled_input_and_reach_the_workflow(
        monkeypatch, door, attached, ids, lines):
    seen, ran = _turn(monkeypatch, door, attached)
    first = seen[0]["messages"]
    stated = [m["content"] for m in first if m["role"] == "system" and m["content"].startswith(HEAD)]
    assert stated == (["\n".join([HEAD] + lines)] if lines else [])
    # The fact sits before the user's own message, which stays last.
    assert first[-1] == {"role": "user", "content": "build it from this"}
    assert ran == {"action": "generate_wbs", "document_ids": ids}


@pytest.mark.parametrize("project_id,project_ok,given,expected", [
    ("proj-1", True, ["doc-a", "doc-b"], ["doc-a", "doc-b"]),
    ("proj-1", True, None, []),
    (None, True, ["doc-a"], []),
    ("proj-1", False, ["doc-a"], []),
])
def test_run_hands_the_ids_only_with_an_accessible_project(monkeypatch, project_id, project_ok, given, expected):
    ran = _stub_workflow(monkeypatch, project_ok=project_ok)
    out = asyncio.run(routes.run({"workflow": "generate_wbs"}, "x", project_id, "u1", None,
                                 document_ids=given))
    assert out["ok"] is True
    assert ran["document_ids"] == expected


@pytest.mark.parametrize("workflow", ["invent_a_bridge", ""])
def test_run_refuses_a_workflow_not_in_the_catalogue_without_running_one(monkeypatch, workflow):
    ran = _stub_workflow(monkeypatch)
    out = asyncio.run(routes.run({"workflow": workflow}, "x", "proj-1", "u1", None, document_ids=["doc-a"]))
    assert out == {"ok": False, "error": f"No workflow named {workflow!r}."}
    assert ran == {}
