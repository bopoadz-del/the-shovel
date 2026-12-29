"""The chat-scratch wiring: a scratch record reaches the model input of its
own chat and of no other chat, through every door a turn is built by.

The grade's control-deletes (M16-M21) showed each of these wiring points
could be removed with every related test green:

* M16 -- the list tool's scratch filter (shovel_memory_tools.py),
* M17 -- ``Agent._build_messages`` passing the chat to the block builder
  (app/agents/core/context.py),
* M18 -- ``driver.context.messages`` passing it (app/agents/driver/context.py),
* M19 -- the core loop passing it to ``_build_messages`` (app/agents/core/loop.py),
* M20 -- the streaming loop passing it (app/agents/core/streaming.py),
* M21 -- the driver loop passing it (app/agents/driver/loop.py).

Each test is two-input (two chats, or the same record seen from its own
chat and from another). Memory rows are synthetic; the model is stubbed.
Also here: the second grader's claim that chat notes are not reliably
cleared when more than one process runs -- two handles on the same store,
one writing, one clearing, the first reading back.
"""
from __future__ import annotations

import asyncio
import os
import pathlib
import subprocess
import sys
import time
import uuid

import pytest

from app.core import agent_memory, shovel_memory

#: The scratch label as a record's line prints it, and the note that explains it: a tool's
#: own description may say "this chat" too.
_MARKER = ", this chat"
_LEGEND = "A record marked 'this chat'"


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    agent_memory._initialized = False
    agent_memory._initialized_for_url = None


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="scratch-probe", description="probe", system_prompt="", allowed_blocks=[])


def _scratch_row(conversation_id, content="the crews are noted in the daily report"):
    return {"id": f"r-{conversation_id}", "project_id": "p1", "user_id": "u1",
            "type": "source_note", "content": content, "provenance": "turn-1",
            "fingerprint": None, "brief_sha": None, "conversation_id": conversation_id,
            "created_at": "2026-01-01", "updated_at": "2026-01-01",
            "deleted": False, "deleted_at": None}


def _patch_records(monkeypatch, rows):
    monkeypatch.setattr(shovel_memory, "current_fingerprint", lambda project_id: None)
    monkeypatch.setattr(shovel_memory, "list_records",
                        lambda project_id, user_id, include_deleted=False:
                        [r for r in rows if r["project_id"] == project_id
                         and r["user_id"] == user_id])
    monkeypatch.setattr(
        "app.agents.runtime.project_is_rag_ready", lambda _pid: False)
    # Let the turn reach the model call: the project has context, so the
    # zero-chunk guardrail does not end it before messages are built.
    monkeypatch.setattr(
        "app.agents.runtime._project_has_non_rag_context", lambda _pid, _msg: True)


def _system_text(messages):
    return "\n".join(m["content"] for m in messages if m.get("role") == "system")


def _capture_model(monkeypatch, seen):
    from app.agents.runtime import Agent

    async def _stub(self, messages, api_key, project_id=None, **kwargs):
        seen.append([dict(m) for m in messages])
        return {"status": "success",
                "choice": {"message": {"content": "MODEL STUB: no tool call."}},
                "raw": {}}

    monkeypatch.setattr(Agent, "_call_llm", _stub)


# ── M17: Agent._build_messages hands the chat to the block builder ──────────


@pytest.mark.parametrize("own,other", [("ws-p1-100", "ws-p1-200"), ("ws-p1-300", "ws-p1-400")])
def test_core_build_messages_shows_the_scratch_only_in_its_own_chat(monkeypatch, own, other):
    _patch_records(monkeypatch, [_scratch_row(own)])
    agent = _agent()
    mine = agent._build_messages("the crews?", [], project_id="p1", user_id="u1",
                                 conversation_id=own)
    assert _MARKER in _system_text(mine)
    assert _LEGEND in _system_text(mine)
    assert "the crews are noted in the daily report" in _system_text(mine)
    theirs = agent._build_messages("the crews?", [], project_id="p1", user_id="u1",
                                   conversation_id=other)
    assert _MARKER not in _system_text(theirs)
    assert _LEGEND not in _system_text(theirs)
    assert "the crews are noted in the daily report" not in _system_text(theirs)


# ── M18: driver.context.messages hands the chat to the block builder ────────


@pytest.mark.parametrize("own,other", [("ws-p1-101", "ws-p1-201"), ("ws-p1-301", "ws-p1-401")])
def test_driver_context_messages_shows_the_scratch_only_in_its_own_chat(monkeypatch, own, other):
    from app.agents.driver import context

    _patch_records(monkeypatch, [_scratch_row(own)])
    mine = context.messages("the crews?", None, "p1", "u1", None, own)
    assert _MARKER in _system_text(mine)
    assert _LEGEND in _system_text(mine)
    theirs = context.messages("the crews?", None, "p1", "u1", None, other)
    assert _MARKER not in _system_text(theirs)
    assert _LEGEND not in _system_text(theirs)
    assert "the crews are noted in the daily report" not in _system_text(theirs)


# ── M19: the core loop hands the turn's chat to _build_messages ─────────────


@pytest.mark.parametrize("own,other", [("ws-p1-102", "ws-p1-202"), ("ws-p1-302", "ws-p1-402")])
def test_a_core_turn_carries_the_scratch_only_in_its_own_chat(monkeypatch, own, other):
    _patch_records(monkeypatch, [_scratch_row(own)])
    seen = []
    _capture_model(monkeypatch, seen)
    agent = _agent()
    asyncio.run(agent.chat("the crews?", api_key="test-key", project_id="p1",
                           user_id="u1", conversation_id=own))
    assert seen, "the model was never called"
    assert _MARKER in _system_text(seen[-1])
    assert _LEGEND in _system_text(seen[-1])
    asyncio.run(agent.chat("the crews?", api_key="test-key", project_id="p1",
                           user_id="u1", conversation_id=other))
    assert _MARKER not in _system_text(seen[-1])
    assert _LEGEND not in _system_text(seen[-1])
    assert "the crews are noted in the daily report" not in _system_text(seen[-1])


# ── M20: the streaming loop hands the turn's chat to _build_messages ────────


@pytest.mark.parametrize("own,other", [("ws-p1-103", "ws-p1-203"), ("ws-p1-303", "ws-p1-403")])
def test_a_streamed_turn_carries_the_scratch_only_in_its_own_chat(monkeypatch, own, other):
    from app.agents.runtime import Agent

    _patch_records(monkeypatch, [_scratch_row(own)])
    seen = []
    _capture_model(monkeypatch, seen)
    seen_chats = []
    real = Agent._build_messages

    def spy(self, user_message, history, project_id=None, user_id=None, conversation_id=None):
        seen_chats.append(conversation_id)
        return real(self, user_message, history, project_id=project_id,
                    user_id=user_id, conversation_id=conversation_id)

    monkeypatch.setattr(Agent, "_build_messages", spy)
    agent = _agent()

    async def run(chat):
        return [event async for event in agent.chat_stream(
            "the crews?", api_key="test-key", project_id="p1", user_id="u1",
            conversation_id=chat)]

    asyncio.run(run(own))
    assert own in seen_chats
    assert seen, "the model was never called"
    assert _MARKER in _system_text(seen[-1])
    assert _LEGEND in _system_text(seen[-1])
    asyncio.run(run(other))
    assert seen_chats[-1] == other
    assert _MARKER not in _system_text(seen[-1])
    assert _LEGEND not in _system_text(seen[-1])


# ── M21: the driver loop hands the turn's chat to context.messages ──────────


@pytest.mark.parametrize("own,other", [("ws-p1-104", "ws-p1-204"), ("ws-p1-304", "ws-p1-404")])
def test_a_driver_turn_carries_the_scratch_only_in_its_own_chat(monkeypatch, own, other):
    from app.agents.driver import loop

    _patch_records(monkeypatch, [_scratch_row(own)])
    seen = []

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        seen.append([dict(m) for m in messages])
        reply = "Done."
        yield "content", reply
        yield "done", {"status": "success", "message": {"content": reply}}

    monkeypatch.setattr(loop.llm, "stream", fake_stream)
    agent = _agent()

    async def run(chat):
        return [event async for event in loop.stream(
            agent, user_message="the crews?", project_id="p1", user_id="u1",
            conversation_id=chat)]

    asyncio.run(run(own))
    assert seen, "the model was never called"
    assert _MARKER in _system_text(seen[-1])
    assert _LEGEND in _system_text(seen[-1])
    asyncio.run(run(other))
    assert _MARKER not in _system_text(seen[-1])
    assert _LEGEND not in _system_text(seen[-1])
    assert "the crews are noted in the daily report" not in _system_text(seen[-1])


# ── M16: the list tool hides another chat's scratch ─────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("own,other", [("ws-p1-105", "ws-p1-205"), ("ws-p1-305", "ws-p1-405")])
async def test_list_chat_memory_hides_another_chats_scratch(monkeypatch, own, other):
    from app.agents.base import shovel_memory_tools
    from app.agents.core.tool_registry import ToolCall

    for chat, content in ((own, "the note of the first chat"),
                          (other, "the note of the second chat")):
        shovel_memory.save_record(
            "p1", "u1",
            {"type": "source_note", "content": content, "provenance": "turn-1"},
            conversation_id=chat)
    monkeypatch.setattr(agent_memory, "get_conversation",
                        lambda conversation_id: {"owner_id": "u1"})
    call = ToolCall(agent=None, name="list_chat_memory", args={},
                    project_id="p1", conversation_id=own, user_message="q")
    result = await shovel_memory_tools.handle_list_chat_memory(call)
    assert result["ok"] is True
    contents = [r["content"] for r in result["result"]["records"]]
    assert "the note of the first chat" in contents
    assert "the note of the second chat" not in contents


# ── second grader: clearing is decided by the store, not the process ────────


@pytest.mark.parametrize("ending", ["clear_conversation", "delete_conversation"])
def test_the_clearing_is_decided_by_the_store_not_the_process(ending):
    """Two handles on the same store, as two worker processes would be: the
    first writes the chat and its scratch; a fresh handle -- no module state
    carried over -- ends the chat; the first handle reads the scratch back
    and finds it gone. If anything that decides the clearing lived in one
    process's memory, the fresh handle could not clear and this fails."""
    project_id = uuid.uuid4().hex
    conversation_id = f"ws-{project_id}-1"
    # Handle A: the chat exists and holds a scratch note.
    agent_memory.get_or_create_conversation(conversation_id, "project-assistant", project_id)
    shovel_memory.save_record(
        project_id, "user-a",
        {"type": "source_note", "content": "the shifts are in the profile",
         "provenance": "turn-1"},
        conversation_id=conversation_id)
    assert shovel_memory.list_records(project_id, "user-a"), "setup: the scratch was written"
    # Handle B starts fresh, as a second process would: no module-level
    # initialisation state from handle A.
    agent_memory._initialized = False
    agent_memory._initialized_for_url = None
    getattr(agent_memory, ending)(conversation_id)
    # Handle A reads the same store back.
    assert shovel_memory.list_records(project_id, "user-a", include_deleted=True) == []


_SLOW_WRITER = """
import pathlib, sys, time
from app.core import shovel_memory

project_id, loaded = sys.argv[1], pathlib.Path(sys.argv[2])
read = shovel_memory._load_registry

def slow_read(project):
    registry = read(project)
    loaded.write_text("read")
    time.sleep(3)
    return registry

shovel_memory._load_registry = slow_read
shovel_memory.save_record(project_id, "user-b", {
    "type": "preference", "content": "answer in short lines", "provenance": "turn-1"})
"""


@pytest.mark.parametrize("chat", ["ws-p1-501", "ws-p1-601"])
def test_a_chat_stays_cleared_while_another_process_is_writing(tmp_path, chat):
    """A second process has read the ledger (the scratch in it) and has not
    written yet when this one ends the chat. Its write must not bring the
    scratch back: the ledger is locked by a lock every process sees."""
    project_id = uuid.uuid4().hex
    shovel_memory.save_record(
        project_id, "user-a",
        {"type": "source_note", "content": "the shifts are in the profile",
         "provenance": "turn-1"},
        conversation_id=chat)
    loaded = tmp_path / "loaded"
    root = str(pathlib.Path(__file__).resolve().parents[1])
    writer = subprocess.Popen(
        [sys.executable, "-c", _SLOW_WRITER, project_id, str(loaded)],
        cwd=root, env={**os.environ, "DATA_DIR": str(tmp_path), "PYTHONPATH": root})
    try:
        deadline = time.monotonic() + 120
        while not loaded.exists():
            assert writer.poll() is None, "the writer ended before it read the ledger"
            assert time.monotonic() < deadline, "the writer never read the ledger"
            time.sleep(0.05)
        assert shovel_memory.clear_chat_scratch(project_id, chat) == 1
        assert writer.wait(timeout=120) == 0
    finally:
        if writer.poll() is None:
            writer.kill()
    assert shovel_memory.list_records(project_id, "user-a", include_deleted=True) == []
    assert len(shovel_memory.list_records(project_id, "user-b")) == 1
