"""Driver-turn ledger wiring: the shovel memory block rides every turn.

Through the public ``loop.stream``: a saved preference for the project and
user appears in the model's actual system messages during that turn; a stale
verified-state record does not; another user's record does not; no records
means no block. Memory rows are synthetic throughout."""
from __future__ import annotations

import asyncio
import json

import pytest

from app.agents.driver import loop
from app.core import shovel_memory

_MARKER = "Memory records (context, not facts):"


def _agent():
    from app.agents.runtime import Agent

    return Agent(name="driver-probe", description="probe", system_prompt="", allowed_blocks=[])


def _model(requests):
    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        requests.append([m for m in messages])
        reply = "Done."
        yield "content", reply
        yield "done", {"status": "success", "message": {"content": reply}}
    return fake_stream


def _row(user_id, rtype, content, fingerprint=None):
    return {"id": "r1", "project_id": "p1", "user_id": user_id, "type": rtype,
            "content": content, "fingerprint": fingerprint,
            "created_at": "2026-01-01", "updated_at": "2026-01-01"}


def _run(monkeypatch, rows, fingerprint, user_id="u1", question="How many widgets?"):
    import app.agents.runtime as rt
    import app.core.rag.inject as inject

    monkeypatch.setattr(inject, "rag_inject", lambda *a, **k: "")
    monkeypatch.setattr(rt, "rag_inject", lambda *a, **k: "")
    monkeypatch.setattr(shovel_memory, "current_fingerprint", lambda project_id: fingerprint)
    monkeypatch.setattr(shovel_memory, "list_records",
                        lambda project_id, user_id, include_deleted=False:
                        [r for r in rows if r["project_id"] == project_id
                         and r["user_id"] == user_id])
    requests = []
    monkeypatch.setattr(loop.llm, "stream", _model(requests))
    agent = _agent()

    async def go():
        return [e async for e in loop.stream(agent, user_message=question,
                                             project_id="p1", user_id=user_id)]

    asyncio.run(go())
    return requests


def _system_text(request):
    return "\n".join(m["content"] for m in request if m["role"] == "system")


@pytest.mark.parametrize("preference,question", [
    ("the client prefers metric units in all reports", "which units for the report?"),
    ("the reviewer wants sections ordered by discipline", "how should I order the sections?"),
])
def test_a_saved_preference_appears_in_the_model_system_messages(monkeypatch, preference, question):
    rows = [_row("u1", "preference", preference)]
    requests = _run(monkeypatch, rows, fingerprint=None, question=question)
    text = _system_text(requests[0])
    assert _MARKER in text
    assert preference in text


@pytest.mark.parametrize("content", ["slab depth is 300 mm", "the tower crane is a Potain"])
def test_a_stale_verified_state_record_does_not_appear(monkeypatch, content):
    rows = [_row("u1", "verified_project_state", content, fingerprint="old-fp")]
    requests = _run(monkeypatch, rows, fingerprint="current-fp")
    text = _system_text(requests[0])
    assert content not in text
    # Stale-on-read: nothing is injected, but the stale record is counted
    # in the block's total line.
    assert _MARKER in text
    assert "You hold 0 of 1 memory records; 1 stale excluded." in text


@pytest.mark.parametrize("content", ["slab depth is 300 mm", "the tower crane is a Potain"])
def test_a_current_verified_state_record_appears(monkeypatch, content):
    rows = [_row("u1", "verified_project_state", content, fingerprint="current-fp")]
    requests = _run(monkeypatch, rows, fingerprint="current-fp")
    assert content in _system_text(requests[0])


@pytest.mark.parametrize("asked_user,other_user", [("u1", "u2"), ("u2", "u1")])
def test_another_users_record_does_not_appear(monkeypatch, asked_user, other_user):
    rows = [_row(other_user, "preference", f"secret preference of {other_user}")]
    requests = _run(monkeypatch, rows, fingerprint=None, user_id=asked_user)
    text = _system_text(requests[0])
    assert f"secret preference of {other_user}" not in text
    assert _MARKER not in text


@pytest.mark.parametrize("question", ["What is the programme status?", "Summarise the site diary."])
def test_no_records_means_no_block(monkeypatch, question):
    requests = _run(monkeypatch, [], fingerprint=None, question=question)
    text = _system_text(requests[0])
    assert _MARKER not in text


@pytest.mark.parametrize("preference", [
    "the client prefers metric units in all reports",
    "the reviewer wants sections ordered by discipline",
])
def test_context_messages_appends_the_block_only_when_records_exist(monkeypatch, preference):
    """Directly through ``context.messages``: with a matching record the
    memory block is an extra system message after the lead; with none the
    message list is exactly lead + user turn."""
    from app.agents.driver import context

    monkeypatch.setattr(shovel_memory, "current_fingerprint", lambda project_id: None)
    monkeypatch.setattr(shovel_memory, "list_records",
                        lambda project_id, user_id, include_deleted=False: [
                            _row(user_id, "preference", preference)])
    with_rows = context.messages("q?", None, "p1", "u1", None)
    assert with_rows[1]["role"] == "system"
    assert preference in with_rows[1]["content"]
    assert with_rows[-1] == {"role": "user", "content": "q?"}

    monkeypatch.setattr(shovel_memory, "list_records",
                        lambda project_id, user_id, include_deleted=False: [])
    without_rows = context.messages("q?", None, "p1", "u1", None)
    assert [m["role"] for m in without_rows] == ["system", "user"]


def test_the_block_still_allows_a_normal_answer(monkeypatch):
    """The wiring is context only: the turn still completes with its answer."""
    rows = [_row("u1", "preference", "the client prefers metric units in all reports")]
    requests = _run(monkeypatch, rows, fingerprint=None)
    assert requests  # the model was called and the turn finished
    assert json.dumps(requests[0])  # messages are serialisable as sent
