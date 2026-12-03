"""Tests for the Shovel per-project, per-user memory ledger."""
from __future__ import annotations

import os
from typing import Any, Dict

import pytest

from app.core import shovel_memory


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    """Each test gets its own DATA_DIR so registries never share state."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SHOVEL_MEMORY_MAX_RECORDS", "5")
    monkeypatch.setenv("SHOVEL_MEMORY_MAX_BYTES", "1024")


def _save(
    project_id: str,
    user_id: str,
    type_: str,
    content: str,
    fingerprint: str | None = None,
    provenance: str = "turn-1",
) -> Dict[str, Any]:
    data: Dict[str, Any] = {"type": type_, "content": content, "provenance": provenance}
    if fingerprint is not None:
        data["fingerprint"] = fingerprint
    return shovel_memory.save_record(project_id, user_id, data)


def test_save_and_list_record():
    rec = _save("proj-1", "user-a", "preference", "always show rates in AED")
    assert rec["type"] == "preference"
    assert rec["content"] == "always show rates in AED"
    assert rec["user_id"] == "user-a"
    assert rec["id"]
    listed = shovel_memory.list_records("proj-1", "user-a")
    assert len(listed) == 1
    assert listed[0]["id"] == rec["id"]


def test_list_filters_by_user():
    _save("proj-1", "user-a", "preference", "pref A")
    _save("proj-1", "user-b", "preference", "pref B")
    assert len(shovel_memory.list_records("proj-1", "user-a")) == 1
    assert len(shovel_memory.list_records("proj-1", "user-b")) == 1
    assert shovel_memory.list_records("proj-1", "user-c") == []


def test_save_refuses_invalid_type():
    with pytest.raises(shovel_memory.MemoryError):
        _save("proj-1", "user-a", "random_type", "some content")


def test_save_refuses_empty_content():
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.save_record(
            "proj-1", "user-a", {"type": "preference", "content": "", "provenance": "t1"}
        )


def test_save_refuses_figures_except_preference():
    # Two non-preference types must refuse figures.
    for type_ in ("user_correction", "verified_project_state"):
        with pytest.raises(shovel_memory.MemoryError):
            _save("proj-1", "user-a", type_, "the total is 1234")


def test_save_allows_numbers_in_preference():
    rec = _save("proj-1", "user-a", "preference", "round all sums to 2 decimal places")
    assert rec["content"]
    rec2 = _save("proj-1", "user-a", "preference", "warn me when more than 5 items are missing")
    assert rec2["content"]


def test_update_full_replace():
    rec = _save("proj-1", "user-a", "preference", "first wording")
    updated = shovel_memory.update_record(
        "proj-1", "user-a", rec["id"],
        {"type": "user_correction", "content": "corrected wording", "provenance": "turn-2"},
    )
    assert updated["id"] == rec["id"]
    assert updated["type"] == "user_correction"
    assert updated["content"] == "corrected wording"
    assert updated["created_at"] == rec["created_at"]
    assert updated["updated_at"] >= rec["updated_at"]


def test_update_refuses_figures_for_non_preference():
    rec = _save("proj-1", "user-a", "preference", "plain text")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.update_record(
            "proj-1", "user-a", rec["id"],
            {"type": "user_correction", "content": "the value is 99", "provenance": "turn-2"},
        )


def test_delete_soft_delete():
    rec = _save("proj-1", "user-a", "preference", "to delete")
    deleted = shovel_memory.delete_record("proj-1", "user-a", rec["id"])
    assert deleted["deleted"] is True
    assert len(shovel_memory.list_records("proj-1", "user-a")) == 0
    assert len(shovel_memory.list_records("proj-1", "user-a", include_deleted=True)) == 1


def test_delete_wrong_user_fails():
    rec = _save("proj-1", "user-a", "preference", "private")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.delete_record("proj-1", "user-b", rec["id"])


def test_relevance_sorts_by_query_match():
    _save("proj-1", "user-a", "preference", "use blue for headings")
    match = _save("proj-1", "user-a", "preference", "show rebar quantities by diameter")
    result = shovel_memory.relevant_records("proj-1", "user-a", "what about rebar")
    assert result["records"][0]["id"] == match["id"]


def test_relevance_cap_respects_max_records():
    for i in range(10):
        _save("proj-1", "user-a", "preference", f"preference number {i}")
    result = shovel_memory.relevant_records("proj-1", "user-a", "preference")
    assert result["shown"] == 5
    assert result["total"] == 10


def test_stale_verified_state_is_excluded():
    fresh = _save("proj-1", "user-a", "verified_project_state",
                  "current milestone is slab pour", fingerprint="fp-v1")
    _save("proj-1", "user-a", "verified_project_state",
          "old milestone was footing", fingerprint="fp-v0")
    result = shovel_memory.relevant_records("proj-1", "user-a", "milestone",
                                            current_fingerprint="fp-v1")
    assert len(result["records"]) == 1
    assert result["records"][0]["id"] == fresh["id"]
    assert result["stale_excluded"] == 1


def test_context_block_includes_total_line_and_warning():
    _save("proj-1", "user-a", "preference", "answer in British English")
    block = shovel_memory.build_context_block("proj-1", "user-a", "how should I answer")
    assert block is not None
    assert "context, not facts" in block
    assert "You hold 1 of 1 memory records" in block


def test_context_block_is_none_when_no_records():
    assert shovel_memory.build_context_block("proj-1", "user-a", "hello") is None


def test_invalid_project_id_refused():
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.save_record(
            "../bad", "user-a", {"type": "preference", "content": "x", "provenance": "t1"}
        )


@pytest.mark.asyncio
async def test_tool_handler_public_path():
    """The save/list tools run through their real entry point on a temp DB."""
    from app.agents.base import shovel_memory_tools
    from app.agents.core.tool_registry import ToolCall
    from app.core import agent_memory

    agent_memory.init_db()
    agent_memory.get_or_create_conversation(
        "conv-tool", "base", project_id="proj-tool", owner_id="user-tool"
    )
    save_call = ToolCall(
        agent=None,
        name="save_chat_memory",
        args={"type": "preference", "content": "always answer in metric units"},
        project_id="proj-tool",
        conversation_id="conv-tool",
        user_message="remember this",
    )
    saved = await shovel_memory_tools.handle_save_chat_memory(save_call)
    assert saved["ok"] is True
    assert saved["result"]["status"] == "success"

    list_call = ToolCall(
        agent=None,
        name="list_chat_memory",
        args={},
        project_id="proj-tool",
        conversation_id="conv-tool",
        user_message="list",
    )
    listed = await shovel_memory_tools.handle_list_chat_memory(list_call)
    assert listed["ok"] is True
    assert listed["result"]["total"] == 1
    assert listed["result"]["records"][0]["type"] == "preference"
