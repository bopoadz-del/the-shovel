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
    provenance: str = "turn-1",
) -> Dict[str, Any]:
    data: Dict[str, Any] = {"type": type_, "content": content, "provenance": provenance}
    return shovel_memory.save_record(project_id, user_id, data)


@pytest.mark.parametrize(
    "type_,content",
    [
        ("preference", "always show rates in AED"),
        ("user_correction", "the client prefers email over chat"),
    ],
)
def test_save_and_list_record(type_, content):
    rec = _save("proj-1", "user-a", type_, content)
    assert rec["type"] == type_
    assert rec["content"] == content
    assert rec["user_id"] == "user-a"
    assert rec["id"]
    listed = shovel_memory.list_records("proj-1", "user-a")
    assert len(listed) == 1
    assert listed[0]["id"] == rec["id"]


@pytest.mark.parametrize(
    "writer,reader,content",
    [
        ("user-a", "user-b", "pref for a"),
        ("user-c", "user-d", "pref for c"),
    ],
)
def test_list_filters_by_user(writer, reader, content):
    _save("proj-1", writer, "preference", content)
    _save("proj-1", reader, "preference", "pref for " + reader)
    listed = shovel_memory.list_records("proj-1", writer)
    assert len(listed) == 1
    assert listed[0]["content"] == content
    assert len(shovel_memory.list_records("proj-1", reader)) == 1
    assert shovel_memory.list_records("proj-1", "user-nobody") == []


@pytest.mark.parametrize("empty_user", ["", None])
def test_list_records_without_user_returns_empty(empty_user):
    """The empty-user guard in list_records must fire."""
    _save("proj-1", "user-a", "preference", "pref A")
    assert shovel_memory.list_records("proj-1", empty_user) == []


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


@pytest.mark.parametrize(
    "new_type,new_content",
    [
        ("user_correction", "corrected wording"),
        ("preference", "revised preference wording"),
    ],
)
def test_update_full_replace(new_type, new_content):
    rec = _save("proj-1", "user-a", "preference", "first wording")
    updated = shovel_memory.update_record(
        "proj-1", "user-a", rec["id"],
        {"type": new_type, "content": new_content, "provenance": "turn-2"},
    )
    assert updated["id"] == rec["id"]
    assert updated["type"] == new_type
    assert updated["content"] == new_content
    assert updated["created_at"] == rec["created_at"]
    assert updated["updated_at"] >= rec["updated_at"]


def test_update_refuses_figures_for_non_preference():
    rec = _save("proj-1", "user-a", "preference", "plain text")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.update_record(
            "proj-1", "user-a", rec["id"],
            {"type": "user_correction", "content": "the value is 99", "provenance": "turn-2"},
        )


@pytest.mark.parametrize("content", ["to delete", "also to delete"])
def test_delete_soft_delete(content):
    rec = _save("proj-1", "user-a", "preference", content)
    deleted = shovel_memory.delete_record("proj-1", "user-a", rec["id"])
    assert deleted["deleted"] is True
    assert len(shovel_memory.list_records("proj-1", "user-a")) == 0
    assert len(shovel_memory.list_records("proj-1", "user-a", include_deleted=True)) == 1


def test_delete_wrong_user_fails():
    rec = _save("proj-1", "user-a", "preference", "private")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.delete_record("proj-1", "user-b", rec["id"])


@pytest.mark.parametrize(
    "noise,match,query",
    [
        ("use blue for headings", "show rebar quantities by diameter", "what about rebar"),
        ("file the letters by date", "paint colour schedule is on sheet A-201", "which paint colour"),
    ],
)
def test_relevance_sorts_by_query_match(noise, match, query):
    _save("proj-1", "user-a", "preference", noise)
    match_rec = _save("proj-1", "user-a", "preference", match)
    result = shovel_memory.relevant_records("proj-1", "user-a", query)
    assert result["records"][0]["id"] == match_rec["id"]


@pytest.mark.parametrize("max_records", [2, 5])
def test_relevance_cap_respects_max_records(max_records, monkeypatch):
    monkeypatch.setenv("SHOVEL_MEMORY_MAX_RECORDS", str(max_records))
    for i in range(10):
        _save("proj-1", "user-a", "preference", f"preference number {i}")
    result = shovel_memory.relevant_records("proj-1", "user-a", "preference")
    assert result["shown"] == max_records
    assert result["total"] == 10


@pytest.mark.parametrize(
    "content,changed_fp",
    [
        ("current milestone is slab pour", "identity-after-change-a"),
        ("current milestone is frame complete", "identity-after-change-b"),
    ],
)
def test_stale_verified_state_is_excluded(content, changed_fp):
    """State records carry the server identity at save time; a different
    current fingerprint marks them stale, a matching one keeps them."""
    rec = _save("proj-1", "user-a", "verified_project_state", content)
    kept = shovel_memory.relevant_records("proj-1", "user-a", "milestone",
                                          current_fingerprint=rec["fingerprint"])
    assert [r["id"] for r in kept["records"]] == [rec["id"]]
    assert kept["stale_excluded"] == 0
    stale = shovel_memory.relevant_records("proj-1", "user-a", "milestone",
                                           current_fingerprint=changed_fp)
    assert stale["records"] == []
    assert stale["stale_excluded"] == 1


@pytest.mark.parametrize(
    "type_,word",
    [
        ("preference", "preference"),
        ("user_correction", "correction"),
    ],
)
def test_default_max_records_applies_without_env_override(type_, word, monkeypatch):
    """The shipped default cap (no SHOVEL_MEMORY_MAX_RECORDS) is what the PR claims."""
    monkeypatch.delenv("SHOVEL_MEMORY_MAX_RECORDS", raising=False)
    monkeypatch.delenv("SHOVEL_MEMORY_MAX_BYTES", raising=False)
    assert shovel_memory.DEFAULT_MAX_RECORDS == 20
    for i in range(25):
        suffix = chr(97 + (i // 26)) + chr(97 + i % 26)
        _save("proj-1", "user-a", type_, f"default cap {word} entry {suffix}")
    result = shovel_memory.relevant_records("proj-1", "user-a", word)
    assert result["shown"] == 20
    assert result["total"] == 25
    assert len(result["records"]) == 20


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


@pytest.mark.parametrize("empty_user", ["", None])
def test_save_refuses_empty_user(empty_user):
    with pytest.raises(shovel_memory.MemoryError, match="needs a user"):
        _save("proj-1", empty_user, "preference", "pref A")


@pytest.mark.parametrize("empty_user", ["", None])
def test_update_refuses_empty_user(empty_user):
    rec = _save("proj-1", "user-a", "preference", "pref A")
    with pytest.raises(shovel_memory.MemoryError, match="needs a user"):
        shovel_memory.update_record(
            "proj-1", empty_user, rec["id"],
            {"type": "preference", "content": "pref B", "provenance": "t2"},
        )


@pytest.mark.parametrize("bad_id", ["no-such-id", "0" * 16])
def test_update_missing_record_refused(bad_id):
    """update_record must raise, not return None, when no active record matches."""
    _save("proj-1", "user-a", "preference", "pref A")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.update_record(
            "proj-1", "user-a", bad_id,
            {"type": "preference", "content": "pref B", "provenance": "t2"},
        )


@pytest.mark.parametrize("empty_user", ["", None])
def test_delete_refuses_empty_user(empty_user):
    rec = _save("proj-1", "user-a", "preference", "pref A")
    with pytest.raises(shovel_memory.MemoryError, match="needs a user"):
        shovel_memory.delete_record("proj-1", empty_user, rec["id"])


@pytest.mark.parametrize("payload", ['{"records": "not-a-list"}', '["not a dict"]'])
def test_load_registry_refuses_bad_shape(payload, tmp_path):
    """_load_registry: a registry that is not a dict with a records list is refused."""
    path = tmp_path / "projects" / "proj-1" / "shovel_memory.json"
    path.parent.mkdir(parents=True)
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.list_records("proj-1", "user-a")


@pytest.mark.parametrize("payload", ["{not json", '{"records": ['])
def test_load_registry_refuses_invalid_json(payload, tmp_path):
    """_load_registry: a corrupt registry file is refused, never silently reset."""
    path = tmp_path / "projects" / "proj-1" / "shovel_memory.json"
    path.parent.mkdir(parents=True)
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.list_records("proj-1", "user-a")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,total",
    [
        ("always answer in metric units", 1),
        ("always cite the sheet revision", 1),
    ],
)
async def test_tool_handler_public_path(content, total):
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
        args={"type": "preference", "content": content},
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
    assert listed["result"]["total"] == total
    assert listed["result"]["records"][0]["type"] == "preference"
    assert listed["result"]["records"][0]["content"] == content


@pytest.mark.parametrize("known", sorted(shovel_memory.RECORD_TYPES))
def test_type_validator_accepts_each_known_type(known):
    """_type_allowed: every known type passes validation."""
    rec = _save("proj-1", "user-a", known, "plain wording", provenance="t-" + known)
    assert rec["type"] == known


@pytest.mark.parametrize("bad", ["note", "PREFERENCE"])
def test_type_validator_rejects_unknown_type(bad):
    """_type_allowed: an unknown type is refused."""
    with pytest.raises(shovel_memory.MemoryError):
        _save("proj-1", "user-a", bad, "plain wording")


@pytest.mark.parametrize("type_", ["user_correction", "verified_project_state"])
def test_figure_rule_refuses_digits_for_non_preference(type_):
    """_content_no_figures_unless_preference: digits refused outside preference."""
    with pytest.raises(shovel_memory.MemoryError):
        _save("proj-1", "user-a", type_, "revision 3 of the note")
    rec = _save("proj-1", "user-a", type_, "no digits here", provenance="t2")
    assert rec["type"] == type_


@pytest.mark.parametrize("content", ["revision 3 of the note", "cap at 250 mm"])
def test_figure_rule_allows_digits_in_preference(content):
    """_content_no_figures_unless_preference: preference may carry digits."""
    rec = _save("proj-1", "user-a", "preference", content)
    assert rec["content"] == content


@pytest.mark.parametrize("user", ["user-a", "user-b"])
def test_record_count_tracks_saves_and_deletes(user):
    assert shovel_memory.record_count("proj-1", user) == 0
    first = _save("proj-1", user, "preference", "first pref for " + user)
    _save("proj-1", user, "preference", "second pref for " + user)
    assert shovel_memory.record_count("proj-1", user) == 2
    shovel_memory.delete_record("proj-1", user, first["id"])
    assert shovel_memory.record_count("proj-1", user) == 1
    assert shovel_memory.record_count("proj-other", user) == 0


@pytest.mark.parametrize(
    "content,expected_tail",
    [
        ("line one\nline two", "line one line two"),
        ("word " * 60, "..."),
    ],
)
def test_one_line_flattens_and_truncates(content, expected_tail):
    row = {"type": "preference", "content": content}
    line = shovel_memory._one_line(row)
    assert line.startswith("- [preference] ")
    assert "\n" not in line
    assert line.endswith(expected_tail)


@pytest.mark.parametrize(
    "project_id,user_id",
    [(None, "user-a"), ("proj-1", None), ("", "user-a"), ("proj-1", "")],
)
def test_context_block_needs_project_and_user(project_id, user_id):
    _save("proj-1", "user-a", "preference", "answer in British English")
    assert shovel_memory.build_context_block(project_id, user_id, "anything") is None


def _memory_call(name, args, conversation_id="conv-tool", project_id="proj-tool"):
    from app.agents.core.tool_registry import ToolCall

    return ToolCall(
        agent=None,
        name=name,
        args=args,
        project_id=project_id,
        conversation_id=conversation_id,
        user_message="memory turn",
    )


def _fresh_conversation():
    from app.core import agent_memory

    agent_memory.init_db()
    agent_memory.get_or_create_conversation(
        "conv-tool", "base", project_id="proj-tool", owner_id="user-tool"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["always answer in metric units", "cite the sheet revision"])
async def test_tool_save_ignores_model_supplied_fingerprint(content):
    """handle_save_chat_memory never stores a model-supplied fingerprint;
    the stored value is the server-side project identity (None for a fresh project)."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    call = _memory_call(
        "save_chat_memory",
        {"type": "verified_project_state", "content": content, "fingerprint": "model-invented"},
    )
    saved = await shovel_memory_tools.handle_save_chat_memory(call)
    assert saved["ok"] is True
    stored = shovel_memory.list_records("proj-tool", "user-tool")
    assert len(stored) == 1
    assert stored[0]["fingerprint"] != "model-invented"
    assert stored[0]["fingerprint"] == shovel_memory.current_fingerprint("proj-tool")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler_name,args",
    [
        ("save_chat_memory", {"type": "preference", "content": "plain pref"}),
        ("update_chat_memory", {"id": "x", "type": "preference", "content": "plain pref"}),
        ("delete_chat_memory", {"id": "x"}),
    ],
)
async def test_tool_without_conversation_errors(handler_name, args):
    """_user_id / _error_result: no conversation -> ok False naming the cause."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    handler = getattr(shovel_memory_tools, f"handle_{handler_name}")
    result = await handler(_memory_call(handler_name, args, conversation_id=""))
    assert result is not None
    assert result["ok"] is False
    assert "conversation" in result["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "new_content",
    ["corrected wording one", "corrected wording two"],
)
async def test_tool_update_full_replace(new_content):
    """handle_update_chat_memory replaces content by id and recomputes the
    fingerprint server-side (never from the model's args)."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    saved = await shovel_memory_tools.handle_save_chat_memory(
        _memory_call("save_chat_memory", {"type": "preference", "content": "first wording"})
    )
    rec_id = saved["result"]["id"]
    updated = await shovel_memory_tools.handle_update_chat_memory(
        _memory_call(
            "update_chat_memory",
            {"id": rec_id, "type": "preference", "content": new_content,
             "fingerprint": "model-invented"},
        )
    )
    assert updated["ok"] is True
    stored = shovel_memory.list_records("proj-tool", "user-tool")
    assert len(stored) == 1
    assert stored[0]["content"] == new_content
    assert stored[0]["fingerprint"] is None  # preference records carry no fingerprint


@pytest.mark.asyncio
@pytest.mark.parametrize("content", ["pref to remove one", "pref to remove two"])
async def test_tool_delete_removes_record(content):
    """handle_delete_chat_memory soft-deletes through the real entry point."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    saved = await shovel_memory_tools.handle_save_chat_memory(
        _memory_call("save_chat_memory", {"type": "preference", "content": content})
    )
    rec_id = saved["result"]["id"]
    deleted = await shovel_memory_tools.handle_delete_chat_memory(
        _memory_call("delete_chat_memory", {"id": rec_id})
    )
    assert deleted["ok"] is True
    assert deleted["result"]["deleted"] == rec_id
    assert shovel_memory.list_records("proj-tool", "user-tool") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content,doc_name,email",
    [
        ("the mobilisation milestone is confirmed", "WTR-2241 addendum.pdf",
         "memory-owner-one@example.invalid"),
        ("the piling subcontract award is confirmed", "KLD-8830 instruction.pdf",
         "memory-owner-two@example.invalid"),
    ],
)
async def test_state_record_goes_stale_through_real_path(content, doc_name, email):
    """Real path: tool save stamps the server identity; injection keeps the
    record while the identity matches and drops it once the project identity
    changes; a full-replace update re-stamps it and it is injected again."""
    from app.agents.base import shovel_memory_tools
    from app.agents.core.tool_registry import ToolCall
    from app.core import agent_memory, projects, users

    users.init_db()
    uid = users.create_user(email, "memory-test-pw")["id"]
    project = projects.create_project("memory real path", user_id=uid)
    pid = project["id"]
    agent_memory.init_db()
    agent_memory.get_or_create_conversation(
        "conv-real", "base", project_id=pid, owner_id=uid
    )
    saved = await shovel_memory_tools.handle_save_chat_memory(
        ToolCall(
            agent=None,
            name="save_chat_memory",
            args={"type": "verified_project_state", "content": content},
            project_id=pid,
            conversation_id="conv-real",
            user_message="remember this",
        )
    )
    assert saved["ok"] is True
    rec_id = saved["result"]["id"]

    def injected_block() -> str | None:
        return shovel_memory.build_context_block(
            pid, uid, content,
            current_fingerprint=shovel_memory.current_fingerprint(pid),
        )

    fresh_block = injected_block()
    assert fresh_block is not None
    assert content in fresh_block

    projects.add_document(pid, doc_name)
    changed_fp = shovel_memory.current_fingerprint(pid)
    stored = shovel_memory.list_records(pid, uid)[0]
    assert changed_fp is not None
    assert changed_fp != stored["fingerprint"]
    stale_block = injected_block()
    # Stale-on-read (08:08Z order): the stale record is excluded from
    # injection but still counted in the total line.
    assert stale_block is not None
    assert content not in stale_block
    assert "You hold 0 of 1 memory records; 1 stale excluded." in stale_block

    updated = await shovel_memory_tools.handle_update_chat_memory(
        ToolCall(
            agent=None,
            name="update_chat_memory",
            args={"id": rec_id, "type": "verified_project_state", "content": content},
            project_id=pid,
            conversation_id="conv-real",
            user_message="refresh this",
        )
    )
    assert updated["ok"] is True
    restamped = shovel_memory.list_records(pid, uid)[0]
    assert restamped["fingerprint"] == changed_fp
    refreshed_block = injected_block()
    assert refreshed_block is not None
    assert content in refreshed_block


@pytest.mark.parametrize("bad_id", [None, ""])
def test_current_fingerprint_needs_project_id(bad_id, monkeypatch):
    """current_fingerprint: no project id -> None, and the store is never read."""
    from app.core import projects

    projects._ensure_db()

    def _boom():
        raise AssertionError("store must not be read without a project id")

    monkeypatch.setattr(projects, "SessionLocal", _boom)
    assert shovel_memory.current_fingerprint(bad_id) is None


@pytest.mark.parametrize("project_id", ["proj-absent-one", "proj-absent-two"])
def test_current_fingerprint_none_for_unknown_project(project_id):
    """current_fingerprint: a project with no row has no identity."""
    from app.core import projects

    projects._ensure_db()
    assert shovel_memory.current_fingerprint(project_id) is None


@pytest.mark.parametrize(
    "email,name",
    [
        ("fp-owner-one@example.invalid", "fingerprint stable project one"),
        ("fp-owner-two@example.invalid", "fingerprint stable project two"),
    ],
)
def test_current_fingerprint_stable_once_derived(email, name):
    """current_fingerprint: once the identity set is derived, later reads
    return the same stored value without re-deriving."""
    from app.core import projects, users

    users.init_db()
    uid = users.create_user(email, "memory-test-pw")["id"]
    pid = projects.create_project(name, user_id=uid)["id"]
    first = shovel_memory.current_fingerprint(pid)
    assert first is not None
    assert shovel_memory.current_fingerprint(pid) == first


@pytest.mark.parametrize(
    "raw_identity",
    ['"a plain string, not a set"', "{not json at all"],
)
def test_current_fingerprint_unusable_stored_set_is_rederived(raw_identity):
    """current_fingerprint: a stored identity that is not a JSON object with a
    derived set is treated as absent and re-derived, never returned raw."""
    from sqlalchemy import update

    from app.core import projects, users
    from app.core.models import Project

    users.init_db()
    uid = users.create_user("fp-raw@example.invalid", "memory-test-pw")["id"]
    pid = projects.create_project("fingerprint raw stored project", user_id=uid)["id"]
    projects._ensure_db()
    with projects.SessionLocal() as session:
        session.execute(update(Project).where(Project.id == pid).values(identity=raw_identity))
        session.commit()
    value = shovel_memory.current_fingerprint(pid)
    assert value != raw_identity
    assert value is not None
    assert '"derived"' in value


@pytest.mark.parametrize("store_error", ["store down one", "store down two"])
def test_current_fingerprint_store_failure_is_memory_error(store_error, monkeypatch):
    """current_fingerprint: a store failure raises MemoryError naming the cause,
    never silently returns None."""
    from app.core import projects

    projects._ensure_db()

    def _boom():
        raise RuntimeError(store_error)

    monkeypatch.setattr(projects, "SessionLocal", _boom)
    with pytest.raises(shovel_memory.MemoryError, match="store down"):
        shovel_memory.current_fingerprint("proj-1")


@pytest.mark.parametrize(
    "saved_sha,current_sha",
    [
        ("brief-sha-a", "brief-sha-b"),
        ("brief-sha-c", None),
    ],
)
def test_a_brief_hash_mismatch_is_stale_and_counted(saved_sha, current_sha):
    """A record that references a brief is stale once the current brief hash
    differs (or there is no current brief); it is excluded and counted."""
    rec = shovel_memory.save_record(
        "proj-1", "user-a",
        {"type": "preference", "content": "brief-linked preference", "provenance": "turn-1"},
        brief_sha=saved_sha,
    )
    assert rec["brief_sha"] == saved_sha
    fresh = _save("proj-1", "user-a", "preference", "unlinked preference")
    result = shovel_memory.relevant_records("proj-1", "user-a", "preference",
                                            current_brief_sha=current_sha)
    assert [r["id"] for r in result["records"]] == [fresh["id"]]
    assert result["stale_excluded"] == 1
    assert result["total"] == 2
    kept = shovel_memory.relevant_records("proj-1", "user-a", "preference",
                                          current_brief_sha=saved_sha)
    assert {r["id"] for r in kept["records"]} == {rec["id"], fresh["id"]}
    assert kept["stale_excluded"] == 0


@pytest.mark.parametrize("changed_fp", ["identity-x", "identity-y"])
def test_the_total_line_counts_stale_fingerprint_records(changed_fp):
    """Stale fingerprint records are excluded from injection but counted in
    the total line: 'you hold X of Y; Z stale excluded'."""
    stale_rec = _save("proj-1", "user-a", "verified_project_state", "current milestone is X")
    fresh = _save("proj-1", "user-a", "preference", "answer in British English")
    block = shovel_memory.build_context_block(
        "proj-1", "user-a", "milestone answer", current_fingerprint=changed_fp)
    assert block is not None
    assert "You hold 1 of 2 memory records; 1 stale excluded." in block
    assert fresh["content"] in block
    assert stale_rec["content"] not in block


def test_the_block_survives_when_every_record_is_stale():
    _save("proj-1", "user-a", "verified_project_state", "current milestone is Y")
    block = shovel_memory.build_context_block(
        "proj-1", "user-a", "milestone", current_fingerprint="a-different-identity")
    assert block is not None
    assert "You hold 0 of 1 memory records; 1 stale excluded." in block
    assert "milestone is Y" not in block


# --- notebook record classes: source_note and user_choice -------------------


@pytest.mark.parametrize("plain,with_figure", [
    ("the working week is stated in the contract particulars", "the shift is 9 hours"),
    ("the holidays are on the programme calendar", "the duration is 2.5 weeks"),
])
def test_source_note_is_a_record_type_and_refuses_figures(plain, with_figure):
    rec = _save("proj-1", "user-a", "source_note", plain)
    assert rec["type"] == "source_note"
    assert rec["content"] == plain
    with pytest.raises(shovel_memory.MemoryError):
        _save("proj-1", "user-a", "source_note", with_figure)


@pytest.mark.parametrize("content", [
    "concrete rates are in BOQ rev 3",
    "slab areas are on drawing A-101",
    "the deflection clause is 4.2.1 in the conditions",
    "the levels are on page 12 of the survey report",
])
def test_a_source_note_saves_a_document_identifier(content):
    """A locator is not a figure: a revision, a drawing number, a clause
    number. Their digits name where the figure lives; the note holds no
    value."""
    rec = _save("proj-1", "user-a", "source_note", content)
    assert rec["content"] == content


@pytest.mark.parametrize("content,figure", [
    ("the slab is 300 mm", "300"),
    ("the rate is SAR 12,000 per day", "12,000"),
    ("the excavation is 2.5 deep", "2.5"),
    ("the shift is 9 hours", "9"),
])
def test_a_source_note_refuses_a_value_and_names_it(content, figure):
    """A value -- a figure with a unit or a currency, or written as a
    measured quantity -- is refused, and the refusal names the figure."""
    with pytest.raises(shovel_memory.MemoryError) as excinfo:
        _save("proj-1", "user-a", "source_note", content)
    assert figure in str(excinfo.value)


@pytest.mark.parametrize("content,figure", [
    ("of the two sourced shifts the user chose 8 hours", "8"),
    ("the user chose 6 working days a week", "6"),
])
def test_user_choice_is_a_record_type_and_may_carry_the_users_figure(content, figure):
    rec = _save("proj-1", "user-a", "user_choice", content)
    assert rec["type"] == "user_choice"
    assert figure in rec["content"]


@pytest.mark.parametrize("type_,content,refused", [
    ("source_note", "the shift is 9 hours", True),
    ("source_note", "the shift is on drawing A-101", False),
    ("user_choice", "the user chose 9 hours", False),
    ("fact", "the calendar is in the programme", False),
])
def test_the_figure_validator_refuses_or_returns_the_content(type_, content, refused):
    """The ``content`` validator, called by name: a refused figure raises;
    an allowed content comes back unchanged (never dropped or replaced)."""
    class _Info:
        data = {"type": type_}

    check = shovel_memory.MemoryRecord._content_no_figures_unless_user_stated
    if refused:
        with pytest.raises(ValueError):
            check(content, _Info())
    else:
        assert check(content, _Info()) == content


@pytest.mark.parametrize("content", ["the user chose 8 hours", "the rate is 12.5"])
def test_update_to_source_note_with_a_figure_is_refused(content):
    rec = _save("proj-1", "user-a", "user_choice", "the user chose 8 hours")
    with pytest.raises(shovel_memory.MemoryError):
        shovel_memory.update_record(
            "proj-1", "user-a", rec["id"],
            {"type": "source_note", "content": content,
             "provenance": "turn-2"},
        )


def test_only_the_users_own_statements_may_hold_a_digit():
    # Every class outside the user-stated set must refuse a figure, so a new
    # class cannot slip figures into memory by default. A source_note refuses
    # the figure by its value form (its locators carry digits legitimately);
    # the other classes refuse any digit.
    assert shovel_memory.FIGURE_ALLOWED_TYPES <= shovel_memory.RECORD_TYPES
    for type_ in shovel_memory.RECORD_TYPES - shovel_memory.FIGURE_ALLOWED_TYPES:
        probe = "a value of 42 mm" if type_ == "source_note" else "a value of 42"
        with pytest.raises(shovel_memory.MemoryError):
            _save("proj-1", "user-a", type_, probe)


@pytest.mark.parametrize("content,query", [
    ("the user chose the shorter shift", "shift"),
    ("the user chose the second rate", "rate"),
])
def test_context_block_tells_the_model_a_user_choice_is_the_users(content, query):
    _save("proj-1", "user-a", "user_choice", content)
    block = shovel_memory.build_context_block("proj-1", "user-a", query)
    assert "[user_choice]" in block
    assert "the user chose it" in block


@pytest.mark.parametrize("type_,content", [
    ("source_note", "the calendar is in the programme"),
    ("user_correction", "the reviewer is not the checker"),
])
def test_context_block_without_a_user_choice_is_unchanged(type_, content):
    _save("proj-1", "user-a", type_, content)
    block = shovel_memory.build_context_block("proj-1", "user-a", content)
    assert f"[{type_}]" in block
    assert "the user chose it" not in block


def test_the_tool_note_names_every_record_type():
    from app.agents.base.shovel_memory_tools import MEMORY_RECORDS_ARE
    for type_ in shovel_memory.RECORD_TYPES:
        assert f"'{type_}'" in MEMORY_RECORDS_ARE


# ── chat-scoped scratch section ─────────────────────────────────────────────


def _scratch(project_id: str, user_id: str, conversation_id: str,
             content: str, type_: str = "source_note") -> Dict[str, Any]:
    data: Dict[str, Any] = {"type": type_, "content": content, "provenance": "turn-1"}
    return shovel_memory.save_record(project_id, user_id, data,
                                     conversation_id=conversation_id)


@pytest.mark.parametrize("own,other", [("ws-p1-1", "ws-p1-2"), ("ws-p2-7", None)])
def test_a_scratch_note_is_shown_only_in_its_own_chat(own, other):
    _scratch("proj-1", "user-a", own, "the calendar is on the programme cover")
    mine = shovel_memory.build_context_block("proj-1", "user-a", "calendar",
                                             conversation_id=own)
    assert "[source_note, this chat]" in mine
    assert "gone when the chat ends" in mine
    # Neither shown nor counted anywhere else: no block at all.
    assert shovel_memory.build_context_block("proj-1", "user-a", "calendar",
                                             conversation_id=other) is None


@pytest.mark.parametrize("ending,kept", [("ws-p1-1", "ws-p1-2"), ("ws-p1-9", "ws-p1-3")])
def test_clearing_a_chat_removes_only_its_scratch(ending, kept):
    _scratch("proj-1", "user-a", ending, "the crews are in the daily reports")
    _scratch("proj-1", "user-b", ending, "the rates are in the bill")
    _scratch("proj-1", "user-a", kept, "the holidays are in the contract")
    _save("proj-1", "user-a", "preference", "answer in short lines")
    assert shovel_memory.clear_chat_scratch("proj-1", ending) == 2
    left = shovel_memory.list_records("proj-1", "user-a", include_deleted=True)
    assert sorted(r["content"] for r in left) == [
        "answer in short lines", "the holidays are in the contract"]
    assert shovel_memory.clear_chat_scratch("proj-1", ending) == 0


@pytest.mark.parametrize("content", ["a value of 42 mm", "the rate is 2.5 per hour"])
def test_a_scratch_note_keeps_the_figure_rule(content):
    with pytest.raises(shovel_memory.MemoryError):
        _scratch("proj-1", "user-a", "ws-p1-1", content)


@pytest.mark.parametrize("conversation_id", ["ws-p1-1", "ws-p1-2"])
def test_an_update_keeps_the_record_in_its_chat(conversation_id):
    rec = _scratch("proj-1", "user-a", conversation_id, "the bill is the rate source")
    shovel_memory.update_record("proj-1", "user-a", rec["id"], {
        "type": "source_note", "content": "the daily reports hold the crews",
        "provenance": "turn-2"})
    assert shovel_memory.clear_chat_scratch("proj-1", conversation_id) == 1


@pytest.mark.parametrize("project_id,conversation_id", [("proj-1", None), ("proj-1", ""), (None, "ws-p1-1")])
def test_clearing_without_a_chat_or_project_removes_nothing(project_id, conversation_id):
    """No chat named means no scratch to clear: the project's own records
    (which carry no conversation id) must never be taken for scratch."""
    _save("proj-1", "user-a", "preference", "answer in short lines")
    _scratch("proj-1", "user-a", "ws-p1-1", "the calendar is in the programme")
    assert shovel_memory.clear_chat_scratch(project_id, conversation_id) == 0
    left = shovel_memory.list_records("proj-1", "user-a", include_deleted=True)
    assert len(left) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("scope", ["everywhere", "session"])
async def test_the_save_tool_refuses_an_unknown_scope(scope):
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    result = await shovel_memory_tools.handle_save_chat_memory(_memory_call(
        "save_chat_memory",
        {"type": "source_note", "content": "the calendar is in the programme", "scope": scope}))
    assert result["ok"] is False
    assert "scope" in result["result"]["error"]
    assert shovel_memory.list_records("proj-tool", "user-tool") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("scope,expected", [("chat", "chat"), ("project", "project"), (None, "project")])
async def test_the_save_tool_files_the_record_under_its_scope(scope, expected):
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    args = {"type": "source_note", "content": "the calendar is in the programme"}
    if scope is not None:
        args["scope"] = scope
    saved = await shovel_memory_tools.handle_save_chat_memory(_memory_call("save_chat_memory", args))
    assert saved["ok"] is True
    assert saved["result"]["scope"] == expected
    removed = shovel_memory.clear_chat_scratch("proj-tool", "conv-tool")
    assert removed == (1 if expected == "chat" else 0)


@pytest.mark.parametrize("ending", ["clear_conversation", "delete_conversation"])
def test_the_chat_ending_clears_its_scratch(ending):
    import uuid
    from app.core import agent_memory
    project_id = uuid.uuid4().hex
    conversation_id = f"ws-{project_id}-1"
    agent_memory.get_or_create_conversation(conversation_id, "project-assistant", project_id)
    _scratch(project_id, "user-a", conversation_id, "the shifts are in the profile")
    _save(project_id, "user-a", "preference", "answer in short lines")
    getattr(agent_memory, ending)(conversation_id)
    left = shovel_memory.list_records(project_id, "user-a", include_deleted=True)
    assert [r["content"] for r in left] == ["answer in short lines"]


@pytest.mark.parametrize("type_,content", [
    ("preference", "answer in short lines"),
    ("source_note", "the calendar is in the programme"),
])
def test_without_scratch_the_block_has_no_chat_line(type_, content):
    _save("proj-1", "user-a", type_, content)
    block = shovel_memory.build_context_block("proj-1", "user-a", content,
                                              conversation_id="ws-p1-1")
    assert block == shovel_memory.build_context_block("proj-1", "user-a", content)
    assert "this chat" not in block


# ── a user_choice holds only a figure this conversation has seen ────────────


def _choice_call(content: str, user_message: str, history=None,
                 conversation_id: str = "conv-tool"):
    from app.agents.core.tool_registry import ToolCall

    return ToolCall(
        agent=None,
        name="save_chat_memory",
        args={"type": "user_choice", "content": content},
        project_id="proj-tool",
        conversation_id=conversation_id,
        user_message=user_message,
        history=history,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("user_message,content", [
    ("I want 8 hours shifts from next month", "the user chose 8 hours"),
    ("use 6 working days a week", "the user chose 6 working days"),
])
async def test_a_figure_the_user_typed_is_saved(user_message, content):
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    result = await shovel_memory_tools.handle_save_chat_memory(
        _choice_call(content, user_message))
    assert result["ok"] is True, result
    assert shovel_memory.list_records("proj-tool", "user-tool")[0]["content"] == content


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,user_message,content", [
    ("The sources give 8 hours or 10 hours; which do you want?",
     "the first one", "the user chose 8 hours"),
    ("Two rates came back: 12.5 and 15 per day.",
     "take the lower", "the user chose 12.5"),
])
async def test_a_figure_from_an_answer_the_user_was_shown_is_saved(answer, user_message, content):
    """The user may pick a figure the model LISTED, without typing it: the
    figure was shown in an answer of this same chat."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    history = [{"role": "user", "content": "what are the options?"},
               {"role": "assistant", "content": answer}]
    result = await shovel_memory_tools.handle_save_chat_memory(
        _choice_call(content, user_message, history))
    assert result["ok"] is True, result
    assert shovel_memory.list_records("proj-tool", "user-tool")[0]["content"] == content


@pytest.mark.asyncio
@pytest.mark.parametrize("content,figure", [
    ("the user chose 12000 per day", "12000"),
    ("the user chose 42.5", "42.5"),
])
async def test_a_figure_nowhere_in_the_conversation_is_refused(content, figure):
    """A figure that is in neither the user's messages nor an answer the user
    was shown is refused, plainly, naming the figure; nothing is saved."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    result = await shovel_memory_tools.handle_save_chat_memory(
        _choice_call(content, "memory turn"))
    assert result["ok"] is False
    assert figure in result["result"]["error"]
    assert shovel_memory.list_records("proj-tool", "user-tool") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("content,figure", [
    ("the user chose 9 hours", "9"),
    ("the user chose 7.5 per shift", "7.5"),
])
async def test_a_figure_from_another_chat_is_refused(content, figure):
    """The same figure saved in one chat (the user typed it there) is still
    refused in another chat that has never seen it."""
    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    # Chat conv-tool: the user types the figure; the save stands.
    result = await shovel_memory_tools.handle_save_chat_memory(
        _choice_call(content, f"we agreed {figure} here"))
    assert result["ok"] is True, result
    # Chat conv-other: the figure is nowhere in THIS conversation.
    from app.core import agent_memory
    agent_memory.get_or_create_conversation(
        "conv-other", "base", project_id="proj-tool", owner_id="user-tool")
    result = await shovel_memory_tools.handle_save_chat_memory(
        _choice_call(content, "memory turn", conversation_id="conv-other"))
    assert result["ok"] is False
    assert figure in result["result"]["error"]
    saved = shovel_memory.list_records("proj-tool", "user-tool")
    assert len(saved) == 1  # only the first chat's record


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,content,figure", [
    ("The sources give 8 hours or 10 hours; which do you want?", "the user chose 8 hours", "8"),
    ("Two rates came back: 12.5 and 15 per day.", "the user chose 12.5", "12.5"),
])
async def test_a_delegated_turn_cannot_vouch_for_a_figure(answer, content, figure):
    """The same history and the same save: in the user's own turn the answer
    was shown to the user, so the figure may be chosen and the save stands;
    in a delegated turn nothing in the call is the user's or was shown to the
    user, so the figure is from nowhere and is refused."""
    import dataclasses

    from app.agents.base import shovel_memory_tools

    _fresh_conversation()
    history = [{"role": "user", "content": "what are the options?"},
               {"role": "assistant", "content": answer}]
    delegated = dataclasses.replace(_choice_call(content, "take the first", history), depth=1)
    refused = await shovel_memory_tools.handle_save_chat_memory(delegated)
    assert refused["ok"] is False
    assert figure in refused["result"]["error"]
    assert shovel_memory.list_records("proj-tool", "user-tool") == []

    saved = await shovel_memory_tools.handle_save_chat_memory(
        _choice_call(content, "take the first", history))
    assert saved["ok"] is True, saved
    assert shovel_memory.list_records("proj-tool", "user-tool")[0]["content"] == content


# ── update and delete keep the chat scope (one chat cannot touch another's) ─


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["update", "delete"])
async def test_another_chat_cannot_touch_a_scratch_record(op):
    from app.agents.base import shovel_memory_tools
    from app.agents.core.tool_registry import ToolCall

    _fresh_conversation()
    from app.core import agent_memory
    agent_memory.get_or_create_conversation(
        "conv-other", "base", project_id="proj-tool", owner_id="user-tool")
    rec = _scratch("proj-tool", "user-tool", "conv-tool",
                   "the shifts are in the profile")
    other = ToolCall(
        agent=None, name=f"{op}_chat_memory",
        args={"id": rec["id"], "type": "source_note",
              "content": "the crews are in the daily report"},
        project_id="proj-tool", conversation_id="conv-other",
        user_message="change it")
    handler = getattr(shovel_memory_tools, f"handle_{op}_chat_memory")
    result = await handler(other)
    assert result["ok"] is False
    assert "no active record" in result["result"]["error"]
    # The record is untouched.
    left = shovel_memory.list_records("proj-tool", "user-tool")
    assert len(left) == 1 and left[0]["content"] == "the shifts are in the profile"
    # Its own chat can.
    own = ToolCall(
        agent=None, name=f"{op}_chat_memory",
        args={"id": rec["id"], "type": "source_note",
              "content": "the crews are in the daily report"},
        project_id="proj-tool", conversation_id="conv-tool",
        user_message="change it")
    result = await handler(own)
    assert result["ok"] is True, result


@pytest.mark.asyncio
@pytest.mark.parametrize("op", ["update", "delete"])
async def test_a_project_record_is_in_scope_from_any_chat(op):
    """The scope check is on scratch only: a project-scoped record stays
    reachable from every chat of its user."""
    from app.agents.base import shovel_memory_tools
    from app.agents.core.tool_registry import ToolCall

    _fresh_conversation()
    from app.core import agent_memory
    agent_memory.get_or_create_conversation(
        "conv-other", "base", project_id="proj-tool", owner_id="user-tool")
    rec = _save("proj-tool", "user-tool", "preference", "answer in short lines")
    call = ToolCall(
        agent=None, name=f"{op}_chat_memory",
        args={"id": rec["id"], "type": "preference",
              "content": "answer in numbered lines"},
        project_id="proj-tool", conversation_id="conv-other",
        user_message="change it")
    handler = getattr(shovel_memory_tools, f"handle_{op}_chat_memory")
    result = await handler(call)
    assert result["ok"] is True, result
