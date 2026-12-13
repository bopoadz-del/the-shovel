"""Validated tools for the Shovel per-project, per-user memory ledger.

The model may author records only through these tools. Every write is
schema-validated, full-replace by id, and soft-deleted. Provenance is the
current turn id, set by the tool - never by the model.
"""
from __future__ import annotations

from typing import Any, Dict

from app.agents.core.tool_registry import ToolCall, tool
from app.core import agent_memory, shovel_memory
from app.core.offload import off_loop
from app.lib.formula_registry import Param


MEMORY_RECORDS_ARE = (
    "Your project/user memory holds short records of five kinds only: "
    "'user_correction' (something the user told you to correct), "
    "'preference' (a way the user wants answers phrased or formatted), "
    "'verified_project_state' (a project fact you have verified), "
    "'source_note' (where a kind of fact is found for this project; no figures), and "
    "'user_choice' (what the user chose when the sources gave more than one). "
    "Each record is context, not evidence: it must never be the source of a "
    "figure in an answer. Figures come from project documents or kernel "
    "computations; a user_choice is cited as the user's choice. "
    "Records are scoped to this project and this user. A record saved with "
    "scope 'chat' is this chat's scratch note: it is shown only in this chat "
    "and is gone when the chat ends.")


def _turn_id(call: ToolCall) -> str:
    """The user turn that authored the record: conversation id + message number."""
    asked = sum(
        1 for m in (call.history or []) if isinstance(m, dict) and m.get("role") == "user"
    )
    return f"{call.conversation_id or ''}#{asked + 1}"


async def _user_id(call: ToolCall) -> str:
    """The owner of the current conversation = the user the memory belongs to."""
    if not call.conversation_id:
        raise shovel_memory.MemoryError("memory tools need a conversation")
    conv = await off_loop(agent_memory.get_conversation, call.conversation_id)
    user_id = (conv or {}).get("owner_id")
    if not user_id:
        raise shovel_memory.MemoryError("memory tools need a user")
    return user_id


def _error_result(call: ToolCall, error: str) -> Dict[str, Any]:
    return {"name": call.name, "ok": False, "result": {"status": "error", "error": error}}


@tool("save_chat_memory", owner="base", display_name="Save chat memory", kind="notes",
      driver=False, driver_instead="write_memory", params={
          "type": Param(label="record type", kind="text", required=True),
          "content": Param(label="what to remember", kind="text", required=True),
          "scope": Param(label="'project' (default) or 'chat'", kind="text", required=False),
      })
async def handle_save_chat_memory(call: ToolCall) -> Dict[str, Any]:
    """Create a new project/user memory record."""
    try:
        user_id = await _user_id(call)
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    args = call.args or {}
    data = {
        "type": args.get("type"),
        "content": args.get("content"),
        "provenance": _turn_id(call),
    }
    scope = str(args.get("scope") or "project").strip().lower()
    if scope not in ("project", "chat"):
        return _error_result(call, "scope must be 'project' or 'chat'")
    try:
        record = await off_loop(
            shovel_memory.save_record, call.project_id or "", user_id, data,
            conversation_id=call.conversation_id if scope == "chat" else None,
        )
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    return {
        "name": call.name,
        "ok": True,
        "result": {"status": "success", "id": record["id"], "type": record["type"],
                   "scope": "chat" if record.get("conversation_id") else "project"},
    }


@tool("update_chat_memory", owner="base", display_name="Update chat memory", kind="notes",
      driver=False, driver_instead="write_memory", params={
          "id": Param(label="record id", kind="text", required=True),
          "type": Param(label="record type", kind="text", required=True),
          "content": Param(label="what to remember", kind="text", required=True),
      })
async def handle_update_chat_memory(call: ToolCall) -> Dict[str, Any]:
    """Replace a whole project/user memory record by id."""
    try:
        user_id = await _user_id(call)
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    args = call.args or {}
    record_id = args.get("id")
    data = {
        "type": args.get("type"),
        "content": args.get("content"),
        "provenance": _turn_id(call),
    }
    try:
        record = await off_loop(
            shovel_memory.update_record, call.project_id or "", user_id, record_id, data
        )
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    return {
        "name": call.name,
        "ok": True,
        "result": {"status": "success", "id": record["id"], "type": record["type"]},
    }


@tool("delete_chat_memory", owner="base", display_name="Delete chat memory", kind="notes",
      driver=False, driver_instead="write_memory", params={
          "id": Param(label="record id", kind="text", required=True),
      })
async def handle_delete_chat_memory(call: ToolCall) -> Dict[str, Any]:
    """Soft-delete a project/user memory record."""
    try:
        user_id = await _user_id(call)
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    record_id = (call.args or {}).get("id")
    try:
        await off_loop(shovel_memory.delete_record, call.project_id or "", user_id, record_id)
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    return {"name": call.name, "ok": True, "result": {"status": "success", "deleted": record_id}}


@tool("list_chat_memory", owner="base", display_name="List chat memory", kind="notes",
      driver=False, params={})
async def handle_list_chat_memory(call: ToolCall) -> Dict[str, Any]:
    """List this user's active project memory records."""
    try:
        user_id = await _user_id(call)
    except shovel_memory.MemoryError as exc:
        return _error_result(call, str(exc))
    records = [
        r for r in await off_loop(shovel_memory.list_records, call.project_id or "", user_id)
        if not r.get("conversation_id") or r.get("conversation_id") == call.conversation_id
    ]
    return {
        "name": call.name,
        "ok": True,
        "result": {
            "status": "success",
            "note": MEMORY_RECORDS_ARE,
            "records": [
                {"id": r["id"], "type": r["type"],
                 "content": r["content"][:200], "updated_at": r["updated_at"],
                 "scope": "chat" if r.get("conversation_id") else "project"}
                for r in records
            ],
            "total": len(records),
        },
    }
