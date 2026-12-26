"""``search_earlier_chats`` and ``read_earlier_chat``: what this user said and
was told in their own earlier chats of the open project.

Both read live through ``app.core.earlier_chats``; the user is the turn's
signed-in user. What they return is notes (``kind="notes"``): never evidence,
never the source of a figure. Both are private: the record of the turn keeps
that they ran, never what they were asked or what they returned.
"""
from __future__ import annotations

from typing import Any, Dict

from app.agents.base.bill_rows import whole
from app.agents.core.tool_registry import ToolCall, tool
from app.core import earlier_chats, features
from app.core.offload import off_loop
from app.core.privileges import caller_user
from app.lib.formula_registry import Param


def _available() -> bool:
    return features.on(earlier_chats.FEATURE.name)


SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_earlier_chats",
        "description": (
            "Find this user's own earlier chats in this project: by words said in them "
            "(query), by date (since, until), or the newest when nothing is given. Returns "
            "each chat's id, title, date and matching passages. Words are matched as "
            "written, so try the other words the user may have used when nothing is found. "
            + earlier_chats.NOTE),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "Words that were said in the chat. Leave out for the newest chats."},
                "since": {"type": "string", "description": "Earliest date, YYYY-MM-DD."},
                "until": {"type": "string", "description": "Latest date, YYYY-MM-DD."},
            },
            "required": [],
            "additionalProperties": False,
        },
    },
}

READ_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_earlier_chat",
        "description": (
            "Read one of this user's own earlier chats in this project, message by message: "
            "who said it, the date, the words, where each figure of an answer came from as "
            "recorded then (figures_from), and what state each document it used is in today "
            "(documents). A long chat comes in parts: read on with from_message set to the "
            "number in next, and start to next_start when it is given. "
            + earlier_chats.NOTE),
        "parameters": {
            "type": "object",
            "properties": {
                "chat": {"type": "string", "description": "The chat's id, from search_earlier_chats."},
                "from_message": {"type": "integer",
                                 "description": "The message number to read from; 1 is the first."},
                "start": {"type": "integer",
                          "description": "Where to begin in that message: next_start of the read before."},
            },
            "required": ["chat"],
            "additionalProperties": False,
        },
    },
}

_WHEN = ("The user refers to an earlier chat, or to something that was said, agreed, worked out "
         "or found before, and this chat does not hold it.")
_WHEN_NOT = ("As the source of a figure or a fact: open the document the chat names, or run the "
             "calculation again. Not for the project's documents themselves, and not for this chat.")


#: A specialist's turn (delegate_to_agent) is not told which chat is being
#: written, and its reply reaches the user's turn as its own work: what it took
#: from an earlier chat could not be left out, nor marked as said there.
NOT_FOR_A_SPECIALIST = ("Earlier chats are read only by the assistant the user is writing to. "
                        "Say in your reply what is needed from them; that assistant can look it up.")


def _result(call: ToolCall, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"name": call.name, "ok": "error" not in result,
            "result": {"status": "error" if "error" in result else "success", **result}}


@tool("search_earlier_chats", stores=False, owner="base", display_name="Earlier chats", kind="notes",
      schema=SEARCH_SCHEMA, available=_available, private=True,
      when_to_use=_WHEN, when_not=_WHEN_NOT,
      params={
          "query": Param(label="words said in the chat", kind="text", required=False),
          "since": Param(label="earliest date", kind="text", required=False),
          "until": Param(label="latest date", kind="text", required=False),
      })
async def handle_search_earlier_chats(call: ToolCall) -> Dict[str, Any]:
    if call.depth:
        return _result(call, {"error": NOT_FOR_A_SPECIALIST})
    args = call.args or {}
    found = await off_loop(
        earlier_chats.find, call.project_id, caller_user(), str(args.get("query") or ""),
        leave_out=call.conversation_id,
        since=str(args.get("since") or "") or None, until=str(args.get("until") or "") or None)
    return _result(call, found)


@tool("read_earlier_chat", stores=False, owner="base", display_name="Earlier chat", kind="notes",
      schema=READ_SCHEMA, available=_available, private=True,
      when_to_use=_WHEN, when_not=_WHEN_NOT,
      params={
          "chat": Param(label="the chat's id", kind="text", required=True),
          "from_message": Param("nr", 1, earlier_chats.MAX_MESSAGE_NUMBER, label="message number to read from",
                                kind="integer", required=False),
          "start": Param("nr", 0, earlier_chats.MAX_START, label="character of that message to read from",
                         kind="integer", required=False),
      })
async def handle_read_earlier_chat(call: ToolCall) -> Dict[str, Any]:
    if call.depth:
        return _result(call, {"error": NOT_FOR_A_SPECIALIST})
    args = call.args or {}
    read = await off_loop(
        earlier_chats.read, call.project_id, caller_user(), str(args.get("chat") or ""),
        whole(args.get("from_message")), whole(args.get("start")),
        current=call.conversation_id)
    return _result(call, read)
