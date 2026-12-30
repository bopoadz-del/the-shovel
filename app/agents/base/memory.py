"""The model's own JSON memory as three tools: ``write_memory``,
``read_memory``, ``list_memory`` (store: ``app.core.llm_memory``).

What a note is, the model reads in one text (``NOTES_ARE``): every tool
description and the list result carry it, never a second wording. A note is
how to work, or what the user told the model to keep, marked in the note's
own JSON (``llm_memory.TOLD_BY_USER``). The project and the note's owner
(``note_owner``) are the turn's, never an argument. Nothing here puts a note into a prompt; the model gets one only as
the result of its own call, labelled with the date it was written and
whether the owner verified it. Every call returns a ``trace`` entry
(operation, name, size, turn) the turn's trace record keeps.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence

from app.agents.core.tool_registry import ToolCall, tool
from app.core import llm_memory, privileges
from app.core.offload import off_loop
from app.lib.formula_registry import Param

_NAME = {
    "type": "string",
    "description": "The note's name: letters, digits, '-' or '_', at most 64 characters; "
                   "'.json' optional. Any other name is made valid: a file extension at its end "
                   "is dropped and every run of other characters becomes one '_'; the note is "
                   "read back by the name given.",
}


def saved_name(name: str) -> str:
    """The name a note is kept under: a name already valid as it is, so every
    note the list shows opens by the name shown; any other name without a file
    extension (a dot, a letter, then up to four letters or digits, at the
    end), every run of characters outside letters, digits, '-' and '_' as
    one '_', at most 64 characters."""
    valid = llm_memory.valid_name(name)
    if valid is not None:
        return valid
    stem = re.sub(r"\.[A-Za-z][A-Za-z0-9]{0,4}$", "", str(name or "").strip())
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")[:64]


def _stored(name: Any) -> Any:
    """The name a tool hands the store for ``name``: its saved name; a name
    whose saved name is empty (blank, dots only, not text) goes as given, so
    the store refuses it in the words of the rule."""
    return saved_name(name) if isinstance(name, str) and saved_name(name) else name

#: What notes are, the one text the model reads it in.
NOTES_ARE = (
    "Your memory holds YOUR NOTES for this project: how to work in it (paths that "
    "worked, which tool answers which kind of question, what to ask the user first), "
    "the standing terms its documents set for the whole project (such as a contract's "
    "advance, retention, payment time and damages, or the working week), and what the "
    "user tells you to remember about the project, in a note whose "
    f'object carries "{llm_memory.TOLD_BY_USER}": true, holds only what the user wrote '
    f'(a figure the user did not write is refused) and carries in "{llm_memory.USER_ASKED}" the '
    "user's own words asking you to keep it, copied word for word (without them it is refused). Keep each standing term with its value, "
    "document, page and revision, in a note of its own kind, the first time you find it. When "
    "a question turns on a standing term, read that note before you search: open the "
    "page it names and cite it, and look in the list of documents for a later revision or an "
    "amendment of that document; where there is one, read what it says of the term, give both "
    "and write the note again. Search further only when the note has no such term or the "
    "page no longer says it. A figure the user gave, one question's own figure, or one from a file "
    "attached to a chat is not a standing term: it is used in the question it was given for and "
    "goes in no note unless the user asks you to keep it. A figure the user told you to keep "
    "belongs to the item it was said for; where this question gives no figure of its own, say "
    "it is missing, and offer the kept one as what the user said then, never as given now. A note is not verified until "
    "the owner keeps it; an answer that uses a note says it comes from the notes and "
    "whether it is verified. A figure from a note the user told you is shown as told "
    "by the user, never as verified; calculated figures always come from the tools at "
    "answer time, never from a note. A note you write on an admin's turn is the project's and is "
    "read on every user's turn. A note you write on any other user's "
    "turn is that user's own, read on that user's turns only, until "
    "an admin keeps it for the project. The reply to write_memory "
    "says which it is. Notes never leave their project.")

#: Who a written note is for, as the reply to ``write_memory`` says it.
KEPT_FOR_PROJECT = "the project: read on every user's turn"
KEPT_FOR_USER = "this user: read on this user's turns only"

#: Whose note was read, as the result of ``read_memory`` says it: a project
#: note may hold what another user of the project said.
WHOSE_NOTE = {"project": "the project's: the user its words speak of may be another user of this project",
              "yours": "this user's own"}


def note_owner() -> Optional[str]:
    """Whose notes this turn writes: the project's on an admin's turn, the
    signed-in user's on any other; None when the turn has no known user."""
    user = privileges.caller_user()
    if not user:
        return None
    return llm_memory.PROJECT if privileges.caller_role() == "admin" else str(user)


def _reads_as() -> str:
    """Whose notes this turn reads beside the project's: a turn with no known
    user reads the project's only."""
    return note_owner() or llm_memory.PROJECT


def _fn(name: str, description: str, properties: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "strict": True,
            "parameters": {"type": "object", "properties": properties,
                           "required": sorted(properties), "additionalProperties": False},
        },
    }


WRITE_SCHEMA = _fn(
    "write_memory",
    NOTES_ARE + " Writes the whole note named `name`, replacing any note of that "
                       "name. Read it first if you mean to add to it.",
    {"name": _NAME,
     "data": {"type": "string",
              "description": "The whole note as JSON text: an object or an array."}})

READ_SCHEMA = _fn(
    "read_memory",
    NOTES_ARE + " Returns the note named `name` with the date it was written.",
    {"name": _NAME})

LIST_SCHEMA = _fn(
    "list_memory",
    NOTES_ARE + " Lists the names of your notes in this project, with their size "
                       "and the date each was written.",
    {})


def turn_of(call: ToolCall) -> str:
    """The turn a call belongs to: its conversation and the number of the
    user's message in it."""
    asked = sum(1 for m in (call.history or []) if isinstance(m, dict) and m.get("role") == "user")
    return f"{call.conversation_id or ''}#{asked + 1}"


def _traced_name(name: Any) -> Any:
    """The note name as the trace may keep it: the stored name when the name
    given is a valid one, else None. A refused name, and a name the tool made
    valid (``saved_name``), is free text from the model (it can hold the
    user's words), and the trace goes to the turn's log line, which keeps
    ids and never text."""
    return llm_memory.valid_name(name)


def _refused(call: ToolCall, op: str, error: str, name: Any = None) -> dict:
    return {"name": call.name, "ok": False,
            "result": {"status": "error", "error": error},
            "trace": {"memory": op, "name": _traced_name(name),
                      "bytes": 0, "turn": turn_of(call), "ok": False}}


def _label(written_at: str, review: str, told: bool, asked: Sequence[str] = ()) -> str:
    """The note's own record in words: when it was written, whether the user
    told it, whether the owner verified it, and the user's words it was kept
    for (or that a told note has none)."""
    by = "told by the user" if told else "not marked as told by the user"
    label = f"Your own note, written {written_at[:10]}, {by}, {llm_memory.verified_words(review)}."
    if not told:
        return label
    if not asked:
        return label + " Nothing in it shows the user asked to keep it: it may be one earlier question's own figure."
    return label + " Kept because the user wrote: " + "; ".join(f'"{words}"' for words in asked) + "."


def users_words(call: ToolCall) -> list:
    """What the user wrote in the conversation the call belongs to: the
    turn's message and the user's earlier messages. A note marked as told
    by the user is checked against these, never against the model's text.
    A delegated turn has none: the message it was started with is written
    by the model that delegated, so there a told note may hold no figure."""
    if call.depth:
        return []
    said =[call.user_message] + [m.get("content") for m in (call.history or [])
                                  if isinstance(m, dict) and m.get("role") == "user"]
    return [t for t in said if isinstance(t, str) and t]


#: The refusal a delegated turn reads when it writes a told note at all: it
#: has none of the user's words to show that they asked.
ASKED_ON_A_DELEGATED_TURN = (
    f"this note is marked {llm_memory.TOLD_BY_USER}; a turn another turn delegated cannot see the user's own "
    "words, so it cannot show that they asked to keep it; nothing was written. Say so in your reply: only the "
    "turn the user wrote to, the one no turn delegated, can write this note")


def told_on_a_delegated_turn(figures: list) -> str:
    """The refusal a delegated turn reads when it writes figures into a note
    marked as told by the user: what was refused and why, with the one thing
    that works at any depth of delegation. It does not say the user did not
    give them."""
    return (f"this note is marked {llm_memory.TOLD_BY_USER} and holds {', '.join(figures)}; a turn another "
            "turn delegated cannot see the user's own words, so it cannot keep a figure as told by the user; "
            "nothing was written. Say so in your reply and give the figures back: only the turn the user "
            "wrote to, the one no turn delegated, can write this note")


@tool("write_memory", stores=True, owner="base", display_name="Working notes", kind="notes", schema=WRITE_SCHEMA, params={
    "name": Param(label="note name", kind="text", required=True),
    "data": Param(label="note as JSON", kind="text", required=True),
})
async def handle_write_memory(call: ToolCall) -> dict:
    name, turn = call.args.get("name"), turn_of(call)
    owner = note_owner()
    if owner is None:
        return _refused(call, "write", "this turn has no signed-in user, so it keeps no note; nothing was written",
                        name)
    try:
        done = await off_loop(llm_memory.write_retrying, call.project_id or "", _stored(name),
                              call.args.get("data"), turn, users_words(call), True, owner)
    except llm_memory.ToldRefused as exc:
        # On a delegated turn the check had no user's words to hold the
        # figures against; the refusal says that, never that the user did
        # not give them.
        return _refused(call, "write", told_on_a_delegated_turn(exc.untold) if call.depth else str(exc), name)
    except llm_memory.NotAskedRefused as exc:
        return _refused(call, "write", ASKED_ON_A_DELEGATED_TURN if call.depth else str(exc), name)
    except llm_memory.MemoryRefused as exc:
        return _refused(call, "write", str(exc), name)
    # A name made valid is said, so the model knows what the note is under;
    # it is read back by the name given as well.
    renamed = {"saved_as": (f"The note is kept as {done['name']!r}: the name given, {name!r}, made "
                            "valid (letters, digits, '-' or '_'). It is read back by either name.")
               } if done["name"] != name else {}
    return {"name": call.name, "ok": True,
            "result": {"status": "success", "written": done["name"], "bytes": done["bytes"],
                       "replaced": not done["created"],
                       "kept_for": KEPT_FOR_PROJECT if owner == llm_memory.PROJECT else KEPT_FOR_USER,
                       **renamed},
            "trace": {"memory": "write", "name": _traced_name(name), "bytes": done["bytes"],
                      "turn": turn, "ok": True}}


@tool("read_memory", stores=False, owner="base", display_name="Working notes", kind="notes", schema=READ_SCHEMA, params={
    "name": Param(label="note name", kind="text", required=True),
})
async def handle_read_memory(call: ToolCall) -> dict:
    name = call.args.get("name")
    try:
        note = await off_loop(llm_memory.read, call.project_id or "", _stored(name), _reads_as())
    except llm_memory.MemoryRefused as exc:
        return _refused(call, "read", str(exc), name)
    told = llm_memory.told_by_user(note["data"])
    return {"name": call.name, "ok": True,
            "result": {"status": "success",
                       "note": _label(note["written_at"], note.get("review", ""), told,
                                      llm_memory.asked_words(note["data"])),
                       "whose": WHOSE_NOTE[note["whose"]],
                       "name": note["name"], "written_at": note["written_at"],
                       "told_by_user": told, "data": note["data"]},
            "trace": {"memory": "read", "name": _traced_name(name), "bytes": note["bytes"],
                      "turn": turn_of(call), "ok": True}}


@tool("list_memory", stores=False, owner="base", display_name="Working notes", kind="notes", schema=LIST_SCHEMA, params={})
async def handle_list_memory(call: ToolCall) -> dict:
    try:
        notes = await off_loop(llm_memory.listing, call.project_id or "", owner=_reads_as())
    except llm_memory.MemoryRefused as exc:
        return _refused(call, "list", str(exc))
    return {"name": call.name, "ok": True,
            "result": {"status": "success",
                       "note": NOTES_ARE,
                       "notes": [{"name": n["name"], "bytes": n["bytes"], "written_at": n["written_at"],
                                  "whose": n["whose"]}
                                 for n in notes]},
            "trace": {"memory": "list", "name": None, "bytes": sum(n["bytes"] for n in notes),
                      "turn": turn_of(call), "ok": True}}
