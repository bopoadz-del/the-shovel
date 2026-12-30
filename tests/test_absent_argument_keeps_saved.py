"""A storing tool refuses a call that leaves out a required argument.

Every case goes through ``Agent._run_tool_call`` of ``app.agents.core.tools``
from a saved state, then reads the store back. The refusal is made once, there,
for every tool registered with ``stores=True``
(``app.agents.core.tool_registry``).
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import uuid

import pytest

from app.agents import driver
from app.agents.core import tool_registry
from app.agents.runtime import get_agent
from app.core import agent_memory, llm_memory, projects, shovel_memory, timed_actions
from app.core.conversation_wbs import load_conversation_wbs
from app.core.privileges import set_caller_role, set_caller_user
from app.lib.formula_registry import Param
from tests.test_project_calendar_chain import client  # noqa: F401 -- fixture

AGENT = "project-assistant"
CALENDAR = {"work_weekdays": [1, 3, 5], "holidays": ["2027-02-09"], "week_starts_on": 2}


@pytest.fixture()
def saved(client, monkeypatch):
    """One row in every store a tool writes, all in one project and chat."""
    monkeypatch.setattr(driver, "enabled", lambda: False)
    monkeypatch.setenv("SCHEDULER_ENABLED", "true")  # its tools exist only while it is on
    tag = uuid.uuid4().hex[:12]
    user, chat = "system", f"ws-{tag}-1"
    pid = projects.create_project(f"absent {tag}")["id"]
    agent_memory.get_or_create_conversation(chat, AGENT, project_id=pid, owner_id=user)
    agent_memory.set_agent_fact(AGENT, "site", "gate B", chat, pid, verified_by="owner")
    record = shovel_memory.save_record(
        pid, user, {"type": "preference", "content": "rates in m3", "provenance": "t1"})
    llm_memory.write(pid, "paths", {"first": "bill"}, "t1", owner=user)
    projects.set_project_calendar(pid, dict(CALENDAR))
    return {"pid": pid, "user": user, "chat": chat, "record": record["id"]}


def _call(saved, tool, args):
    call = {"id": "c1", "function": {"name": tool, "arguments": json.dumps(args)}}

    def go():
        set_caller_user(saved["user"])
        set_caller_role("user")
        return asyncio.run(get_agent(AGENT)._run_tool_call(
            call, project_id=saved["pid"], conversation_id=saved["chat"]))

    return contextvars.copy_context().run(go)


def _stored(saved):
    note = llm_memory.read(saved["pid"], "paths", owner=saved["user"])
    return {
        "facts": [(f["key"], f["value"], f.get("verified_by"))
                  for f in agent_memory.list_agent_facts(AGENT, saved["pid"])],
        "records": [(r["id"], r["type"], r["content"])
                    for r in shovel_memory.list_records(saved["pid"], saved["user"])],
        "notes": [(n["name"]) for n in llm_memory.listing(saved["pid"], owner=saved["user"])],
        "note": note["data"],
        "timed": timed_actions.listing(saved["user"]),
        "calendar": projects.get_project(saved["pid"]).get("profile"),
    }


# (tool, arguments sent, the required arguments left out); "ID" is the saved record.
LEFT_OUT = [
    ("remember_fact", {"key": "site"}, ["value"]),
    ("remember_fact", {"key": "site", "value": None}, ["value"]),
    ("remember_fact", {"value": "gate C"}, ["key"]),
    ("remember_fact", {}, ["key", "value"]),
    ("write_memory", {"name": "paths"}, ["data"]),
    ("write_memory", {"name": "paths", "data": None}, ["data"]),
    ("write_memory", {"data": "{}"}, ["name"]),
    ("save_chat_memory", {"type": "preference"}, ["content"]),
    ("save_chat_memory", {"content": "rates in ft", "type": None}, ["type"]),
    ("update_chat_memory", {"id": "ID", "type": "preference"}, ["content"]),
    ("update_chat_memory", {"id": "ID", "content": "new", "type": None}, ["type"]),
    ("delete_chat_memory", {}, ["id"]),
    ("delete_chat_memory", {"id": None}, ["id"]),
    ("set_project_calendar", {"work_weekdays": [0, 2]}, ["holidays"]),
    ("set_project_calendar", {"holidays": [], "work_weekdays": None}, ["work_weekdays"]),
    ("set_timed_action", {"title": "Late", "question": "List what is late."}, ["first_local"]),
    ("set_timed_action", {"question": None, "first_local": "2030-01-01T08:00"}, ["title", "question"]),
    ("cancel_timed_action", {}, ["id"]),
    ("cancel_timed_action", {"id": None}, ["id"]),
]


@pytest.mark.parametrize("tool, args, missing", LEFT_OUT)
def test_a_required_argument_left_out_is_refused_and_nothing_changes(saved, tool, args, missing):
    before = _stored(saved)
    args = {k: saved["record"] if v == "ID" else v for k, v in args.items()}

    got = _call(saved, tool, args)

    assert got["ok"] is False, got
    error = got["result"]["error"]
    assert error.startswith(f"{' and '.join(missing)} not given"), error
    assert error.endswith("Nothing was changed."), error
    assert _stored(saved) == before


@pytest.mark.parametrize("owner", tool_registry.OWNERS)
def test_every_storing_tool_has_left_out_cases_above(owner):
    tool_registry.load()
    specs = [tool_registry.get(n) for n in tool_registry.tools_of(owner)]
    held = {s.name for s in specs if s.stores and any(p.required for p in s.params.values())}
    assert held <= {tool for tool, _args, _missing in LEFT_OUT}


def _row(rid):
    return {"id": rid, "name": f"task {rid}",
            "duration_days": {"value": 3, "basis": {"by_user": True}}}


@pytest.mark.parametrize("args", [
    {"rows": []},
    {"rows": [], "mode": None, "start_date": None},
    {"changes": [], "rows": None},
])
def test_the_one_storing_door_with_nothing_required_keeps_what_was_staged(saved, args):
    """``generate_wbs`` has no required argument (each door takes different
    ones), so what it leaves out is read from the staged schedule."""
    first = _call(saved, "generate_wbs",
                  {"rows": [_row("A"), _row("B")], "start_date": "2027-03-01", "mode": "new"})
    assert first["ok"] is True, first
    before = load_conversation_wbs(saved["chat"])

    got = _call(saved, "generate_wbs", args)

    assert got["ok"] is True, got
    after = load_conversation_wbs(saved["chat"])
    assert [a["id"] for a in after["activities"]] == ["A", "B"]
    assert after["start_date"] == before["start_date"] == "2027-03-01"


def _spec(stores):
    params = {"note": Param(label="note", kind="text", required=True),
              "extra": Param(label="extra", kind="text")}
    return tool_registry.ToolSpec("probe", "base", None, params=params, stores=stores)


@pytest.mark.parametrize("stores, args, missing", [
    (True, {}, ["note"]),
    (True, {"note": None, "extra": "x"}, ["note"]),
    (True, None, ["note"]),
    (True, {"note": ""}, []),
    (False, {}, []),
    (False, None, []),
])
def test_only_a_storing_tool_has_arguments_left_out(stores, args, missing):
    assert tool_registry.left_out(_spec(stores), args) == missing


@pytest.mark.parametrize("tool, args", [("read_memory", {}), ("construction_calc", {})])
def test_a_tool_that_does_not_store_is_not_held_at_the_door(saved, tool, args):
    got = _call(saved, tool, args)

    assert "this call stores something" not in str(got["result"])


@pytest.mark.parametrize("tool, args", [
    ("remember_fact", {"key": "site", "value": "gate C"}),
    ("write_memory", {"name": "paths", "data": "{\"first\": \"drawing\"}"}),
    ("save_chat_memory", {"type": "preference", "content": "rates in ft"}),
    ("update_chat_memory", {"id": "ID", "type": "preference", "content": "rates in ft"}),
    ("delete_chat_memory", {"id": "ID"}),
    ("set_project_calendar", {"work_weekdays": [0, 2], "holidays": []}),
])
def test_a_complete_call_still_stores(saved, tool, args):
    before = _stored(saved)
    args = {k: saved["record"] if v == "ID" else v for k, v in args.items()}

    got = _call(saved, tool, args)

    assert got["ok"] is True, got
    assert _stored(saved) != before
