"""``set_project_calendar``: the chat save of a project's calendar.

The same store and shape check as ``PUT /v1/projects/{id}/calendar``. The
model reads the saved calendar in the project profile; this tool only writes
what the model sends. Code checks shape and who is asking, nothing else.
"""
from __future__ import annotations

from app.agents.core.tool_registry import ToolCall, tool
from app.core import audit, projects as store
from app.core.offload import off_loop
from app.core.privileges import caller_role, caller_user
from app.core.project_calendar import (
    WEEK_START_KEY, WorkingWeekError, calendar_settings)
from app.lib.formula_registry import Param

_WEEKDAY = "Monday=0 .. Sunday=6"

SCHEMA = {
    "type": "function",
    "function": {
        "name": "set_project_calendar",
        "description": (
            "Save this project's calendar: the weekdays worked, its holidays and "
            "the weekday a calendar view opens a week on. Schedules are dated on "
            "it. The saved calendar is in the project profile. work_weekdays and "
            "holidays replace the saved ones whole, so always send both: the saved "
            "value where the user changes nothing, the user's value where they do, "
            "[] for both to clear them. A call that leaves either out or null is "
            "refused and changes nothing. week_starts_on null or left out keeps "
            "the saved day. Only the project's owner or an admin may save."),
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "work_weekdays": {
                    "type": "array", "items": {"type": "integer"},
                    "description": f"Every weekday worked, {_WEEKDAY}."},
                "holidays": {
                    "type": "array", "items": {"type": "string"},
                    "description": "Every non-working date, as YYYY-MM-DD."},
                "week_starts_on": {
                    "type": ["integer", "null"],
                    "description": f"{_WEEKDAY}; null keeps what is saved."},
            },
            "required": ["holidays", "week_starts_on", "work_weekdays"],
            "additionalProperties": False,
        },
    },
}


def _refused(call: ToolCall, error: str) -> dict:
    return {"name": call.name, "ok": False,
            "result": {"status": "error", "error": f"{error}. Nothing was changed."}}


@tool("set_project_calendar", owner="base", display_name="Project calendar",
      schema=SCHEMA, params={
          "work_weekdays": Param(label="weekdays worked", kind="list", required=True),
          "holidays": Param(label="holidays", kind="list", required=True),
          "week_starts_on": Param("nr", 0, 6, label="first day of the week",
                                  kind="integer", required=False),
      })
async def handle_set_project_calendar(call: ToolCall) -> dict:
    if call.depth:
        return _refused(call, "a turn another turn delegated cannot see the user's "
                              "own words, so it cannot save the calendar")
    if not call.project_id:
        return _refused(call, "this chat is in no project, so there is no calendar to save")
    user_id = caller_user()
    if not await off_loop(store.may_change_calendar, call.project_id, user_id,
                          caller_role()):
        return _refused(call, "only the project's owner or an admin changes its calendar")
    args = call.args or {}
    # The store reads None as "clear", so a list that was not sent must not reach it.
    missing = [name for name in ("work_weekdays", "holidays") if args.get(name) is None]
    if missing:
        return _refused(call, f"{' and '.join(missing)} not given: send both lists, the "
                              "saved values where nothing changes, or [] for both to clear")
    try:
        settings = calendar_settings(args.get("work_weekdays"), args.get("holidays"),
                                     args.get("week_starts_on"))
    except WorkingWeekError as exc:
        return _refused(call, str(exc))
    if settings[WEEK_START_KEY] is None:
        del settings[WEEK_START_KEY]
    updated = await off_loop(store.set_project_calendar, call.project_id, settings)
    if updated is None:
        return _refused(call, "the project was not found")
    await audit.arecord("project.calendar_changed", project_id=call.project_id,
                        user_id=user_id, **settings)
    return {"name": call.name, "ok": True,
            "result": {"status": "success", "profile": updated.get("profile")}}
