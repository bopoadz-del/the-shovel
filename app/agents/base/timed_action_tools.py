"""The Scheduler in the chat: what the user has, and a card that sets one.

``set_timed_action`` saves nothing on the model's call. It writes a
confirmation (app/core/confirm.py) with the question whole, the zone and the
next times worked out by code; the item is saved when the user presses Start.
A turn nobody is present at is offered neither of the two that store.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from fastapi import HTTPException

from app.agents.core.tool_registry import ToolCall, tool
from app.core import confirm, deliveries, features, llm_memory, projects, timed_actions as store, turn_facts
from app.core.offload import off_loop
from app.core.privileges import caller_user
from app.core.users import SYSTEM_USER_ID
from app.lib.formula_registry import Param, written_in_full

CARD_KIND = "timed_action"
_FIELDS = ("title", "question", "first_local", "repeat_rule", "time_zone")


def _available() -> bool:
    return features.on(store.FEATURE.name)


def _open_project(project_id: str, user_id: str) -> None:
    if not projects.can_access_project(project_id, user_id, True):
        raise HTTPException(403, "You can no longer open this project.")


def _promised(payload: Dict[str, Any]) -> list:
    """Where the card says its results also go: the places the user named, or
    those the item had. A card from before there were places says none."""
    return payload.get("deliver_to") or payload.get("kept") or []


def _check(payload: Dict[str, Any], auth: Dict[str, Any]) -> None:
    """It may still be saved now: the project, the item it replaces, the time."""
    _open_project(payload["project_id"], auth["user_id"])
    before = None
    if payload["replaces"]:
        before = store.get(payload["replaces"], auth["user_id"])
        if before is None:
            raise HTTPException(409, "The item this was to replace is gone. Prepare it again.")
    try:
        store.checked(payload["fields"], before=before)
        now_there = {(p.kind, p.target) for p in deliveries.places(auth["user_id"])}
        promised = {(p["kind"], p["target"]) for p in _promised(payload)}
        if promised - now_there:
            raise store.NotPossible("The phone or place it was to send to is no longer connected.")
        if payload.get("deliver_to") is None and promised - {
                (p["kind"], p["target"]) for p in (before or {}).get("deliver_to", [])}:
            raise store.NotPossible("Where its results go was changed since.")
    except store.NotPossible as exc:
        raise HTTPException(409, f"{exc} Prepare it again.") from exc


async def _do(row: Dict[str, Any], auth: Dict[str, Any]) -> Dict[str, Any]:
    payload = row["payload"]
    try:
        item = await off_loop(store.save, auth["user_id"], payload["project_id"], payload["fields"],
                              payload["replaces"], None, payload.get("deliver_to"), payload.get("dropped") or ())
    except store.NotPossible as exc:
        raise confirm.NotDone(str(exc)) from exc
    if item is None:
        raise confirm.NotDone("The item this was to replace is gone.")
    upcoming = store.in_zone(store.moment(item["next_run_at"]), item["time_zone"])
    return {"result": {"said": f"Started. Next: {upcoming}, {item['time_zone']}.",
                       "timed_action": item["id"], "next_run_at": item["next_run_at"]}}


confirm.register(confirm.Kind(CARD_KIND, store.FEATURE.name, _check, _do))


def card_for(fields: Dict[str, Any], upcoming: list, replaces: str, deliver_to: list = (),
             no_more: list = (), named: bool = False) -> Dict[str, Any]:
    """The card, from what will be saved. The question is shown whole, and so
    is a place the item had and will not have any more. Its form has the places
    only when the user ``named`` them: else it shows the item's as they are then."""
    zone = fields["time_zone"]
    rows = [["Question", fields["question"]],
            ["Repeats", store.repeat_words(fields["repeat_rule"])],
            ["Time zone", zone],
            *[["Next" if nth == 0 else "Then", store.in_zone(t, zone)] for nth, t in enumerate(upcoming)],
            *[["Also goes to", f"{p['shown']}, after every run"] for p in deliver_to],
            *[["No longer goes to", p["shown"]] for p in no_more]]
    return {"title": fields["title"], "rows": rows, "button": "Start",
            "note": "This replaces the item you have now." if replaces else "",
            "edit": {**fields, "replaces": replaces, **({"deliver_to": list(deliver_to)} if named else {})}}


def _fn(name: str, description: str, properties: Dict[str, Any], required: list) -> Dict[str, Any]:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


def _refused(call: ToolCall, error: str) -> dict:
    return {"name": call.name, "ok": False, "result": {"status": "error", "error": error}}


def _whose(call: ToolCall) -> str:
    """The signed-in user of a turn in a project, or why there is none."""
    user_id = caller_user()
    if not user_id or user_id == SYSTEM_USER_ID:
        raise store.NotPossible("Only a signed-in user has a Scheduler.")
    if not call.project_id:
        raise store.NotPossible("This chat is in no project, and an item belongs to a project.")
    return user_id


LIST_SCHEMA = _fn(
    "timed_actions",
    "The questions this user has set to be asked again at set times in this project (the page calls it the "
    "Scheduler): each with its id, question, repeat, zone, state, next run and how the last run ended. "
    "It is a list of what is set, never a source for an answer.", {}, [])

SET_SCHEMA = _fn(
    "set_timed_action",
    "Prepare a question to be asked again at a set time, once or repeating, such as every Sunday at 8. Nothing is "
    "saved and nothing runs until the user presses Start on the card this puts up: say so, and never say that it "
    "is set. Every run asks the question on its own, in a new chat: write it so that it stands alone. A run sees "
    "the project's documents, not files attached to this chat and nothing said here. Write no figure into it "
    "that the user did not write.",
    {"title": {"type": "string", "description": "A few words that name it."},
     "question": {"type": "string", "description": "The question exactly as each run asks it, whole."},
     "first_local": {"type": "string", "description":
                     "The first time on the user's own clock, YYYY-MM-DDTHH:MM, with no zone and no Z."},
     "repeat_rule": {"type": "string", "description":
                     "One RFC 5545 rule, such as FREQ=WEEKLY;BYDAY=SU; left out, it runs once. Clock times in it are "
                     "the user's own. The shortest gap is 60 minutes."},
     "time_zone": {"type": "string", "description":
                   "The IANA name of the user's zone when they named another one than this turn's; otherwise left out."},
     "deliver_to": {"type": "array", "items": {"type": "string"}, "description":
                    "Where each result also goes, by the kinds that timed_actions lists as connected (the places the "
                    "user connected): only when the user asked for it there. Otherwise left out; the result is in the Scheduler either way."},
     "replaces": {"type": "string", "description": "The id of the item this changes, which runs until Start is pressed."}},
    ["title", "question", "first_local"])

CANCEL_SCHEMA = _fn(
    "cancel_timed_action",
    "Stop one of the user's timed questions at once, when the user asks for it. The id comes from timed_actions.",
    {"id": {"type": "string", "description": "The item's id."}}, ["id"])


@tool("timed_actions", stores=False, owner="base", display_name="Scheduler", kind="notes", schema=LIST_SCHEMA,
      params={}, available=_available, opens_no_document=True,
      when_to_use="The user asks what is set to run at set times, or wants to change or stop one.",
      when_not="A question about the construction programme or its dates.")
async def handle_timed_actions(call: ToolCall) -> dict:
    try:
        user_id = _whose(call)
    except store.NotPossible as exc:
        return _refused(call, str(exc))
    items = await off_loop(store.listing, user_id, projects.ui_project_id(call.project_id))
    connected = await off_loop(deliveries.places, user_id)
    return {"name": call.name, "ok": True, "result": {"status": "success", **({"connected": [
        {"kind": p.kind, "name": p.name} for p in connected]} if connected else {}), "items": [
        {**{k: i[k] for k in ("id", *_FIELDS, "state", "reason", "next_run_at")},
         **({"deliver_to": [p["kind"] for p in i["deliver_to"]]} if "deliver_to" in i else {}),
         "last_run": {k: i["last_run"][k] for k in ("due_at", "state", "reason")} if i["last_run"] else None}
        for i in items]}}


@tool("set_timed_action", stores=True, owner="base", display_name="Scheduler", kind="notes", schema=SET_SCHEMA,
      params={"title": Param(label="title", kind="text", required=True),
              "question": Param(label="question", kind="text", required=True),
              "first_local": Param(label="first time, on the user's clock", kind="text", required=True),
              "repeat_rule": Param(label="repeat rule", kind="text", required=False),
              "time_zone": Param(label="time zone", kind="text", required=False),
              "deliver_to": Param(label="where each result also goes", kind="list", required=False,
                                  available=deliveries.any_on),
              "replaces": Param(label="id of the item it replaces", kind="text", required=False)},
      available=_available, opens_no_document=True,
      when_to_use="The user wants a question asked again later, at a time or on a repeat they state.",
      when_not="The user wants the answer now, or a date in the construction programme.")
async def handle_set_timed_action(call: ToolCall) -> dict:
    from app.agents.base.memory import users_words

    if call.depth:
        return _refused(call, "A turn another turn delegated cannot see the user's own words, so it sets nothing.")
    args, zone = call.args or {}, turn_facts.current().zone
    fields = {k: args.get(k) or "" for k in _FIELDS}
    fields["time_zone"] = fields["time_zone"] or zone
    replaces = str(args.get("replaces") or "")
    try:
        user_id = _whose(call)
        if not fields["time_zone"]:
            raise store.NotPossible("The user's time zone is not known. Ask the user for it.")
        before = await off_loop(store.get, replaces, user_id) if replaces else None
        project_id = projects.ui_project_id(call.project_id)
        if replaces and (before is None or before["project_id"] != project_id):
            raise store.NotPossible("The user has no such item in this project. Read timed_actions for the ids.")
        good = await off_loop(store.checked, fields, datetime.now(timezone.utc), before)
        told = users_words(call) + ([before["question"], before["title"]] if before else [])
        untold = llm_memory.untold_figures([good["title"], good["question"]], told)
        if untold:
            raise store.NotPossible(
                f"The user did not write {', '.join(written_in_full(f) for f in untold)}. Leave it out, or ask the user.")
        upcoming = good.pop("next")
        # None named says nothing of places: the item keeps what it has when Start is pressed.
        named = args.get("deliver_to") is not None
        deliver_to = await off_loop(store.places_for, user_id, args.get("deliver_to"), before)
        goes = {(p["kind"], p["target"]) for p in deliver_to}
        no_more = [p for p in (before or {}).get("deliver_to", []) if (p["kind"], p["target"]) not in goes]
        await off_loop(_open_project, project_id, user_id)
        row = await off_loop(confirm.propose, CARD_KIND, user_id, project_id, call.conversation_id,
                             {"project_id": project_id, "fields": good, "replaces": replaces,
                              **({"deliver_to": deliver_to} if named else {"deliver_to": None, "kept": deliver_to, "dropped": no_more})},
                             card_for(good, upcoming, replaces, deliver_to, no_more, named))
    except store.NotPossible as exc:
        return _refused(call, f"{exc} Nothing was prepared.")
    except HTTPException as exc:
        return _refused(call, f"{exc.detail} Nothing was prepared.")
    return {"name": call.name, "ok": True, "confirm": row["id"], "result": {
        "status": "waiting_for_the_user", "note": "A card is under your answer. Nothing runs until the user presses Start.",
        "next_times": [store.in_zone(t, good["time_zone"]) for t in upcoming], "time_zone": good["time_zone"]}}


@tool("cancel_timed_action", stores=True, owner="base", display_name="Scheduler", kind="notes", schema=CANCEL_SCHEMA,
      params={"id": Param(label="id of the item", kind="text", required=True)},
      available=_available, opens_no_document=True,
      when_to_use="The user asks to stop or remove a question that is asked at set times.",
      when_not="The user only asks what is set.")
async def handle_cancel_timed_action(call: ToolCall) -> dict:
    if call.depth:
        return _refused(call, "A turn another turn delegated cannot see the user's own words, so it stops nothing.")
    try:
        user_id = _whose(call)
    except store.NotPossible as exc:
        return _refused(call, str(exc))
    item = await off_loop(store.get, str((call.args or {}).get("id") or ""), user_id)
    if item is None or item["project_id"] != projects.ui_project_id(call.project_id):
        return _refused(call, "The user has no such item in this project. Nothing was stopped.")
    await off_loop(store.stop, item["id"], user_id)
    return {"name": call.name, "ok": True, "result": {"status": "stopped", "id": item["id"], "title": item["title"]}}
