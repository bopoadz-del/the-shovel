"""The project's site log in the chat: the model reads what people on site
sent (app/core/whatsapp/site_log.py). It writes nothing there.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

from app.agents.core.tool_registry import ToolCall, tool
from app.core import projects, turn_facts
from app.core.confirm import utc
from app.core.offload import off_loop
from app.core.whatsapp import site_log
from app.lib.formula_registry import Param

#: The most entries one read returns: the newest. A log this long is read in parts, by time.
MOST = 2000


def _zone() -> Optional[ZoneInfo]:
    name = turn_facts.current().zone
    return ZoneInfo(name) if name else None


def _utc(local: Any, zone: Optional[ZoneInfo]) -> Optional[str]:
    """A time the model wrote on the user's clock, as the log stores times."""
    if not local:
        return None
    try:
        read = datetime.fromisoformat(str(local).strip().replace(" ", "T"))
    except ValueError as exc:
        raise ValueError(f"{local!r} is not a time written as YYYY-MM-DD or YYYY-MM-DDTHH:MM.") from exc
    if read.tzinfo is None:
        read = read.replace(tzinfo=zone or timezone.utc)
    try:
        return utc(read.astimezone(timezone.utc))
    except OverflowError as exc:  # the first or last day there is, moved past it
        raise ValueError(f"{local!r} is too far off to be a time in the log.") from exc


def _shown(stored: str, zone: Optional[ZoneInfo]) -> str:
    """A stored time on the user's clock, or in UTC when their zone is not known."""
    at = datetime.strptime(stored, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return f"{at.astimezone(zone):%A %Y-%m-%d %H:%M}" if zone else f"{at:%A %Y-%m-%d %H:%M} UTC"


READ_SCHEMA = {"type": "function", "function": {
    "name": "read_site_log",
    "description":
        "What people on site sent to this project's site log over WhatsApp: each entry with the time it was sent, "
        "the sender's WhatsApp name and the last digits of their number, and their words as they wrote them. "
        "An entry is a report by that person and is not verified: an answer that uses one says who reported it "
        "and when, and where it differs from a project document the answer gives both and says which is which. "
        "With no time given it returns the whole log, oldest first: the updates bear on each other, so read all "
        "of it. `count` says how many entries there are; `left_out`, when it is there, how many earlier ones "
        "this read did not return, to be read with `until`.",
    "parameters": {"type": "object", "additionalProperties": False, "required": [], "properties": {
        "since": {"type": "string", "description":
                  "Only entries sent at or after this time on the user's clock, YYYY-MM-DD or YYYY-MM-DDTHH:MM."},
        "until": {"type": "string", "description": "Only entries sent before this time, written the same way."}}}}}


def _available() -> bool:
    return site_log.on()


@tool("read_site_log", stores=False, owner="base", display_name="Site log", schema=READ_SCHEMA,
      params={"since": Param(label="from, on the user's clock", kind="text", required=False),
              "until": Param(label="until, on the user's clock", kind="text", required=False)},
      available=_available, credit="Reported from site, not verified",
      when_to_use="The user asks what was reported from site, or a question turns on what was done, started, delivered "
                  "or found wrong on site. Where the project's reports and documents say nothing on it, the log answers.",
      when_not="What a project document says: a site log entry is a person's report, not a record of the project.")
async def handle_read_site_log(call: ToolCall) -> Dict[str, Any]:
    def refused(error: str) -> Dict[str, Any]:
        return {"name": call.name, "ok": False, "result": {"status": "error", "error": error}}

    if not call.project_id:
        return refused("This chat is in no project, and a site log belongs to a project.")
    args, zone = call.args or {}, _zone()
    try:
        since, until = _utc(args.get("since"), zone), _utc(args.get("until"), zone)
    except (TypeError, ValueError) as exc:
        return refused(f"{exc} Nothing was read.")
    found = await off_loop(site_log.entries, projects.storage_project_id(call.project_id), since, until, MOST)
    earlier = found["count"] - len(found["entries"])
    return {"name": call.name, "ok": True, "result": {
        "status": "success", "count": found["count"], "returned": len(found["entries"]),
        **({"left_out": earlier} if earlier else {}),
        "times": turn_facts.current().zone or "UTC",
        "note": "Reports from site by the people named, as they wrote them. Not verified.",
        "entries": [{"sent": _shown(e["sent_at"], zone), "from": e["from"]["name"] or "No name given",
                     "phone_ending": e["from"]["phone_ending"], "words": e["words"]} for e in found["entries"]]}}
