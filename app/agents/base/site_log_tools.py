"""The project's site log in the chat: the model reads what people on site
sent (app/core/whatsapp/site_log.py). It writes nothing there.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from app.agents.core.tool_registry import ToolCall, tool
from app.core import projects, turn_facts
from app.core.confirm import utc
from app.core.offload import off_loop
from app.core.whatsapp import site_log
from app.lib.formula_registry import Param

#: The most entries one read looks at: the newest.
MOST = 2000
#: The characters of entries one read returns, counted as a turn writes a
#: tool result out for the model (a letter outside ASCII is six there): less
#: than a turn passes on of one result, so that no read is cut on its way. A
#: log that holds more is read in parts, the newest first.
ROOM = 18000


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


def _size(row: Dict[str, Any]) -> int:
    return len(json.dumps(row)) + 2


def _whole_or_cut(row: Dict[str, Any]) -> Dict[str, Any]:
    """An entry as one read returns it: whole, or, when it alone is longer
    than one read, its words up to what fits and how much of them that is."""
    if _size(row) <= ROOM:
        return row
    words, fits, over = row["words"], 0, len(row["words"])

    def cut(n: int) -> Dict[str, Any]:
        return {**row, "words": words[:n], "words_cut": f"the first {n} of {len(words)} characters"}
    while fits < over:
        n = (fits + over + 1) // 2
        fits, over = (n, over) if _size(cut(n)) <= ROOM else (fits, n - 1)
    return cut(fits)


def _first_that_fits(rows: List[Dict[str, Any]]) -> int:
    """Where one read starts in ``rows`` (oldest first): at the newest that
    fit in its room. The newest entry is always returned."""
    room, first = ROOM, len(rows)
    while first > 0:
        room -= _size(rows[first - 1])
        if room < 0 and first < len(rows):
            break
        first -= 1
    return first


def _earlier(given: Any, zone: Optional[ZoneInfo]) -> Tuple[Optional[str], Optional[str], int]:
    """An ``until`` as the log is asked for it: the time entries were sent
    before, and, for a `read_earlier_until`, its second and how many entries
    of that second, the newest, were read already."""
    stored, mark, read = str(given or "").partition("#")
    if not mark:
        return _utc(given, zone), None, 0
    second = _utc(stored, zone)
    if not second or not (read.isdecimal() and len(read) < 10):
        raise ValueError(f"{given!r} is not a `read_earlier_until` as a read gave it.")
    try:
        after = datetime.strptime(second, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) + timedelta(seconds=1)
    except OverflowError as exc:  # the last second there is
        raise ValueError(f"{given!r} is too far off to be a time in the log.") from exc
    return utc(after), second, int(read)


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
        "and when and that it is a report from site, not verified, and where it differs from a project document "
        "the answer gives both and says which is which. "
        "With no time given it returns the log up to now, oldest first: the updates bear on each other, so read "
        "all of it. `count` says how many entries there are in the time asked for. A long log comes in parts, "
        "the newest first: `left_out`, when it is there, says how many earlier entries this read did not "
        "return, and `read_earlier_until` is the `until` to read them with, next to the same `since`. An entry that alone is longer than "
        "one read has `words_cut`, which says how much of its words is there.",
    "parameters": {"type": "object", "additionalProperties": False, "required": [], "properties": {
        "since": {"type": "string", "description":
                  "Only entries sent at or after this time on the user's clock, YYYY-MM-DD or YYYY-MM-DDTHH:MM."},
        "until": {"type": "string", "description":
                  "Only entries sent before this time, written the same way, or the value of "
                  "`read_earlier_until` as it was given."}}}}}


def _available() -> bool:
    return site_log.on()


@tool("read_site_log", stores=False, owner="base", display_name="Site log", schema=READ_SCHEMA,
      params={"since": Param(label="from, on the user's clock", kind="text", required=False),
              "until": Param(label="until, on the user's clock", kind="text", required=False)},
      available=_available, reads=True,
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
        since, (until, second, read) = _utc(args.get("since"), zone), _earlier(args.get("until"), zone)
    except (TypeError, ValueError) as exc:
        return refused(f"{exc} Nothing was read.")
    project = projects.storage_project_id(call.project_id)
    if second:  # never more than that second holds: a larger number would pass over entries not read
        read = min(read, (await off_loop(site_log.entries, project, max(since or second, second), until, 1))["count"])
    found = await off_loop(site_log.entries, project, since, until, MOST, read)
    kept, count = found["entries"], found["count"] - read
    rows = [_whole_or_cut({"sent": _shown(e["sent_at"], zone), "from": e["from"]["name"] or "No name given",
                           "phone_ending": e["from"]["phone_ending"], "words": e["words"]}) for e in kept]
    first = _first_that_fits(rows)
    rows, earlier = rows[first:], count - (len(rows) - first)
    # What is left out is all that stands before the first entry returned: the
    # next read passes over its second's entries that were read, this time and before.
    before = kept[first]["sent_at"] if earlier else None
    mark = f"{before}#{sum(e['sent_at'] == before for e in kept[first:]) + (read if before == second else 0)}"
    return {"name": call.name, "ok": True, "result": {
        "status": "success", "count": count, "returned": len(rows),
        **({"left_out": earlier, "read_earlier_until": mark} if earlier else {}),
        "times": turn_facts.current().zone or "UTC",
        "note": "Reports from site by the people named, as they wrote them. Not verified.",
        "entries": rows}}
