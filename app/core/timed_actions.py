"""Questions a user asked to be put to the Shovel again at set times.

The screen calls this the Scheduler. The code says "timed action", because
"schedule" already means a construction programme here. An item (``timed_actions``)
holds one question, the user's own clock time, a repeat rule and a zone. Every
time it is due, or run by hand, is one row in ``timed_action_runs``; the unique
(item, due time) makes a double run impossible, with or without Redis.

Every function a user reaches filters by ``user_id``. Only the runner's own two
(``claim_due``, ``take_run``) look at everybody's rows. Times are UTC text.
app/core/timed_runner.py is what runs them.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence
from zoneinfo import ZoneInfo

from dateutil.rrule import rrulestr
from sqlalchemy import func, or_, select, text as sql_text, update
from sqlalchemy.exc import IntegrityError

from app.core import deliveries, features, turn_facts
from app.core.db import SessionLocal, add_missing_columns, engine, get_database_url
from app.core.models import Delivery, TimedAction, TimedActionRun

FEATURE = features.register(features.Feature("scheduler", "SCHEDULER_ENABLED"))
turn_facts.dated_by(FEATURE.name)

logger = logging.getLogger(__name__)

#: Item states.
ON, PAUSED, STOPPED, OVER = "on", "paused", "stopped", "done"
#: Run states; ``STOPPED`` is shared.
WAITING, RUNNING, DONE, NEEDS_YOU, FAILED, SKIPPED, MISSED = (
    "waiting", "running", "done", "needs_you", "failed", "skipped", "missed")
OPEN = (WAITING, RUNNING)

MAX_ITEMS = 10
MAX_RUNS_A_DAY = 10
MAX_TITLE = 120
MAX_QUESTION = 4000
LOOK_AHEAD = timedelta(days=5 * 365 + 2)
TOO_LATE = timedelta(hours=6)
SILENT = timedelta(minutes=3)
RETRY_AFTER = timedelta(minutes=10)
BUSY_AFTER = timedelta(minutes=1)
MAX_TRIES = 2
MAX_FAILURES = 3
#: Missed times listed one by one; the oldest row says how many came before.
MISSED_LISTED = 20

_initialized_for_url: Optional[str] = None
_init_lock = threading.Lock()


class NotPossible(ValueError):
    """What was asked cannot be saved or done. The words are for the user."""


def init_db() -> None:
    """Create the tables if absent (SQLite and tests; Postgres uses Alembic)."""
    global _initialized_for_url
    url = get_database_url()
    if _initialized_for_url == url:
        return
    from app.core.users import init_db as init_users

    with _init_lock:  # two first calls at once must not both create them
        init_users()
        deliveries.init_db()
        TimedAction.__table__.create(bind=engine, checkfirst=True)
        add_missing_columns("timed_actions", deliver_to="TEXT NOT NULL DEFAULT '[]'")  # Alembic 0050
        TimedActionRun.__table__.create(bind=engine, checkfirst=True)
        _initialized_for_url = url


def utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def moment(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _now(now: Optional[datetime]) -> datetime:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc)


# -- when ----------------------------------------------------------------

#: The calendar repeats every 400 years. A rule is worked out this far on, so
#: that one with no matching day reaches the last year there is (9999) at once
#: instead of after eight thousand years.
_SHIFT = 7600
_FREQS = ("HOURLY", "DAILY", "WEEKLY", "MONTHLY", "YEARLY")
_NOT_READ = "The repeat rule cannot be read. Write one RFC 5545 rule, such as FREQ=MONTHLY;BYMONTHDAY=1."
_TOO_CLOSE = ("The shortest gap between two runs is 60 minutes, so a rule has one minute and one second: "
              "times at other minutes of the hour are items of their own.")
_NOT_HERE = "That repeat rule cannot be used here."
_COUNTED = re.compile(r"[1-9][0-9]{0,5}")
_NUMBER = re.compile(r"([+-]?)([0-9]{1,3})")
_DAY = re.compile(r"(?:([+-]?)([0-9]{1,2}))?(MO|TU|WE|TH|FR|SA|SU)")
_UNTIL = re.compile(r"([0-9]{4})([0-9]{4})(?:T([0-9]{6}))?")
#: The numbers each part may hold: the least, the most, and whether a minus
#: counts from the end. dateutil leaves out a number that is outside and runs
#: the rest, which is another rule than the one that was written.
_NUMBERS = {"BYSETPOS": (1, 366, True), "BYMONTH": (1, 12, False), "BYMONTHDAY": (1, 31, True),
            "BYYEARDAY": (1, 366, True), "BYHOUR": (0, 23, False), "BYMINUTE": (0, 59, False),
            "BYSECOND": (0, 59, False)}
_PARTS = {"FREQ", "INTERVAL", "COUNT", "UNTIL", "WKST", "BYDAY", *_NUMBERS}
#: The parts that RFC 5545 gives a meaning only with some repeats.
_ONLY_WITH = {"BYYEARDAY": ("HOURLY", "YEARLY"), "BYMONTHDAY": ("HOURLY", "DAILY", "MONTHLY", "YEARLY")}
#: Each position is looked up in every period, so a long list is slow work.
_MOST_POSITIONS = 12
MAX_RULE = 500  # characters
_CLOCK_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?")


def local_time(text: Any) -> datetime:
    """``text`` as the clock time it states, with no zone in it."""
    said = _CLOCK_TIME.fullmatch(str(text).strip())
    try:
        read = datetime.fromisoformat(said[0]) if said else None
    except ValueError:
        read = None
    if read is None or not 1970 <= read.year < 9999 - _SHIFT:
        raise NotPossible("The first time must be a date and a clock time, as YYYY-MM-DDTHH:MM, with no zone in it.")
    return read.replace(second=0, microsecond=0)


def _numbers(name: str, value: str) -> List[str]:
    """The numbers of one part of a rule, each once and in its range."""
    least, most, from_the_end = _NUMBERS[name]
    found = [_NUMBER.fullmatch(one) for one in value.split(",")]
    if not all(n and least <= int(n[2]) <= most and (from_the_end or n[1] != "-") for n in found):
        raise NotPossible(_NOT_READ)
    return list(dict.fromkeys(str(int(n[0])) for n in found if n))


def _days(value: str, parts: Dict[str, str]) -> List[str]:
    """The weekdays of a rule, each once. A number before one, such as 2MO,
    is the second in its month or year, so only those repeats may have it."""
    most = {"MONTHLY": 5, "YEARLY": 5 if "BYMONTH" in parts else 53}.get(parts["FREQ"], 0)
    found = [_DAY.fullmatch(one) for one in value.split(",")]
    if not all(d and (d[2] is None or 1 <= int(d[2]) <= most) for d in found):
        raise NotPossible(_NOT_READ)
    if len({d[2] is None for d in found if d}) > 1:
        raise NotPossible(_NOT_HERE)  # dateutil takes the days that are both, not either
    return list(dict.fromkeys((f"{int(d[1] + d[2])}" if d[2] else "") + d[3] for d in found if d))


def _parts(rule: str) -> Dict[str, str]:
    """The parts of a repeat rule. Every one is known, there once and written
    as RFC 5545 has it, so that dateutil reads what the user wrote and no more."""
    if len(rule) > MAX_RULE:
        raise NotPossible(f"A repeat rule has at most {MAX_RULE} characters.")
    parts: Dict[str, str] = {}
    for piece in rule.strip().rstrip(";").upper().removeprefix("RRULE:").split(";"):
        name, _, value = piece.partition("=")
        if name == "BYWEEKNO":  # dateutil counts these weeks wrongly around New Year
            raise NotPossible("A repeat by week number cannot be used here. Give the dates or the weekdays.")
        if name in parts or name not in _PARTS:
            raise NotPossible(_NOT_READ)
        parts[name] = value
    if parts.get("FREQ") not in _FREQS:
        raise NotPossible(f"The repeat must state how often, FREQ= one of {', '.join(_FREQS)}. "
                          "The shortest gap between two runs is 60 minutes.")
    if not all(_COUNTED.fullmatch(parts.get(name, "1")) for name in ("INTERVAL", "COUNT")) \
            or parts.get("WKST", "MO") not in _DAYS:
        raise NotPossible(_NOT_READ)
    for name, repeats in _ONLY_WITH.items():
        if name in parts and parts["FREQ"] not in repeats:
            raise NotPossible(f"{name} has no meaning with FREQ={parts['FREQ']}, only with {', '.join(repeats)}.")
    lists = {name: _numbers(name, parts[name]) for name in _NUMBERS if name in parts}
    if "BYDAY" in parts:
        lists["BYDAY"] = _days(parts["BYDAY"], parts)
    # With one minute and one second in the hour, two runs are at least an hour apart.
    if any(len(lists.get(name, [])) > 1 for name in ("BYMINUTE", "BYSECOND")):
        raise NotPossible(_TOO_CLOSE)
    if len(lists.get("BYSETPOS", [])) > _MOST_POSITIONS:
        raise NotPossible(f"BYSETPOS can hold at most {_MOST_POSITIONS} positions here.")
    if "BYSETPOS" in parts and parts["FREQ"] in ("HOURLY", "WEEKLY"):
        raise NotPossible(_NOT_HERE)  # dateutil counts from the first run, not from the start of its hour or week
    if "UNTIL" in parts:
        until = _UNTIL.fullmatch(parts["UNTIL"])
        if not until:
            raise NotPossible("UNTIL is in the user's own clock time: YYYYMMDD or YYYYMMDDTHHMMSS, with no Z.")
        if int(until[1]) + _SHIFT > 9999:  # past every year there is; it must still be a time
            try:
                datetime.strptime(until[1] + until[2] + (until[3] or "000000"), "%Y%m%d%H%M%S")
            except ValueError as exc:
                raise NotPossible(_NOT_READ) from exc
            del parts["UNTIL"]
        else:  # a date alone means to the end of that day
            parts["UNTIL"] = f"{int(until[1]) + _SHIFT}{until[2]}T{until[3] or '235959'}"
    return {**parts, **{name: ",".join(values) for name, values in lists.items()}}


def _rule(rule: str, first: datetime):
    """The times of the repeat rule as dateutil runs it, ``_SHIFT`` years on."""
    written = ";".join(f"{name}={value}" for name, value in _parts(rule).items())
    try:  # some of what is wrong in a rule shows only while its times are worked out
        yield from rrulestr(written, dtstart=first.replace(year=first.year + _SHIFT))
    except (ValueError, TypeError, IndexError, KeyError) as exc:
        raise NotPossible(_NOT_READ) from exc


def _zone(zone: Any) -> ZoneInfo:
    known = turn_facts.known_zone(zone)
    if not known:
        raise NotPossible("The time zone is not known. Give its IANA name, an area and a city with a slash between them.")
    return ZoneInfo(known)


def _to_utc(local: datetime, zone: ZoneInfo) -> datetime:
    """An hour that does not exist that day is an hour later; one that occurs
    twice is the first of the two."""
    return local.replace(tzinfo=zone, fold=0).astimezone(timezone.utc)


def _times(first_local: str, repeat_rule: str, zone: str, until: datetime):
    """Every time of the item up to ``until``, in UTC, each once."""
    first, where = local_time(first_local), _zone(zone)
    if not (repeat_rule or "").strip():
        yield _to_utc(first, where)
        return
    last = None
    for shifted in _rule(repeat_rule, first):
        due = _to_utc(shifted.replace(year=shifted.year - _SHIFT), where)
        if due > until:
            return
        if last is None or due > last:
            last = due
            yield due


def next_times(first_local: str, repeat_rule: str, zone: str, after: datetime, n: int = 3) -> List[datetime]:
    """The next ``n`` times after ``after``, in UTC; fewer when there are not
    so many in the next five years. Worked in the user's local time and then
    converted, so 08:00 stays 08:00 across a clock change."""
    after, out = _now(after), []
    for due in _times(first_local, repeat_rule, zone, after + LOOK_AHEAD):
        if due > after:
            out.append(due)
            if len(out) == n:
                break
    return out


def in_zone(due: datetime, zone: str) -> str:
    """A time as the user reads it on a card."""
    return f"{due.astimezone(ZoneInfo(zone)):%A %Y-%m-%d %H:%M}"


_EVERY = {"HOURLY": "hour", "DAILY": "day", "WEEKLY": "week", "MONTHLY": "month", "YEARLY": "year"}
_DAYS = {"MO": "Monday", "TU": "Tuesday", "WE": "Wednesday", "TH": "Thursday", "FR": "Friday",
         "SA": "Saturday", "SU": "Sunday"}


def repeat_words(rule: str) -> str:
    """The rule as a person says it; a rule with more in it than how often and
    on which weekdays is shown as it is written, and so is a weekday in a month
    or a year: it is every such day of it, and "every month on Monday" is not."""
    if not rule:
        return "Once"
    parts = dict(p.split("=", 1) for p in rule.upper().removeprefix("RRULE:").split(";") if "=" in p)
    every, often = _EVERY.get(parts.pop("FREQ", "")), parts.pop("INTERVAL", "1")
    days = [_DAYS.get(d) for d in parts.pop("BYDAY", "").split(",") if d]
    if not every or parts or None in days or days and every in ("month", "year"):
        return rule
    said = f"Every {every}" if often == "1" else f"Every {often} {every}s"
    return f"{said} on {', '.join(days)}" if days else said


def checked(fields: Dict[str, Any], now: Optional[datetime] = None,
            before: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The item's fields as they are saved, with ``next`` (up to three times).
    Raises ``NotPossible``. A first time that has passed is refused, unless it
    is the one the item ``before`` already had."""
    now = _now(now)
    title = " ".join(str(fields.get("title") or "").split())
    question = str(fields.get("question") or "").strip()
    if not title or len(title) > MAX_TITLE:
        raise NotPossible(f"Give it a title of at most {MAX_TITLE} characters.")
    if not question or len(question) > MAX_QUESTION:
        raise NotPossible(f"Write the question, in at most {MAX_QUESTION} characters.")
    if any(c == "\0" or "\ud800" <= c <= "\udfff" for c in title + question):
        raise NotPossible("The title or the question holds a character that cannot be stored.")
    zone = _zone(fields.get("time_zone")).key
    first = local_time(fields.get("first_local"))
    rule = str(fields.get("repeat_rule") or "").strip()
    first_local = first.strftime("%Y-%m-%dT%H:%M")
    kept = before is not None and (before["first_local"], before["time_zone"]) == (first_local, zone)
    if _to_utc(first, ZoneInfo(zone)) <= now and not kept:
        raise NotPossible(f"That time has passed. It is now {in_zone(now, zone)} in {zone}.")
    upcoming = next_times(first_local, rule, zone, now)
    if not upcoming:
        raise NotPossible("That never comes up in the next five years.")
    return {"title": title, "question": question, "first_local": first_local, "repeat_rule": rule,
            "time_zone": zone, "next": upcoming}


def places_for(user_id: str, kinds: Any, before: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """The places a result is to go to, of the kinds the user named: which
    phone it is, and how the card says it. None named (``kinds`` None) is the
    item's own when it is being changed, those that are still connected, and
    nowhere otherwise."""
    connected = {p.kind: {"kind": p.kind, "target": p.target, "shown": p.shown} for p in deliveries.places(user_id)}
    if kinds is None:
        return [p for p in (before or {}).get("deliver_to", [])
                if connected.get(p["kind"], {}).get("target") == p["target"]]
    if not isinstance(kinds, list) or any(k not in connected for k in kinds):
        raise NotPossible("That place is not connected. " + (
            f"Connected: {', '.join(sorted(connected))}." if connected else "None is connected."))
    return [connected[k] for k in dict.fromkeys(kinds)]


def still_goes_to(run_id: str, kind: str, target: str) -> bool:
    """The run's item is still there, on or done, and still sends there."""
    init_db()
    with SessionLocal() as session:
        run = session.get(TimedActionRun, run_id)
        item = session.get(TimedAction, run.action_id) if run is not None else None
        return item is not None and item.state in (ON, OVER) and any(
            (p["kind"], p["target"]) == (kind, target) for p in json.loads(item.deliver_to))


# -- a user's items ------------------------------------------------------

def _dict(row: Any) -> Dict[str, Any]:
    out = {c.name: getattr(row, c.name) for c in row.__table__.columns}
    if "deliver_to" in out:
        places = _of_blocks_on(out.pop("deliver_to"))
        if deliveries.any_on():
            out["deliver_to"] = places
    return out


def _of_blocks_on(deliver_to: Optional[str], on: bool = True) -> List[Dict[str, str]]:
    """An item's places of the blocks that are on, or of those that are off:
    a place of a block that is off is kept and neither told nor used."""
    return [p for p in json.loads(deliver_to or "[]") if deliveries.on(p["kind"]) is on]


def _one_at_a_time(session, user_id: str) -> None:
    """Hold this user's lock until the transaction ends, so what is counted is
    what the write is made against. SQLite has one writer at a time."""
    if session.get_bind().dialect.name == "postgresql":
        session.execute(sql_text("SELECT pg_advisory_xact_lock(hashtextextended(:who, 0))"),
                        {"who": f"timed_actions:{user_id}"})


def _mine(session, item_id: str, user_id: str) -> Optional[TimedAction]:
    return session.execute(select(TimedAction).where(
        TimedAction.id == item_id, TimedAction.user_id == user_id).with_for_update()).scalar_one_or_none()


def _room(session, user_id: str, but: Optional[str]) -> None:
    active = session.execute(select(func.count()).select_from(TimedAction).where(
        TimedAction.user_id == user_id, TimedAction.state == ON, TimedAction.id != (but or ""))).scalar_one()
    if active >= MAX_ITEMS:
        raise NotPossible(f"You already have {active} active items, and {MAX_ITEMS} is the most. "
                          "Pause or remove one first.")


def get(item_id: str, user_id: str) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = session.get(TimedAction, item_id)
        return _dict(row) if row is not None and row.user_id == user_id else None


def save(user_id: str, project_id: str, fields: Dict[str, Any], item_id: Optional[str] = None,
         now: Optional[datetime] = None, deliver_to: Optional[List[Dict[str, str]]] = None,
         dropped: Sequence[Dict[str, str]] = ()) -> Optional[Dict[str, Any]]:
    """Save a new item, or change the user's item ``item_id``, and turn it on.
    ``deliver_to`` is ``places_for``'s; None keeps what the item has, without
    those ``dropped``. None when there is no such item of this user."""
    init_db()
    now = _now(now)
    with SessionLocal() as session:
        _one_at_a_time(session, user_id)
        row = _mine(session, item_id, user_id) if item_id else None
        if item_id and row is None:
            return None
        good = checked(fields, now, _dict(row) if row is not None else None)
        upcoming = good.pop("next")
        _room(session, user_id, item_id)
        if row is None:
            row = TimedAction(id=uuid.uuid4().hex, user_id=user_id, project_id=project_id, created_at=utc(now))
            session.add(row)
        for name, value in {**good, "state": ON, "reason": None, "failures": 0,
                            "next_run_at": utc(upcoming[0]), "updated_at": utc(now)}.items():
            setattr(row, name, value)
        if deliver_to is not None:
            row.deliver_to = json.dumps([*deliver_to, *_of_blocks_on(row.deliver_to, on=False)], ensure_ascii=False)
        elif dropped:
            gone = {(p["kind"], p["target"]) for p in dropped}
            row.deliver_to = json.dumps([p for p in json.loads(row.deliver_to or "[]")
                                         if (p["kind"], p["target"]) not in gone], ensure_ascii=False)
        session.commit()
        return _dict(row)


def _rest(session, item: TimedAction, state: str, reason: Optional[str], now: datetime,
          runs: tuple = (WAITING,)) -> None:
    """Take the item off the clock, and end its runs that are in ``runs``."""
    item.state, item.reason, item.next_run_at, item.updated_at = state, reason, None, utc(now)
    session.execute(update(TimedActionRun).where(
        TimedActionRun.action_id == item.id, TimedActionRun.state.in_(runs)).values(
            state=STOPPED, reason=reason or "The item was stopped.", ended_at=utc(now)))


def pause(item_id: str, user_id: str, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """No more runs until it is started again. One that runs now goes on."""
    return _set(item_id, user_id, PAUSED, "You paused it.", _now(now), (WAITING,))


def stop(item_id: str, user_id: str, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """Over at once, a run in progress included; the row is kept."""
    return _set(item_id, user_id, STOPPED, "You stopped it.", _now(now), OPEN)


def _set(item_id: str, user_id: str, state: str, reason: str, now: datetime,
         runs: tuple) -> Optional[Dict[str, Any]]:
    init_db()
    with SessionLocal() as session:
        row = _mine(session, item_id, user_id)
        if row is None:
            return None
        _rest(session, row, state, reason, now, runs)
        session.commit()
        return _dict(row)


def start(item_id: str, user_id: str, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """Put a paused or stopped item back on the clock, from now on."""
    init_db()
    now = _now(now)
    with SessionLocal() as session:
        _one_at_a_time(session, user_id)
        row = _mine(session, item_id, user_id)
        if row is None:
            return None
        if row.state != ON:
            upcoming = next_times(row.first_local, row.repeat_rule, row.time_zone, now, 1)
            if not upcoming:
                raise NotPossible("Its times have all passed. Edit it and give it a new time.")
            _room(session, user_id, item_id)
            row.state, row.reason, row.failures = ON, None, 0
            row.next_run_at, row.updated_at = utc(upcoming[0]), utc(now)
            session.commit()
        return _dict(row)


def remove(item_id: str, user_id: str) -> bool:
    """The item goes and its runs with it; the chats they opened stay. A run in
    progress finds its row gone at the next beat and stops."""
    init_db()
    with SessionLocal() as session:
        row = _mine(session, item_id, user_id)
        if row is None:
            return False
        session.delete(row)
        session.commit()
        return True


def run_now(item_id: str, user_id: str, now: Optional[datetime] = None) -> Optional[Dict[str, Any]]:
    """The item's open run when it has one, else a new run due now. Decided
    under the item's lock, so two presses are one run and one bill."""
    init_db()
    now = _now(now)
    with SessionLocal() as session:
        # The update comes first: it takes the row on PostgreSQL and the
        # writer's place on SQLite, before the open run is looked for.
        if not session.execute(update(TimedAction).where(
                TimedAction.id == item_id, TimedAction.user_id == user_id).values(updated_at=utc(now))).rowcount:
            return None
        run = session.execute(select(TimedActionRun).where(
            TimedActionRun.action_id == item_id, TimedActionRun.state.in_(OPEN)).order_by(
                TimedActionRun.due_at).limit(1)).scalar_one_or_none()
        if run is None:
            taken = set(session.execute(select(TimedActionRun.due_at).where(
                TimedActionRun.action_id == item_id, TimedActionRun.due_at >= utc(now))).scalars())
            while utc(now) in taken:
                now += timedelta(seconds=1)
            run = _run(item_id, user_id, now)
            session.add(run)
            session.commit()
        return _dict(run)


def _run(item_id: str, user_id: str, due: datetime, state: str = WAITING, **values: Any) -> TimedActionRun:
    return TimedActionRun(id=uuid.uuid4().hex, action_id=item_id, user_id=user_id, due_at=utc(due),
                          state=state, attempt=0, failed_tries=0, **values)


_RUN_SHOWN = ("id", "due_at", "started_at", "ended_at", "state", "reason", "conversation_id", "message_id", "seen_at")


def shown_run(run: Dict[str, Any]) -> Dict[str, Any]:
    return {k: run[k] for k in _RUN_SHOWN}


def runs(item_id: str, user_id: str, limit: int = 50) -> Optional[List[Dict[str, Any]]]:
    """The item's runs, newest first; None when it is not this user's."""
    item = get(item_id, user_id)
    if item is None:
        return None
    with SessionLocal() as session:
        rows = session.execute(select(TimedActionRun).where(
            TimedActionRun.action_id == item_id, TimedActionRun.user_id == user_id).order_by(
                TimedActionRun.due_at.desc()).limit(limit)).scalars().all()
        found = [_dict(r) for r in rows]
    answers = [r["message_id"] for r in found if r["message_id"]]
    sent: Dict[str, List[Dict[str, Any]]] = {}
    for row in deliveries.of_answers(user_id, Delivery.message_id.in_(answers)) if answers else []:
        sent.setdefault(row["message_id"], []).append(
            {k: v for k, v in deliveries.shown(row).items() if k in ("id", "kind", "state", "reason", "again")})
    return [{**shown_run(r), "due_shown": in_zone(moment(r["due_at"]), item["time_zone"]),
             **({"deliveries": sent.get(r["message_id"], [])} if deliveries.any_on() else {})} for r in found]


def listing(user_id: str, project_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """The user's items, oldest first, each with its last run and how many
    results they have not looked at."""
    init_db()
    with SessionLocal() as session:
        query = select(TimedAction).where(TimedAction.user_id == user_id)
        if project_id:
            query = query.where(TimedAction.project_id == project_id)
        items = [_dict(r) for r in session.execute(
            query.order_by(TimedAction.created_at, TimedAction.id)).scalars().all()]
        ids = [i["id"] for i in items]
        newest = select(TimedActionRun.action_id, func.max(TimedActionRun.due_at).label("due")).where(
            TimedActionRun.action_id.in_(ids)).group_by(TimedActionRun.action_id).subquery()
        last = {r.action_id: shown_run(_dict(r)) for r in session.execute(
            select(TimedActionRun).join(newest, (TimedActionRun.action_id == newest.c.action_id)
                                        & (TimedActionRun.due_at == newest.c.due))).scalars()}
        new = dict(session.execute(select(TimedActionRun.action_id, func.count()).where(
            TimedActionRun.action_id.in_(ids), TimedActionRun.seen_at.is_(None),
            TimedActionRun.ended_at.is_not(None)).group_by(TimedActionRun.action_id)).all())
    return [{**item, "last_run": last.get(item["id"]), "new_results": new.get(item["id"], 0),
             "repeats": repeat_words(item["repeat_rule"]),
             "next_shown": in_zone(moment(item["next_run_at"]), item["time_zone"]) if item["next_run_at"] else None}
            for item in items]


def seen(item_id: str, user_id: str, now: Optional[datetime] = None) -> bool:
    if get(item_id, user_id) is None:
        return False
    with SessionLocal() as session:
        session.execute(update(TimedActionRun).where(
            TimedActionRun.action_id == item_id, TimedActionRun.user_id == user_id,
            TimedActionRun.ended_at.is_not(None), TimedActionRun.seen_at.is_(None)).values(seen_at=utc(_now(now))))
        session.commit()
    return True


# -- the runner's side ---------------------------------------------------

def claim_due(now: Optional[datetime] = None) -> int:
    """Turn every item that is due into a waiting run and set its next time,
    each in its own transaction. After a stop of the server only the latest
    time that passed runs, and only when it is less than six hours old; the
    others are listed as missed. How many items were claimed."""
    init_db()
    now, claimed = _now(now), 0
    while True:
        with SessionLocal() as session:
            item = session.execute(select(TimedAction).where(
                TimedAction.state == ON, TimedAction.next_run_at <= utc(now)).order_by(
                    TimedAction.next_run_at, TimedAction.id).limit(1).with_for_update(
                        skip_locked=True)).scalar_one_or_none()
            if item is None:
                return claimed
            due = item.next_run_at
            passed, following = [moment(due)], None
            try:
                for time in _times(item.first_local, item.repeat_rule, item.time_zone, now + LOOK_AHEAD):
                    if time > now:
                        following = time
                        break
                    if time > passed[0]:
                        passed.append(time)
            except NotPossible as exc:  # saved when it could be read: it stops, and holds up no one else
                _rest(session, item, STOPPED, str(exc), now)
                session.commit()
                continue
            # Only the caller that moves the item on writes its runs.
            if session.execute(update(TimedAction).where(
                    TimedAction.id == item.id, TimedAction.state == ON, TimedAction.next_run_at == due).values(
                        next_run_at=utc(following) if following else None,
                        state=ON if following else OVER, updated_at=utc(now))).rowcount:
                missed = passed if now - passed[-1] >= TOO_LATE else passed[:-1]
                earlier = len(missed) - MISSED_LISTED
                for nth, time in enumerate(missed[-MISSED_LISTED:]):
                    more = f" So were {earlier} earlier times." if nth == 0 and earlier > 0 else ""
                    _add_once(session, _run(item.id, item.user_id, time, MISSED, ended_at=utc(now),
                                            reason="The Shovel was not running at this time." + more))
                if len(missed) < len(passed):
                    _add_once(session, _run(item.id, item.user_id, passed[-1]))
                claimed += 1
            session.commit()


def _add_once(session, run: TimedActionRun) -> None:
    """A run by hand may already stand at that very second: it is the run."""
    try:
        with session.begin_nested():
            session.add(run)
    except IntegrityError:
        logger.info("a run of item %s stands at %s already", run.action_id, run.due_at)


def take_run(now: Optional[datetime], worker: str) -> Optional[Dict[str, Any]]:
    """The only way a run starts. The oldest one that waits and may start, or
    that runs and has been silent for three minutes, is now ``worker``'s: the
    run's row with its ``item``, and ``taken_over`` when another process had
    it. A person has one run at a time and ten in 24 hours."""
    init_db()
    now, busy = _now(now), []
    run = TimedActionRun
    ready = or_((run.state == WAITING) & or_(run.not_before.is_(None), run.not_before <= utc(now)),
                (run.state == RUNNING) & (func.coalesce(run.beat_at, run.started_at) < utc(now - SILENT)))
    while True:
        with SessionLocal() as session:
            found = session.execute(select(run.id, run.user_id).where(ready, run.user_id.not_in(busy)).order_by(
                run.due_at, run.id).limit(1)).first()
            if found is None:
                return None
            _one_at_a_time(session, found.user_id)
            row = session.execute(select(run).where(run.id == found.id, ready).with_for_update(
                skip_locked=True).execution_options(populate_existing=True)).scalar_one_or_none()
            if row is None:  # another process has it, or had it a moment ago
                busy.append(found.user_id)
                continue
            was = (row.state, row.attempt)
            change: Dict[str, Any] = {"state": RUNNING, "worker": worker, "attempt": row.attempt + 1,
                                      "started_at": utc(now), "beat_at": utc(now), "not_before": None}
            if row.state == WAITING:
                if now - moment(row.due_at) >= TOO_LATE:
                    change = {"state": MISSED, "ended_at": utc(now),
                              "reason": "It could not be started within 6 hours of its time."}
                elif session.execute(select(run.id).where(
                        run.user_id == row.user_id, run.id != row.id, run.state == RUNNING,
                        func.coalesce(run.beat_at, run.started_at) >= utc(now - SILENT)).limit(1)).first():
                    busy.append(row.user_id)
                    continue
                elif session.execute(select(func.count()).select_from(run).where(
                        run.user_id == row.user_id, run.id != row.id,
                        run.started_at > utc(now - timedelta(hours=24)))).scalar_one() >= MAX_RUNS_A_DAY:
                    change = {"state": SKIPPED, "ended_at": utc(now),
                              "reason": f"You had {MAX_RUNS_A_DAY} runs in the last 24 hours, which is the most."}
            mine = session.execute(update(run).where(
                run.id == row.id, run.state == was[0], run.attempt == was[1]).values(**change)).rowcount
            session.commit()
            if mine and change["state"] == RUNNING:
                taken = session.get(run, found.id, populate_existing=True)
                item = session.get(TimedAction, taken.action_id) if taken is not None else None
                if item is not None:
                    return {**_dict(taken), "item": _dict(item), "taken_over": was[0] == RUNNING}


def _held(run: Dict[str, Any]):
    """The run while it is still this worker's, and this start of it."""
    return (TimedActionRun.id == run["id"], TimedActionRun.state == RUNNING,
            TimedActionRun.worker == run["worker"], TimedActionRun.attempt == run["attempt"])


def _change(run: Dict[str, Any], **values: Any) -> bool:
    with SessionLocal() as session:
        changed = session.execute(update(TimedActionRun).where(*_held(run)).values(**values)).rowcount
        session.commit()
        return changed == 1


def beat(run: Dict[str, Any], now: Optional[datetime] = None) -> bool:
    """Still at work. False: the run is no longer this runner's."""
    return _change(run, beat_at=utc(_now(now)))


def in_chat(run: Dict[str, Any], conversation_id: str) -> bool:
    """The chat this run asks in, written before the question is asked."""
    return _change(run, conversation_id=conversation_id)


def wait_for_room(run: Dict[str, Any], now: Optional[datetime] = None) -> bool:
    """The server was busy: later again. That is no failed try."""
    return _change(run, state=WAITING, conversation_id=None, not_before=utc(_now(now) + BUSY_AFTER))


def try_again(run: Dict[str, Any], now: Optional[datetime] = None,
              after: timedelta = RETRY_AFTER) -> Optional[bool]:
    """A try failed. True: the run waits for its one new try, and the chat of
    this one is the caller's to remove. False: it has had it. None: the run is
    no longer this runner's."""
    tries = run["failed_tries"] + 1
    if tries >= MAX_TRIES:
        return False
    waits = _change(run, state=WAITING, failed_tries=tries, conversation_id=None, not_before=utc(_now(now) + after))
    return True if waits else None


def finish(run: Dict[str, Any], state: str, reason: Optional[str] = None, message_id: Optional[str] = None,
           now: Optional[datetime] = None, stop_item: bool = False) -> bool:
    """End the run. Three that failed in a row pause the item; ``stop_item``
    stops it at once with the reason. False: no longer this runner's."""
    now = _now(now)
    with SessionLocal() as session:
        item = session.execute(select(TimedAction).where(
            TimedAction.id == run["action_id"]).with_for_update()).scalar_one_or_none()
        values: Dict[str, Any] = {"state": state, "reason": reason, "message_id": message_id, "ended_at": utc(now)}
        if state == FAILED:
            values["failed_tries"] = run["failed_tries"] + 1
        if item is None or not session.execute(
                update(TimedActionRun).where(*_held(run)).values(**values)).rowcount:
            session.rollback()
            return False
        if state == DONE and message_id and item.state in (ON, OVER):
            # In the transaction that ends the run: one row for each place the
            # user chose for this item, which its sender takes from there.
            for place in _of_blocks_on(item.deliver_to):
                session.add(deliveries.row_of(
                    f"{run['id']}:{place['kind']}:{place['target']}", place["kind"], item.user_id,
                    project_id=item.project_id, conversation_id=run["conversation_id"], message_id=message_id,
                    target=place["target"], now=now))
        if state in (DONE, NEEDS_YOU):
            item.failures = 0
        elif state == FAILED:
            item.failures += 1
        if stop_item:
            _rest(session, item, STOPPED, reason, now)
        elif item.failures >= MAX_FAILURES and item.state == ON:
            _rest(session, item, PAUSED, f"{MAX_FAILURES} runs in a row failed. The last one: {reason}", now)
        session.commit()
        return True


def outcome(turn_end: Optional[Dict[str, Any]]) -> str:
    """How a run ended, from how its turn ended: the one rule, for a turn that
    just ended and for one found after a crash. An answer stored with no
    ending was stopped, or its ending is not known."""
    if turn_end is None or "complete" not in turn_end:
        return STOPPED
    if turn_end.get("ended") == "asked_input":
        return NEEDS_YOU
    return DONE if turn_end.get("complete") else FAILED
