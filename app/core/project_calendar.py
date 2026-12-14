"""The project's declared working week — one reader for every schedule path.

A project's working week (which weekdays are worked, Monday=0, and its
holidays) is project data. It is declared either on the call itself
(``work_weekdays`` / ``holidays`` arguments) or once on the project's profile
under ``working_week``. Nothing here assumes a week: when neither declares one
the reader returns ``None`` and the caller says what is missing with
:data:`MISSING_WORKING_WEEK` instead of dating or bucketing the programme.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from datetime import date
from typing import Any

from pydantic import ValidationError

from app.schemas.cpm import WorkCalendar

logger = logging.getLogger(__name__)

#: What a schedule path asks for when it needs dates or weeks and the project
#: declared no working week.
MISSING_WORKING_WEEK = (
    "the project's working week: which weekdays are worked (Monday=0, so a "
    "Sunday to Thursday week is 6, 0, 1, 2, 3) and its holidays as YYYY-MM-DD; "
    "no working week is assumed"
)

#: The key a project profile declares its week under.
PROFILE_KEY = "working_week"
#: The profile key for the weekday (Monday=0) a calendar view opens a week on.
#: It orders what is drawn; it never changes which days are worked.
WEEK_START_KEY = "week_starts_on"


class WorkingWeekError(ValueError):
    """A declared working week that cannot be read as one."""


def needs_working_week(what: str) -> str:
    """The refusal for ``what`` (e.g. "calendar dates") without a declared week."""
    return f"{what} need {MISSING_WORKING_WEEK}."


def _declared(source: Any) -> WorkCalendar | None:
    if not isinstance(source, Mapping):
        return None
    days = source.get("work_weekdays")
    if days in (None, "", []):
        return None
    holidays = source.get("holidays")
    if holidays in (None, "", []):
        holidays = []
    if isinstance(days, str):
        days = [part for part in days.replace(",", " ").split() if part]
    if isinstance(holidays, str):
        holidays = [part for part in holidays.replace(",", " ").split() if part]
    if not isinstance(days, (list, tuple)):
        raise WorkingWeekError(
            f"work_weekdays {days!r} is not a working week: give the worked "
            "weekdays as a list of weekday numbers (Monday=0 .. Sunday=6)")
    if not isinstance(holidays, (list, tuple)):
        raise WorkingWeekError(
            f"holidays {holidays!r} is not a holiday list: give the dates as "
            "a list, each YYYY-MM-DD")
    try:
        weekdays = [int(str(d).strip()) for d in days]
    except ValueError as exc:
        raise WorkingWeekError(
            f"work_weekdays {days!r} are not weekday numbers (Monday=0 .. Sunday=6)"
        ) from exc
    try:
        parsed_holidays = [
            h if isinstance(h, date) else date.fromisoformat(str(h).strip())
            for h in holidays
        ]
    except ValueError as exc:
        raise WorkingWeekError(
            f"holidays {holidays!r} are not dates: give each as YYYY-MM-DD"
        ) from exc
    try:
        return WorkCalendar(work_weekdays=weekdays, holidays=parsed_holidays)
    except ValidationError as exc:
        reasons = "; ".join(str(e.get("msg", "")) for e in exc.errors())
        raise WorkingWeekError(f"the working week cannot be read: {reasons}") from exc


def calendar_settings(work_weekdays: Any, holidays: Any,
                      week_starts_on: Any) -> dict[str, Any]:
    """The profile values that record a project's calendar, shape checked.

    A value of ``None`` means "not set". No weekdays and no holidays is a
    project with no declared week; holidays without weekdays are refused.
    """
    week = _declared({"work_weekdays": work_weekdays, "holidays": holidays})
    if week is None and holidays not in (None, "", []):
        raise WorkingWeekError(
            "holidays need the worked weekdays as well: give work_weekdays "
            "(Monday=0 .. Sunday=6)")
    if week_starts_on is not None and (
            type(week_starts_on) is not int or not 0 <= week_starts_on <= 6):
        raise WorkingWeekError(
            f"week_starts_on {week_starts_on!r} is not a weekday number "
            "(Monday=0 .. Sunday=6)")
    stored = None
    if week is not None:
        stored = {"work_weekdays": week.work_weekdays,
                  "holidays": sorted({d.isoformat() for d in week.holidays})}
    return {PROFILE_KEY: stored, WEEK_START_KEY: week_starts_on}


def declared_work_calendar(
    explicit: Mapping[str, Any] | None = None,
    profile: Mapping[str, Any] | None = None,
) -> WorkCalendar | None:
    """The project's working week, or ``None`` when none is declared.

    ``explicit`` is the call's own arguments (``work_weekdays`` and
    ``holidays``); it wins over the profile's ``working_week``. A declaration
    that cannot be read raises :class:`WorkingWeekError` naming what is wrong.
    """
    found = _declared(explicit)
    if found is not None:
        return found
    if isinstance(profile, Mapping):
        return _declared(profile.get(PROFILE_KEY))
    return None


def calendar_changed_note(used_week: Mapping[str, Any] | None,
                          profile: Mapping[str, Any] | None) -> str | None:
    """What to tell the reader of dates made on ``used_week``, or ``None``.

    Dates already computed are kept; when the week the project declares now
    differs from the one they were made on, that is said rather than the
    programme being re-dated without a word.
    """
    try:
        current = declared_work_calendar(None, profile)
    except WorkingWeekError as exc:
        return (f"Dates use the week this schedule was built on; the project "
                f"calendar could not be read: {exc}")
    if current is None:
        return None
    used = declared_work_calendar(used_week)
    if (set(used.work_weekdays) == set(current.work_weekdays)
            and set(used.holidays) == set(current.holidays)):
        return None
    return ("Dates use the working week this schedule was built on. The project "
            "calendar now differs: rebuild the schedule to date it on the "
            "current one.")


def project_profile(project_id: str | None) -> Mapping[str, Any] | None:
    """The profile on record for ``project_id``, or ``None`` when there is none.

    A profile that cannot be read raises :class:`WorkingWeekError`: an
    unreadable profile is not a project without a declared week.
    """
    if not project_id:
        return None
    from app.core.projects import get_project

    try:
        record = get_project(str(project_id), user_id=None,
                             include_admin_approved=True, doc_limit=0)
    except Exception as exc:  # any read failure is named, never taken as "no week"
        logger.warning("could not read the profile of project %s", project_id, exc_info=True)
        raise WorkingWeekError(
            f"the project's working week could not be read from its profile: {exc}"
        ) from exc
    profile = (record or {}).get("profile")
    return profile if isinstance(profile, Mapping) else None


def calendar_for_call(*sources: Mapping[str, Any] | None) -> WorkCalendar | None:
    """The working week a schedule call runs on.

    Each source is a mapping of the call's arguments (params, input data); the
    first that declares ``work_weekdays`` wins, then the profile of the first
    ``project_id`` they carry.
    """
    project_id = None
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        found = _declared(source)
        if found is not None:
            return found
        project_id = project_id or source.get("project_id")
    return declared_work_calendar(None, project_profile(project_id))
