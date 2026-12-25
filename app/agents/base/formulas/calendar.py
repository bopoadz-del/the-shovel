"""The calendar days between two dates, or a date shifted by a whole period.

Elapsed difference: the start day is not counted and the end day is. Beside
it stand the days counting both dates, and the working days among them when
the caller names the weekdays off: no day off is assumed. A count of days
with the weekdays off named is stepped in working days. A month or a year
keeps the same day of the month, or the last day of a shorter month. No
public holidays and no time zone.
"""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.lib.formula_registry import Param, formula

# The span of dates the platform calendar can hold. An amount outside it
# cannot be applied, so it is refused rather than run past the calendar.
_SPAN = (date.max - date.min).days
_WEEK_DAYS = timedelta(weeks=1).days
_WORKING_DAY = "working day"
_PERIODS = ("day", _WORKING_DAY, "week", "month", "year")
_RULE = (
    "elapsed difference: the start day is not counted and the end day is; "
    "a month or a year keeps the same day of the month, or the last day of "
    "a shorter month"
)
_WINDOW_NOTE = (
    "Days counting both dates counts the start day as well; working days leaves "
    "out only the weekly days off given, never a public holiday."
)
_WORKING_RULE = (
    "working days: the start day is not counted, so working day 1 is the first "
    "working day after it (before it, for a negative count), and the date given "
    "is the last working day counted. When the start day is itself worked and "
    "counted as day 1, the count to step is one fewer"
)
_WORKING_NOTE = "Only the weekly days off given ({}) are left out, never a public holiday."


def _present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return bool(value)
    return bool(value.strip()) if isinstance(value, str) else True


def _refusal(reason: str, *fields: str) -> Dict[str, Any]:
    return {"error": reason, "needs_input": list(fields)}


def _calendar_date(value: Any) -> Tuple[Optional[date], Optional[Dict[str, Any]]]:
    text = value.strip() if isinstance(value, str) else ""
    try:
        parsed = date.fromisoformat(text)
    except ValueError:
        return None, _refusal("not_a_date")
    if parsed.isoformat() != text:
        return None, _refusal("not_a_date")
    return parsed, None


def _whole(amount: Any) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    number = amount if isinstance(amount, (int, float)) and not isinstance(amount, bool) else None
    if number is None or not float(number).is_integer():
        return None, _refusal("not_whole", "amount")
    return int(number), None


def _period(unit: Any) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    name = str(unit or "").strip().lower()
    name = name[:-1] if name[:-1] in _PERIODS and name.endswith("s") else name
    if name not in _PERIODS:
        return None, _refusal("unknown_unit", "period_unit")
    return name, None


def _days_off(value: Any) -> Tuple[List[int], Optional[Dict[str, Any]]]:
    """The weekdays off as numbers (Monday 0), from names in a list or a text."""
    names = value if isinstance(value, (list, tuple)) else str(value or "").replace(",", " ").split()
    week = {name.lower(): number for days in (calendar.day_name, calendar.day_abbr)
            for number, name in enumerate(days)}
    given = [str(name).strip().lower() for name in names]
    if any(name not in week for name in given):
        return [], _refusal("unknown_day", "weekdays_off")
    return sorted({week[name] for name in given}), None


def _worked(start: date, days: int, off: List[int]) -> int:
    """How many of ``days`` days from ``start`` are not on a weekday off."""
    weeks, rest = divmod(days, _WEEK_DAYS)
    return weeks * (_WEEK_DAYS - len(off)) + sum(
        (start.weekday() + i) % _WEEK_DAYS not in off for i in range(rest))


def _step_worked(start: date, amount: int, off: List[int]) -> Optional[date]:
    """The last of ``amount`` working days after ``start`` (before it when
    negative), or None past the calendar. ``amount`` is not 0 and ``off``
    leaves a weekday worked."""
    way = 1 if amount > 0 else -1
    # Whole weeks first, all but the last working day's own week: what is
    # left is stepped day by day and so ends on a working day.
    weeks, rest = divmod(abs(amount) - 1, _WEEK_DAYS - len(off))
    ordinal, left = start.toordinal() + way * weeks * _WEEK_DAYS, rest + 1
    while left:
        ordinal += way
        left -= (start.weekday() + ordinal - start.toordinal()) % _WEEK_DAYS not in off
    return _on_calendar(ordinal)


def _on_calendar(ordinal: int) -> Optional[date]:
    if ordinal < date.min.toordinal() or ordinal > date.max.toordinal():
        return None
    return date.fromordinal(ordinal)


def _add_months(start: date, months: int) -> Optional[date]:
    index = start.month - 1 + months
    year, month = start.year + index // 12, index % 12 + 1
    if year < date.min.year or year > date.max.year:
        return None
    last = calendar.monthrange(year, month)[1]
    return date(year, month, min(start.day, last))


def _shift(start: date, amount: int, period: str) -> Optional[date]:
    if period == "day":
        return _on_calendar(start.toordinal() + amount)
    if period == "week":
        return _on_calendar(start.toordinal() + amount * _WEEK_DAYS)
    return _add_months(start, amount if period == "month" else amount * 12)


@formula(
    owner="base",
    display_name="Calendar date step",
    description=(
        "The calendar days between two dates, or the date a whole number of "
        "days, weeks, months or years before or after a date. The count is the "
        "elapsed difference; the days counting both dates, and the working days "
        "among them when the weekly days off are given, stand beside it. A "
        "number of days with the weekly days off given is stepped in working "
        "days. A month or a year keeps the same day of the month, or the last "
        "day of a shorter month."
    ),
    inputs={
        "start_date": Param("-", label="start date"),
        "end_date": Param("-", label="end date"),
        "amount": Param("count", -_SPAN, _SPAN, label="period count"),
        "period_unit": Param("-", label="period unit"),
        "weekdays_off": Param("-", label="weekly days off, by name"),
    },
    outputs={"elapsed_days": "d", "elapsed_weeks": "week", "days_counting_both_dates": "d",
             "working_days": "days", "result_date": "-", "rule": "-"},
    main_output="elapsed_days",
    standard="Gregorian calendar",
    when_to_use=(
        "Any date derived by adding or counting a period — a completion date "
        "plus a contractual period, the days between two dates — is computed "
        "here, never by prose arithmetic. Worked example on invented dates: a "
        "substantial-completion date of 2041-03-10 plus 30 days of extension "
        "is start_date=2041-03-10, amount=30, period_unit=day, giving "
        "result_date 2041-04-09; the days from a progress date of "
        "2041-03-10 to a milestone date of 2041-04-09 are start_date and "
        "end_date, giving elapsed_days 30. The same span in weeks is the "
        "output elapsed_weeks: a plan step that names it gives a figure in "
        "weeks, so a quantity divided by it is a rate per week. The days an "
        "activity has from its start date to its finish date, both worked, are "
        "the output days_counting_both_dates; with weekdays_off given, "
        "working_days leaves out the days off: 2041-03-10 to 2041-03-19 is "
        "elapsed_days 9, days_counting_both_dates 10 and, with weekdays_off "
        "sunday, working_days 8. A number of working days from a date is "
        "amount, period_unit=working day and weekdays_off: 2041-03-10 and 7 with "
        "weekdays_off sunday is result_date 2041-03-18, the start day not "
        "counted; a negative amount steps back."
    ),
)
def calendar_date_step(
    start_date: str,
    end_date: str = "",
    amount: Optional[float] = None,
    period_unit: str = "",
    weekdays_off: Any = "",
) -> Dict[str, Any]:
    """Days from start to end, or start shifted by a whole period. A date that
    is not a calendar date, a part of a period, an unknown period, both an end
    and a period, neither, days off with a period other than days, or working
    days with no day off named, is refused — never guessed."""
    end_given, amount_given = _present(end_date), _present(amount)
    if end_given and _present(period_unit) and not amount_given:
        # The period unit was given; what the refusal asks for is the amount.
        return _refusal("period_unit only applies with amount", "amount")
    if end_given and amount_given:
        return _refusal("both_given", "end_date", "amount")
    if not end_given and not amount_given:
        return _refusal("neither_given", "end_date", "amount")
    start, bad = _calendar_date(start_date)
    if bad:
        bad["needs_input"] = ["start_date"]
        return bad
    if end_given:
        end, bad = _calendar_date(end_date)
        if bad:
            bad["needs_input"] = ["end_date"]
            return bad
        days = (end - start).days
        out = {"elapsed_days": days, "elapsed_weeks": round(days / 7, 10), "rule": _RULE,
               "standard": "Gregorian calendar"}
        off, bad = _days_off(weekdays_off)
        if bad:
            return bad
        if days >= 0:
            out["days_counting_both_dates"] = days + 1
            out["note"] = _WINDOW_NOTE
            if off:
                out["working_days"] = _worked(start, days + 1, off)
        return out
    off, bad = _days_off(weekdays_off)
    if bad:
        return bad
    whole, bad = _whole(amount)
    if bad:
        return bad
    period, bad = _period(period_unit)
    if bad:
        return bad
    if period == _WORKING_DAY and not off:
        return _refusal("working days need the weekly days off", "weekdays_off")
    if off and period not in ("day", _WORKING_DAY):
        return _refusal("weekdays_off only applies with end_date or an amount of days", "period_unit")
    if len(off) == _WEEK_DAYS:
        return _refusal("no_day_worked", "weekdays_off")
    working = bool(off and whole)  # no day is counted in a step of 0
    result = _step_worked(start, whole, off) if working else _shift(start, whole, "day" if off else period)
    if result is None:
        return _refusal("not_a_date", "start_date", "amount")
    if working:
        note = _WORKING_NOTE.format(", ".join(calendar.day_name[number] for number in off))
        return {"result_date": result.isoformat(), "rule": _WORKING_RULE, "note": note,
                "standard": "Gregorian calendar"}
    return {"result_date": result.isoformat(), "rule": _RULE, "standard": "Gregorian calendar"}
