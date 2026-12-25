"""Shared helpers for the construction container package."""

import re
from datetime import datetime
from typing import Any, Optional
import logging

from app.lib.written_number import read_number

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """``value`` as a float, or ``default`` when it is not one number ("10%"
    is 10, "1,200" is 1200, "1,5" is 1.5; text and None give the default)."""
    if isinstance(value, str):
        value = value.replace("%", "")
    number = read_number(value)
    return default if number is None else number


def _parse_money_str(value: Any) -> Optional[float]:
    """The amount in a money string, or None: read_number's rules, with words
    around the figure ignored and a point that can group thousands read as
    grouping them ("500.000" is 500000; "1234.567", "0.500" and "1.5" are
    not grouped). A value that is already a number is returned as it is."""
    if value is None or isinstance(value, (int, float)):
        return read_number(value)
    return read_number(re.sub(r"[^0-9,.\-]", "", str(value)).strip(".,"), point_groups=True)


def as_rows(value: Any, text_key: str = "description") -> list:
    """A declared list input as a list of dict rows, so a handler can ``.get``
    each item without crashing on a plain string.

    A declared list input (issues, bids, systems, BOQ line items, …) may reach
    a handler as a list of dicts, a list that mixes dicts and plain strings, a
    single dict, or a single string -- because the model, or the user, gave the
    item as free text. Every string item becomes ``{text_key: item}``: the
    item's own words are read as that field (its description / name), never
    dropped and never replaced by an invented value. ``None`` / empty becomes
    ``[]``. ``text_key`` is the field the calling handler reads the item's text
    from (e.g. ``"name"`` for a system, ``"description"`` for a BOQ row)."""
    if value is None or value == "":
        return []
    if isinstance(value, dict):
        return [value]
    if isinstance(value, str):
        return [{text_key: value}]
    if isinstance(value, (list, tuple)):
        rows = []
        for item in value:
            if isinstance(item, dict):
                rows.append(item)
            elif item is None or item == "":
                continue
            else:
                rows.append({text_key: str(item)})
        return rows
    return [{text_key: str(value)}]


_NUMERIC_DATE_RE = re.compile(r"(\d{1,2})([/-])(\d{1,2})\2\d{4}")


def numeric_date_order(values: Any) -> "tuple[bool, Optional[str]]":
    """How the all-figure dates of one list are read: ``(month_first, example)``.

    The dates of one list share one order. It is day first, unless a date in
    the list can only be month first ("04/13/2027") and none can only be day
    first. ``example`` is the first date both orders would read ("03/04/2027"),
    for the answer to say which was used; None when there is none."""
    day_only = month_only = False
    example = None
    for value in values:
        m = _NUMERIC_DATE_RE.fullmatch(str(value or "").strip())
        if not m:
            continue
        first, second = int(m.group(1)), int(m.group(3))
        day_only |= first > 12
        month_only |= second > 12
        if example is None and first <= 12 and second <= 12 and first != second:
            example = m.group(0)
    return month_only and not day_only, example


def _safe_iso_date(value: Any, month_first: bool = False) -> Optional[datetime]:
    """Parse a date string tolerating common AEC formats.

    Handles: ISO 8601 (with/without Z), `YYYY-MM-DD`, `DD/MM/YYYY`,
    `MM/DD/YYYY`, Primavera's date strings. A date both orders would read is
    day first unless ``month_first`` (see numeric_date_order). Returns None on failure
    instead of crashing — the audit flagged datetime.fromisoformat()
    blowing up on legitimate non-ISO inputs.
    """
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    s = str(value).strip()
    # ISO 8601 with optional trailing Z
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        logger.warning(
            "swallowed %s in _safe_iso_date() — continuing",
            "ValueError", exc_info=True,
        )
    # Common alternates
    day_order, month_order = ("%d/%m/%Y", "%d-%m-%Y"), ("%m/%d/%Y", "%m-%d-%Y")
    ordered = month_order + day_order if month_first else day_order + month_order
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", *ordered, "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None
