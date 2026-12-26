"""Shared helpers for the construction container package."""

import re
from datetime import datetime
from typing import Any, Optional
import logging

from app.lib.boq_units import in_one_unit
from app.lib.written_number import THE_CALL, figure_in_words, lone_point_reading, point_use, read_number, unit_written

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """``value`` as a float, or ``default`` when it is not one number ("10%"
    is 10, "1,200.00" is 1200, "1,5" is 1.5; text and None give the default,
    and so does "1,250" where the call's other inputs do not decide it)."""
    if isinstance(value, str):
        value = value.replace("%", "")
    number = read_number(value)
    return default if number is None else number


def _parse_money_str(value: Any, point_groups: Optional[bool] = THE_CALL, amount: bool = False) -> Optional[float]:
    """The figure in a money string, or None: read_number's rules, with words
    and a unit around the figure ignored ("1,200.00 AED/m3" is 1200, "(8,450.50)"
    is -8450.5). None when the text holds no figure, or more than one. With
    ``amount`` the text is a sum of money and a K, M or B after it is its scale;
    without, it is a rate or a quantity and has none."""
    if isinstance(value, str):
        value = _SHORT_MARK_RE.sub("", value)
    return figure_in_words(value, point_groups=point_groups, amount=amount)


def _quantity_points(quantities: dict) -> "tuple[Optional[bool], list, str]":
    """How the point is used in a set of named quantities (point_use), and the
    figures whose one mark reads two ways: the list and the sentence that name
    them (lone_point_reading)."""
    given = {name: value.get("quantity") if isinstance(value, dict) else value for name, value in quantities.items()}
    point_groups = point_use(given.values(), given_in_the_call=True)
    return (point_groups, *lone_point_reading(((f"{name} quantity", value) for name, value in given.items()), point_groups))


def _stated_quantity(value: Any, point_groups: Optional[bool] = None,
                     key_unit: str = "") -> "tuple[Optional[float], str, str]":
    """A quantity given bare or as ``{"quantity": .., "unit": ..}``: its figure,
    its unit, and why there is no figure (``None``; one not given is not 0).

    The unit is the one given beside it, else the one written with the figure
    ("5 t"), else ``key_unit``, the one its name ends with. A figure written in
    another of them is turned into the one given, or not used."""
    unit = ""
    if isinstance(value, dict):
        unit, value = str(value.get("unit") or "").strip(), value.get("quantity")
    unit = unit or key_unit
    if value is None or value == "":
        return None, unit, "no quantity is given"
    number = figure_in_words(value, point_groups=point_groups)
    if number is None:
        return None, unit, f"the quantity {value!r} could not be read as one number; give it as a plain number"
    return in_one_unit(number, unit_written(value), unit)


#: A short word glued to the front of an amount: "Rs.500", "Rs500".
_SHORT_MARK_RE = re.compile(r"^\s*(?![mM][23]\b)[A-Za-z]{1,4}\.?(?=\d)")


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
