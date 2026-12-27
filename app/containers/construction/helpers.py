"""Shared helpers for the construction container package."""

import re
from datetime import datetime
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Convert anything to a float without crashing on bad input.

    The audit flagged several _safe_float(p.get(...)) sites that crash with
    ValueError when the user passes a string like "10%" or "1,200" or None.
    This swallows those cases and returns `default` instead.
    """
    if value is None or value == "":
        return default
    try:
        if isinstance(value, str):
            value = value.replace(",", "").replace("%", "").strip()
            if not value:
                return default
        return float(value)
    except (ValueError, TypeError):
        return default


def _parse_money_str(value: Any) -> Optional[float]:
    """Parse a money string handling US (1,234,567.89) and EU (1.234.567,89)
    thousands/decimal conventions. Returns None if unparseable.

    Heuristics for ambiguous cases (single separator, no other):
    - followed by exactly 3 digits → thousands separator ("500.000" → 500000)
    - followed by 1-2 or 4+ digits → decimal separator ("1.5", "1.2345")
    Multiple occurrences of one separator → all thousands ("1.234.567" → 1234567).
    """
    if value is None:
        return None
    s = re.sub(r"[^0-9,.\-]", "", str(value))
    if not s or s in ("-", ".", ","):
        return None

    has_comma = "," in s
    has_period = "." in s

    if has_comma and has_period:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif has_comma:
        if s.count(",") > 1:
            s = s.replace(",", "")
        else:
            after = s.split(",")[-1]
            s = s.replace(",", "") if len(after) == 3 else s.replace(",", ".")
    elif has_period:
        if s.count(".") > 1:
            s = s.replace(".", "")
        else:
            after = s.split(".")[-1]
            if len(after) == 3:
                s = s.replace(".", "")

    try:
        return float(s)
    except ValueError:
        return None


class InputOfAnotherKind(ValueError):
    """A caller gave a workflow input in another kind than the workflow reads
    it in (a list where one number is read, text where a table is read). It
    carries the input's name (``name``) and what is read (``needed``), so the
    refusal says which input to give again; the container's ``route`` turns
    it into the workflow's own refusal. Made by ``another_kind``."""

    name: str = ""
    needed: str = ""


def another_kind(name: str, needed: str, got: Any) -> InputOfAnotherKind:
    """The refusal for the input ``name``, read as ``needed``, given ``got``:
    its words name the input, what is needed and what was given."""
    given = ("a list" if isinstance(got, (list, tuple, set))
             else "a table" if isinstance(got, dict)
             else "yes or no" if isinstance(got, bool)
             else f"the number {got}" if isinstance(got, (int, float))
             else f"the text {str(got)[:60]!r}")
    refusal = InputOfAnotherKind(f"{name}: {needed} is needed, and {given} was given")
    refusal.name, refusal.needed = name, needed
    return refusal


_ONE_FIGURE = re.compile(r"-?\d[\d.,]*")


def as_number(value: Any, name: str) -> Optional[float]:
    """A caller's figure for the input ``name``, read the same way by every
    workflow. ``None`` when it was not given, so an ``a or b or 0`` chain goes
    on as before. A number as it is. Text that is a number as it is; text
    holding one figure with a currency word, thousands separators or a percent
    sign round it, as that figure. Anything else (a list, a table, yes or no,
    words, text holding two figures) raises ``InputOfAnotherKind``."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise another_kind(name, "one number", value)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            figures = _ONE_FIGURE.findall(text)
            if len(figures) == 1:
                parsed = _parse_money_str(figures[0])
                if parsed is not None:
                    return parsed
    raise another_kind(name, "one number", value)


def as_table(value: Any, name: str) -> dict:
    """A caller's table of names and values for the input ``name``: the table
    itself, an empty one when it was not given, and ``InputOfAnotherKind`` for
    a list, a number or text."""
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return value
    raise another_kind(name, "a table of names and values", value)


def as_text(value: Any, name: str) -> str:
    """A caller's words for the input ``name``: the text itself, a number as
    its own text, empty when it was not given, and ``InputOfAnotherKind`` for
    a list or a table."""
    if value is None:
        return ""
    if isinstance(value, bool) or isinstance(value, (list, tuple, set, dict)):
        raise another_kind(name, "one piece of text", value)
    return str(value)


def as_paths(value: Any, name: str) -> list:
    """A caller's file or files for the input ``name``, as a list of path
    texts: one path alone becomes a list of one, nothing given an empty list,
    and a list holding anything but text raises ``InputOfAnotherKind``."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        return list(value)
    raise another_kind(name, "a file path, or a list of file paths", value)


def texts_read(input_data: Any, params: Any, *names: str) -> Any:
    """``input_data`` as given, once each input in ``names`` (read from it, or
    else from ``params``) was read as text by ``as_text``: a list or a table
    given where a block reads text raises ``InputOfAnotherKind`` naming it,
    which the container's ``route`` turns into the workflow's own refusal."""
    data = input_data if isinstance(input_data, dict) else {}
    given = params if isinstance(params, dict) else {}
    for name in names:
        as_text(data.get(name) or given.get(name), name)
    return input_data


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


def _safe_iso_date(value: Any) -> Optional[datetime]:
    """Parse a date string tolerating common AEC formats.

    Handles: ISO 8601 (with/without Z), `YYYY-MM-DD`, `DD/MM/YYYY`,
    `MM/DD/YYYY`, Primavera's date strings. Returns None on failure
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
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None
