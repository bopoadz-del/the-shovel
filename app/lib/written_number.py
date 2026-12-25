"""A figure as a document writes it, read as a number: one reader for bills,
money and plain inputs, so the same text is the same number wherever it is read.

* "1,234.50" and "1.234,50": the last mark is the decimal mark, the other one
  groups thousands.
* "1,5" and "0,125": a single comma that cannot group thousands is a decimal
  mark. "1,234" groups thousands.
* "(1,200.00)" is the accountant's negative; a currency code or sign on either
  side is not part of the figure.
* "500.000" reads as 500 unless the caller says a point may group thousands
  (``point_groups=True``, how money amounts are read here).

Anything else that is not one finite number is None: unreadable is never zero.
"""
from __future__ import annotations

import math
import re
from typing import Any, Optional

from app.core.currencies import ABBREVIATIONS, CODE_OR_SYMBOL_PATTERN

_MARK = rf"(?:{CODE_OR_SYMBOL_PATTERN}|(?:{'|'.join(ABBREVIATIONS)})(?![A-Za-z]))\.?"
_MARK_BEFORE_RE = re.compile(rf"^{_MARK}\s*")
_MARK_AFTER_RE = re.compile(rf"\s*(?<![A-Za-z]){_MARK}$")
_GROUP_SPACE_RE = re.compile(r"(?<=\d)[\s'\u2019](?=\d{3}(?!\d))")
_PLAIN_RE = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _groups_thousands(text: str, mark: str) -> bool:
    """True when every ``mark`` in ``text`` closes a group: "1,234,567", and
    the lakh grouping "12,34,567". A figure led by 0 is never grouped."""
    m = re.escape(mark)
    return re.fullmatch(rf"[1-9]\d{{0,2}}(?:{m}\d{{2,3}})*{m}\d{{3}}", text) is not None


def read_number(value: Any, *, point_groups: bool = False) -> Optional[float]:
    """``value`` as a finite float, or None when it is not one number."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    text = str(value).strip().replace("\u2212", "-")
    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()
    text = _MARK_AFTER_RE.sub("", _MARK_BEFORE_RE.sub("", text)).strip()
    if text[:1] in ("-", "+"):
        negative = negative or text[0] == "-"
        text = _MARK_BEFORE_RE.sub("", text[1:].strip())
    text = _GROUP_SPACE_RE.sub("", text)

    if "," in text and "." in text:
        decimal = max(",.", key=text.rfind)
        group = "." if decimal == "," else ","
        whole, _, rest = text.rpartition(decimal)
        if decimal in whole or not re.fullmatch(rf"\d+(?:{re.escape(group)}\d{{2,3}})*{re.escape(group)}\d{{3}}", whole):
            return None
        text = whole.replace(group, "") + "." + rest
    elif "," in text:
        if _groups_thousands(text, ","):
            text = text.replace(",", "")
        elif text.count(",") == 1:
            text = text.replace(",", ".")
        else:
            return None
    elif text.count(".") > 1 or (point_groups and "." in text):
        if _groups_thousands(text, "."):
            text = text.replace(".", "")
        elif text.count(".") > 1:
            return None

    if not _PLAIN_RE.fullmatch(text):
        return None
    number = float(text)
    if not math.isfinite(number):
        return None
    return -number if negative else number
