"""A figure as a document writes it, read as a number: one reader for bills,
money and plain inputs, so the same text is the same number wherever it is read.

* "1,234.50" and "1.234,50": the last mark is the decimal mark, the other one
  groups thousands.
* "1,5" and "0,125": a single comma that cannot group thousands is a decimal
  mark. "1,234" groups thousands.
* "(1,200.00)" and "1,200.00-" are the accountant's negatives; a currency code
  or sign on either side is not part of the figure.
* "1.250" alone reads two ways, 1.25 or 1,250, and is None: it is reported, not
  chosen. The other figures of the same document may settle it (``point_use``),
  and the caller passes that on as ``point_groups``.
* ``figure_in_words`` reads the one figure of a cell that also holds words or a
  unit ("1,200 AED/m3", "approx 40", "40 cu m").

Anything else that is not one finite number is None: unreadable is never zero.
"""
from __future__ import annotations

import math
import re
from typing import Any, Iterable, Optional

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


def _bare(text: str) -> "tuple[str, bool]":
    """``text`` without currency marks and without its sign, and whether the
    sign makes it negative: "-40", "(40)", "SAR (40)" and "40-" all do."""
    text = text.strip().replace("\u2212", "-")
    negative = False
    while True:
        shorter = _MARK_AFTER_RE.sub("", _MARK_BEFORE_RE.sub("", text)).strip()
        if shorter.startswith("(") and shorter.endswith(")"):
            shorter, negative = shorter[1:-1].strip(), True
        elif shorter[:1] in ("-", "+"):
            shorter, negative = shorter[1:].strip(), negative or shorter[0] == "-"
        elif shorter.endswith("-") and shorter[-2:-1].isdigit():
            shorter, negative = shorter[:-1], True
        if shorter == text:
            return _GROUP_SPACE_RE.sub("", text), negative
        text = shorter


_TWO_WAYS_RE = re.compile(r"[1-9]\d{0,2}\.\d{3}")
_POINT_DECIMAL_RE = re.compile(r"(?:0|\d{4,})?\.\d+|\d+\.(?:\d{1,2}|\d{4,})|\d[\d,]*,\d{3}\.\d+")
_POINT_GROUPS_RE = re.compile(r"\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:\.\d{3}){2,}|\d+,(?:\d{1,2}|\d{4,})|0,\d+")


def reads_two_ways(value: Any) -> bool:
    """True for text whose one point may be a decimal mark or may group
    thousands: "1.250" is, "0.250", "12.5" and "1250.000" are not."""
    return isinstance(value, str) and _TWO_WAYS_RE.fullmatch(_bare(value)[0]) is not None


def point_use(values: Iterable[Any]) -> Optional[bool]:
    """How the figures of one document use the point: True when it groups
    thousands ("1.250,00" or "2,5" stands among them), False when it is the
    decimal mark ("31.50"), None when none of them says or they disagree."""
    texts = [_bare(v)[0] for v in values if isinstance(v, str)]
    groups = any(_POINT_GROUPS_RE.fullmatch(t) for t in texts)
    decimal = any(_POINT_DECIMAL_RE.fullmatch(t) for t in texts)
    return groups if groups != decimal else None


def read_number(value: Any, *, point_groups: Optional[bool] = None) -> Optional[float]:
    """``value`` as a finite float, or None when it is not one number.

    ``point_groups`` says how a point that reads two ways is used: True groups
    thousands, False is the decimal mark, None is not known (the figure is
    then None)."""
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    text, negative = _bare(str(value))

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
    elif text.count(".") > 1:
        if not _groups_thousands(text, "."):
            return None
        text = text.replace(".", "")
    elif _TWO_WAYS_RE.fullmatch(text):
        if point_groups is None:
            return None
        text = text.replace(".", "" if point_groups else ".")

    if not _PLAIN_RE.fullmatch(text):
        return None
    number = float(text)
    if not math.isfinite(number):
        return None
    return -number if negative else number


# A figure standing free in words: not the digits of a name or a unit ("C30",
# "m2", "VO-001"), and not the rest of a figure already begun.
_FREE_FIGURE_RE = re.compile(
    r"(?<![A-Za-z0-9^])(?<![A-Za-z]-)(?<!\d[.,])"
    r"(\(\s*)?([-+]\s?)?((?:(?<![A-Za-z])\.)?\d(?:[\d.,]|[ '\u2019](?=\d{3}(?!\d)))*)(\s*\))?"
)
_TIMES_RE = re.compile(r"\d\s*[xX\u00d7*]\s*\d|\d[eE][+-]?\d")
_SCALE_WORDS = {"thousand": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
_SCALE_RE = re.compile(rf"\s*({'|'.join(_SCALE_WORDS)})\b", re.IGNORECASE)
#: Beside a currency, a capital letter closing the figure is its scale: "USD 1.2M".
_SCALE_LETTERS = {"K": 1e3, "M": 1e6, "B": 1e9}
_ANY_MARK_RE = re.compile(rf"(?<![A-Za-z]){_MARK}(?![A-Za-z])")


def figure_in_words(value: Any, *, point_groups: Optional[bool] = None) -> Optional[float]:
    """The one figure of a cell that may also hold words or a unit, or None
    when it holds no figure, or more than one ("12-14 m", "10 x 3")."""
    number = read_number(value, point_groups=point_groups)
    if number is not None or not isinstance(value, str):
        return number
    text = _ANY_MARK_RE.sub(" ", value.replace("\u2212", "-")).strip()
    figures = list(_FREE_FIGURE_RE.finditer(text))
    if len(figures) != 1 or _TIMES_RE.search(text):
        return None
    opened, sign, digits, closed = figures[0].groups()
    number = read_number(digits.rstrip(".,"), point_groups=point_groups)
    if number is None:
        return None
    rest = text[figures[0].end():]
    scale = _SCALE_RE.match(rest)
    letter = re.match(r"\s?([KMB])(?![A-Za-z0-9])", rest)
    if scale:
        number *= _SCALE_WORDS[scale.group(1).lower()]
    elif letter and _ANY_MARK_RE.search(value):
        number *= _SCALE_LETTERS[letter.group(1)]
    negative = bool(opened and closed) or (sign or "").strip() == "-" or rest.strip() == "-"
    return -number if negative else number
