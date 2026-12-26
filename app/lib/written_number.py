"""A figure as a document writes it, read as a number: one reader for bills,
money and plain inputs, so the same text is the same number wherever it is read.

* "1,234.50" and "1.234,50": the last mark is the decimal mark, the other one
  groups thousands.
* "8,5" and "0,125": a single comma that cannot group thousands is a decimal mark.
* "1,250" and "1.250": one mark with exactly three digits after it is not decided
  alone, it may be 1250 or 1.25. It is read the way the other figures of the same
  document use their marks, or its own quantity x rate = amount shows
  (``point_use``; the caller passes that on as ``point_groups``). With neither it
  is None, and ``lone_point_reading`` says so: it is never guessed.
* "(1,200.00)" and "1,200.00-" are the accountant's negatives; a currency code
  or sign on either side is not part of the figure.
* ``figure_in_words`` reads the one figure of a cell that also holds words or a
  unit ("1,200 AED/m3", "approx 40", "40 cu m"), ``unit_written`` the unit
  that stands with it.

Anything else that is not one finite number is None: unreadable is never zero.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterable, Iterator, Optional

from app.core.currencies import ABBREVIATIONS, CODE_OR_SYMBOL_PATTERN
from app.lib.boq_units import PER_RE, canon_unit, is_unit
from app.lib.formula_registry import written_in_full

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
_LONE_COMMA_RE = re.compile(r"[1-9]\d{0,2},\d{3}")
_POINT_DECIMAL_RE = re.compile(
    r"(?:0|\d{4,})?\.\d+|\d+\.(?:\d{1,2}|\d{4,})|\d[\d,]*,\d{3}\.\d+|\d{1,3}(?:,\d{2,3})+,\d{3}")
_POINT_GROUPS_RE = re.compile(r"\d{1,3}(?:\.\d{3})+,\d+|\d{1,3}(?:\.\d{3}){2,}|\d+,(?:\d{1,2}|\d{4,})|0,\d+")


def reads_two_ways(value: Any) -> bool:
    """True for text whose one mark may be a decimal mark or may group
    thousands: "1.250" and "1,250 m3" are, "0.250", "12.5" and "1250.000" not."""
    figure = _one_figure(value) or ""
    return (_TWO_WAYS_RE.fullmatch(figure) or _LONE_COMMA_RE.fullmatch(figure)) is not None


def _one_figure(value: Any) -> Optional[str]:
    """The digits of the one figure in a text, as written, without its sign,
    currency, unit or words; None when it holds none, or more than one."""
    if not isinstance(value, str):
        return None
    bare = _bare(value)[0]
    if re.fullmatch(r"[\d.,]*\d[\d.,]*", bare):
        return bare
    found = _figure_among_words(value)
    return found and found[1].group(3).rstrip(".,")


#: How the inputs of the workflow call now running use the point (``marks_of_the_call``).
_CALL_USE: ContextVar[Optional[bool]] = ContextVar("point_use_of_the_call", default=None)
#: ``point_groups`` of a caller that holds one figure and no document: the call's use.
THE_CALL: Any = object()


def point_use(values: Iterable[Any], products: Iterable[tuple[Any, Any, Any]] = (), *,
              given_in_the_call: bool = False) -> Optional[bool]:
    """How the figures of one document use the point: True when it groups
    thousands ("1.250,00" or "2,5" stands among them), False when it is the
    decimal mark ("31.50"), None when none of them says or they disagree.
    ``products`` are its rows of quantity, rate and amount: a row whose amount is
    the quantity times the rate in one reading only ("10", "125", "1,250") shows
    that reading. ``given_in_the_call``: the figures are the call's own inputs, so
    when none of them says, its other inputs may."""
    texts = [figure for v in values if (figure := _one_figure(v))]
    groups = any(_POINT_GROUPS_RE.fullmatch(t) for t in texts)
    decimal = any(_POINT_DECIMAL_RE.fullmatch(t) for t in texts)
    for row in products:
        if any(reads_two_ways(cell) for cell in row):
            as_groups, as_decimal = (_is_the_product(row, use) for use in (True, False))
            groups, decimal = groups or (as_groups and not as_decimal), decimal or (as_decimal and not as_groups)
    if not groups and not decimal and given_in_the_call:
        return _CALL_USE.get()
    return groups if groups != decimal else None


#: A figure in a sentence: the currency before it, its digits, the percent after it.
_OF_A_SENTENCE_RE = re.compile(rf"({_MARK}\s*)?(?<![A-Za-z0-9.,])(\d[\d.,]*\d|\d)(\s*(?:%|per\s?cent\b))?", re.IGNORECASE)


def point_use_in_a_sentence(text: str) -> Optional[bool]:
    """How the figures written in a message use the point (``point_use``), or, when
    none of them says, how the call's other inputs do. "Items 3,4" and "clause 14.2"
    show nothing: one mark with one or two digits after it counts only in an amount
    of money or a percent."""
    return point_use((m[2] for m in _OF_A_SENTENCE_RE.finditer(text)
                      if m[1] or m[3] or len(re.findall(r"[.,]", m[2])) > 1), given_in_the_call=True)


def _is_the_product(row: "tuple[Any, Any, Any]", point_groups: bool) -> bool:
    """Whether the last figure of ``row`` is the first times the second, to one
    part in a thousand or half a cent, as a printed amount is rounded. A quantity
    or a rate with its unit in the cell shows nothing: a tonne is 1000 kg, the
    same step as the two readings of one mark."""
    if unit_written(row[0]) or unit_written(row[1]) or unit_written(row[1], rate=True):
        return False
    quantity, rate, amount = (figure_in_words(cell, point_groups=point_groups) for cell in row)
    if not quantity or not rate or not amount:
        return False
    return abs(quantity * rate - amount) <= max(0.006, abs(amount) / 1000)


#: How many such figures a sentence names; the caller's list holds them all.
_NAMED_AT_MOST = 20


def lone_point_reading(cells: Iterable[tuple[str, Any]], point_groups: Optional[bool]) -> tuple[list[dict], str]:
    """The figures among ``cells`` (what each one is, and its text) whose one
    mark reads two ways, and one sentence on them: the reading used, because the
    other figures show it, or, when nothing shows it, that they are not read.
    A comma that groups thousands as the others do is ordinary and not named.
    ``([], "")`` when there is none."""
    found = [{"cell": name, "as_written": text.strip(), "read_as": figure_in_words(text, point_groups=point_groups)}
             for name, text in cells
             if reads_two_ways(text) and (point_groups is not False or "," not in (_one_figure(text) or ""))]
    if not found:
        return [], ""
    commas = [f for f in found if "," in (_one_figure(f["as_written"]) or "")]
    mark = "point" if not commas else "comma" if len(commas) == len(found) else "point or comma"
    more = f"; and {len(found) - _NAMED_AT_MOST} more" if len(found) > _NAMED_AT_MOST else ""
    count = f"{len(found)} figure{'s' if len(found) > 1 else ''} written with one {mark} and three figures after it"
    if point_groups is None:
        named = "; ".join(f"{f['cell']} {f['as_written']!r} is "
                          + " or ".join(written_in_full(figure_in_words(f["as_written"], point_groups=use))
                                        for use in ("," in f["as_written"], "," not in f["as_written"]))
                          for f in found[:_NAMED_AT_MOST])
        return found, (f"{count}: not read, because nothing else given shows whether the {mark} is the decimal mark or "
                       f"groups thousands. {named}{more}. Give each as a plain number.")
    use = "a mark that groups thousands" if point_groups else "the decimal mark"
    named = "; ".join(f"{f['cell']} {f['as_written']!r} is {written_in_full(f['read_as'])}" for f in found[:_NAMED_AT_MOST])
    read_as = {"point": f"the point is read as {use}", "comma": "the comma is read as the decimal mark"}.get(
        mark, "the comma is read as the decimal mark and the point as a mark that groups thousands")
    return found, f"{count}: {read_as}, as the other figures given show. {named}{more}."


#: The fields a call gives a quantity, a rate and an amount in.
_QUANTITY, _RATE = ("quantity", "qty"), ("rate", "unit_rate", "unit_cost", "unit_price")
_AMOUNT = ("amount", "total", "total_cost", "line_total", "total_price")
_MEASURED = frozenset((*_QUANTITY, *_RATE, *_AMOUNT))


def _call_figures(given: Any, name: str = "") -> Iterator[tuple[str, str]]:
    """Every input text of a call that is a figure and nothing else ("1,250",
    "AED 40", "8 %", "12 m3"), with its field. A bare "14.2" may number a clause,
    so it is a figure only in a field that holds one."""
    if isinstance(given, dict):
        for key, value in given.items():
            yield from _call_figures(value, str(key))
    elif isinstance(given, (list, tuple)):
        for value in given:
            yield from _call_figures(value, name)
    elif isinstance(given, str) and (figure := _one_figure(given)):
        beside = _ANY_MARK_RE.sub(" ", given).replace(figure, " ", 1).strip(" ()+-%\u2212")
        alone = given.strip() == figure
        if (not beside or is_unit(PER_RE.sub("", beside).strip())) and not (
                alone and "," not in figure and name not in _MEASURED):
            yield name, given


def _call_rows(given: Any) -> Iterator[tuple[Any, Any, Any]]:
    """The rows of a call that state a quantity, a rate and an amount."""
    if isinstance(given, dict):
        row = tuple(next((given[k] for k in keys if given.get(k) not in (None, "")), None)
                    for keys in (_QUANTITY, _RATE, _AMOUNT))
        if None not in row:
            yield row
        given = list(given.values())
    if isinstance(given, (list, tuple)):
        for value in given:
            yield from _call_rows(value)


@contextmanager
def marks_of_the_call(inputs: Any) -> Iterator[str]:
    """While a workflow runs, a figure it was given by itself is read the way the
    call's other inputs use their marks. Yields what to say of those that read
    two ways: how they are read, or that they are not ("" when there are none)."""
    figures = list(_call_figures(inputs))
    use = point_use((text for _, text in figures), _call_rows(inputs))
    token = _CALL_USE.set(use)
    try:
        yield lone_point_reading(figures, use)[1]
    finally:
        _CALL_USE.reset(token)


def read_number(value: Any, *, point_groups: Optional[bool] = THE_CALL) -> Optional[float]:
    """``value`` as a finite float, or None when it is not one number.

    ``point_groups`` says how the document uses its marks (``point_use``). True:
    the point groups thousands and the comma is the decimal mark; False: the
    other way round. None: not known, so one mark with exactly three digits
    after it ("1,250", "1.250") is not read. Left out: as the inputs of the
    workflow call now running show it (``marks_of_the_call``)."""
    if point_groups is THE_CALL:
        point_groups = _CALL_USE.get()
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) else None
    text, negative = _bare(str(value))

    if point_groups is None and (_TWO_WAYS_RE.fullmatch(text) or _LONE_COMMA_RE.fullmatch(text)):
        return None
    if "," in text and "." in text:
        decimal = max(",.", key=text.rfind)
        group = "." if decimal == "," else ","
        whole, _, rest = text.rpartition(decimal)
        if decimal in whole or not re.fullmatch(rf"\d+(?:{re.escape(group)}\d{{2,3}})*{re.escape(group)}\d{{3}}", whole):
            return None
        text = whole.replace(group, "") + "." + rest
    elif "," in text:
        if _groups_thousands(text, ",") and not (point_groups and _LONE_COMMA_RE.fullmatch(text)):
            text = text.replace(",", "")
        elif text.count(",") == 1:
            text = text.replace(",", ".")
        else:
            return None
    elif text.count(".") > 1:
        if not _groups_thousands(text, "."):
            return None
        text = text.replace(".", "")
    elif point_groups and _TWO_WAYS_RE.fullmatch(text):
        text = text.replace(".", "")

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
#: A letter closing an amount is its scale: "USD 1.2M".
_SCALE_LETTERS = {"K": 1e3, "M": 1e6, "B": 1e9}
_ANY_MARK_RE = re.compile(rf"(?<![A-Za-z]){_MARK}(?![A-Za-z])")


def _figure_among_words(value: str) -> Optional[tuple[str, re.Match[str]]]:
    """``value`` without its currency marks, and where its one figure stands."""
    text = _ANY_MARK_RE.sub(" ", value.replace("\u2212", "-")).strip()
    figures = list(_FREE_FIGURE_RE.finditer(text))
    return None if len(figures) != 1 or _TIMES_RE.search(text) else (text, figures[0])


def _scale(rest: str, amount: bool) -> Optional[float]:
    """The scale the words after a figure give it: 1.0 for none, None when a
    letter there does not say. A K, M or B is a scale only for an amount: after
    a quantity or a rate an M is the metre."""
    word = _SCALE_RE.match(rest)
    letter = re.match(r"\s?([KkMmBb])(?![A-Za-z0-9])", rest)
    if word or not letter:
        return _SCALE_WORDS[word.group(1).lower()] if word else 1.0
    if amount:
        return None if letter.group(1) == "m" else _SCALE_LETTERS[letter.group(1).upper()]
    # "1.5M m2": the M stands before the unit, so it is no metre and may be a scale.
    before_a_unit = is_unit(re.split(r"[\s()\[\]:;,]+", rest[letter.end():].strip())[0])
    return 1.0 if letter.group(1) in "Mm" and not before_a_unit else None


def scaled(number: float, by: float) -> float:
    """``number`` times a scale, as written: 4.1 million is 4100000, and the
    product of the two floats is 4099999.9999999995."""
    return float(Decimal(repr(float(number))) * Decimal(repr(float(by))))


def figure_in_words(value: Any, *, point_groups: Optional[bool] = THE_CALL, amount: bool = False) -> Optional[float]:
    """The one figure of a cell that may also hold words or a unit, or None
    when it holds no figure, or more than one ("12-14 m", "10 x 3"). ``amount``
    says that the cell is a sum of money, not a quantity or a unit rate."""
    number = read_number(value, point_groups=point_groups)
    if number is not None or not isinstance(value, str):
        return number
    found = _figure_among_words(value)
    if not found:
        return None
    text, figure = found
    opened, sign, digits, closed = figure.groups()
    number = read_number(digits.rstrip(".,"), point_groups=point_groups)
    rest = text[figure.end():]
    scale = _scale(rest, amount)
    if number is None or scale is None:
        return None
    number = scaled(number, scale)
    negative = bool(opened and closed) or (sign or "").strip() == "-" or rest.strip() == "-"
    return -number if negative else number


def unit_written(value: Any, *, rate: bool = False) -> str:
    """The unit a text states with its one figure, after it or before it: "cu yd"
    of "40 cu yd", "m3" of "m3 40". With ``rate``, the unit the figure is per:
    "m2" of "45 AED/m2". "" when it states none the unit table holds."""
    found = _figure_among_words(value) if isinstance(value, str) else None
    if not found:
        return ""
    text, figure = found
    for side, last in ((text[figure.end():], False), (text[:figure.start()], True)):
        if (PER_RE.match(side) is not None) is not rate:
            continue
        words = [w for w in re.split(r"[\s()\[\]:;,]+", PER_RE.sub("", side)) if w]
        for n in range(min(3, len(words)), 0, -1):
            unit, rest = " ".join(words[:n]), words[n:]
            # "40 kg per m3" is a rate, and "in" before a word is no inch. A letter
            # and a unit ("k m2", "M m2") are not one unit, km2 or mm2.
            if n > 1 and words[0].lower() in ("k", "m", "b") and is_unit(" ".join(words[1:n])):
                return ""
            if is_unit(unit) and not (rest and (last or PER_RE.match(rest[0]) or canon_unit(unit) == "in")):
                return unit
    return ""


def scale_reading(name: str, value: Any, *, point_groups: Optional[bool] = THE_CALL, amount: bool = False) -> str:
    """What to say of a letter K, M or B after a figure: the scale used in an
    amount, or that a rate or quantity has none. "" when there is no letter."""
    found = _figure_among_words(value) if isinstance(value, str) else None
    letter = found and re.match(r"\s?([KMBkb])(?![A-Za-z0-9])", found[0][found[1].end():])
    number = figure_in_words(value, point_groups=point_groups, amount=amount)
    if not letter or number is None:
        return ""
    how = f"with {letter.group(1)} as its scale" if amount else "the M is the metre, not a scale"
    return f"The {name} {value.strip()!r} is read as {written_in_full(number)}: {how}."
