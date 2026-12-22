"""What a unit is made of, and how it cancels: the one place a product's or a
quotient's unit is worked, and the one place a unit is written for the panel.

A unit is carried as its token: the names the unit table reads, those above
the line and those under it ("m3/week", "day", "-" for a pure number). A
product joins two tokens and a quotient turns the second over; what stands
above and under the line then cancels through the table, so a day over a day is
a pure number and a volume over a volume per day is a day. No unit is ever made
by writing two names next to each other. The number is never changed here: two
units of one kind at two scales (days over weeks) stay as they are.
"""
from __future__ import annotations

import re
from typing import List, NamedTuple, Optional, Tuple

from app.agents.base.formulas.construction_formulas_planning import Unit, _atom, normalise_rate, unit_key

#: A pressure as the force over the area it is by definition, so a force over
#: a pressure is an area and a pressure over an area is a force.
_PRESSURE_IS = {"pa": ("N", "m2"), "kpa": ("kN", "m2"), "mpa": ("N", "mm2"), "gpa": ("kN", "mm2")}
_LENGTH_POWER = re.compile(r"([A-Za-z]+)([1-4]?)")
PURE = "-"


class Token(NamedTuple):
    """The names above the line and those under it."""
    of: Tuple[str, ...] = ()
    per: Tuple[str, ...] = ()


def _known(name: str) -> Optional[Unit]:
    return _atom(name, in_ratio=False)


def read(unit: str) -> Token:
    """``unit`` as written, taken apart at its "*" and "/": what follows the
    first "/" stands under the line, as the unit table reads a ratio."""
    above, *under = normalise_rate(unit).split("/")
    names = [tuple(n.strip() for n in part.split("*") if n.strip() not in ("", "1", PURE))
             for part in (above, "*".join(under))]
    return Token(names[0], names[1])


def name(token: Token) -> str:
    """The token written the way the unit table reads it back."""
    above = "*".join(token.of) or ("1" if token.per else PURE)
    return "/".join((above, *token.per))


def _cancels(a: str, b: str) -> bool:
    """True when one unit over the other is a pure number: the same name, or
    one kind at one scale in the table (two currencies never are)."""
    if unit_key(a) == unit_key(b):
        return True
    x, y = _known(a), _known(b)
    return (x is not None and y is not None and x.dimension == y.dimension != "currency"
            and (x.scale, x.offset, x.needs) == (y.scale, y.offset, y.needs))


def length_power(unit: str) -> Optional[Tuple[str, int]]:
    """``unit`` as a length and its power when the table names it so ("mm2" ->
    ("mm", 2)), else None: a name that merely ends in a digit is not one."""
    match = _LENGTH_POWER.fullmatch(unit.strip())
    base = _known(match.group(1)) if match else None
    if base is None or base.dimension != "length" or _known(unit) is None:
        return None
    return match.group(1), int(match.group(2) or 1)


def _lengths_joined(of: List[str], per: List[str]) -> Tuple[List[str], List[str]]:
    """Powers of one length written as one ("m3" over "m" is "m2"), where the
    table names the power; otherwise left as they stand."""
    for base in {p[0].lower(): p[0] for n in (*per, *of)[::-1] if (p := length_power(n))}.values():
        ours = [n for n in (*of, *per) if (p := length_power(n)) and p[0].lower() == base.lower()]
        net = sum(length_power(n)[1] * (1 if side is of else -1)
                  for side in (of, per) for n in side if n in ours)
        joined = base if abs(net) == 1 else f"{base}{abs(net)}"
        if len(ours) < 2 or (net and length_power(joined) is None):
            continue
        place = next(i for i, n in enumerate(of if net > 0 else per) if n in ours) if net else 0
        rest_of, rest_per = [n for n in of if n not in ours], [n for n in per if n not in ours]
        if net:
            (rest_of if net > 0 else rest_per).insert(place, joined)
        of, per = rest_of, rest_per
    return of, per


def _struck(of: List[str], per: List[str]) -> Tuple[List[str], List[str]]:
    """What is left once each name above the line is struck out against one
    under it that is the same unit."""
    left = list(per)
    kept = []
    for n in of:
        match = next((m for m in left if _cancels(n, m)), None)
        if match is None:
            kept.append(n)
        else:
            left.remove(match)
    return kept, left


def _pressures_opened(of: List[str], per: List[str]) -> Tuple[List[str], List[str]]:
    """Each pressure written as its force over its area."""
    out: Tuple[List[str], List[str]] = ([], [])
    for side, names in enumerate((of, per)):
        for n in names:
            force, area = _PRESSURE_IS.get(unit_key(n), (n, ""))
            out[side].append(force)
            if area:
                out[1 - side].append(area)
    return out


def reduced(token: Token) -> Token:
    """``token`` with everything that cancels cancelled."""
    plain = _lengths_joined(*_struck(list(token.of), list(token.per)))
    opened = _lengths_joined(*_struck(*_pressures_opened(*plain)))
    # A pressure is opened only where that leaves less to say.
    best = opened if sum(map(len, opened)) < sum(map(len, plain)) else plain
    return Token(tuple(best[0]), tuple(best[1]))


def times(a: str, b: str) -> str:
    """The unit of a value in ``a`` times one in ``b``."""
    x, y = read(a), read(b)
    if not (x.per or y.per) and x.of and y.of:
        # A count of things each measured in a unit is that unit.
        counts = [all((u := _known(n)) is not None and u.dimension == "count" for n in t.of) for t in (x, y)]
        if any(counts):
            return PURE if all(counts) else name(y if counts[0] else x)
    return name(reduced(Token(x.of + y.of, x.per + y.per)))


def over(a: str, b: str) -> str:
    """The unit of a value in ``a`` divided by one in ``b``."""
    x, y = read(a), read(b)
    return name(reduced(Token(x.of + y.per, x.per + y.of)))


# -- the panel ------------------------------------------------------------------------

_POWERS = {"2": "\u00b2", "3": "\u00b3", "4": "\u2074"}
_DAYS_AND_WEEKS = {24.0: "day", 168.0: "week"}
_COUNTED_IN_WORDS = ("time", "calendar period", "labour effort", "working time")


def _name_shown(unit: str, many: bool) -> str:
    known = _known(unit)
    if length_power(unit):
        return re.sub(r"[2-4]$", lambda m: _POWERS[m.group(0)], unit)
    if known is None or known.dimension not in _COUNTED_IN_WORDS:
        return unit
    word = _DAYS_AND_WEEKS.get(known.scale, unit) if known.dimension == "time" else unit
    single = word[:-1] if len(word) > 3 and word.endswith("s") else word
    return single + ("s" if many and len(single) > 2 else "")


def shown(unit: str, value: object = None) -> str:
    """``unit`` as the panel prints it beside ``value``: "m\u00b3/week", "kN",
    "days"; "" for a pure number."""
    token = read(unit)
    if token == Token():
        return ""
    above = "\u00b7".join(_name_shown(n, value != 1) for n in token.of) or "1"
    return "/".join((above, *(_name_shown(n, False) for n in token.per)))
