"""What a unit is made of, and how it cancels: the one place a product's or a
quotient's unit is worked, and the one place a unit is written for the panel.

A unit is carried as its token: the names the unit table reads, those above
the line and those under it ("m3/week", "day", "-" for a pure number). A
product joins two tokens and a quotient turns the second over; what stands
above and under the line then cancels through the table, so a day over a day is
a pure number and a volume over a volume per day is a day. Two units of one kind
at two scales cancel too, and so do lengths, areas and volumes: the number the
scales leave is returned beside the unit (days over weeks is 1/7), and the
caller multiplies by it. An hour against a day does not cancel: whether the day
is 24 hours or a working day is asked for.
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


class DayOrHours(ValueError):
    """An hour set against a day: 24 hours or a working day, nobody said."""


#: Hours in a calendar day: from here up a time is counted in days.
_DAY = 24.0


def _over_scale(a: str, b: str) -> Optional[float]:
    """How many of ``b`` one ``a`` is, when one over the other is a pure
    number: the same name, or one kind in the table (two currencies never are,
    nor two units that need a value nobody gave)."""
    if unit_key(a) == unit_key(b):
        return 1.0
    x, y = _known(a), _known(b)
    if x is None or y is None or x.dimension != y.dimension or x.dimension == "currency":
        return None
    if (x.offset, x.needs) != (y.offset, y.needs) or (x.offset and x.scale != y.scale):
        return None
    if x.dimension == "time" and (x.scale < _DAY) != (y.scale < _DAY):
        raise DayOrHours(f"{a} and {b}")
    return x.scale / y.scale


def length_power(unit: str) -> Optional[Tuple[str, int]]:
    """``unit`` as a length and its power when the table names it so ("mm2" ->
    ("mm", 2)), else None: a name that merely ends in a digit is not one."""
    match = _LENGTH_POWER.fullmatch(unit.strip())
    base = _known(match.group(1)) if match else None
    if base is None or base.dimension != "length" or _known(unit) is None:
        return None
    return match.group(1), int(match.group(2) or 1)


#: The kinds a length makes when it is multiplied by itself, and the powers.
_LENGTH_KINDS = {"length": 1, "area": 2, "volume": 3, "second moment of area": 4}


def _lengths_joined(of: List[str], per: List[str]) -> Tuple[float, List[str], List[str]]:
    """The lengths, areas and volumes written as one power of one length ("m3"
    over "m" is "m2", "m" times "mm" is "m2"), where the table names it;
    otherwise left as they stand. The length kept is that of the highest power,
    then of the longest unit. A unit that is no length's power (a litre, a
    hectare) is joined in a product only: a litre per m2 is a rate."""
    named = {n: p for n in (*of, *per) if (p := length_power(n))}
    other = {n: ("m", _LENGTH_KINDS[u.dimension]) for n in (*of, *per)
             if n not in named and (u := _known(n)) is not None and u.dimension in _LENGTH_KINDS}
    ours = {**named, **other}
    if other and any(n in ours for n in of) and any(n in ours for n in per):
        ours = named
    if sum(n in ours for n in (*of, *per)) < 2:
        return 1.0, of, per
    net = sum(ours[n][1] for n in of if n in ours) - sum(ours[n][1] for n in per if n in ours)
    ranked = sorted(ours.values(), key=lambda p: (-p[1], -_known(p[0]).scale))
    base = next((b for b, _ in ranked if not net or length_power(_power_name(b, abs(net)))), None)
    if base is None:
        return 1.0, of, per
    factor = 1.0
    for side, sign in ((of, 1), (per, -1)):
        for n in side:
            if n in ours:
                factor = factor * _known(n).scale if sign > 0 else factor / _known(n).scale
    factor /= _known(base).scale ** net
    place = next(i for i, n in enumerate(of if net > 0 else per) if n in ours) if net else 0
    rest_of, rest_per = [n for n in of if n not in ours], [n for n in per if n not in ours]
    if net:
        (rest_of if net > 0 else rest_per).insert(place, _power_name(base, abs(net)))
    return float(f"{factor:.15g}"), rest_of, rest_per


def _power_name(base: str, power: int) -> str:
    return base if power == 1 else f"{base}{power}"


def _struck(of: List[str], per: List[str]) -> Tuple[float, List[str], List[str]]:
    """What is left once each name above the line is struck out against one
    under it of the same kind, and the number the two scales leave. A name
    goes against its own unit before it goes against another scale."""
    kept, left, factor = list(of), list(per), 1.0
    for same in (True, False):
        for n in list(kept):
            for m in left:
                if same and unit_key(n) != unit_key(m):
                    continue
                scale = _over_scale(n, m)
                if scale is not None:
                    factor *= scale
                    kept.remove(n)
                    left.remove(m)
                    break
    return factor, kept, left


def _pressures_opened(of: List[str], per: List[str]) -> Tuple[float, List[str], List[str]]:
    """Each pressure written as its force over its area; one the table names by
    its size alone (a bar, a psi) as that many kN over m2."""
    factor = 1.0
    out: Tuple[List[str], List[str]] = ([], [])
    for side, names in enumerate((of, per)):
        for n in names:
            known = _known(n)
            force, area = _PRESSURE_IS.get(unit_key(n), (n, ""))
            if not area and known is not None and known.dimension == "pressure":
                force, area = _PRESSURE_IS["kpa"]
                factor = factor / known.scale if side else factor * known.scale
            out[side].append(force)
            if area:
                out[1 - side].append(area)
    return factor, out[0], out[1]


def _cancelled(of: List[str], per: List[str]) -> Tuple[float, List[str], List[str]]:
    struck, of, per = _struck(of, per)
    joined, of, per = _lengths_joined(of, per)
    return struck * joined, of, per


def reduced(token: Token) -> Tuple[float, Token]:
    """``token`` with everything that cancels cancelled, and the number the
    scales leave: one ``token`` is that many of the unit returned."""
    plain, of, per = _cancelled(list(token.of), list(token.per))
    opening, o_of, o_per = _pressures_opened(of, per)
    opened, o_of, o_per = _cancelled(o_of, o_per)
    # A pressure is opened only where that leaves less to say.
    if len(o_of) + len(o_per) < len(of) + len(per):
        return plain * opening * opened, Token(tuple(o_of), tuple(o_per))
    return plain, Token(tuple(of), tuple(per))


def times(a: str, b: str) -> Tuple[float, str]:
    """A value in ``a`` times one in ``b``: the number to multiply the bare
    product by, and its unit."""
    x, y = read(a), read(b)
    if not (x.per or y.per) and x.of and y.of:
        # A count of things each measured in a unit is that unit.
        counts = [all((u := _known(n)) is not None and u.dimension == "count" for n in t.of) for t in (x, y)]
        if any(counts):
            return 1.0, PURE if all(counts) else name(y if counts[0] else x)
    factor, token = reduced(Token(x.of + y.of, x.per + y.per))
    return factor, name(token)


def over(a: str, b: str) -> Tuple[float, str]:
    """A value in ``a`` divided by one in ``b``: the number to multiply the
    bare quotient by, and its unit."""
    x, y = read(a), read(b)
    factor, token = reduced(Token(x.of + y.per, x.per + y.of))
    return factor, name(token)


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
