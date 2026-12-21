"""The ``arithmetic_step`` formula: one step of plain arithmetic on two values.

Every in-between step of a chained answer -- a sum, a difference, a product,
even a single division -- is a calculator call, never arithmetic written in
the model's text. The values carry their units: two values in the same unit
are added or subtracted as they are; a second value in another unit of the
first one's kind (mm against m) is put into the first one's unit through the
unit table, the reading shown in the method; another kind, two different
named currencies, or a unit the table needs more to convert (a temperature,
a working day) is refused naming both units. A product or quotient composes
the units, and the written method is returned with the result. The units are read
through the one unit table (``parse_unit``): in a product or quotient a
fraction (a percent) is its number times the table's scale, a count is a
plain number in a product
(a rate times the unit it is per is what it is a rate of), and a length unit raised to a power the table
names is written as that unit (mm by mm is mm2, m3 over m is m2).

The result's unit depends on the inputs, so it is returned beside the
result as ``result_unit`` (an output ``<name>`` whose unit is not fixed is
written next to it as ``<name>_unit``).
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, Optional, Tuple

from app.lib.formula_registry import Param, formula

_LOG = logging.getLogger(__name__)

OPERATORS = ("add", "subtract", "multiply", "divide")

#: A value's declared unit: a bare number. Its real unit is given beside it
#: (``a_unit`` / ``b_unit``); a value written with a unit is refused and asked
#: for by its label, so the unit goes where the arithmetic reads it.
BARE_NUMBER = "ratio"

#: The magnitude either value may have. Wide on purpose: this is plain
#: arithmetic on figures that already passed their own formula's checks.
_LIMIT = 1e15


def finite_number(value: Any) -> Optional[float]:
    """``value`` as a finite float -- a number, or text such as "3,000" --
    or None for anything else (a flag, a word, None, NaN, an infinity)."""
    if isinstance(value, bool):
        return None
    try:
        number = float(str(value).replace(",", "").strip()) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        _LOG.debug("not a number: %r", value)
        return None
    return number if math.isfinite(number) else None


def _unit(text: Any) -> str:
    return str(text or "").strip() or "-"


def _same_unit(a: str, b: str) -> bool:
    return a.lower().replace(" ", "") == b.lower().replace(" ", "")


_POWERED_RE = re.compile(r"([A-Za-z]+)([1-4]?)")


def _table_unit(text: str) -> Any:
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    return parse_unit(text) if text != "-" else None


def _length_power(unit: str) -> Optional[Tuple[str, int]]:
    """``unit`` as a length unit and its power when the unit table names it
    so ("mm2" -> ("mm", 2), "m" -> ("m", 1)), else None. The power is taken
    only when the base is a length and the table knows the whole name, so a
    name that merely ends in a digit is not one (the table holds each power
    of a length under its own dimension: area, volume, second moment)."""
    match = _POWERED_RE.fullmatch(unit.strip())
    if match is None:
        return None
    base, power = match.group(1), int(match.group(2) or 1)
    base_unit, whole = _table_unit(base), _table_unit(unit.strip())
    if base_unit is None or whole is None or base_unit.dimension != "length":
        return None
    return base, power


def _powered_name(base: str, power: int) -> Optional[str]:
    """The unit the table names for ``base`` to ``power``, else None (a
    power of zero or below, or one past the table)."""
    name = base if power == 1 else f"{base}{power}"
    return name if _length_power(name) is not None else None


def _into_unit(value: float, unit: str, target: str) -> Tuple[Optional[float], str]:
    """``value`` in ``unit`` put into ``target`` for a sum or difference.
    Returns the number and how it was read ("" when the two units are the
    same scale), or None and the refusal. Converted only when the table holds
    both as the same kind with no offset and no further value needed, and
    they are not two different named currencies (the table holds every
    currency at one scale, so converting would relabel the amount; the plain
    word "currency" names none and is read as the number, as at the front
    door)."""
    from app.agents.base.formulas.construction_formulas_planning import normalise_rate

    refused = "they are not the same kind of quantity"
    src, dst = _table_unit(unit), _table_unit(target)
    if src is None or dst is None or src.dimension != dst.dimension:
        return None, refused
    if src.offset or dst.offset or src.needs or dst.needs:
        return None, "they do not convert by a scale alone"
    named = [str(normalise_rate(u)).split("/")[0].strip().lower() for u in (unit, target)]
    if src.dimension.split("/")[0] == "currency" and "currency" not in named and named[0] != named[1]:
        return None, "they are different currencies and no exchange rate is given"
    if src.scale == dst.scale:
        return value, ""
    # by the two scales, unrounded: the sum is built on this number
    number = value * src.scale / dst.scale
    return number, f"{value:.15g} {unit} = {number:.15g} {target}"


def _as_plain(value: float, unit: str) -> Tuple[float, str, str]:
    """A value about to be multiplied or divided, with a fraction unit (a
    percent) turned into its plain number by the table's scale. Returns the
    value, the unit that composes, and how it was read ("" when as given)."""
    table = _table_unit(unit)
    if table is not None and table.dimension == "fraction":
        plain = value * table.scale
        return plain, "-", f"{value:.15g} {unit} = {plain:.15g}"
    return value, unit, ""


def _per(rate: str, other: str) -> Optional[str]:
    """What ``rate`` ("AED/nr") is a rate of when ``other`` is the unit it is
    per (the same name, or the table holds both as one kind at one scale,
    two currencies aside), else None: a value per nr times nr is the value."""
    num, slash, den = rate.partition("/")
    if not slash or not num.strip() or "/" in den:
        return None
    if _same_unit(den, other):
        return num.strip()
    d, o = _table_unit(_unit(den)), _table_unit(other)
    if d is None or o is None or d.dimension != o.dimension or d.dimension == "currency":
        return None
    if d.scale != o.scale or d.offset or o.offset or d.needs or o.needs:
        return None
    return num.strip()


def _compose(a: str, b: str, operator: str) -> str:
    """The unit of a product or quotient of a value in ``a`` and one in ``b``."""
    pa, pb = _length_power(a), _length_power(b)
    if pa is not None and pb is not None and pa[0].lower() == pb[0].lower():
        power = pa[1] + pb[1] if operator == "multiply" else pa[1] - pb[1]
        named = _powered_name(pa[0], power)
        if named is not None:
            return named
    if operator == "multiply":
        for rate, other in ((a, b), (b, a)):
            of = _per(rate, other)
            if of is not None:
                return of
        if "-" in (a, b):   # a plain number (a percent read as one) leaves the other unit as it is
            return b if a == "-" else a
        # a count times a unit that is not per something is that unit (a count
        # times a length is a length); against a rate _per could not read, it stays
        a, b = ("-" if "/" not in o and _table_unit(u) is not None and _table_unit(u).dimension == "count"
                else u for u, o in ((a, b), (b, a)))
        if a == "-":
            return b
        return a if b == "-" else f"{a}*{b}"
    if b == "-":
        return a
    if _same_unit(a, b):
        return "-"
    return f"1/{b}" if a == "-" else f"{a}/{b}"


@formula(
    owner="base",
    display_name="Arithmetic step",
    description=("One arithmetic step on two values with their units: add, subtract, multiply "
                 "or divide. Use it for every in-between step of a worked answer, even a single "
                 "division. In a sum or difference the second value is put into the first one's "
                 "unit when it is the same kind (mm into m); another kind is refused."),
    inputs={
        "operator": Param("-", label="operator (add, subtract, multiply or divide)"),
        "a": Param(BARE_NUMBER, -_LIMIT, _LIMIT, label="first value"),
        "b": Param(BARE_NUMBER, -_LIMIT, _LIMIT, label="second value"),
        "a_unit": Param("-", label="unit of the first value"),
        "b_unit": Param("-", label="unit of the second value"),
    },
    outputs={"result": "-", "result_unit": "-"},
    main_output="result",
    standard="arithmetic",
)
def arithmetic_step(operator: str, a: float, b: float, a_unit: str = "-", b_unit: str = "-") -> Dict[str, Any]:
    """``a <operator> b`` with units. An unknown operator, a value that is
    not a finite number, a sum or difference of two units that do not convert
    by a scale (another kind, two currencies, a temperature), or a division
    by zero is refused with the reason -- never a guessed result."""
    op = str(operator or "").strip().lower()
    if op not in OPERATORS:
        return {"error": f"operator must be one of {', '.join(OPERATORS)}"}
    x, y = finite_number(a), finite_number(b)
    if x is None or y is None:
        return {"error": "both values must be finite numbers"}
    au, bu = _unit(a_unit), _unit(b_unit)
    readings = []
    y_sum = y
    if op in ("add", "subtract") and not _same_unit(au, bu):
        y_sum, read_b = _into_unit(y, bu, au)
        if y_sum is None:
            return {"error": f"cannot {op} {au} and {bu}: {read_b}"}
        readings = [read_b] if read_b else []
    if op == "divide" and y == 0:
        return {"error": "division by zero"}
    if op in ("multiply", "divide"):
        au_frac = _table_unit(au) is not None and _table_unit(au).dimension == "fraction"
        bu_frac = _table_unit(bu) is not None and _table_unit(bu).dimension == "fraction"
        # A dimensionless value times a percent is that same quantity stated in
        # the percent's unit (0.25 "-" * 100 % = 25 %, i.e. 0.25 read as a
        # percentage), not the percent collapsed to its fraction — which left
        # the value unchanged and wasted the step. Only when the other side
        # carries no unit of its own; "a percent OF an amount" stays as it was.
        if op == "multiply" and au_frac != bu_frac and "-" in (au, bu):
            px, cu_a, read_a = (x, au, "") if au_frac else _as_plain(x, au)
            py, cu_b, read_b = (y, bu, "") if bu_frac else _as_plain(y, bu)
        else:
            px, cu_a, read_a = _as_plain(x, au)
            py, cu_b, read_b = _as_plain(y, bu)
        readings = [r for r in (read_a, read_b) if r]
    if op == "add":
        value, sign, unit = x + y_sum, "+", au
    elif op == "subtract":
        value, sign, unit = x - y_sum, "-", au
    elif op == "multiply":
        value, sign, unit = px * py, "*", _compose(cu_a, cu_b, op)
    else:
        value, sign, unit = px / py, "/", _compose(cu_a, cu_b, op)
    value = round(value, 10)
    method = f"{x:.15g} {au} {sign} {y:.15g} {bu} = {value:.15g} {unit}"
    if readings:
        method += f" (taking {'; '.join(readings)})"
    return {"result": value, "result_unit": unit, "standard": "arithmetic", "method": method}
