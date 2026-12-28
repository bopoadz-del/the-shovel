"""The ``arithmetic_step`` formula: one step of plain arithmetic on two values.

Every in-between step of a chained answer -- a sum, a difference, a product,
even a single division -- is a calculator call, never arithmetic written in
the model's text. The values carry their units: two values in the same unit
are added or subtracted as they are; a second value in another unit of the
first one's kind (mm against m) is put into the first one's unit through the
unit table, the reading shown in the method; another kind, two different
named currencies, or a unit the table needs more to convert (a temperature,
a working day) is refused naming both units. A product's or quotient's unit is
worked in one place (``unit_tokens``), where like units cancel through the one
unit table, across scales too: a day over a day is a pure number, m3 over m3 a
day is a day, 2 m times 500 mm is 1 m2. An hour against a day is refused until
the hours of the day are said. A fraction (a percent) is its number times the
table's scale.
The written method is returned with the result.

The result's unit depends on the inputs, so it is returned beside the
result as ``result_unit`` (an output ``<name>`` whose unit is not fixed is
written next to it as ``<name>_unit``).
"""
from __future__ import annotations

import logging
import math
from typing import Any, Dict, Optional, Tuple

from app.agents.base.formulas import unit_tokens
from app.lib.formula_registry import Param, formula

_LOG = logging.getLogger(__name__)

OPERATORS = ("add", "subtract", "multiply", "divide")

#: The other ways an operator is written, each as the operator it is.
_WRITTEN = {"+": "add", "plus": "add", "-": "subtract", "\u2212": "subtract", "minus": "subtract",
            "*": "multiply", "x": "multiply", "\u00d7": "multiply", "times": "multiply",
            "/": "divide", "\u00f7": "divide", "over": "divide", "divided by": "divide"}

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
    from app.agents.base.formulas.construction_formulas_planning import unit_key

    return unit_key(a) == unit_key(b)


def _table_unit(text: str) -> Any:
    """The unit as the table holds it; a value with no unit is a plain number,
    which is what a fraction is counted in."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    return parse_unit(text if text != "-" else "fraction")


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
    if src is None or dst is None:
        return None, f"the unit table does not hold {unit if src is None else target}"
    if src.dimension != dst.dimension:
        return None, refused
    if src.offset or dst.offset or src.needs or dst.needs:
        return None, "they do not convert by a scale alone"
    named = [str(normalise_rate(u)).split("/")[0].strip().lower() for u in (unit, target)]
    if src.dimension.split("/")[0] == "currency" and "currency" not in named and named[0] != named[1]:
        return None, "they are different currencies and no exchange rate is given"
    if src.scale == dst.scale:
        return value, ""
    try:
        # a rate per hour against a rate per day: the day's hours are not known
        unit_tokens.over(unit, target)
    except unit_tokens.DayOrHours as exc:
        if "/" in src.dimension:
            return None, _day_or_hours(exc)
    # by the two scales, unrounded: the sum is built on this number
    number = value * src.scale / dst.scale
    return number, f"{value:.15g} {unit} = {number:.15g}{'' if target == '-' else ' ' + target}"


def _day_or_hours(units: Exception) -> str:
    return (f"{units} are hours against days, and a day is 24 hours on the calendar or fewer at work; "
            "put both in hours or both in days first with pe_unit_convert (hours_per_day for a working day)")


def _as_plain(value: float, unit: str) -> Tuple[float, str, str]:
    """A value about to be multiplied or divided, with a fraction unit (a
    percent) turned into its plain number by the table's scale. Returns the
    value, the unit that composes, and how it was read ("" when as given)."""
    table = _table_unit(unit)
    if unit != "-" and table is not None and table.dimension == "fraction":
        plain = value * table.scale
        return plain, "-", f"{value:.15g} {unit} = {plain:.15g}"
    return value, unit, ""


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
    op = _WRITTEN.get(op, op)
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
        px, cu_a, read_a = _as_plain(x, au)
        py, cu_b, read_b = _as_plain(y, bu)
        readings = [r for r in (read_a, read_b) if r]
        try:
            scale, unit = (unit_tokens.times if op == "multiply" else unit_tokens.over)(cu_a, cu_b)
        except unit_tokens.DayOrHours as exc:
            return {"error": f"cannot {op} {au} and {bu}: {_day_or_hours(exc)}"}
        sign, bare = ("*", px * py) if op == "multiply" else ("/", px / py)
        # to fifteen figures, however small: a unit's scale can move the point far
        value = float(f"{bare * scale:.15g}")
        if scale != 1.0:
            readings.append(f"{bare:.15g} {cu_a}{sign}{cu_b} = {value:.15g} {unit}".replace(" -", ""))
    else:
        sign, unit = ("+" if op == "add" else "-"), au
        value = round(x + y_sum if op == "add" else x - y_sum, 10)
    method = f"{x:.15g} {au} {sign} {y:.15g} {bu} = {value:.15g} {unit}"
    if readings:
        method += f" (taking {'; '.join(readings)})"
    return {"result": value, "result_unit": unit, "standard": "arithmetic", "method": method}
