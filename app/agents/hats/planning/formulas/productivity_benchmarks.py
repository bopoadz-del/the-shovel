"""Productivity benchmark table (SPEC_09NOV_PROJECT_CONTROL_FORMULAS_AND_RATES,
section B). Owner-supplied planner template, UNVERIFIED.

Rate = units per crew-day on a 10-hour day. GENERAL tier, MEDIUM confidence:
these are never a project figure; a project question gets its rate from the
project's own documents or asks for it.
"""
from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
import re
import sys
from typing import Any, Optional, Tuple

from app.lib.formula_registry import Param, formula, in_declared_range

_BENCHMARK_PROVENANCE = (
    "benchmark, unverified, owner-supplied planner template "
    "(GCC residential tower, finishing trades)"
)

#: The planner template's rows live in the shipped knowledge base, one entry
#: per work item (``productivity.<work item>``), each with its unit, crew,
#: rate, flag and the exclusions the template states, if any. That is the one copy of the
#: figures; the catalogue offers each row as its own entry. This tuple names
#: the rows the planner template holds, in the template's order.
ROW_IDS = (
    "productivity.blockwork_walls",
    "productivity.internal_wall_plaster",
    "productivity.ceiling_plaster",
    "productivity.wall_paint_primer_and_stucco",
    "productivity.emulsion_paint_walls_final_coat",
    "productivity.acrylic_emulsion_ceilings",
    "productivity.ceramic_tiles_floors",
    "productivity.ceramic_tiles_walls",
    "productivity.ceiling_finishes_false_ceiling",
    "productivity.wall_finishes_common_areas",
    "productivity.floor_finishes_common_areas",
    "productivity.epoxy_paint_floors",
    "productivity.epoxy_paint_ceilings",
    "productivity.ceiling_painting_common_areas",
)


def template_rows() -> list:
    """The planner template's rows as ``(work item, unit, crew, rate per
    crew-day, flag note, not covered)``, read from the shipped knowledge
    base. A named row the knowledge base does not hold raises: the table is
    never served with a row silently missing."""
    from app.blocks import _knowledge

    out = []
    for rid in ROW_IDS:
        entry = _knowledge.shipped_entry(rid)
        if entry is None:
            raise LookupError(f"planner template row {rid} is not in the knowledge base")
        t = entry["thresholds"]
        out.append((t["work_item"], t["unit"], t["crew"], float(t["rate_per_crew_day"]),
                    t.get("flag") or "", tuple(t.get("not_covered") or ())))
    return out


#: What a row reports when its source states no exclusions.
_EXCLUSIONS_NOT_STATED = "not stated by the planner template"


def _normalise_work_item(text: str) -> str:
    """Canonical lookup form of a work item.

    Case, punctuation, hyphens, parentheses and whitespace do not
    distinguish one name from another, so "Blockwork (walls)" and
    "blockwork walls" reach the same row. Applied to both the stored keys
    and the lookup key; crew strings and flag notes stay as written.
    """
    s = str(text or "").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


_BENCHMARK_KEYS = {
    _normalise_work_item(item): (unit, crew, rate, flag)
    for item, unit, crew, rate, flag, _not_covered in template_rows()
}


@formula(
    owner="planning",
    display_name="Productivity benchmark",
    description=(
        "Indicative productivity rate (units per crew-day) for a finishing "
        "trade, from the owner-supplied planner template. Unverified."
    ),
    inputs={
        "work_item": Param("-", label="work item"),
    },
    outputs={
        "work_item": "-",
        "unit": "-",
        "crew": "-",
        "rate_per_crew_day": "count/d",
        "provenance": "-",
        "tier": "-",
        "confidence": "-",
        "flag": "-",
    },
)
def productivity_benchmark(work_item: str) -> dict:
    """Look up the benchmark rate for a finishing-trade work item.

    GENERAL tier / MEDIUM confidence: the returned provenance says
    "owner-supplied planner template, unverified", and an answer using this
    rate must say so rather than present it as a project figure.
    """
    key = _normalise_work_item(work_item)
    if key not in _BENCHMARK_KEYS:
        return {
            "work_item": work_item,
            "rate_per_crew_day": None,
            "provenance": _BENCHMARK_PROVENANCE,
            "tier": "GENERAL",
            "confidence": "MEDIUM",
            "flag": "no benchmark entry for this work item; use the project's own rate",
        }
    unit, crew, rate, flag = _BENCHMARK_KEYS[key]
    return {
        "work_item": work_item,
        "unit": unit,
        "crew": crew,
        "rate_per_crew_day": rate,
        "provenance": _BENCHMARK_PROVENANCE,
        "tier": "GENERAL",
        "confidence": "MEDIUM",
        "flag": flag,
        "note": f"{work_item}: {rate} {unit} / crew-day ({crew}). {_BENCHMARK_PROVENANCE}."
                + (f" FLAG: {flag}." if flag else ""),
    }


def _same_unit(a: Any, b: Any) -> bool:
    """Two unit words name the same unit, as the platform's unit converter
    reads them: the same dimension at the same scale, needing the same
    things to convert (m², M2, sqm and m2 are one unit; ft2 is an area but
    not this one). A word the converter
    does not know, or a value that is not text, is not a unit."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    ua, ub = parse_unit(a), parse_unit(b)
    if ua is None or ub is None:
        return False
    return (ua.dimension, ua.scale, ua.offset, ua.needs) == (ub.dimension, ub.scale, ub.offset, ub.needs)


#: Text that writes a whole number: a sign and digits, nothing else.
_WHOLE_NUMBER_TEXT = re.compile(r"[+-]?[0-9]+")


def _exact(value: Any) -> Fraction:
    """A finite number exactly as this calculator holds it: a whole number
    as itself; anything else as the shortest decimal that names its float,
    which is what is read when the float is printed. Text is read the way
    the platform's front door reads it before it calls a calculator: text
    that writes a whole number is that whole number, any other text is its
    float. So the direct call and the front door hold the same figure."""
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str) and _WHOLE_NUMBER_TEXT.fullmatch(value.strip()):
        return Fraction(int(value.strip()))
    return Fraction(Decimal(repr(float(value))))


def _plain(figure: Fraction) -> Optional[str]:
    """``figure`` written out in full with thousands separators, every
    digit its own, or None when it has no finite decimal form."""
    rest, twos, fives = figure.denominator, 0, 0
    while rest % 2 == 0:
        rest, twos = rest // 2, twos + 1
    while rest % 5 == 0:
        rest, fives = rest // 5, fives + 1
    if rest != 1:
        return None
    places = max(twos, fives)
    whole, part = divmod(abs(figure.numerator) * 10 ** places // figure.denominator, 10 ** places)
    text = f"{whole:,}"
    if part:
        text += "." + str(part).rjust(places, "0").rstrip("0")
    return ("-" if figure < 0 else "") + text


def _exact_text(figure: Fraction) -> Tuple[str, bool]:
    """``figure`` as a refusal or a conversion writes it, and whether what
    is written IS the figure. It is, wherever that can be done: in plain
    notation where that is readable (zero, or from 1e-4 up to 1e16); else
    as the shortest form of the float it equals; else, a figure no float
    equals (a whole number past what a float holds exactly, a product past
    a float), in plain notation in full. Only a figure with no finite
    decimal form is written as its nearest float (to 17 significant digits
    when it is past a float), and that alone is not called equal."""
    readable = figure == 0 or Fraction(1, 10000) <= abs(figure) < 10 ** 16
    plain = _plain(figure)
    if readable and plain is not None:
        return plain, True
    try:
        near = float(figure)
    except OverflowError:
        near = None
    if near is not None and Fraction(Decimal(repr(near))) == figure:
        return _figure(near), True
    if plain is not None:
        return plain, True
    if near is not None:
        return _figure(near), False
    with localcontext() as ctx:
        ctx.prec = 17
        return format((Decimal(figure.numerator) / Decimal(figure.denominator)).normalize(), "e"), False


def _outside(spec: Any, figure: Fraction) -> bool:
    """``figure`` is outside the range ``spec`` declares, decided on the
    exact figure: one a hair past a bound is outside, though the nearest
    float is the bound itself."""
    if spec.lo is not None and figure < _exact(spec.lo):
        return True
    if spec.hi is not None and figure > _exact(spec.hi):
        return True
    try:
        return not in_declared_range(spec, float(figure))
    except OverflowError:  # past a float: outside whatever range is declared
        return True


def _into_row_unit(quantity: Any, quantity_unit: Any, row_unit: str) -> tuple:
    """``quantity`` (in ``quantity_unit``) in the row's unit, exactly, and
    what was converted (empty when the quantity is already in it). A unit of
    the same kind as the row's is converted by the unit table's own factors
    in exact arithmetic, so the range is checked on the product itself and
    the conversion shown is true as written: ``=`` only where each side as
    written is exactly its figure, ``≈`` where a side has no finite decimal
    form and is written as its nearest float.
    Another kind, a unit the table does not know, or one that does not
    convert by a plain factor, is refused naming both."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    exact = _exact(quantity)
    if _same_unit(quantity_unit, row_unit):
        return exact, ""
    given = parse_unit(quantity_unit)  # None for a word or value it does not know
    row = parse_unit(row_unit)
    if (given is not None and row is not None and given.dimension == row.dimension
            and not (given.offset or row.offset or given.needs or row.needs)):
        in_row = exact * _exact(given.scale) / _exact(row.scale)
        left, left_is = _exact_text(exact)
        right, right_is = _exact_text(in_row)
        return in_row, f"{left} {quantity_unit} {'=' if left_is and right_is else '≈'} {right} {row_unit}"
    kinds = (f" ({given.dimension} against the row's {row.dimension})"
             if given is not None and row is not None and given.dimension != row.dimension else "")
    raise ValueError(
        f"is measured in {row_unit}; the quantity is in "
        f"{quantity_unit or 'no unit'}{kinds}, so this row does not apply to it")


def _refusal(reason: str, field: str, given: bool = True) -> dict:
    """A refused input, returned the way the sibling planning calculators
    return one: the reason and the input to give again. ``given`` is False
    when the input is absent (asked for), True when a given value is wrong."""
    out = {"error": reason, "needs_input": [field]}
    if given:
        out["required"] = [field]
    return out


def _absent(value: Any) -> bool:
    """An input nobody gave: null, or text with nothing in it."""
    return value is None or (isinstance(value, str) and not value.strip())


#: The largest whole number a float holds. A whole number beyond it, either
#: way, cannot be turned into a float (Python raises), so it is never tried.
_FLOAT_MAX = int(sys.float_info.max)

#: The longest quotation of a given value a refusal carries.
_SHOWN_CHARS = 80


def _past_float(value: Any) -> bool:
    """A whole number too large to be a float (Python raises on turning it
    into one, and past a few thousand digits on printing it)."""
    return isinstance(value, int) and not isinstance(value, bool) and abs(value) > _FLOAT_MAX


def _figure(value: Any) -> str:
    """A number as a refusal or a conversion quotes it: every digit the
    number holds, in plain notation with thousands separators, so a figure
    just past a bound is never shown as the bound itself (rounded to ten
    digits, 1,000,000,000,001 read "1e+12 ... outside 0 to 1e+12"). Where
    plain notation stops being readable (from 1e16 up, below 1e-4) the
    number's own shortest exact form is used."""
    number = float(value)
    if number == 0 or 1e-4 <= abs(number) < 1e16:
        text = format(Decimal(repr(number)), ",f")
        return text[:-2] if text.endswith(".0") else text
    return repr(number)


def _shown(value: Any) -> str:
    """A given value as a refusal quotes it: as written, cut to a length a
    reader can take in. A whole number too large to be a float is described
    by its size, never printed; a list or mapping that holds a number
    Python cannot print (past 4300 digits) is named by its kind."""
    if _past_float(value):
        return f"a whole number of {value.bit_length()} bits"
    try:
        text = repr(value)
    except ValueError:
        text = f"a {type(value).__name__} holding a whole number too large to print"
    return text if len(text) <= _SHOWN_CHARS else text[:_SHOWN_CHARS - 3] + "..."


#: The quantity input. Its range holds in the row's unit: the quantity is
#: checked against it after it is put into that unit, on every path.
_QUANTITY = Param("-", lo=0.0, hi=1e12, label="quantity of the work item",
                  unit_from="quantity_unit")


@formula(
    owner="planning",
    display_name="Production duration from a planner template row",
    description=(
        "Crew-days to do a quantity of one finishing-trade work item at the "
        "planner template's rate: duration = quantity / rate per crew-day. "
        "The work item is one template row, named exactly as the row is "
        "(see the productivity.* knowledge entries for each row's unit and "
        "crew). The quantity's unit goes in quantity_unit; a quantity written "
        "with a unit of its own is taken in that unit. A quantity in another "
        "unit of the row's kind (sq ft for an m2 row) is converted into the "
        "row's unit and the conversion reported in unit_conversion; another "
        "kind is refused, naming both, and a quantity with no unit is asked "
        "for its unit. Unverified owner-supplied template: never a project "
        "figure."
    ),
    inputs={
        "work_item": Param("-", label="planner template row (work item, as the row names it)"),
        # Its unit is quantity_unit's value, so the row-unit check below
        # reads the unit the figure is in. A unit written in the value
        # arrives here as quantity_unit (or is refused at the front door),
        # never dropped.
        "quantity": _QUANTITY,
        "quantity_unit": Param("-", label="unit the quantity is measured in"),
    },
    outputs={
        "duration_crew_days": "d",
        "work_item": "-",
        "unit": "-",
        "crew": "-",
        "rate_per_crew_day": "count/d",
        "not_covered": "-",
        "unit_conversion": "-",
        "provenance": "-",
    },
    main_output="duration_crew_days",
)
def crew_days_from_rate_row(work_item: str, quantity: float, quantity_unit: str) -> dict:
    """Duration of one template row's work: the row the caller names, the
    quantity put into that row's unit (converted when it is the same kind,
    refused when it is not). No row is guessed from a
    description: a name that is not a row is refused with the rows listed.
    Every refusal is returned (never raised), naming the input to give. An
    input that is absent (null, or blank text) is asked for; only a value
    that was given and is wrong is refused as given."""
    if _absent(work_item):
        return _refusal("the work item, the name of one planner template row, was not given",
                        "work_item", given=False)
    if not isinstance(work_item, str):
        return _refusal(f"the work item is the name of one planner template row, not {_shown(work_item)}",
                        "work_item")
    if _absent(quantity):
        return _refusal("the quantity of the work item was not given", "quantity", given=False)
    # A quantity that was given and is no finite number (a truth value, a
    # list, text that is no number, NaN, an infinity, a whole number too
    # large to be a float) is refused as given.
    not_a_number = _refusal(f"the quantity of the work item is not a finite number ({_shown(quantity)})",
                            "quantity")
    if isinstance(quantity, bool) or not isinstance(quantity, (int, float, str)) or _past_float(quantity):
        return not_a_number
    try:
        finite = math.isfinite(float(quantity))
    except (ValueError, OverflowError):
        return not_a_number
    if not finite:
        return not_a_number
    key = _normalise_work_item(work_item)
    if key not in _BENCHMARK_KEYS:
        rows = ", ".join(item for item, *_ in template_rows())
        return _refusal(f"{_shown(work_item)} is not a planner template row; the rows are: {rows}",
                        "work_item")
    unit, crew, rate, _flag = _BENCHMARK_KEYS[key]
    if quantity_unit is not None and not isinstance(quantity_unit, str):
        # A unit is written as text. Anything else that was given is a wrong
        # value, quoted by what it is, never run through the unit reader.
        return _refusal(f"the unit the quantity is measured in is written as text (row {key!r} is "
                        f"measured in {unit}), not {_shown(quantity_unit)}", "quantity_unit")
    written = quantity_unit.strip() if isinstance(quantity_unit, str) else quantity_unit
    if written in ("", "-", None):
        # "-" is the platform's "no unit" marker, as blank is: the unit is
        # missing, which is asked for; the row is not said not to apply.
        return _refusal(f"row {key!r} is measured in {unit}; the quantity was given with no unit",
                        "quantity_unit", given=False)
    try:
        exact, converted = _into_row_unit(quantity, quantity_unit, unit)
    except ValueError as exc:
        return _refusal(f"row {key!r} {exc}", "quantity_unit")
    if _outside(_QUANTITY, exact):
        # Checked in the row's unit, the unit the quantity is divided in,
        # whatever unit it was written in, and on the exact figure.
        shown = converted or f"{_exact_text(exact)[0]} {unit}"
        return _refusal(f"the quantity of the work item, {shown}, is outside what this "
                        f"calculator accepts ({_figure(_QUANTITY.lo)} to {_figure(_QUANTITY.hi)} {unit})",
                        "quantity")
    quantity = float(exact)
    not_covered = next(nc for item, _u, _c, _r, _f, nc in template_rows()
                       if _normalise_work_item(item) == key)
    return {
        "duration_crew_days": float(quantity) / rate,
        "work_item": key,
        "unit": unit,
        "crew": crew,
        "rate_per_crew_day": rate,
        # Only exclusions the source states; when it states none, that is
        # said, never an empty list a reader could take as "covers all".
        "not_covered": list(not_covered) or _EXCLUSIONS_NOT_STATED,
        # The quantity is divided in the row's unit; a conversion into it
        # is shown, never applied silently.
        "unit_conversion": converted or f"none: the quantity is in the row's unit ({unit})",
        "provenance": _BENCHMARK_PROVENANCE,
    }
