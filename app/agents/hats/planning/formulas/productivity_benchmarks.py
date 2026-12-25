"""Productivity benchmark table (SPEC_09NOV_PROJECT_CONTROL_FORMULAS_AND_RATES,
section B). Owner-supplied planner template, UNVERIFIED.

Rate = units per crew-day, on the length of day the row states. GENERAL tier,
with the confidence the knowledge base gives the row: these are never a
project figure; a project question gets its rate from the project's own
documents or asks for it.
"""
from __future__ import annotations

import math
import re
from typing import Any

from app.lib.formula_registry import Param, formula

_BENCHMARK_PROVENANCE = (
    "benchmark, unverified, owner-supplied planner template "
    "(residential tower, finishing trades)"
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


def _row_standing() -> dict:
    """``{work item: what its knowledge entry says of it}``: the hours of its
    crew-day, its confidence and whether it still needs review. Read from the
    one copy, never held here."""
    from app.blocks import _knowledge

    out = {}
    for rid in ROW_IDS:
        entry = _knowledge.shipped_entry(rid)
        if entry is None:
            raise LookupError(f"planner template row {rid} is not in the knowledge base")
        out[_normalise_work_item(entry["thresholds"]["work_item"])] = {
            "crew_day_hours": entry["thresholds"]["crew_day_hours"],
            "confidence": entry["provenance"]["confidence"],
            "needs_review": entry["needs_review"],
        }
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
_ROW_STANDING = _row_standing()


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
        "crew_day_hours": "h",
        "provenance": "-",
        "tier": "-",
        "confidence": "-",
        "needs_review": "-",
        "flag": "-",
    },
)
def productivity_benchmark(work_item: str) -> dict:
    """Look up the benchmark rate for a finishing-trade work item.

    GENERAL tier, with the confidence and the review mark of the row's
    knowledge entry: the returned provenance says "owner-supplied planner
    template, unverified", and an answer using this rate must say so rather
    than present it as a project figure. ``crew_day_hours`` is the length of
    the crew-day the rate was measured on.
    """
    key = _normalise_work_item(work_item)
    if key not in _BENCHMARK_KEYS:
        return {
            "work_item": work_item,
            "rate_per_crew_day": None,
            "provenance": _BENCHMARK_PROVENANCE,
            "tier": "GENERAL",
            "confidence": None,
            "flag": "no benchmark entry for this work item; use the project's own rate",
        }
    unit, crew, rate, flag = _BENCHMARK_KEYS[key]
    standing = _ROW_STANDING[key]
    return {
        "work_item": work_item,
        "unit": unit,
        "crew": crew,
        "rate_per_crew_day": rate,
        "provenance": _BENCHMARK_PROVENANCE,
        "tier": "GENERAL",
        **standing,
        "flag": flag,
        "note": f"{work_item}: {rate} {unit} / crew-day of {standing['crew_day_hours']} hours ({crew}). "
                f"{_BENCHMARK_PROVENANCE}."
                + (f" FLAG: {flag}." if flag else ""),
    }


def _same_unit(a: Any, b: Any) -> bool:
    """Two unit words name the same unit, as the platform's unit converter
    reads them: the same dimension at the same scale (m², M2, sqm and
    m2 are one unit; ft2 is an area but not this one). A word the converter
    does not know, or a value that is not text, is not a unit."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    ua, ub = parse_unit(a), parse_unit(b)
    if ua is None or ub is None:
        return False
    return (ua.dimension, ua.scale, ua.offset) == (ub.dimension, ub.scale, ub.offset)


def _into_row_unit(quantity: float, quantity_unit: Any, row_unit: str) -> tuple:
    """``quantity`` (in ``quantity_unit``) in the row's unit, and what was
    converted (empty when the quantity is already in it). A unit of the same
    kind as the row's is converted by the platform's unit converter; another
    kind is refused naming both; a missing unit or a word the converter does
    not know is refused saying which."""
    from app.agents.base.formulas.construction_formulas_planning import convert_units, parse_unit

    if _same_unit(quantity_unit, row_unit):
        return float(quantity), ""
    given = parse_unit(quantity_unit)  # None for a word or value it does not know
    row = parse_unit(row_unit)
    if given is not None and row is not None and given.dimension == row.dimension:
        out = convert_units(quantity, quantity_unit, row_unit)
        if "value_out" in out:
            value = float(out["value_out"])
            return value, f"{float(quantity):.10g} {quantity_unit} = {value:.10g} {row_unit}"
    # Each refusal gives its own true reason. Only a unit of another kind
    # means the row does not apply; a missing unit (blank, or the platform's
    # "-" for no unit) or a word the unit table does not know says so.
    if quantity_unit is None or (isinstance(quantity_unit, str)
                                 and quantity_unit.strip() in ("", "-")):
        raise ValueError(
            f"is measured in {row_unit}; the quantity's unit is not given, "
            f"so it cannot be put into {row_unit}: say what unit it is in")
    if given is None or row is None:
        raise ValueError(
            f"is measured in {row_unit}; {quantity_unit!r} is not a unit the unit "
            f"table knows, so the quantity cannot be converted into {row_unit}")
    kinds = (f" ({given.dimension} against the row's {row.dimension})"
             if given.dimension != row.dimension else "")
    raise ValueError(
        f"is measured in {row_unit}; the quantity is in "
        f"{quantity_unit}{kinds}, so this row does not apply to it")


@formula(
    owner="planning",
    display_name="Production duration from a planner template row",
    description=(
        "Crew-days to do a quantity of one finishing-trade work item at the "
        "planner template's rate: duration = quantity / rate per crew-day. "
        "The work item is one template row, named exactly as the row is "
        "(see the productivity.* knowledge entries for each row's unit and "
        "crew). The quantity's unit goes in quantity_unit; a quantity written "
        "with a unit of its own is converted into quantity_unit when it is "
        "the same kind and refused, naming both, when it is not. A quantity "
        "in another unit of the row's kind (sq ft for an m2 row) is "
        "converted into the row's unit and the conversion reported in "
        "unit_conversion; another kind is refused, naming both. Unverified "
        "owner-supplied template: never a project figure."
    ),
    inputs={
        "work_item": Param("-", label="planner template row (work item, as the row names it)"),
        # Its unit is quantity_unit's value, so the row-unit check below
        # reads the unit the figure is in. A unit written in the value is
        # converted into it or refused at the front door, never dropped.
        "quantity": Param("-", lo=0.0, hi=1e12, label="quantity of the work item",
                          unit_from="quantity_unit"),
        "quantity_unit": Param("-", label="unit the quantity is measured in"),
    },
    outputs={
        "duration_crew_days": "d",
        "work_item": "-",
        "unit": "-",
        "crew": "-",
        "rate_per_crew_day": "count/d",
        "crew_day_hours": "h",
        "flag": "-",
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
    description: a name that is not a row is refused with the rows listed."""
    if not isinstance(work_item, str):
        raise ValueError(f"the work item is the name of one planner template row, not {work_item!r}")
    if not math.isfinite(float(quantity)):
        raise ValueError(f"the quantity of the work item is not a finite number ({quantity!r})")
    key = _normalise_work_item(work_item)
    if key not in _BENCHMARK_KEYS:
        rows = ", ".join(item for item, *_ in template_rows())
        raise ValueError(f"{work_item!r} is not a planner template row; the rows are: {rows}")
    unit, crew, rate, flag = _BENCHMARK_KEYS[key]
    try:
        quantity, converted = _into_row_unit(quantity, quantity_unit, unit)
    except ValueError as exc:
        raise ValueError(f"row {key!r} {exc}") from None
    not_covered = next(nc for item, _u, _c, _r, _f, nc in template_rows()
                       if _normalise_work_item(item) == key)
    return {
        "duration_crew_days": float(quantity) / rate,
        "work_item": key,
        "unit": unit,
        "crew": crew,
        "rate_per_crew_day": rate,
        # The day the crew-days are counted in, and the template's own doubt
        # about its rate, go with the duration worked from it.
        "crew_day_hours": _ROW_STANDING[key]["crew_day_hours"],
        "flag": flag or "none stated by the planner template",
        # Only exclusions the source states; when it states none, that is
        # said, never an empty list a reader could take as "covers all".
        "not_covered": list(not_covered) or _EXCLUSIONS_NOT_STATED,
        # The quantity is divided in the row's unit; a conversion into it
        # is shown, never applied silently.
        "unit_conversion": converted or f"none: the quantity is in the row's unit ({unit})",
        "provenance": _BENCHMARK_PROVENANCE,
    }
