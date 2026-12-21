"""Man-hours for one unit of work from a source's rate, and several sources
for one item set side by side.

A source states its rate one of two ways: man-hours for one unit, taken as it
is; or an output in a working day by a crew, converted with THAT source's own
crew and THAT source's own hours of the working day. Neither the crew nor the
hours of the day is ever assumed. Side by side, the result gives each source's
figure, whether the units and the crew bases agree, and the lowest, highest
and their ratio; it picks no figure, averages nothing and carries no status
word: the user chooses.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from app.lib.formula_registry import Param, formula, written_in_full


def _figure(value: Any) -> Tuple[Optional[float], Optional[str]]:
    """``(number, None)`` for a figure, ``(None, None)`` when none was given,
    and ``(None, text)`` when what was given is not a number (a quantity
    typed with its unit, for example)."""
    if value in (None, ""):
        return None, None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None, str(value)
    return (number, None) if math.isfinite(number) else (None, str(value))


def _positive(value: Any) -> Optional[float]:
    """The figure as a float when one was given and it is above 0, else None."""
    number = _figure(value)[0]
    return number if number is not None and number > 0 else None


def _one_source(stated: Any, output_per_day: Any, crew_size: Any, hours_per_day: Any) -> Dict[str, Any]:
    """One source's man-hours for one unit, with how it was worked, or the
    plain reason it could not be."""
    stated_f = _positive(stated)
    if stated_f is not None:
        return {"manhours_per_unit": stated_f, "worked_from": "man-hours for one unit as stated"}
    given = (
        ("the man-hours for one unit", stated),
        ("the output in a working day", output_per_day),
        ("the crew size", crew_size),
        ("the hours of the working day", hours_per_day),
    )
    not_numbers = [f"{label} is given as '{text}'" for label, value in given
                   if (text := _figure(value)[1]) is not None]
    if not_numbers:
        return {"manhours_per_unit": None,
                "not_worked": "not worked: " + ", ".join(not_numbers) + ", which is not a number"}
    missing = [label for label, value in given[1:] if _positive(value) is None]
    if missing:
        return {"manhours_per_unit": None,
                "not_worked": "not worked: no man-hours for one unit stated, and "
                              + ", ".join(missing) + " not given (or not above 0)"}
    crew, hours, output = float(crew_size), float(hours_per_day), float(output_per_day)
    return {"manhours_per_unit": crew * hours / output,
            "worked_from": f"crew {written_in_full(crew)} x {written_in_full(hours)} hours of the day / {written_in_full(output)} a day"}


@formula(
    owner="planning",
    display_name="Man-hours for one unit from a source's rate",
    description=(
        "Man-hours for one unit of work from one source: a stated man-hours "
        "figure is taken as it is; otherwise crew size times the hours of the "
        "working day over the output in a day. The crew and the hours of the "
        "day are inputs; with either missing nothing is worked and the result "
        "says which is missing."
    ),
    inputs={
        "stated_manhours_per_unit": Param("man-hour", 0, 1e6, label="man-hours for one unit, as the source states it"),
        "output_per_day": Param("count/d", 0, 1e9, label="output in a working day (units a day)"),
        "crew_size": Param("count", 0, 1e6, label="crew size"),
        "hours_per_day": Param("h/d", 0, 24, label="working hours per day"),
    },
    outputs={"manhours_per_unit": "man-hour", "worked_from": "-", "not_worked": "-"},
    main_output="manhours_per_unit",
)
def manhours_per_unit_from_source(
    stated_manhours_per_unit: float | None = None,
    output_per_day: float | None = None,
    crew_size: float | None = None,
    hours_per_day: float | None = None,
) -> dict:
    """MH/unit = stated figure, else crew x hours of the day / output a day.
    When it cannot be worked, the result says why and names the inputs the
    crew working still needs, so the caller can ask for them."""
    worked = _one_source(stated_manhours_per_unit, output_per_day, crew_size, hours_per_day)
    if worked["manhours_per_unit"] is None:
        crew_working = {"output_per_day": output_per_day, "crew_size": crew_size,
                        "hours_per_day": hours_per_day}
        return {"error": worked["not_worked"],
                "needs_input": [name for name, value in crew_working.items()
                                if _positive(value) is None]}
    return worked


@formula(
    owner="planning",
    display_name="Sources' rates for one item side by side",
    description=(
        "Several sources' rates for one item side by side: each source's "
        "man-hours for one unit worked with its own crew and its own hours of "
        "the day, whether the units agree, whether the crew bases agree, and "
        "the lowest, the highest and how far apart they are as a ratio. When "
        "the rows are stages of one finished item they are added into that "
        "item's man-hours for one unit. Picks no figure and averages nothing."
    ),
    inputs={
        "sources": Param("-", label=(
            "each source by its name, with the man-hours for one unit as it states "
            "them, or its output in a working day, crew size and working hours per "
            "day; its unit; and who its crew counts (for example the whole gang or "
            "the skilled men only)")),
        "stages_of_one_item": Param("-", label="the rows are stages of one finished item (yes / no)"),
    },
    outputs={
        "by_source": "-", "units_agree": "-", "crew_bases_agree": "-",
        "lowest_manhours_per_unit": "man-hour", "highest_manhours_per_unit": "man-hour",
        "highest_over_lowest": "-", "finished_item_manhours_per_unit": "man-hour",
        "each_source": "-", "not_worked": "-",
    },
)
def rate_sources_side_by_side(sources: Dict[str, Any], stages_of_one_item: bool = False) -> dict:
    """Each source worked on its own terms; spread = highest / lowest when the
    units and crew bases agree; stages of one item are summed."""
    if not isinstance(sources, dict) or not sources:
        return {"error": "no sources given", "needs_input": ["sources"]}
    by_source: Dict[str, Any] = {}
    for name, row in sources.items():
        row = row if isinstance(row, dict) else {}
        worked = _one_source(row.get("stated_manhours_per_unit"), row.get("output_per_day"),
                             row.get("crew_size"), row.get("hours_per_day"))
        worked["unit"] = str(row.get("unit") or "").strip() or None
        worked["crew_basis"] = str(row.get("crew_basis") or "").strip() or None
        by_source[str(name)] = worked
    figures = {k: v for k, v in by_source.items() if v["manhours_per_unit"] is not None}
    units = {v["unit"] for v in figures.values()}
    bases = {v["crew_basis"] for v in figures.values()}
    out: Dict[str, Any] = {
        "by_source": by_source,
        "units_agree": len(units) == 1 and None not in units if figures else None,
        "crew_bases_agree": len(bases) == 1 and None not in bases if figures else None,
        "lowest_manhours_per_unit": None, "highest_manhours_per_unit": None,
        "highest_over_lowest": None, "finished_item_manhours_per_unit": None,
    }
    out["each_source"] = "; ".join(
        f"{k}: {written_in_full(v['manhours_per_unit'])} man-hours for one {v['unit'] or 'unit'} ({v['worked_from']}), "
        f"crew basis {v['crew_basis'] or 'not given'}" if v["manhours_per_unit"] is not None
        else f"{k}: {v['not_worked']}" for k, v in by_source.items())
    reasons = []
    if len(figures) < 2 and not (stages_of_one_item and figures):
        reasons.append(f"{len(figures)} source(s) give a figure; at least 2 are needed to set them side by side")
    if figures and not out["units_agree"]:
        reasons.append("the units are not the same (or not all given): " + ", ".join(
            f"{k} {v['unit'] or 'no unit'}" for k, v in figures.items()))
    if figures and not out["crew_bases_agree"]:
        reasons.append("the crews are not on the same basis (or a basis is not given), so they are neither "
                       "compared nor added: " + ", ".join(
                           f"{k} {v['crew_basis'] or 'basis not given'}" for k, v in figures.items()))
    if stages_of_one_item:
        if len(figures) != len(by_source):
            reasons.append("a stage has no figure, so the finished item is not added up")
        elif not reasons:
            out["finished_item_manhours_per_unit"] = sum(v["manhours_per_unit"] for v in figures.values())
    elif not reasons:
        low, high = min(v["manhours_per_unit"] for v in figures.values()), max(
            v["manhours_per_unit"] for v in figures.values())
        out["lowest_manhours_per_unit"], out["highest_manhours_per_unit"] = low, high
        out["highest_over_lowest"] = high / low
    if reasons:
        out["not_worked"] = "; ".join(reasons)
    return out
