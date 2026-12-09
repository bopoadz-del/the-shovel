"""A programme built from rows the model writes (S1 door).

Each row carries its own figures, and every figure carries its basis: the
model's own words for where the figure came from (``label``) and whether it
is an assumption (``assumed``; an assumption needs a ``reason``). Code knows
no list of sources; it counts assumed against not assumed and groups the rest
by the label it was given. Code supplies no activity, norm, crew, shift,
duration or sequence: a row that lacks one is refused back by id, and the
other rows are still built.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from app.lib.boq_schedule import duration_days, from_daily_output, manhours

#: Norm units the man-hour method converts (a unit conversion, not a figure).
NORM_UNITS = ("mh_per_unit", "output_per_tradesman_day", "output_per_crew_day")


def _figure(row: Dict[str, Any], key: str, problems: List[str]) -> Optional[float]:
    """The value of ``row[key]`` when it is a positive number with a basis."""
    fig = row.get(key)
    if fig is None:
        return None
    if not isinstance(fig, dict) or not isinstance(fig.get("value"), (int, float)) \
            or isinstance(fig.get("value"), bool) or fig["value"] <= 0:
        problems.append(f"{key} is not a positive number")
        return None
    basis = fig.get("basis")
    if not isinstance(basis, dict) or not (basis.get("assumed") or str(basis.get("label") or "").strip()):
        problems.append(f"{key} has no basis: say where it was read, or mark it assumed with the reason")
        return None
    if basis.get("assumed") and not str(basis.get("reason") or "").strip():
        problems.append(f"{key} is assumed with no reason")
        return None
    return float(fig["value"])


def row_duration(row: Dict[str, Any]) -> Tuple[Optional[int], Optional[float], List[str]]:
    """(working days, man-hours or None, problems) for one row."""
    problems: List[str] = []
    stated = _figure(row, "duration_days", problems)
    qty = _figure(row, "quantity", problems)
    norm = _figure(row, "norm", problems)
    crew = _figure(row, "crew", problems)
    shift = _figure(row, "shift_hours", problems)
    if problems:
        return None, None, problems
    if qty is None and norm is None:
        if stated is None:
            return None, None, ["no duration route: send quantity, norm, crew and shift_hours, or duration_days"]
        return max(1, round(stated)), None, []
    if stated is not None:
        return None, None, ["send one duration route: duration_days, or the quantity route, not both"]
    unit = (row.get("norm") or {}).get("unit")
    missing = [k for k, v in (("quantity", qty), ("norm", norm), ("crew", crew), ("shift_hours", shift)) if v is None]
    if missing:
        return None, None, [f"quantity route lacks {', '.join(missing)}"]
    if unit not in NORM_UNITS:
        return None, None, [f"norm unit must be one of {', '.join(NORM_UNITS)}"]
    if unit == "mh_per_unit":
        per_unit = norm
    elif unit == "output_per_tradesman_day":
        per_unit = from_daily_output(norm, shift)
    else:
        heads = (row.get("norm") or {}).get("heads")
        if not isinstance(heads, (int, float)) or isinstance(heads, bool) or heads <= 0:
            return None, None, ["a crew-day norm needs heads (the crew it was measured on)"]
        per_unit = heads * from_daily_output(norm, shift)
    mh = manhours(qty, per_unit)
    return duration_days(mh, crew_size=max(1, round(crew)), hours_per_day=shift), mh, []


def merge_rows(staged: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Staged rows with ``incoming`` added; a row with a staged id replaces it in place."""
    by_id = {str(r.get("id")): r for r in incoming if isinstance(r, dict)}
    out = [by_id.pop(str(r.get("id")), r) for r in staged]
    return out + [r for r in incoming if isinstance(r, dict) and str(r.get("id")) in by_id]


def build_from_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Activities (CPM-ready, each holding its row), refusals by id, basis counts."""
    refused: Dict[str, List[str]] = {}
    built: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        rid = str(row.get("id") or "").strip()
        if not rid or not str(row.get("name") or "").strip():
            refused[rid or "?"] = ["a row needs an id and a name"]
            continue
        days, mh, problems = row_duration(row)
        if problems:
            refused[rid] = problems
            continue
        built[rid] = {"id": rid, "name": row["name"], "duration_days": days, "manhours": mh,
                      "wbs_phase": " / ".join(str(p) for p in row.get("wbs") or []),
                      "predecessors": [], "links": [], "resources": [], "row": row}
    changed = True
    while changed:  # a row whose predecessor was not built cannot be placed
        changed = False
        for rid, act in list(built.items()):
            links = act["row"].get("predecessors") or []
            gone = [str(p.get("id")) for p in links if isinstance(p, dict) and str(p.get("id")) not in built]
            if gone:
                refused[rid] = [f"predecessor {', '.join(gone)} is not a built row"]
                del built[rid]
                changed = True
            else:
                act["predecessors"] = [str(p["id"]) for p in links]
                act["links"] = [{"id": str(p["id"]), "type": p.get("type") or "FS",
                                 "lag_days": int(p.get("lag_days") or 0)} for p in links]
    counts: Dict[str, int] = {"assumed": 0}
    assumed: List[Dict[str, Any]] = []
    for act in built.values():
        for key in ("quantity", "norm", "crew", "shift_hours", "duration_days"):
            basis = (act["row"].get(key) or {}).get("basis") if isinstance(act["row"].get(key), dict) else None
            if not basis:
                continue
            if basis.get("assumed"):
                counts["assumed"] += 1
                assumed.append({"row": act["id"], "figure": key, "reason": basis.get("reason"),
                                "manhours": act["manhours"]})
            else:
                label = str(basis["label"]).strip()
                counts[label] = counts.get(label, 0) + 1
    assumed.sort(key=lambda a: -(a["manhours"] or 0))
    return {"activities": list(built.values()), "refused": refused,
            "basis_counts": counts, "assumed_figures": assumed}


def run_network(activities: List[Dict[str, Any]], start_date: Optional[str] = None) -> Dict[str, Any]:
    """The CPM pass over built rows, with each link's type and lag as the model gave it."""
    from datetime import date

    from app.lib.pm_computations import run_cpm
    from app.schemas.cpm import Activity, CPMInput, Dependency

    start = None
    if start_date:
        try:
            start = date.fromisoformat(str(start_date)[:10])
        except ValueError:
            start = None
    out = run_cpm(CPMInput(project_start=start, activities=[
        Activity(id=a["id"], name=a["name"], duration=a["duration_days"], wbs_code=a["wbs_phase"],
                 predecessors=[Dependency(predecessor_id=l["id"], type=l["type"], lag=l["lag_days"])
                               for l in a["links"]])
        for a in activities]))
    by_id = {r.id: r for r in out.results}
    for a in activities:
        r = by_id[a["id"]]
        a.update({"early_start_day": r.early_start_day, "early_finish_day": r.early_finish_day,
                  "late_start_day": r.late_start_day, "late_finish_day": r.late_finish_day,
                  "total_float_days": r.total_float, "critical": r.is_critical})
        if r.early_start is not None:
            a["early_start_date"] = r.early_start.isoformat()
            a["early_finish_date"] = r.early_finish.isoformat()
    return {"total_duration_days": out.project_duration, "critical_path_activity_ids": out.critical_path,
            "project_finish": out.project_finish.isoformat() if out.project_finish else None}
