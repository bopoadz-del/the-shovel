"""A programme built from rows the model writes (S1 door).

Each row carries its own figures, and every figure carries its basis: the
model's own words for where the figure came from (``label``) and whether it
is an assumption (``assumed``; an assumption needs a ``reason``), or a change
the user asked for (``by_user``, set by code when a change is applied). Code knows
no list of sources; it counts assumed against not assumed and groups the rest
by the label it was given. Code supplies no activity, norm, crew, shift,
duration or sequence: a row that lacks one is refused back by id, and the
other rows are still built.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from app.lib.boq_schedule import duration_days, from_daily_output, manhours

#: Norm units the man-hour method converts (a unit conversion, not a figure).
NORM_UNITS = ("mh_per_unit", "output_per_tradesman_day", "output_per_crew_day")
#: The figures a row carries (the keys a change may name).
FIGURE_KEYS = ("quantity", "norm", "crew", "shift_hours", "duration_days")


def _positive(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def _figure(row: Dict[str, Any], key: str, problems: List[str]) -> Optional[float]:
    """The value of ``row[key]`` when it is a positive number with a basis.
    A stated duration may also be zero: that row is a milestone."""
    fig = row.get(key)
    if fig is None:
        return None
    name = key.replace("_", " ")  # the words a person reads, not the field name
    number = isinstance(fig, dict) and isinstance(fig.get("value"), (int, float)) \
        and not isinstance(fig.get("value"), bool) and math.isfinite(fig["value"])
    milestone = number and key == "duration_days" and fig["value"] == 0
    if not number or (fig["value"] <= 0 and not milestone):
        problems.append(f"{name} is not a positive number" + (
            ", or zero for a milestone" if key == "duration_days" else ""))
        return None
    basis = fig.get("basis")
    if not isinstance(basis, dict) or not (basis.get("assumed") or basis.get("by_user")
                                           or str(basis.get("label") or "").strip()):
        problems.append(f"{name} has no basis: say where it was read, or mark it assumed with the reason")
        return None
    if basis.get("assumed") and not str(basis.get("reason") or "").strip():
        problems.append(f"{name} is assumed with no reason")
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
        # a stated zero is a milestone: it takes no time and no crew
        return (0 if stated == 0 else max(1, round(stated))), None, []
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
        if not _positive(heads):
            return None, None, ["a crew-day norm needs heads (the crew it was measured on)"]
        per_unit = heads * from_daily_output(norm, shift)
    # binary noise (900 x 1.1 = 990.0000000000001) is not a figure and must not cross a whole day
    mh = round(manhours(qty, per_unit), 6)
    # The crew as given: the duration, the peak and the workbook count the same heads.
    return duration_days(mh, crew_size=crew, hours_per_day=shift), mh, []


def apply_changes(staged: List[Dict[str, Any]], changes: List[Any]
                  ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """(rows, figures changed, problems). Each change names staged row ids, one
    figure, its new value and optionally its unit and the model's label. Only
    the named figure of the named rows is replaced, its basis marked
    ``by_user``; every other row is returned as the same object."""
    import copy

    by_id = {str(r.get("id")): i for i, r in enumerate(staged)}
    rows = list(staged)
    applied: List[Dict[str, Any]] = []
    problems: List[str] = []
    for n, ch in enumerate(changes):
        if not isinstance(ch, dict) or not isinstance(ch.get("rows"), list) or not ch["rows"]:
            problems.append(f"change {n + 1}: name the rows it applies to (a list of row ids)")
            continue
        key = ch.get("figure")
        if key not in FIGURE_KEYS:
            problems.append(f"change {n + 1}: figure must be one of {', '.join(FIGURE_KEYS)}")
            continue
        for rid in (str(r) for r in ch["rows"]):
            if rid not in by_id:
                problems.append(f"change {n + 1}: row {rid} is not on the staged schedule")
                continue
            i = by_id[rid]
            row = rows[i] = copy.deepcopy(rows[i]) if rows[i] is staged[i] else rows[i]
            old = row.get(key) if isinstance(row.get(key), dict) else {}
            fig = {k: v for k, v in old.items() if k not in ("value", "basis")}
            if ch.get("unit") is not None:
                fig["unit"] = ch["unit"]
            fig["value"] = ch.get("value")
            label = str(ch.get("label") or "").strip()
            fig["basis"] = {"by_user": True, **({"label": label} if label else {})}
            row[key] = fig
            applied.append({"row": rid, "figure": key, "old": old.get("value"), "new": ch.get("value")})
    # A change the row cannot be built with is refused, not kept: the row stays
    # as staged and the refusal is said once, so no "changed" line names a row
    # the door did not keep.
    for rid in dict.fromkeys(a["row"] for a in applied):
        i = by_id[rid]
        _, _, bad = row_duration(rows[i])
        if bad:
            rows[i] = staged[i]
            mine = [a for a in applied if a["row"] == rid]
            applied = [a for a in applied if a["row"] != rid]
            asked = ", ".join(f"{a['figure'].replace('_', ' ')} to {a['new']}" for a in mine)
            problems.append(f"row {rid} ({asked}) was refused: {'; '.join(bad)}; "
                            "the row keeps its earlier figures")
    return rows, applied, problems


def merge_rows(staged: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Staged rows with ``incoming`` added; a row with a staged id replaces it in place."""
    by_id = {str(r.get("id")): r for r in incoming if isinstance(r, dict)}
    out = [by_id.pop(str(r.get("id")), r) for r in staged]
    return out + [r for r in incoming if isinstance(r, dict) and str(r.get("id")) in by_id]


def _links_said(rid: str, links: List[Any]) -> str:
    """Where a row's links come from: each link's own basis, written as a
    figure's is, and by name the links that carry none."""
    said, unsaid = [], []
    for link in links:
        basis = link.get("basis") if isinstance(link.get("basis"), dict) else {}
        why = basis.get("label") or (f"assumed: {basis.get('reason') or 'no reason given'}"
                                     if basis.get("assumed") else "")
        if why:
            said.append(f"{link['id']} ({why})")
        else:
            unsaid.append(str(link["id"]))
    if unsaid:
        said.append(f"{', '.join(unsaid)} (assumed: no source was given for this order)")
    return f"Order of work, {rid} after {'; '.join(said)}" if said else ""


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
        crew = (row.get("crew") or {}).get("value") if isinstance(row.get("crew"), dict) else None
        built[rid] = {"id": rid, "name": row["name"], "duration_days": days, "manhours": mh,
                      # Stated in the keys every schedule reader takes heads and
                      # man-hours from; a row with no crew states zero heads, so
                      # no reader puts a guessed crew on it.
                      "manpower": crew if _positive(crew) else 0,
                      **({"total_manhours": mh} if _positive(mh) else {}),
                      "wbs_phase": " / ".join(str(p) for p in row.get("wbs") or []),
                      "predecessors": [], "links": [], "resources": [], "row": row}
    changed = True
    while changed:  # a row whose predecessor was not built cannot be placed
        changed = False
        for rid, act in list(built.items()):
            links = act["row"].get("predecessors") or []
            gone = [str(p.get("id")) for p in links if isinstance(p, dict) and str(p.get("id")) not in built]
            bad_lag = [str(p.get("id")) for p in links if isinstance(p, dict) and not (
                p.get("lag_days") is None or (isinstance(p["lag_days"], (int, float))
                                              and not isinstance(p["lag_days"], bool)
                                              and math.isfinite(p["lag_days"])))]
            if bad_lag:
                refused[rid] = [f"the lag on predecessor {', '.join(bad_lag)} is not a number of days"]
                del built[rid]
                changed = True
            elif gone:
                refused[rid] = [f"predecessor {', '.join(gone)} is not a built row"]
                del built[rid]
                changed = True
            else:
                act["predecessors"] = [str(p["id"]) for p in links]
                act["links"] = [{"id": str(p["id"]), "type": p.get("type") or "FS",
                                 "lag_days": int(p.get("lag_days") or 0)} for p in links]
                said = _links_said(act["id"], links)
                if said:
                    act["order_basis"] = said
    counts: Dict[str, int] = {"assumed": 0}
    assumed: List[Dict[str, Any]] = []
    for act in built.values():
        for key in FIGURE_KEYS:
            basis = (act["row"].get(key) or {}).get("basis") if isinstance(act["row"].get(key), dict) else None
            if not basis:
                continue
            if basis.get("by_user"):
                counts["by_user"] = counts.get("by_user", 0) + 1
            elif basis.get("assumed"):
                counts["assumed"] += 1
                assumed.append({"row": act["id"], "figure": key, "reason": basis.get("reason"),
                                "manhours": act["manhours"]})
            else:
                label = str(basis["label"]).strip()
                counts[label] = counts.get(label, 0) + 1
    assumed.sort(key=lambda a: -(a["manhours"] or 0))
    return {"activities": list(built.values()), "refused": refused,
            "basis_counts": counts, "assumed_figures": assumed}


def run_network(activities: List[Dict[str, Any]], start_date: Optional[str] = None,
                calendar: Any = None) -> Dict[str, Any]:
    """The CPM pass over built rows, with each link's type and lag as the model gave it.

    Calendar dates come only on the project's declared working week
    (``calendar``); without one the programme stays in working days and the
    summary says what the dates need. No week is assumed.
    """
    from datetime import date

    from app.lib.pm_computations import run_cpm
    from app.schemas.cpm import Activity, CPMInput, Dependency

    start = None
    if start_date and calendar is not None:
        try:
            start = date.fromisoformat(str(start_date)[:10])
        except ValueError:
            start = None
    from app.lib.pm_computations import peak_crew
    from app.schemas.cpm import ResourceAssignment

    def _crew(a: Dict[str, Any]) -> Optional[float]:
        fig = a["row"].get("crew") if isinstance(a.get("row"), dict) else None
        return fig.get("value") if isinstance(fig, dict) else None

    acts = [Activity(id=a["id"], name=a["name"], duration=a["duration_days"], wbs_code=a["wbs_phase"],
                     predecessors=[Dependency(predecessor_id=l["id"], type=l["type"], lag=l["lag_days"])
                                   for l in a["links"]],
                     resources=[ResourceAssignment(trade=str(a["row"].get("trade") or a["name"]),
                                                   count=float(_crew(a)))] if _crew(a) else [])
            for a in activities]
    out = run_cpm(CPMInput(project_start=start, activities=acts,
                           calendar=calendar if start is not None else None))
    by_id = {r.id: r for r in out.results}
    for a in activities:
        r = by_id[a["id"]]
        a.update({"early_start_day": r.early_start_day, "early_finish_day": r.early_finish_day,
                  "late_start_day": r.late_start_day, "late_finish_day": r.late_finish_day,
                  "total_float_days": r.total_float, "critical": r.is_critical})
        if r.early_start is not None:
            a["early_start_date"] = r.early_start.isoformat()
            a["early_finish_date"] = r.early_finish.isoformat()
            a["last_worked_day"] = r.last_worked_day.isoformat()
    summary = {"total_duration_days": out.project_duration, "critical_path_activity_ids": out.critical_path,
               "critical_count": len(out.critical_path or []),
               "project_finish": out.project_finish.isoformat() if out.project_finish else None,
               "project_last_worked_day": (out.project_last_worked_day.isoformat()
                                           if out.project_last_worked_day else None),
               "peak_crew": peak_crew(out.results, acts),
               # a row with a stated duration and no crew adds no one: not counted, not zero
               "crew_not_counted": [a["id"] for a in activities if not _crew(a)]}
    if start is not None:
        summary["work_weekdays"] = list(calendar.work_weekdays)
    elif start_date:
        from app.core.project_calendar import needs_working_week
        summary["dates_not_given"] = needs_working_week("Calendar dates")
    return summary


#: The arguments that select the rows door: either one present (a list, or
#: anything else, which is refused) means the caller's rows build the schedule.
ROWS_ARGS = ("rows", "changes")


def wants_rows(args: Dict[str, Any]) -> bool:
    """True when the call carries rows or changes for the rows door."""
    return isinstance(args, dict) and any(args.get(k) is not None for k in ROWS_ARGS)


def schedule_from_rows(args: Dict[str, Any], conversation_id: Optional[str],
                       project_id: Optional[str] = None) -> Dict[str, Any]:
    """The rows door: the caller's rows, added by id to the rows staged on the
    conversation (``mode`` "new" starts over), and ``changes`` applied to the
    staged rows. Rows that cannot be built come back by id under ``refused``.
    Every caller (the tool and the workflow) reaches this one function."""
    from app.core.conversation_wbs import load_conversation_wbs, stage_conversation_wbs

    rows = args.get("rows", [])
    changes = args.get("changes")
    bad = [k for k, v in (("rows", rows), ("changes", changes)) if v is not None and not isinstance(v, list)]
    if bad:
        return {"status": "error", "action": "generate_wbs", "error": f"{' and '.join(bad)} must be a list"}
    staged = load_conversation_wbs(conversation_id) if conversation_id and args.get("mode") != "new" else None
    prior = [a["row"] for a in (staged or {}).get("activities") or [] if isinstance(a.get("row"), dict)]
    if changes is not None and not prior:
        return {"status": "error", "action": "generate_wbs",
                "error": "there is no staged schedule on this conversation to change"}
    applied, change_problems = [], []
    if changes:
        prior, applied, change_problems = apply_changes(prior, changes)
    built = build_from_rows(merge_rows(prior, rows or []))
    acts = built["activities"]
    start = args.get("start_date") or (staged or {}).get("start_date")  # a later call keeps the dates
    from app.core.project_calendar import WorkingWeekError, calendar_for_call
    try:
        calendar = calendar_for_call(args, (staged or {}).get("working_week"),
                                     {"project_id": project_id})
    except WorkingWeekError as exc:
        return {"status": "error", "action": "generate_wbs", "error": str(exc),
                "needs_input": ["work_weekdays"]}
    summary = run_network(acts, start, calendar) if acts else {}
    result = {"status": "success" if acts else "error", "action": "generate_wbs",
              "activities": acts, "summary": summary, "start_date": start,
              "rows_built": len(acts), "refused": built["refused"],
              "basis_counts": built["basis_counts"], "assumed_figures": built["assumed_figures"]}
    if calendar is not None:  # a later call on the staged rows keeps the week
        result["working_week"] = calendar.model_dump(mode="json")
    if changes is not None:
        old = (staged or {}).get("summary") or {}
        result["change"] = {"figures": applied, "problems": change_problems, **{
            k: {"old": old.get(k), "new": summary.get(k)}
            for k in ("project_finish", "project_last_worked_day", "total_duration_days", "peak_crew")}}
    if acts and conversation_id:
        stage_conversation_wbs(conversation_id, result)
    if built["refused"]:
        result["error" if not acts else "note"] = (
            f"{len(built['refused'])} of {len(acts) + len(built['refused'])} rows were not built ("
            + "; ".join(f"{rid}: {', '.join(problems) or 'not built'}"
                        for rid, problems in built["refused"].items())
            + ")." + (" The built rows are staged: send" if acts else " Send")
            + " the missing rows (same ids) to add them.")
    return result
