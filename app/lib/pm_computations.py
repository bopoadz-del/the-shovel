"""Reusable project-management computations — Reasoning Engine Plan 1.

Pure functions, no AI, no I/O. Generated code (Plan 4) and the reasoner
(Plan 5) import these instead of re-deriving the algorithms.

CPM math runs in working-day offsets (integers). See the plan header for the
offset conventions.
"""

import logging
import math
import re
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.schemas.cpm import (
    Activity, CPMInput, CPMOutput, CPMResult, Dependency, DependencyType,
    GanttBar, HistogramPeriod, ResourceHistogram, WorkCalendar,
)

_logger = logging.getLogger(__name__)


class CircularDependencyError(ValueError):
    """Raised when the activity network contains a cycle."""


def topological_order(activities: List[Activity]) -> List[str]:
    """Activity ids in dependency order (Kahn's algorithm).

    Raises ValueError for an unknown predecessor, CircularDependencyError for
    a cycle. Ties broken by id, so the order is deterministic.
    """
    ids = {a.id for a in activities}
    indegree: Dict[str, int] = {a.id: 0 for a in activities}
    successors: Dict[str, List[str]] = {a.id: [] for a in activities}

    for a in activities:
        for dep in a.predecessors:
            if dep.predecessor_id not in ids:
                raise ValueError(
                    f"Activity '{a.id}' references unknown predecessor "
                    f"'{dep.predecessor_id}'"
                )
            indegree[a.id] += 1
            successors[dep.predecessor_id].append(a.id)

    queue = sorted(i for i, d in indegree.items() if d == 0)
    order: List[str] = []
    while queue:
        nid = queue.pop(0)
        order.append(nid)
        for succ in successors[nid]:
            indegree[succ] -= 1
            if indegree[succ] == 0:
                queue.append(succ)
        queue.sort()

    if len(order) != len(activities):
        cycle = sorted(set(indegree) - set(order))
        raise CircularDependencyError(
            f"Circular dependency among: {', '.join(cycle)}"
        )
    return order


def cpm_forward_pass(
    acts: Dict[str, Activity], order: List[str]
) -> Dict[str, Tuple[int, int]]:
    """Compute (ES, EF) working-day offsets. `order` must be topological."""
    es: Dict[str, int] = {}
    ef: Dict[str, int] = {}
    for nid in order:
        a = acts[nid]
        start = 0
        for dep in a.predecessors:
            p_es, p_ef = es[dep.predecessor_id], ef[dep.predecessor_id]
            if dep.type == DependencyType.FS:
                cand = p_ef + dep.lag
            elif dep.type == DependencyType.SS:
                cand = p_es + dep.lag
            elif dep.type == DependencyType.FF:
                cand = p_ef + dep.lag - a.duration
            else:  # SF
                cand = p_es + dep.lag - a.duration
            start = max(start, cand)
        es[nid] = start
        ef[nid] = start + a.duration
    return {nid: (es[nid], ef[nid]) for nid in order}


def _successor_map(acts: Dict[str, Activity]) -> Dict[str, List[Tuple[str, DependencyType, int]]]:
    """Map each activity id to a list of (successor_id, dep_type, lag)."""
    succ: Dict[str, list] = {nid: [] for nid in acts}
    for a in acts.values():
        for dep in a.predecessors:
            succ[dep.predecessor_id].append((a.id, dep.type, dep.lag))
    return succ


def cpm_backward_pass(
    acts: Dict[str, Activity], order: List[str], project_duration: int
) -> Dict[str, Tuple[int, int]]:
    """Compute (LS, LF) working-day offsets. `order` must be topological."""
    succ = _successor_map(acts)
    ls: Dict[str, int] = {}
    lf: Dict[str, int] = {}
    for nid in reversed(order):
        a = acts[nid]
        finish = project_duration
        for (s_id, s_type, lag) in succ[nid]:
            s_ls, s_lf = ls[s_id], lf[s_id]
            if s_type == DependencyType.FS:
                cand = s_ls - lag
            elif s_type == DependencyType.SS:
                cand = s_ls - lag + a.duration
            elif s_type == DependencyType.FF:
                cand = s_lf - lag
            else:  # SF
                cand = s_lf - lag + a.duration
            finish = min(finish, cand)
        lf[nid] = finish
        ls[nid] = finish - a.duration
    return {nid: (ls[nid], lf[nid]) for nid in acts}


def calculate_float(
    acts: Dict[str, Activity], fwd: Dict[str, Tuple[int, int]]
) -> Dict[str, int]:
    """Free float per activity: how far it can slip without delaying any
    successor's early dates. Returns -1 for activities with no successor
    (the caller substitutes total float)."""
    succ = _successor_map(acts)
    ff: Dict[str, int] = {}
    for nid, a in acts.items():
        es_j, ef_j = fwd[nid]
        slacks = []
        for (s_id, s_type, lag) in succ[nid]:
            es_k, ef_k = fwd[s_id]
            if s_type == DependencyType.FS:
                slacks.append(es_k - (ef_j + lag))
            elif s_type == DependencyType.SS:
                slacks.append(es_k - (es_j + lag))
            elif s_type == DependencyType.FF:
                slacks.append(ef_k - (ef_j + lag))
            else:  # SF
                slacks.append(ef_k - (es_j + lag))
        ff[nid] = max(0, min(slacks)) if slacks else -1
    return ff


def parse_near_critical_band(value: Any) -> Optional[float]:
    """Read a caller-supplied near-critical band in days.

    ``None`` / ``""`` mean "not supplied" and return ``None``: there is no
    default band. Anything else must be a positive number; a bad value raises
    ``ValueError`` naming the input instead of being replaced by a guess.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, bool):
        raise ValueError("near_critical_band_days must be a positive number of days")
    try:
        band = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"near_critical_band_days must be a positive number of days, got {value!r}"
        ) from None
    if not band > 0:
        raise ValueError(
            f"near_critical_band_days must be a positive number of days, got {value!r}"
        )
    return band


def near_critical_ids(
    floats: List[Tuple[str, float]], band: Optional[float]
) -> Optional[List[str]]:
    """Ids whose total float is positive and within ``band`` days (inclusive).

    Returns ``None`` when ``band`` is ``None``: near-criticality is not
    computed without a band the caller chose.
    """
    if band is None:
        return None
    return [aid for aid, tf in floats if 0 < tf <= band]


def last_worked_day(calendar: Optional[WorkCalendar], start: Optional[date],
                    early_finish_day: int) -> Optional[date]:
    """The date of the last day an activity ending at ``early_finish_day``
    (working days from the start) is worked: the working day before the
    early-finish offset projected, or that projection itself for an activity
    ending at offset 0, which has no worked day before it. ``None`` without
    both a declared working week and a start date."""
    if calendar is None or start is None or early_finish_day < 0:
        return None
    return calendar.nth_working_day(start, max(early_finish_day - 1, 0))


def compute_cpm(data: CPMInput) -> CPMOutput:
    """Run the full Critical Path Method over an activity network."""
    activities = data.activities
    if not activities:
        return CPMOutput(results=[], project_duration=0, project_finish=None,
                         critical_path=[], critical_percentage=0.0,
                         near_critical=near_critical_ids(
                             [], data.near_critical_band_days),
                         near_critical_band_days=data.near_critical_band_days)

    acts = {a.id: a for a in activities}
    if len(acts) != len(activities):
        raise ValueError("Duplicate activity ids in input")

    order = topological_order(activities)
    fwd = cpm_forward_pass(acts, order)
    project_duration = max(ef for (_es, ef) in fwd.values())
    bwd = cpm_backward_pass(acts, order, project_duration)
    ff = calculate_float(acts, fwd)
    cal, start = data.calendar, data.project_start
    if start is not None and cal is None:
        from app.core.project_calendar import needs_working_week
        raise ValueError(needs_working_week("calendar dates from the project start"))

    def proj(offset: int):
        return cal.nth_working_day(start, offset) if (start and cal and offset >= 0) else None

    results: List[CPMResult] = []
    for nid in order:
        a = acts[nid]
        es, ef = fwd[nid]
        ls, lf = bwd[nid]
        tf = ls - es
        results.append(CPMResult(
            id=a.id, name=a.name, duration=a.duration,
            early_start_day=es, early_finish_day=ef,
            late_start_day=ls, late_finish_day=lf,
            total_float=tf,
            free_float=tf if ff[nid] < 0 else ff[nid],
            is_critical=(tf <= 0),
            early_start=proj(es), early_finish=proj(ef),
            late_start=proj(ls), late_finish=proj(lf),
            last_worked_day=last_worked_day(cal, start, ef),
        ))

    critical = sorted((r for r in results if r.is_critical),
                      key=lambda r: (r.early_start_day, r.early_finish_day))
    near = near_critical_ids([(r.id, r.total_float) for r in results],
                             data.near_critical_band_days)
    return CPMOutput(
        results=results,
        project_duration=project_duration,
        project_finish=proj(project_duration),
        project_last_worked_day=last_worked_day(cal, start, project_duration),
        critical_path=[r.id for r in critical],
        critical_percentage=round(len(critical) / len(results) * 100, 1),
        near_critical=near,
        near_critical_band_days=data.near_critical_band_days,
    )

def run_cpm(data: CPMInput) -> CPMOutput:
    """The CPM of ``data`` through the calculation envelope (KS-4).

    Every schedule path that needs a CPM pass calls this, not
    ``compute_cpm``: the network is run by ``run_calculation`` on the
    registered ``cpm_network`` kernel, so the pass is the one copy and every
    caller gets it inside the same envelope the chat path does. The kernel's
    refusal comes back as the exception its ``error_type`` names (a loop is
    ``CircularDependencyError``, anything else ``ValueError``), so callers
    keep catching what they caught before. An empty network has nothing to
    pass over and returns the empty output ``compute_cpm`` defines.
    """
    if not data.activities:
        return compute_cpm(data)
    from app.lib.construction_formulas import run_calculation

    params: Dict[str, Any] = {
        "activities": [
            {"id": a.id, "name": a.name, "duration": a.duration,
             "predecessors": [{"id": d.predecessor_id, "type": d.type.value,
                               "lag": d.lag} for d in a.predecessors]}
            for a in data.activities
        ],
    }
    if data.calendar is not None:
        params["calendar"] = data.calendar.model_dump(mode="json")
    if data.project_start is not None:
        params["project_start"] = data.project_start.isoformat()
    if data.near_critical_band_days is not None:
        params["near_critical_band_days"] = data.near_critical_band_days
    # The network is the caller's own, already read from its input, so the
    # kernel runs with no turn ask: the envelope's repairs that read the
    # user's words (a written sign restored, an unwritten zero dropped) are
    # for a model's call to a calculator, and would otherwise turn the
    # caller's band of 2 days into -2 whenever the ask writes "-2" for a lag.
    from app.lib import construction_formulas as calc

    ask_token = calc.set_current_ask("")
    try:
        env = run_calculation("cpm_network", params)
    finally:
        calc._CURRENT_ASK.reset(ask_token)
    result = env.get("result") if isinstance(env, dict) else None
    if (not isinstance(env, dict) or env.get("status") != "success"
            or not isinstance(result, dict)):
        reason = ((env.get("error") if isinstance(env, dict) else None)
                  or "the CPM kernel returned no result")
        kind = env.get("error_type") if isinstance(env, dict) else None
        if kind == CircularDependencyError.__name__:
            raise CircularDependencyError(reason)
        raise ValueError(reason)
    rows = result.get("activities") or []
    return CPMOutput(
        results=[CPMResult(
            id=r["id"], name=r.get("name") or "", duration=r["duration"],
            early_start_day=r["early_start"], early_finish_day=r["early_finish"],
            late_start_day=r["late_start"], late_finish_day=r["late_finish"],
            total_float=r["total_float"], free_float=r["free_float"],
            is_critical=r["is_critical"],
            early_start=r.get("early_start_date"), early_finish=r.get("early_finish_date"),
            late_start=r.get("late_start_date"), late_finish=r.get("late_finish_date"),
            last_worked_day=last_worked_day(data.calendar, data.project_start, r["early_finish"]),
        ) for r in rows],
        project_duration=result["project_duration"],
        project_finish=result.get("project_finish"),
        project_last_worked_day=result.get("project_last_worked_day"),
        critical_path=list(result.get("critical_path") or []),
        critical_percentage=result.get("critical_percentage") or 0.0,
        near_critical=result.get("near_critical"),
        near_critical_band_days=result.get("near_critical_band_days"),
    )


# ── One duration kernel for every schedule builder (KS-4) ──────────────────
#
# The quantity -> duration step is a schedule kernel, and it goes through the
# calculation envelope: the registered productivity kernel is run by
# ``run_calculation``, so the answer comes back as the same envelope every
# calculator returns (status / calculation / result / standard / provenance /
# certified) instead of a bare dict whose badge was thrown away. There is one
# implementation, here, and every schedule builder calls it -- a duration is
# computed once, by one kernel, and says where it came from wherever it lands.

_DURATION_RESULT_KEYS = ("duration_days", "duration", "days", "remaining_days")


def duration_days_from_rate(
    quantity: Any,
    rate: Any,
) -> Tuple[Optional[int], Optional[str], Dict[str, Any]]:
    """Working days for ``quantity`` at a production ``rate``, via the envelope.

    Returns ``(days, kernel_error, envelope)``. ``days`` is None when the
    kernel produced no usable figure; ``kernel_error`` names a kernel BREAK (a
    raised exception) so a caller can surface it distinctly from a plain
    missing input; ``envelope`` is the standard calculation envelope, empty
    when no calculation ran.
    """
    try:
        qty = float(quantity)
    except (TypeError, ValueError):
        return None, None, {}
    if qty <= 0:
        return None, None, {}
    try:
        from app.lib.construction_formulas import run_calculation

        envelope = run_calculation(
            "productivity_manpower_duration",
            {"quantity": qty, "productivity_rate": str(rate)},
        )
    except Exception as exc:  # noqa: BLE001 — a kernel break is data, not a crash
        _logger.warning(
            "duration kernel raised (quantity=%r rate=%r): %s",
            quantity, rate, exc, exc_info=True,
        )
        return None, f"productivity kernel error: {type(exc).__name__}", {}
    if not isinstance(envelope, dict):
        return None, None, {}
    if envelope.get("status") != "success" and envelope.get("raised"):
        # The calculator RAISED: a kernel BREAK, which a caller must be able to
        # name distinctly from a plain missing input (the envelope says which
        # one it was). Logged at WARNING here, where the one kernel lives.
        error_type = str(envelope.get("error_type") or "Exception")
        _logger.warning(
            "productivity kernel raised (quantity=%r rate=%r): %s",
            quantity, rate, envelope.get("error"),
        )
        return None, f"productivity kernel error: {error_type}", envelope
    result = envelope.get("result")
    if not isinstance(result, dict):
        return None, None, envelope
    for key in _DURATION_RESULT_KEYS:
        value = result.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            from app.lib.formula_registry import whole_up

            return whole_up(value), None, envelope
    return None, None, envelope


def duration_badge(envelope: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The kernel badge a duration carries, as activity fields.

    Empty when no successful calculation ran (a stated duration has no kernel
    behind it), so a row never claims provenance it does not have.
    """
    env = envelope if isinstance(envelope, dict) else {}
    if env.get("status") != "success":
        return {}
    return {
        "duration_provenance": env.get("provenance"),
        "duration_standard": env.get("standard"),
        "duration_certified": env.get("certified"),
    }


_PERIOD_UNITS = ("week", "month")
#: Fallback hours-per-day when the P6 CALENDAR table is unavailable. The real
#: value is read from each activity's CALENDAR row via :func:`parse_xer_full`;
#: this constant only survives as the safety net for synthetic networks.
_HOURS_PER_DAY = 8


def period_bounds(
    period_unit: str,
    last_day: int,
    calendar: Optional[WorkCalendar],
    project_start: Optional[date] = None,
) -> List[Tuple[int, int]]:
    """Working-day ``[start, end)`` offsets of each period up to ``last_day``.

    A week is the project's own week: as many working days as its declared
    ``work_weekdays``. A month is the working days that fall in one calendar
    month, which needs the project start to place day 0 on the calendar. With
    no declared week there is no week or month to bucket into, so the call is
    refused with the words that ask for it.
    """
    from app.core.project_calendar import needs_working_week

    if period_unit not in _PERIOD_UNITS:
        raise ValueError(f"period_unit must be one of {list(_PERIOD_UNITS)}, got {period_unit!r}")
    if last_day <= 0:  # nothing placed: no period to size, so no week is needed
        return []
    if calendar is None:
        raise ValueError(needs_working_week(f"{period_unit}ly periods"))
    if period_unit == "week":
        length = calendar.days_per_week
        return [(k, min(k + length, last_day)) for k in range(0, last_day, length)]
    if project_start is None:
        raise ValueError("monthly periods need the project start date (YYYY-MM-DD) "
                         "to place the working days in calendar months.")
    bounds: List[Tuple[int, int]] = []
    first = 0
    dates = calendar.working_dates(project_start, last_day)
    for day in range(1, last_day):
        if (dates[day].year, dates[day].month) != (dates[day - 1].year, dates[day - 1].month):
            bounds.append((first, day))
            first = day
    bounds.append((first, last_day))
    return bounds


def _period_of(day: int, bounds: List[Tuple[int, int]]) -> int:
    """Index of the period ``day`` falls in (the last one past the end)."""
    for index, (_start, end) in enumerate(bounds):
        if day < end:
            return index
    return len(bounds) - 1


def _peak_person_day(
    day_persons: Dict[int, float],
    bounds: List[Tuple[int, int]],
    period_labels: List[str],
) -> Tuple[float, str]:
    """The busiest day's headcount and the period that day falls in.

    ``day_persons`` maps a working-day offset to the number of persons on site
    that day. Both branches of :func:`resource_histogram` load that mapping —
    the synthetic one from ``Activity.resources``, the TASKRSRC one by turning
    exported man-hours into persons — and both take their peak from here, so
    ``peak_total`` means the same thing for every input shape.
    """
    if not day_persons:
        return 0.0, ""
    peak_day = max(day_persons, key=lambda d: day_persons[d])
    label = period_labels[_period_of(peak_day, bounds)]
    return round(day_persons[peak_day], 2), label


def _period_peak_persons(
    day_persons: Dict[int, float],
    bounds: List[Tuple[int, int]],
) -> List[float]:
    """Each period's busiest day: the most persons on site on any one day
    inside it. The same measure as :func:`_peak_person_day`, so the largest
    of these is ``peak_total``."""
    peaks = [0.0] * len(bounds)
    for day, persons in day_persons.items():
        index = _period_of(day, bounds)
        peaks[index] = max(peaks[index], persons)
    return [round(v, 2) for v in peaks]


def _crew_day_persons(
    es_ef: Dict[str, Tuple[int, int]],
    res_by_id: Dict[str, List[Any]],
) -> Dict[int, float]:
    """Persons on site per working-day offset: day d is covered by a span
    when es <= d < ef, and a part-day still has people on site."""
    day_persons: Dict[int, float] = {}
    for rid, (es, ef) in es_ef.items():
        persons = sum(res.count for res in res_by_id.get(rid, []))
        if persons <= 0:
            continue
        first = int(es)
        stop = int(ef) + (1 if ef > int(ef) else 0)
        for day in range(first, stop):
            day_persons[day] = day_persons.get(day, 0.0) + persons
    return day_persons


def peak_crew(results: List[CPMResult], activities: List[Activity]) -> float:
    """The busiest working day's headcount. A property of a day, so it needs
    no week or month to bucket into."""
    day_persons = _crew_day_persons(
        {r.id: (r.early_start_day, r.early_finish_day) for r in results},
        {a.id: a.resources for a in activities},
    )
    return round(max(day_persons.values()), 2) if day_persons else 0.0


def resource_histogram(
    results: List[CPMResult],
    activities: List[Activity],
    period_unit: str = "week",
    task_resources: Optional[List[Dict[str, Any]]] = None,
    calendar: Optional[WorkCalendar] = None,
    project_start: Optional[date] = None,
    hours_per_day: Optional[float] = None,
) -> ResourceHistogram:
    """Time-phased manpower. An activity contributes its crew to every period
    its early-date span overlaps (concurrent headcount, not man-days).

    The peak is a property of a DAY, not of a bucket: ``peak_total`` is the
    largest number of persons on site on any one day, and ``peak_period`` is
    the period that day falls in. A bucket total adds every crew whose span
    touches the bucket, including crews that finish before the next one
    starts, so it is not the site's headcount at any instant.

    When ``task_resources`` is provided (a list of TASKRSRC-shaped dicts from
    :func:`parse_xer_full`), prefer the real per-task assignments and skip the
    synthetic ``Activity.resources`` distribution. The TASKRSRC path is the
    *only* one that reflects what P6 actually exported; the synthetic path is
    a best-effort substitute for activities authored in code/tests without a
    resource model. Units differ by branch there: TASKRSRC period totals and
    ``by_trade_totals`` are man-hours (what P6 exports), while ``peak_total``
    is persons — the exported quantity spread over its span and divided by the
    module's ``_HOURS_PER_DAY``.

    Periods are the project's own: a week is its declared ``calendar``'s
    working days, a month the working days in one calendar month from
    ``project_start`` (:func:`period_bounds`). No week is assumed.

    On the activity path the totals are man-days (crew x working days);
    man-hours are given only from the caller's ``hours_per_day``, and with
    none ``total_manhours`` is None: no working day's length is assumed.
    """
    if task_resources:
        return histogram_from_taskrsrc(
            task_resources, period_unit=period_unit,
            results=results, activities=activities,
            calendar=calendar, project_start=project_start,
        )
    res_by_id = {a.id: a.resources for a in activities}
    es_ef = {r.id: (r.early_start_day, r.early_finish_day) for r in results}
    last_day = max((ef for (_es, ef) in es_ef.values()), default=0)
    bounds = period_bounds(period_unit, last_day, calendar, project_start)
    day_persons = _crew_day_persons(es_ef, res_by_id)
    period_peaks = _period_peak_persons(day_persons, bounds)

    periods: List[HistogramPeriod] = []
    by_trade_totals: Dict[str, float] = {}
    total_man_days = 0.0

    for p, (p_start, p_end) in enumerate(bounds):
        by_trade: Dict[str, float] = {}
        for rid, (es, ef) in es_ef.items():
            if ef <= p_start or es >= p_end:
                continue  # activity does not overlap this period
            for res in res_by_id.get(rid, []):
                by_trade[res.trade] = by_trade.get(res.trade, 0.0) + res.count
        periods.append(HistogramPeriod(
            index=p, label=f"{period_unit[0].upper()}{p + 1}",
            total=round(sum(by_trade.values()), 2), by_trade=by_trade,
            peak_persons=period_peaks[p],
        ))

    for a in activities:
        if a.id not in es_ef:
            raise ValueError(f"Activity '{a.id}' has no CPM result — "
                             "pass results from the same network")
        es, ef = es_ef[a.id]
        span = ef - es
        for res in a.resources:
            by_trade_totals[res.trade] = (
                by_trade_totals.get(res.trade, 0.0) + res.count
            )
            total_man_days += res.count * span

    peak_total, peak_period = _peak_person_day(
        day_persons, bounds, [p.label for p in periods],
    )
    return ResourceHistogram(
        period_unit=period_unit,
        periods=periods,
        peak_total=peak_total,
        peak_period=peak_period,
        by_trade_totals=by_trade_totals,
        total_man_days=round(total_man_days, 2),
        total_manhours=(round(total_man_days * float(hours_per_day), 2)
                        if hours_per_day else None),
    )


def gantt_data(results: List[CPMResult]) -> List[GanttBar]:
    """One Gantt bar per activity, sorted by early start (then early finish)."""
    bars = [
        GanttBar(
            id=r.id, name=r.name,
            start_day=r.early_start_day, end_day=r.early_finish_day,
            is_critical=r.is_critical,
        )
        for r in results
    ]
    bars.sort(key=lambda b: (b.start_day, b.end_day))
    return bars


def compress_schedule(
    data: CPMInput, reductions: Dict[str, int]
) -> Tuple[CPMOutput, int]:
    """Apply working-day duration cuts to named activities and re-run CPM.

    `reductions` maps activity id -> working days to remove (floored at 0
    duration). Returns (revised CPMOutput, days saved vs the baseline).
    Raises ValueError if an id is not in the network.

    The returned delta is non-negative for FS-only networks and is 0 when
    the reductions do not touch the critical path.
    """
    ids = {a.id for a in data.activities}
    unknown = set(reductions) - ids
    if unknown:
        raise ValueError(f"Unknown activity ids: {', '.join(sorted(unknown))}")

    baseline = run_cpm(data)
    revised_acts = []
    for a in data.activities:
        if a.id in reductions:
            new_dur = max(0, a.duration - reductions[a.id])
            revised_acts.append(a.model_copy(update={"duration": new_dur}))
        else:
            revised_acts.append(a)

    revised = run_cpm(data.model_copy(update={"activities": revised_acts}))
    delta = baseline.project_duration - revised.project_duration
    return revised, delta


# ── I/O — Reasoning Engine Plan 6 ──────────────────────────────────────────

_XER_PRED_TYPE = {
    "PR_FS": DependencyType.FS, "PR_SS": DependencyType.SS,
    "PR_FF": DependencyType.FF, "PR_SF": DependencyType.SF,
}


def xer_number(value: Any) -> Optional[float]:
    """The number an .xer cell states, None for a blank cell. P6 writes the
    decimal mark of the machine it runs on, so "8,5" is 8.5; "1,250" and
    "1,250.5" group their thousands. A cell that states anything else raises:
    it is never read as 0."""
    text = str(value if value is not None else "").strip()
    if not text:
        return None
    if re.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?", text):
        text = text.replace(",", "")
    elif re.fullmatch(r"[-+]?\d+,\d+", text):
        text = text.replace(",", ".")
    number = float(text)
    if not math.isfinite(number):
        raise ValueError(f"{text!r} is not a number")
    return number


def _xer_hours(row: Dict[str, Any], key: str, owner: Any, not_read: List[str]) -> float:
    """The hours (or quantity) in one cell of a row, 0 where the file leaves
    it blank. A cell that is no number does not abort the import: it counts 0
    and is named on ``not_read``, so no caller takes it for a stated 0."""
    try:
        return xer_number(row.get(key)) or 0.0
    except ValueError:
        not_read.append(f"{key} of {owner} reads {row.get(key)!r}, which is not a number")
        return 0.0


def _parse_xer_date(value: Any) -> Optional[date]:
    """Best-effort parse of an .xer date cell. Returns None on miss."""
    if not value:
        return None
    text = str(value).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d", "%d-%b-%y %H:%M", "%d-%b-%y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    return None


def _tokenize_xer_tables(text: str) -> Dict[str, Dict[str, list]]:
    """Tokenise an .xer text blob into ``{table: {"fields": [...], "rows": [...]}}``."""
    tables: Dict[str, Dict[str, list]] = {}
    current: str = ""
    fields: List[str] = []
    for line in text.splitlines():
        if not line:
            continue
        cells = line.split("\t")
        tag = cells[0]
        if tag == "%T":
            current = cells[1] if len(cells) > 1 else ""
            tables[current] = {"fields": [], "rows": []}
        elif tag == "%F":
            fields = cells[1:]
            if current in tables:
                tables[current]["fields"] = fields
        elif tag == "%R":
            if current in tables:
                row = dict(zip(tables[current]["fields"], cells[1:]))
                tables[current]["rows"].append(row)
        elif tag == "%E":
            break
    return tables


def parse_xer_full(text: str) -> Dict[str, Any]:
    """Parse a Primavera P6 ``.xer`` text blob into the full result bundle.

    Returns a dict with:

    * ``activities`` — ``List[Activity]`` (same shape as :func:`parse_xer`).
    * ``calendars_parsed`` — ``{clndr_id: {"name": str, "hours_per_day": float}}``
      from the CALENDAR table, with ``hours_given`` false where the file
      states none and 8 is used. Standard US/EU calendars are 8 h/day;
      10-h-shift sites export 10. Used to convert ``*_hr_cnt`` cells to
      working days *per activity* rather than via a single hardcoded constant.
    * ``task_resources`` — ``List[Dict]`` of TASKRSRC rows shaped as
      ``{task_id, rsrc_id, target_qty, remain_qty, start_date, end_date,
      hours_per_day}``.
      Time-phased loading driven by these reflects what P6 actually planned;
      see :func:`histogram_from_taskrsrc`.

    * ``network_not_known`` / ``work_not_known`` — the cells of the network
      and of the assignments that are no number, each named. They count 0
      here, so a caller says so or does not work the network from them.

    A lag is counted on the predecessor's calendar, as P6 schedules it unless
    told otherwise.
    """
    tables = _tokenize_xer_tables(text)
    network: List[str] = []  # durations, lags, working days
    work: List[str] = []     # quantities of the assignments

    # --- CALENDAR: clndr_id -> {name, hours_per_day} --------------------
    calendars: Dict[str, Dict[str, Any]] = {}
    for r in tables.get("CALENDAR", {}).get("rows", []):
        cid = r.get("clndr_id")
        if not cid:
            continue
        hpd = _xer_hours(r, "day_hr_cnt", f"calendar {r.get('clndr_name') or cid}", network)
        calendars[cid] = {
            "name": r.get("clndr_name") or "",
            "hours_per_day": hpd if hpd > 0 else float(_HOURS_PER_DAY),
            "hours_given": hpd > 0,
        }

    task_rows = tables.get("TASK", {}).get("rows", [])
    pred_rows = tables.get("TASKPRED", {}).get("rows", [])
    taskrsrc_rows = tables.get("TASKRSRC", {}).get("rows", [])

    # --- RSRC: resource dictionary (rsrc_id -> type/name/unit) -----------
    # Needed to distinguish labor from material/cost/equipment resources: a
    # TASKRSRC target_qty is man-hours ONLY for an RT_Labor resource; for
    # RT_Mat/RT_Equip it is a material/cost/equipment quantity in its own unit.
    # Callers building a *labor* histogram must filter on this.
    resources: Dict[str, Dict[str, Any]] = {}
    for r in tables.get("RSRC", {}).get("rows", []):
        rid = r.get("rsrc_id")
        if not rid:
            continue
        resources[rid] = {
            "type": r.get("rsrc_type") or "",
            "short_name": r.get("rsrc_short_name") or r.get("rsrc_name") or rid,
            "name": r.get("rsrc_name") or "",
            "unit_id": r.get("unit_id") or "",
        }

    # --- helper: hours-per-day for a given activity ---------------------
    fallback_logged = {"flag": False}

    def _hpd_for(clndr_id: Optional[str]) -> float:
        if clndr_id and clndr_id in calendars:
            return calendars[clndr_id]["hours_per_day"]
        if not fallback_logged["flag"]:
            _logger.warning(
                "parse_xer_full: missing/unknown calendar id; falling back to "
                "%s h/day for affected activities", _HOURS_PER_DAY,
            )
            fallback_logged["flag"] = True
        return float(_HOURS_PER_DAY)

    if not task_rows:
        return {
            "activities": [],
            "calendars_parsed": calendars,
            "task_resources": [],
            "resources": resources,
            "network_not_known": network,
            "work_not_known": work,
        }

    # task_id -> task_code (human-readable id used as Activity.id)
    code_by_tid = {r.get("task_id"): r.get("task_code") or r.get("task_id")
                   for r in task_rows}
    clndr_by_tid = {r.get("task_id"): r.get("clndr_id") for r in task_rows}

    preds_by_tid: Dict[str, List[Dependency]] = {}
    for r in pred_rows:
        tid = r.get("task_id")
        pred_tid = r.get("pred_task_id")
        pred_code = code_by_tid.get(pred_tid)
        if not tid or not pred_code:
            continue
        ptype = _XER_PRED_TYPE.get(r.get("pred_type", "PR_FS"),
                                   DependencyType.FS)
        lag_days = round(_xer_hours(r, "lag_hr_cnt", f"the link from {pred_code} to {code_by_tid.get(tid) or tid}", network) / _hpd_for(clndr_by_tid.get(pred_tid)))
        preds_by_tid.setdefault(tid, []).append(Dependency(
            predecessor_id=pred_code, type=ptype, lag=int(lag_days),
        ))

    activities: List[Activity] = []
    for r in task_rows:
        tid = r.get("task_id")
        hpd = _hpd_for(clndr_by_tid.get(tid))
        dur_days = round(_xer_hours(r, "target_drtn_hr_cnt", f"activity {code_by_tid.get(tid) or tid}", network) / hpd)
        activities.append(Activity(
            id=code_by_tid.get(tid) or tid,
            name=r.get("task_name") or "",
            duration=max(0, int(dur_days)),
            predecessors=preds_by_tid.get(tid, []),
        ))

    # --- TASKRSRC: per-task resource assignments ------------------------
    task_resources: List[Dict[str, Any]] = []
    for r in taskrsrc_rows:
        tid = r.get("task_id")
        if not tid:
            continue
        task_resources.append({
            # Expose the human task_code as well so callers can join against
            # CPM output (which keys by Activity.id == task_code).
            "task_id": tid,
            "task_code": code_by_tid.get(tid),
            "rsrc_id": r.get("rsrc_id") or "",
            "target_qty": _xer_hours(r, "target_qty", f"a resource of activity {code_by_tid.get(tid) or tid}", work),
            "remain_qty": _xer_hours(r, "remain_qty", f"a resource of activity {code_by_tid.get(tid) or tid}", work),
            "start_date": _parse_xer_date(
                r.get("target_start_date") or r.get("act_start_date")
            ),
            "end_date": _parse_xer_date(
                r.get("target_end_date") or r.get("act_end_date")
            ),
            "hours_per_day": _hpd_for(clndr_by_tid.get(tid)),
        })

    return {
        "activities": activities,
        "calendars_parsed": calendars,
        "task_resources": task_resources,
        "resources": resources,
        "network_not_known": network,
        "work_not_known": work,
    }


def parse_xer(text: str) -> List[Activity]:
    """Parse Primavera P6 ``.xer`` text into Activity objects.

    Backwards-compatible thin wrapper around :func:`parse_xer_full`; existing
    callers that only need activities keep working. Durations are converted
    using the per-activity CALENDAR ``day_hr_cnt`` when available, falling
    back to 8 h/day.
    """
    return parse_xer_full(text)["activities"]


def histogram_from_taskrsrc(
    task_resources: List[Dict[str, Any]],
    period_unit: str = "week",
    results: Optional[List[CPMResult]] = None,
    activities: Optional[List[Activity]] = None,
    calendar: Optional[WorkCalendar] = None,
    project_start: Optional[date] = None,
) -> ResourceHistogram:
    """Time-phase real P6 ``TASKRSRC`` rows into a :class:`ResourceHistogram`.

    Each row contributes ``target_qty`` man-hours spread uniformly across its
    activity's early dates in ``results`` (``early_start_day`` to
    ``early_finish_day``), bucketed into periods. The assignment's own
    ``start_date`` and ``end_date`` are not used, and a row whose activity has
    no CPM result is not placed. ``peak_total`` is the
    busiest day's headcount on the same day-level rule the synthetic branch
    uses, so the peak is in persons even though the period totals are in
    man-hours. ``rsrc_id`` doubles as the trade label since TASKRSRC
    does not name a discipline directly.
    """
    es_ef = {r.id: (r.early_start_day, r.early_finish_day)
             for r in (results or [])}
    # Cross-walk task_code (Activity.id) <-> task_id so TASKRSRC rows keyed
    # on the numeric task_id can be matched against CPM results keyed on the
    # code.
    code_by_tid: Dict[str, str] = {}
    for tr in task_resources:
        if tr.get("task_id") and tr.get("task_code"):
            code_by_tid[tr["task_id"]] = tr["task_code"]

    # Determine the calendar window (in working days) so we can build periods.
    span_max = 0
    for tr in task_resources:
        code = tr.get("task_code") or code_by_tid.get(tr.get("task_id"))
        if code and code in es_ef:
            span_max = max(span_max, es_ef[code][1])
    if span_max == 0 and es_ef:
        span_max = max(ef for (_es, ef) in es_ef.values())
    bounds = period_bounds(period_unit, span_max, calendar, project_start)
    n_periods = len(bounds)

    periods: List[HistogramPeriod] = []
    by_trade_totals: Dict[str, float] = {}
    total_manhours = 0.0

    # Build per-period buckets in working-day offsets.
    period_loading: List[Dict[str, float]] = [
        {} for _ in range(n_periods)
    ]
    day_persons: Dict[int, float] = {}
    for tr in task_resources:
        code = tr.get("task_code") or code_by_tid.get(tr.get("task_id"))
        qty = float(tr.get("target_qty") or 0.0)
        if qty <= 0:
            continue
        if code in es_ef:
            es, ef = es_ef[code]
        else:
            # No CPM cross-reference — skip (can't place on the timeline).
            continue
        span = max(1, ef - es)
        per_day = qty / span
        rsrc = tr.get("rsrc_id") or "unassigned"
        by_trade_totals[rsrc] = by_trade_totals.get(rsrc, 0.0) + qty
        total_manhours += qty
        for p, (p_start, p_end) in enumerate(bounds):
            overlap = max(0, min(ef, p_end) - max(es, p_start))
            if overlap <= 0:
                continue
            period_loading[p][rsrc] = (
                period_loading[p].get(rsrc, 0.0) + per_day * overlap
            )
        # Man-hours -> persons on site: the same quantity over the same span,
        # divided by the working day the quantity's hours are counted in: the
        # activity's own calendar day.
        persons_per_day = per_day / float(tr.get("hours_per_day") or _HOURS_PER_DAY)
        first = int(es)
        stop = int(ef) + (1 if ef > int(ef) else 0)
        for day in range(first, stop):
            day_persons[day] = day_persons.get(day, 0.0) + persons_per_day

    period_peaks = _period_peak_persons(day_persons, bounds)
    for p in range(n_periods):
        by_trade = period_loading[p]
        periods.append(HistogramPeriod(
            index=p, label=f"{period_unit[0].upper()}{p + 1}",
            total=round(sum(by_trade.values()), 2),
            by_trade={k: round(v, 2) for k, v in by_trade.items()},
            peak_persons=period_peaks[p],
        ))

    peak_total, peak_period = _peak_person_day(
        day_persons, bounds, [p.label for p in periods],
    )
    return ResourceHistogram(
        period_unit=period_unit,
        periods=periods,
        peak_total=peak_total,
        peak_period=peak_period,
        by_trade_totals={k: round(v, 2) for k, v in by_trade_totals.items()},
        total_manhours=round(total_manhours, 2),
    )


def _coerce_date(value: Any) -> Optional[date]:
    """Best-effort coerce of str/date/datetime to ``date``."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    parsed = _parse_xer_date(text)
    if parsed is not None:
        return parsed
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            continue
    return None


def activity_overlaps_window(
    start: Optional[date],
    finish: Optional[date],
    window_start: date,
    window_end: date,
) -> bool:
    """True when ``[start, finish]`` overlaps ``[window_start, window_end]``.

    Inclusive calendar-day overlap (same idea as histogram period bucketing).
    Activities with only a start (open finish) or only a finish still match
    when that single date lands in the window. Missing both dates → False.
    """
    if start is None and finish is None:
        return False
    # Open-ended activity: treat a lone date as a one-day span.
    a0 = start if start is not None else finish
    a1 = finish if finish is not None else start
    assert a0 is not None and a1 is not None
    if a1 < a0:
        a0, a1 = a1, a0
    return not (a1 < window_start or a0 > window_end)


def _clock_today() -> date:
    """The real clock. Tests freeze this; look-ahead must not call date.today directly."""
    return date.today()


def select_look_ahead(
    activities: List[Dict[str, Any]],
    *,
    as_of: Optional[date] = None,
    window_days: int = 21,
) -> Dict[str, Any]:
    """Filter schedule activities that overlap a look-ahead calendar window.

    Pure date math — no I/O. Each activity dict may carry ``start``/``finish``
    (or ``early_start``/``early_finish`` / ``es``/``ef``), ``remaining_duration``
    / ``remaining_duration_days``, ``total_float`` / ``total_float_days``,
    ``name``, ``id``/``code``, ``wbs``/``wbs_id``.

    Returns ``{as_of, window_days, window_end, activities, count}``. Empty
    input yields an empty activities list (callers decide whether that is an
    error — the container refuses empty schedules).
    """
    if window_days < 1:
        raise ValueError("window_days must be >= 1")
    as_of_d = as_of or _clock_today()
    # Inclusive end: a 21-day window from day D covers D .. D+20.
    window_end = as_of_d + timedelta(days=window_days - 1)

    selected: List[Dict[str, Any]] = []
    for raw in activities or []:
        if not isinstance(raw, dict):
            continue
        start = _coerce_date(
            raw.get("start") or raw.get("early_start") or raw.get("es")
            or raw.get("target_start")
        )
        finish = _coerce_date(
            raw.get("finish") or raw.get("early_finish") or raw.get("ef")
            or raw.get("target_finish")
        )
        if not activity_overlaps_window(start, finish, as_of_d, window_end):
            continue
        tf_raw = raw.get("total_float")
        if tf_raw is None:
            tf_raw = raw.get("total_float_days")
        try:
            total_float = float(tf_raw) if tf_raw is not None else None
        except (TypeError, ValueError):
            total_float = None
        rem_raw = raw.get("remaining_duration")
        if rem_raw is None:
            rem_raw = raw.get("remaining_duration_days")
        try:
            remaining = float(rem_raw) if rem_raw is not None else None
        except (TypeError, ValueError):
            remaining = None
        is_critical = raw.get("is_critical")
        if is_critical is None:
            is_critical = raw.get("critical")
        if is_critical is None and total_float is not None:
            is_critical = total_float <= 0
        selected.append({
            "id": raw.get("id") or raw.get("code") or "",
            "code": raw.get("code") or raw.get("id") or "",
            "name": raw.get("name") or "",
            "wbs": raw.get("wbs") or raw.get("wbs_id") or "",
            "start": start.isoformat() if start else None,
            "finish": finish.isoformat() if finish else None,
            "remaining_duration_days": remaining,
            "total_float_days": total_float,
            # None: neither a mark nor a float was given, so it is not known.
            "is_critical": bool(is_critical) if is_critical is not None else None,
            "percent_complete": raw.get("percent_complete"),
            "status": raw.get("status") or "",
        })

    selected.sort(key=lambda a: (
        a.get("start") or "9999",
        a.get("finish") or "9999",
        a.get("id") or "",
    ))
    return {
        "as_of": as_of_d.isoformat(),
        "window_days": window_days,
        "window_end": window_end.isoformat(),
        "activities": selected,
        "count": len(selected),
    }


def write_schedule_excel(
    output: CPMOutput,
    path: str,
    histogram: "Optional[ResourceHistogram]" = None,
    calendar: "Optional[WorkCalendar]" = None,
) -> str:
    """Write a CPMOutput to a formatted .xlsx and return the path.

    This is the one genuinely I/O function in the library. Produces a
    'Schedule' sheet (activity table + a Gantt grid) and, when `histogram` is
    given, a 'Manpower' sheet.

    DISPLAY NOTE: CPMResult finish offsets project one working day beyond the
    activity's actual last day (see Plan 1 header). This function is
    user-facing, so finish DATES shown here subtract one working day of the
    project's declared week (``calendar``): the day before on the calendar
    can be a rest day or a holiday. Without the week no finish date is
    shown, and the sheet says why. The *_day integer columns keep the raw
    offsets.
    """
    from openpyxl import Workbook
    from app.lib.excel_templates import (
        header_row, paint_gantt_row, write_histogram_block,
    )
    from app.lib.xlsx_cell_text import as_text

    wb = Workbook()
    ws = wb.active
    ws.title = "Schedule"

    total_days = max((r.early_finish_day for r in output.results), default=0)
    gantt_first_col = 9  # day grid starts after the 8 table columns
    header_row(ws, 1, [
        "ID", "Name", "Duration",
        "Early Start", "Early Finish", "Total Float", "Critical",
        "",  # spacer before the day grid
    ] + [f"D{d}" for d in range(total_days)])

    def _finish_date(r):
        # r.early_finish projects EF+1; show the real last working day. An
        # activity that ends at offset 0 has no worked day before it.
        if r.early_finish is None or calendar is None:
            return ""
        if r.early_finish_day <= 0:
            return str(r.early_finish)
        return str(calendar.working_day_before(r.early_finish))

    for i, r in enumerate(output.results, start=2):
        # An activity's id and name are written as words (as_text): one
        # that starts with "=" is not a formula.
        as_text(ws.cell(row=i, column=1), r.id)
        as_text(ws.cell(row=i, column=2), r.name)
        as_text(ws.cell(row=i, column=3), r.duration)
        ws.cell(row=i, column=4,
                value=str(r.early_start) if r.early_start else "")
        ws.cell(row=i, column=5, value=_finish_date(r))
        ws.cell(row=i, column=6, value=r.total_float)
        ws.cell(row=i, column=7, value="YES" if r.is_critical else "")
        paint_gantt_row(
            ws, row=i, first_col=gantt_first_col,
            start_day=r.early_start_day, end_day=r.early_finish_day,
            total_days=total_days, is_critical=r.is_critical,
        )

    if calendar is None and any(r.early_finish is not None for r in output.results):
        from app.core.project_calendar import needs_working_week
        ws.cell(row=len(output.results) + 3, column=1,
                value=needs_working_week("Early Finish dates"))

    if histogram is not None:
        hs = wb.create_sheet("Manpower")
        write_histogram_block(
            hs, start_row=1,
            periods=[{"label": p.label, "total": p.total}
                     for p in histogram.periods],
        )

    wb.save(path)
    return path
