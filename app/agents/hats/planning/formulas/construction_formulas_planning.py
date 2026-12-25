"""Formulas from app.lib.construction_formulas_planning owned by the planning hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula, written_in_full
import logging
import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple


logger = logging.getLogger(__name__)

@formula(
    owner='planning',
    display_name='Total float and criticality',
    description='Total float of an activity from its early and late dates, and whether it is critical.',
    inputs={
        'early_start': Param('count', 0, 100000, label='early start'),
        'early_finish': Param('count', 0, 100000, label='early finish'),
        'late_start': Param('count', 0, 100000, label='late start'),
        'late_finish': Param('count', 0, 100000, label='late finish'),
    },
    outputs={'total_float': '-', 'is_critical': '-', 'consistency_check_lf_minus_ef': '-'},
)
def critical_path_float(
    early_start: float,
    early_finish: float,
    late_start: float,
    late_finish: float,
) -> dict:
    """Total float TF = LS - ES = LF - EF; the activity is on the critical path
    when TF <= 0. (Free float needs the successor's ES; not computed here.)

    NEGATIVE float is critical too -- MORE critical, not less:     a real 2013 P6
    baseline surfaced an activity at TF = -8.6 days (behind its constraint
    dates) that the old `TF == 0` test reported as NOT critical. On a live
    schedule, negative-float activities are exactly the ones driving the
    forecast delay; a planner asking "is this critical?" must never be told
    no about one of them.

    The start float (LS - ES) and the finish float (LF - EF) are the same
    float of one activity, so dates where they disagree are refused by name
    with both floats shown: no float is picked from them (owner's standing
    policy, 12 Dec 2026, P6 and P10)."""
    if float(early_finish) < float(early_start) or float(late_finish) < float(late_start):
        return {"error": "finish dates must be >= the matching start dates."}
    es, ef = float(early_start), float(early_finish)
    ls, lf = float(late_start), float(late_finish)
    tf = ls - es
    tf_check = lf - ef
    if abs(tf - tf_check) > 1e-9 * max(1.0, abs(ls), abs(lf)):
        return {"error": (
            f"the dates are inconsistent: the start float LS - ES = {written_in_full(ls)} - "
            f"{written_in_full(es)} = {written_in_full(round(tf, 10))} but the finish float "
            f"LF - EF = {written_in_full(lf)} - {written_in_full(ef)} = "
            f"{written_in_full(round(tf_check, 10))}. One activity has one total float, so "
            f"the early duration (EF - ES) and the late duration (LF - LS) must be equal; "
            f"check the four dates.")}
    on_critical = tf < 1e-9
    behind = tf < -1e-9
    return {
        "total_float": round(tf, 3),
        "is_critical": on_critical,
        "consistency_check_lf_minus_ef": round(tf_check, 3),
        "standard": "CPM (PMBOK / planning)",
        "note": (f"TF = LS - ES = {ls} - {es} = {tf:.1f} (= LF - EF = {lf} - {ef} "
                 f"= {tf_check:.1f}); "
                 + ("NEGATIVE float - critical and behind schedule."
                    if behind else
                    ("critical" if on_critical else "has float") + ".")),
    }


def _network_links(raw: Any) -> List[Dict[str, Any]]:
    """One activity's predecessors as ``{"predecessor_id", "type", "lag"}``.

    A predecessor is given as an id (``"A"``), a comma-separated string of
    ids (``"A, B"``) or a mapping with ``id`` and, optionally, ``type``
    (FS/SS/FF/SF) and ``lag`` in working days, or a list or tuple of any of
    those (a sequence is read item by item, never as its printed text). A
    mapping that names no activity gives a link with an empty id, which the
    network refuses by the activity it stands on.
    Nothing is assumed beyond what the CPM convention itself defines: a link
    with no type is FS and a link with no lag has none. A mapping's id is
    kept exactly as written, and so is an id given on its own as text (alone
    or as one item of a list); only an id read out of a comma-separated
    string loses the spaces around it, because there they belong to the
    separator. Which activity each link joins is settled afterwards against
    the network's own ids (``_join_links_to_ids``)."""
    if raw is None or raw == "":
        return []
    items = list(raw) if isinstance(raw, (list, tuple)) else [raw]
    links: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            pid = item.get("id") if item.get("id") not in (None, "") else item.get("predecessor_id")
            links.append({"predecessor_id": "" if pid is None else str(pid),
                          "type": str(item.get("type") or "FS").strip().upper(),
                          "lag": item.get("lag") or 0})
        else:
            pieces = str(item).split(",")
            if len(pieces) > 1:
                pieces = [p.strip() for p in pieces]
            links += [{"predecessor_id": p, "type": "FS", "lag": 0}
                      for p in pieces if p.strip()]
    return links


def _join_links_to_ids(rows: List[Dict[str, Any]]) -> None:
    """Point every link at the activity it names in this same network.

    A link joins the one activity whose id is the same text once the spaces
    around both are dropped (an id pasted with a stray space and a
    predecessor typed without it, or the other way round). When no activity,
    or more than one, matches that way (ids such as "A" and "A " are two
    activities) the link keeps its text exactly: it joins the activity of
    that exact id, or the kernel refuses it as an unknown predecessor."""
    by_trimmed: Dict[str, List[str]] = {}
    for aid in {row["id"] for row in rows}:
        by_trimmed.setdefault(aid.strip(), []).append(aid)
    for row in rows:
        for link in row["predecessors"]:
            same = by_trimmed.get(link["predecessor_id"].strip(), [])
            if len(same) == 1:
                link["predecessor_id"] = same[0]


def _refused_inputs(exc: Any, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Which of the calculator's own inputs the network schedule refused.

    Only the input is named (the first part of each refusal's location); the
    envelope then asks for it again by its declared label, as it does for any
    other input it cannot use. Nothing of the schedule's own refusal text
    reaches the answer. A refusal inside the activities adds which activity
    it was (its id as the caller wrote it) and the part refused. Every part
    of an activity is read and checked here before the schedule sees it
    except a link's ``type`` and ``lag``, which pass on under the caller's
    own key, so the part named is always a word the caller wrote."""
    from app.lib.source_labels import parameter_label

    fields: List[str] = []
    parts: List[str] = []
    for err in exc.errors():
        loc = err["loc"]
        field = str(loc[0])
        if field not in fields:
            fields.append(field)
        if field != "activities":
            continue
        # (activities, row, predecessors, link, part): the row's own id and
        # the part of the link refused.
        part = f"activity {settings['activities'][loc[1]]['id']} ({loc[-1]})"
        if part not in parts:
            parts.append(part)
    labels = [parameter_label("cpm_network", f) for f in fields]
    more = len(parts) - 1
    error = (f"The {' and '.join(labels)} given could not be read"
             + (f": {parts[0]}" + (f" and {more:,} more" if more else "") if parts else "")
             + ".")
    return {"error": error, "needs_input": fields, "required": fields,
            "error_type": "ValueError"}


@formula(
    owner='planning',
    display_name='Critical path of an activity network',
    description=('Forward and backward pass over an activity network: early and '
                 'late dates, total float and free float of every activity, the '
                 'project duration and the critical path.'),
    inputs={
        'activities': Param(label='activities with durations and predecessors'),
        'project_start': Param(label='project start date'),
        'calendar': Param(label='working calendar (working weekdays and holidays)'),
        # The band is a positive span (a band of none is not stated at all),
        # so the declared range is more than 0: the envelope refuses 0 with
        # the range question exactly where the schedule itself does.
        'near_critical_band_days': Param('working days', 0, 100000, above_lo=True,
                                         label='near-critical float band'),
    },
    outputs={'project_duration': 'working days', 'critical_path': '-',
             'activities': '-', 'working': '-'},
    main_output='project_duration',
)
def cpm_network(activities: List[Dict], project_start: Optional[str] = None,
                calendar: Optional[Dict] = None,
                near_critical_band_days: Optional[float] = None) -> dict:
    """CPM over the network the user supplied. Each activity is a mapping
    with ``id``, ``duration`` (whole working days) and ``predecessors``.
    An id is kept exactly as given, so every row of the result joins back to
    the caller's activity by the id it sent; an id that is blank is refused.

    Total float TF = LS - ES; free float FF = the slack to the earliest
    successor date (an activity with no successor has FF = TF, because its
    late finish is the project finish). Durations are taken as given: no
    crashing is applied. Calendar dates are given only when the caller
    states a ``project_start`` (an ISO date), on the caller's ``calendar``
    (``work_weekdays`` Monday=0, ``holidays``), which is then required: no
    working week is assumed; near-critical activities are named only inside a band the caller
    chose. A finish date is the working day AFTER the last one worked;
    ``last_worked_day`` and ``project_last_worked_day`` are the days the work
    ends on. A refusal names its kind in ``error_type`` (a loop in the network
    is ``CircularDependencyError``) so a caller never reads the prose."""
    import json

    from pydantic import ValidationError

    from app.lib.pm_computations import CircularDependencyError, compute_cpm
    from app.schemas.cpm import CPMInput

    if isinstance(activities, str):
        try:
            activities = json.loads(activities)
        except ValueError:
            return {"error": "activities must be a list of {id, duration, predecessors}."}
    if not isinstance(activities, list) or not activities:
        return {"error": "the network needs at least one activity with an id and a duration."}

    rows = []
    for i, act in enumerate(activities, start=1):
        if not isinstance(act, dict):
            return {"error": f"activity {i} is not a mapping of id, duration and predecessors."}
        aid = str(act.get("id") or "")
        if not aid.strip():
            return {"error": f"activity {i} has no id."}
        dur = act.get("duration")
        try:
            dur_f = float(dur)
        except (TypeError, ValueError):
            return {"error": f"activity {aid} has no duration (whole working days)."}
        if dur_f < 0 or dur_f != int(dur_f):
            return {"error": f"activity {aid} duration {dur} is not a whole number of "
                             f"working days >= 0."}
        links = _network_links(act.get("predecessors"))
        if any(not link["predecessor_id"].strip() for link in links):
            return {"error": f"activity {aid} has a predecessor with no id: say which activity it follows."}
        rows.append({"id": aid, "name": str(act.get("name") or ""),
                     "duration": int(dur_f), "predecessors": links})
    _join_links_to_ids(rows)

    settings: Dict[str, Any] = {"activities": rows}
    if project_start not in (None, ""):
        work_days = calendar.get("work_weekdays") if isinstance(calendar, dict) else None
        if work_days in (None, "", []):
            import datetime as _dt
            try:
                _dt.date.fromisoformat(str(project_start).strip())
                bad_start = []
            except ValueError:
                bad_start = ["project_start"]
            start_note = (f" The project start {project_start!r} is not a date: give it as YYYY-MM-DD."
                          if bad_start else "")
            return {"error": ("calendar dates need the project's working week: give calendar "
                              "work_weekdays (Monday=0, so a Sunday to Thursday week is 6, 0, 1, 2, 3); "
                              "no working week is assumed." + start_note),
                    "needs_input": bad_start + ["calendar"]}
        settings["project_start"] = project_start
    if calendar not in (None, "", {}):
        settings["calendar"] = calendar
    if near_critical_band_days not in (None, ""):
        settings["near_critical_band_days"] = near_critical_band_days
    try:
        network = CPMInput(**settings)
    except ValidationError as exc:
        return _refused_inputs(exc, settings)
    try:
        out = compute_cpm(network)
    except CircularDependencyError as exc:
        return {"error": f"the network has a loop: {exc}.",
                "error_type": "CircularDependencyError"}
    except ValueError as exc:
        return {"error": f"the network cannot be scheduled: {exc}.",
                "error_type": "ValueError"}

    table, working = [], []
    for r in out.results:
        row = {
            "id": r.id, "name": r.name, "duration": r.duration,
            "early_start": r.early_start_day, "early_finish": r.early_finish_day,
            "late_start": r.late_start_day, "late_finish": r.late_finish_day,
            "total_float": r.total_float, "free_float": r.free_float,
            "is_critical": r.is_critical,
        }
        row.update({f"{key}_date": getattr(r, key).isoformat()
                    for key in ("early_start", "early_finish", "late_start", "late_finish")
                    if getattr(r, key) is not None})
        if r.last_worked_day is not None:
            row["last_worked_day"] = r.last_worked_day.isoformat()
        table.append(row)
        working.append(
            f"{r.id}: EF = ES + d = {r.early_start_day} + {r.duration} = "
            f"{r.early_finish_day}; LS = LF - d = {r.late_finish_day} - {r.duration} = "
            f"{r.late_start_day}; TF = LS - ES = {r.late_start_day} - "
            f"{r.early_start_day} = {r.total_float}; FF = {r.free_float}"
            + (" (critical)" if r.is_critical else ""))
    dated = ({"project_finish": out.project_finish.isoformat(),
              "project_last_worked_day": out.project_last_worked_day.isoformat()}
             if out.project_finish is not None else {})
    banded = ({"near_critical": out.near_critical,
               "near_critical_band_days": out.near_critical_band_days}
              if out.near_critical is not None else {})
    return {
        "project_duration": out.project_duration,
        "critical_path": out.critical_path,
        "critical_percentage": out.critical_percentage,
        **dated,
        **banded,
        "activities": table,
        "working": working,
        "standard": "CPM forward and backward pass",
        "note": (f"Project duration = max EF = {out.project_duration} working days; "
                 "offsets are working days from the start of the first activity."
                 + (f" The last day worked is {out.project_last_worked_day.isoformat()}; project_finish "
                    "and every finish date are the working day after the last one worked."
                    if dated else "")),
    }


@formula(
    owner='planning',
    display_name='Progress and remaining quantity',
    description='Planned and actual percent complete, remaining quantity and progress variance.',
    inputs={
        'total_qty': Param('count', 0, 1e12, label='total quantity'),
        'planned_qty': Param('count', 0, 1e12, label='planned quantity'),
        'actual_qty': Param('count', 0, 1e12, label='actual quantity'),
    },
    outputs={'planned_percent': '%', 'actual_percent': '%', 'planned_qty': '-', 'actual_qty': '-', 'remaining_qty': '-', 'progress_variance_percent': '%'},
)
def progress_quantity(
    total_qty: float,
    planned_qty: Optional[float] = None,
    actual_qty: Optional[float] = None,
) -> dict:
    """Progress & quantity sheet: Planned %, Actual %, Remaining Qty, Progress Variance.

    Requires ``total_qty`` > 0. Planned and/or actual quantities are optional —
    only the outputs whose inputs are present are returned. Never invents a qty.
    """
    total = float(total_qty)
    if total <= 0:
        return {
            "error": "progress_quantity requires total_qty > 0 — refuse empty total.",
            "required": ["total_qty"],
            "optional": ["planned_qty", "actual_qty"],
        }
    out: Dict[str, Any] = {
        "total_qty": total,
        "units": "same as input quantities",
        "formulas_used": [],
        "standard": "PE formula sheet (Progress & Quantity)",
    }
    if planned_qty is not None:
        pq = float(planned_qty)
        planned_pct = (pq / total) * 100.0
        out["planned_qty"] = pq
        out["planned_percent"] = round(planned_pct, 3)
        out["formulas_used"].append("Planned % = Planned Qty / Total Qty × 100")
    if actual_qty is not None:
        aq = float(actual_qty)
        actual_pct = (aq / total) * 100.0
        remaining = total - aq
        out["actual_qty"] = aq
        out["actual_percent"] = round(actual_pct, 3)
        out["remaining_qty"] = round(remaining, 6)
        out["formulas_used"].append("Actual % = Actual Qty / Total Qty × 100")
        out["formulas_used"].append("Remaining Qty = Total Qty − Actual Qty")
    if planned_qty is not None and actual_qty is not None:
        out["progress_variance_percent"] = round(
            out["actual_percent"] - out["planned_percent"], 3
        )
        out["formulas_used"].append("Progress Variance = Actual % − Planned %")
    if planned_qty is None and actual_qty is None:
        return {
            "error": (
                "progress_quantity needs planned_qty and/or actual_qty in "
                "addition to total_qty — no invented quantities."
            ),
            "required": ["total_qty", "planned_qty|actual_qty"],
        }
    out["note"] = "; ".join(out["formulas_used"])
    return out

def _crew_cost_from_aliases(
    crew_cost_per_day: Optional[float],
    day_rate: Optional[float],
    gang_cost_per_day: Optional[float],
) -> Optional[float]:
    for raw in (crew_cost_per_day, day_rate, gang_cost_per_day):
        if raw is None or raw == "":
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None

# A rate quoted against one of these is output per day, not per man-hour.
_PER_DAY_RATE = ("gang-day", "gang day", "crew-day", "crew day", "per day", "/day")


def _unit_is_per_hour(rate_unit: Optional[str]) -> bool:
    unit = str(rate_unit or "").lower()
    return "hour" in unit or "/h" in unit


def _unit_is_per_day(rate_unit: Optional[str]) -> bool:
    """True when the quoted unit is a day rate, not an hour rate."""
    unit = str(rate_unit or "").lower()
    if not unit or _unit_is_per_hour(unit):
        return False
    if any(token in unit for token in _PER_DAY_RATE):
        return True
    from app.agents.base.formulas.construction_formulas_planning import normalise_rate, parse_unit

    below = parse_unit(normalise_rate(unit).split("/")[-1]) if "/" in normalise_rate(unit) else None
    return below is not None and (below.dimension, below.scale, below.needs) in (
        ("time", 24.0, ()), ("working time", 1.0, ("hours_per_day",)))


# A person named as the thing a rate is per ("m2 per worker per day").
_PERSON_WORD = re.compile(r"^(?:man|men|person|people|worker|workers|labourer|labourers|laborer|laborers|operative|operatives)$")


def _labour_rate_effort(rate_unit: Optional[str]) -> Optional[Tuple[str, Tuple[str, ...], float]]:
    """What a rate is per, read from its own words by the unit table: the
    effort unit as written, the figures it needs to become man-hours (none for
    a man-hour), and its scale. None when the words name no man effort: a crew,
    a clock time or nothing."""
    from app.agents.base.formulas.construction_formulas_planning import normalise_rate, parse_unit, unit_key

    below = [part.strip() for part in normalise_rate(rate_unit).split("/")[1:]]
    if len(below) == 2 and _PERSON_WORD.match(below[0].lower()):
        below = [f"man-{below[1]}"]
    if len(below) == 1:
        named = re.sub(r"^(?:person|worker|labou?r|labou?rer|operative)[\s-]*", "man-", below[0].lower())
        unit = parse_unit(named)
        if unit is not None and unit.dimension == "labour effort" and not unit_key(named).startswith("crew"):
            return below[0], unit.needs, unit.scale
    return None


def _rate_period_not_read(rate_unit: Optional[str]) -> str:
    """The period a rate is written per when this calculator has no reading
    for it (a week, a month, a crew-week); empty otherwise."""
    from app.agents.base.formulas.construction_formulas_planning import normalise_rate, parse_unit

    below = [part.strip() for part in normalise_rate(rate_unit).split("/")[1:]]
    unit = parse_unit(below[-1]) if below else None
    if unit is None or _unit_is_per_hour(rate_unit) or _unit_is_per_day(rate_unit) or _labour_rate_effort(rate_unit):
        return ""
    return below[-1] if unit.dimension in ("time", "calendar period", "working time", "labour effort") else ""


# The number, then the unit words written on the same value. The words stay
# whole: a leading area token is not a reason to drop "per gang-day".
_RATE_VALUE = re.compile(r"^([+-]?\d[\d,]*(?:\.\d+)?)(?:\s+(.*))?$")


def _quoted_rate(raw: Any) -> Tuple[Optional[float], str]:
    """A rate's number and the unit words written beside it.

    A bare number has no unit. The unit is whatever was written, not the
    longest prefix a converter happens to know.
    """
    if isinstance(raw, bool) or raw is None or raw == "":
        return None, ""
    if isinstance(raw, (int, float)):
        return float(raw), ""
    match = _RATE_VALUE.match(str(raw).strip())
    if match is None:
        return None, ""
    return float(match.group(1).replace(",", "")), (match.group(2) or "").strip()


def _daily_production_from_rate_alias(
    *,
    productivity_rate: Optional[float],
    rate_unit: Optional[str],
    crew_cost: Optional[float],
) -> Optional[float]:
    """``productivity_rate`` plus a day unit (or a crew day-rate).

    ``productivity`` on this calculator is qty / man-hour. A rate quoted
    per day is ``daily_production``, not that field.
    """
    if productivity_rate is None or productivity_rate == "":
        return None
    try:
        rate = float(productivity_rate)
    except (TypeError, ValueError):
        logger.debug("productivity_rate is not numeric: %r", productivity_rate)
        return None
    if rate <= 0:
        return None
    unit = str(rate_unit or "").lower()
    if _unit_is_per_day(unit) or crew_cost is not None or not unit:
        # No unit + crew cost (or a bare rate next to a day-cost) is a
        # day rate. A unit that names hours stays on the man-hour path.
        if "hour" in unit or "/h" in unit:
            return None
        return rate
    return None


def _must_be_positive(field: str, value: float, required: list) -> dict:
    """A zero or negative input is refused in the input's own words and asked
    for again -- never normalised (a negative rate is not read as positive)."""
    from app.lib import formula_registry

    spec = formula_registry.get("productivity_manpower_duration")
    params = formula_registry.parameters(spec) if spec is not None else {}
    label = (params[field].label if field in params and params[field].label else field.replace("_", " "))
    return {
        "error": f"The {label} must be greater than zero; {written_in_full(value)} was given, so it cannot be used.",
        "needs_input": [field],
        "required": required,
    }

@formula(
    owner='planning',
    display_name='Quantity, productivity, manpower and duration',
    description='Links quantity, productivity, manpower and duration: any one from the others.',
    inputs={
        'quantity_executed': Param('count', 0, 1e12, label='quantity executed'),
        'man_hours': Param('man-hour', 0, 1e8, label='man-hours'),
        'quantity': Param('count', 0, 1e12, label='work quantity'),
        'productivity': Param(label='labour productivity'),
        'manpower': Param('count', 0, 1e6, label='crew size'),
        'working_hours': Param('h', 0, 1e8, label='working hours'),
        'remaining_manhours': Param('man-hour', 0, 1e10, label='remaining man-hours'),
        'available_hours': Param('h', 0, 1e8, label='available hours'),
        'daily_production': Param('-', 0, 1e9, label='daily production'),
        'remaining_qty': Param('count', 0, 1e12, label='remaining quantity'),
        'remaining_days': Param('days', 0, 36500, label='remaining duration'),
        'productivity_rate': Param(label='production rate'),
        'rate_unit': Param(label='rate unit'),
        'crew_cost_per_day': Param('currency/day', 0, 1e9, label='crew cost per day'),
        'day_rate': Param('currency/day', 0, 1e9, label='day rate'),
        'gang_cost_per_day': Param('currency/day', 0, 1e9, label='gang cost per day'),
    },
    outputs={
        'productivity': '1/man-hour',
        'required_manpower': '-',
        'manhours_required': 'man-hour',
        'mandays_required': 'man-day',
        'daily_required_production': '-',
        'duration': 'days',
        'total_cost': 'currency',
    },
)
def productivity_manpower_duration(
    *,
    quantity_executed: Optional[float] = None,
    man_hours: Optional[float] = None,
    quantity: Optional[float] = None,
    productivity: str = None,
    manpower: Optional[float] = None,
    working_hours: Optional[float] = None,
    remaining_manhours: Optional[float] = None,
    available_hours: Optional[float] = None,
    daily_production: Optional[float] = None,
    remaining_qty: Optional[float] = None,
    remaining_days: Optional[float] = None,
    productivity_rate: str = None,
    rate_unit: Optional[str] = None,
    crew_cost_per_day: Optional[float] = None,
    day_rate: Optional[float] = None,
    gang_cost_per_day: Optional[float] = None,
) -> dict:
    """Qty → productivity → manpower → duration (PE formula sheet).

    Computes every output whose required inputs are present. Refuses when
    nothing can be computed — never invents a productivity rate.

    ``productivity`` and ``productivity_rate`` stay text. A unit written on
    the value ("m2 per gang-day", "per hour") has to reach this function
    whole; a numeric declaration would keep only the leading number.

    ``productivity_rate`` (m2 per gang-day) pairs with ``quantity`` as
    daily production, and ``crew_cost_per_day`` prices the resulting
    duration. These aliases must reach the function, or a call that uses
    them is refused for missing paired inputs.
    """
    # The unit written on the rate decides the output field. A per-day rate
    # is duration in days; an hour rate is man-hours. A bare productivity
    # number stays man-hours, and a bare production rate stays a day rate.
    prod_value, prod_unit = _quoted_rate(productivity)
    rate_value, rate_written = _quoted_rate(productivity_rate)
    if prod_unit and not rate_unit:
        rate_unit = prod_unit
    if rate_written and not rate_unit:
        rate_unit = rate_written
    # A rate per man-day gives man-days. It is neither a rate per man-hour nor
    # what a crew makes in a day, so it takes no other path below.
    unread = _rate_period_not_read(rate_unit)
    if unread:
        return {"error": (f"The rate is written per {unread}, and this calculation reads a rate per man-hour, "
                          "per man-day, or per day for the whole crew. Give the rate in one of those.")}
    effort = _labour_rate_effort(rate_unit)
    manday_rate = None
    if effort is not None and effort[1]:
        manday_rate = prod_value if prod_value is not None else rate_value
        if manday_rate is not None and manday_rate <= 0:
            field = "productivity" if prod_value is not None else "productivity_rate"
            return _must_be_positive(field, manday_rate, ["quantity", field])
    if manday_rate is not None:
        if effort[1] != ("hours_per_day",):
            return {"error": (f"The rate is written per {effort[0]}, and this calculation reads a rate per "
                              "man-hour, per man-day, or per day for the whole crew. Give the rate in one of those.")}
        prod_value = rate_value = productivity = productivity_rate = None
        prod_unit = rate_written = ""
        rate_unit = None
    if prod_value is not None and _unit_is_per_day(prod_unit):
        if daily_production is None:
            daily_production = prod_value
        productivity = None
    else:
        productivity = prod_value
    if rate_value is not None and _unit_is_per_hour(rate_written):
        if productivity is None:
            productivity = rate_value
        productivity_rate = None
    else:
        productivity_rate = rate_value
    crew_cost = _crew_cost_from_aliases(
        crew_cost_per_day, day_rate, gang_cost_per_day,
    )
    # A zero or negative rate given under its alias is refused in its own
    # words like every other input here -- never dropped as "not given",
    # which turned -120 into a generic "needs paired inputs" (LANE2).
    if productivity_rate not in (None, ""):
        try:
            alias_rate = float(productivity_rate)
        except (TypeError, ValueError):
            alias_rate = None
        if alias_rate is not None and alias_rate <= 0:
            return _must_be_positive("productivity_rate", alias_rate, ["quantity", "productivity_rate"])
    if daily_production is None:
        aliased_daily = _daily_production_from_rate_alias(
            productivity_rate=productivity_rate,
            rate_unit=rate_unit,
            crew_cost=crew_cost,
        )
        if aliased_daily is not None:
            daily_production = aliased_daily
    if productivity is None and productivity_rate is not None and daily_production is None:
        try:
            prod_alias = float(productivity_rate)
        except (TypeError, ValueError):
            prod_alias = None
        if prod_alias is not None and prod_alias > 0:
            productivity = prod_alias
    # A per-day unit describes the rate next to it. That figure is duration
    # in days, including when the same number was also passed as productivity.
    if productivity is not None and _unit_is_per_day(rate_unit):
        quoted = productivity_rate if productivity_rate not in (None, "") else productivity
        try:
            same_rate = float(productivity) == float(quoted)
        except (TypeError, ValueError):
            same_rate = False
        if same_rate:
            if daily_production is None:
                daily_production = float(productivity)
            productivity = None

    results: Dict[str, Any] = {
        "formulas_used": [],
        "standard": "PE formula sheet (Productivity / Manpower / Duration)",
    }
    computed = False

    # Productivity = Quantity Executed / Man-hours
    if quantity_executed is not None and man_hours is not None:
        mh = float(man_hours)
        if mh <= 0:
            return _must_be_positive("man_hours", mh, ["quantity_executed", "man_hours"])
        prod = float(quantity_executed) / mh
        results["productivity"] = round(prod, 6)
        results["formulas_used"].append(
            "Productivity = Quantity Executed / Man-hours"
        )
        computed = True
        if productivity is None:
            productivity = prod

    # Manhours Required = Quantity / Productivity
    if quantity is not None and productivity is not None:
        prod = float(productivity)
        if prod <= 0:
            return _must_be_positive("productivity", prod, ["quantity", "productivity"])
        mh_req = float(quantity) / prod
        results["manhours_required"] = round(mh_req, 4)
        results["formulas_used"].append(
            "Manhours Required = Quantity / Productivity"
        )
        computed = True
        if remaining_manhours is None:
            remaining_manhours = mh_req

    # Man-days Required = Quantity / Rate per Man-day
    if quantity is not None and manday_rate is not None:
        results["mandays_required"] = round(float(quantity) / manday_rate, 4)
        results["formulas_used"].append("Man-days Required = Quantity / Rate per Man-day")
        computed = True

    # Manhours = Manpower × Working Hours
    if manpower is not None and working_hours is not None:
        mh = float(manpower) * float(working_hours)
        results["manhours"] = round(mh, 4)
        results["formulas_used"].append(
            "Manhours = Manpower × Working Hours"
        )
        computed = True

    # Required Manpower = Remaining Manhours / Available Hours
    if remaining_manhours is not None and available_hours is not None:
        avail = float(available_hours)
        if avail <= 0:
            return _must_be_positive("available_hours", avail, ["remaining_manhours", "available_hours"])
        req_mp = float(remaining_manhours) / avail
        results["required_manpower"] = round(req_mp, 4)
        results["formulas_used"].append(
            "Required Manpower = Remaining Manhours / Available Hours"
        )
        computed = True

    # Duration = Quantity / Daily Production
    if quantity is not None and daily_production is not None:
        daily = float(daily_production)
        if daily <= 0:
            return _must_be_positive("daily_production", daily, ["quantity", "daily_production"])
        dur = float(quantity) / daily
        results["duration"] = round(dur, 4)
        results["formulas_used"].append(
            "Duration = Quantity / Daily Production"
        )
        computed = True
        if crew_cost is not None:
            cost = dur * crew_cost
            results["total_cost"] = round(cost, 2)
            results["crew_cost_per_day"] = round(crew_cost, 2)
            results["formulas_used"].append(
                "Cost = Duration × Crew Cost per Day"
            )

    # Daily Required Production = Remaining Qty / Remaining Days
    if remaining_qty is not None and remaining_days is not None:
        days = float(remaining_days)
        if days <= 0:
            return _must_be_positive("remaining_days", days, ["remaining_qty", "remaining_days"])
        daily_req = float(remaining_qty) / days
        results["daily_required_production"] = round(daily_req, 6)
        results["formulas_used"].append(
            "Daily Required Production = Remaining Qty / Remaining Days"
        )
        computed = True

    if not computed:
        return {
            "error": (
                "productivity_manpower_duration needs paired inputs (no invented "
                "rates): quantity_executed (qty) + man_hours (h); "
                "quantity (qty) + productivity (qty/h); "
                "quantity (qty) + daily_production (qty/day); "
                "quantity (qty) + productivity_rate (qty/gang-day) + "
                "crew_cost_per_day (currency/day); "
                "manpower (persons) + working_hours (h); "
                "remaining_manhours (h) + available_hours (h); "
                "or remaining_qty (qty) + remaining_days (days)."
            ),
            "required_pairs": [
                ["quantity_executed", "man_hours"],
                ["quantity", "productivity"],
                ["manpower", "working_hours"],
                ["remaining_manhours", "available_hours"],
                ["quantity", "daily_production"],
                ["remaining_qty", "remaining_days"],
                ["quantity", "productivity_rate", "crew_cost_per_day"],
            ],
        }

    note_parts = list(results["formulas_used"])
    if results.get("duration") is not None and quantity is not None and daily_production is not None:
        note_parts.append(
            f"{float(quantity):g} / {float(daily_production):g} = "
            f"{results['duration']:g} days"
        )
    if results.get("mandays_required") is not None:
        note_parts.append(f"{written_in_full(quantity)} / {written_in_full(manday_rate)} = "
                          f"{written_in_full(results['mandays_required'])} man-days")
    if results.get("total_cost") is not None and results.get("duration") is not None:
        note_parts.append(
            f"{results['duration']:g} × {results['crew_cost_per_day']:g} = "
            f"{results['total_cost']:g}"
        )
    results["note"] = "; ".join(note_parts)
    return results


#: The percentiles a schedule or cost risk answer states.
_RISK_PERCENTILES = (50, 80, 90)


def _nearest_rank(ordered: List[float], percent: float) -> float:
    """The nearest-rank percentile of an ascending sample: the smallest
    value with at least ``percent`` per cent of the sample at or below it."""
    return ordered[math.ceil(percent / 100.0 * len(ordered)) - 1]


def _monte_carlo_total(
    low: List[float],
    most_likely: List[float],
    high: List[float],
    iterations: int = 10000,
    seed: int = 1,
) -> dict:
    """P50/P80/P90 of a sum of triangular items, reproducible from its seed.

    The ranges are the user's: nothing is widened, narrowed or defaulted.
    The trial count and the seed have defaults, and both are stated in the
    working, so the same inputs always give the same answer and anyone can
    re-run it. Percentiles are nearest-rank on the sorted trial totals.
    """
    items = [list(v) if isinstance(v, (list, tuple)) else [v]
             for v in (low, most_likely, high)]
    lows, modes, highs = ([float(x) for x in seq] for seq in items)
    if not (len(lows) == len(modes) == len(highs)):
        return {"error": (f"low, most_likely and high must list the same items: "
                          f"got {len(lows)}, {len(modes)} and {len(highs)}.")}
    if not lows:
        return {"error": "At least one item with low, most_likely and high is required."}
    bad = [i + 1 for i, (a, c, b) in enumerate(zip(lows, modes, highs))
           if not a <= c <= b]
    if bad:
        return {"error": ("Each item needs low <= most_likely <= high; it does not "
                          f"hold for item(s) {', '.join(map(str, bad))}.")}
    trials = int(iterations)
    rng = random.Random(int(seed))
    totals = sorted(
        sum(rng.triangular(a, b, c) for a, c, b in zip(lows, modes, highs))
        for _ in range(trials))
    likely = sum(modes)
    within = sum(1 for t in totals if t <= likely) / trials
    out: Dict[str, Any] = {
        f"p{p}": round(_nearest_rank(totals, p), 4) for p in _RISK_PERCENTILES}
    out.update({
        "mean": round(sum(totals) / trials, 4),
        "min_trial": round(totals[0], 4),
        "max_trial": round(totals[-1], 4),
        "most_likely_total": round(likely, 4),
        "probability_within_most_likely_percent": round(within * 100.0, 2),
        "iterations": trials,
        "seed": int(seed),
    })
    out["working"] = [
        (f"{len(lows)} item(s), each drawn from a triangular distribution "
         f"(low, most likely, high) as supplied; {trials:,} trials, seed {int(seed)}."),
        (f"Range of the total: {sum(lows):,.4f} to {sum(highs):,.4f}; "
         f"sum of the most likely values {likely:,.4f}."),
        ("P50 / P80 / P90 (nearest rank of the sorted trial totals) = "
         + " / ".join(f"{out[f'p{p}']:,.4f}" for p in _RISK_PERCENTILES)),
        (f"{out['probability_within_most_likely_percent']:.2f}% of trials finish "
         f"at or within the sum of the most likely values."),
    ]
    return out


def _three_point_inputs(unit: str, what: str) -> Dict[str, Param]:
    """The inputs of a three-point Monte Carlo whose items are ``what``,
    declared in ``unit`` so a figure written in another unit of the same
    kind is converted and one of another kind is refused."""
    return {
        'low': Param(unit, 0, 1e13, label=f'low (optimistic) {what} of each item'),
        'most_likely': Param(unit, 0, 1e13, label=f'most likely {what} of each item'),
        'high': Param(unit, 0, 1e13, label=f'high (pessimistic) {what} of each item'),
        'iterations': Param('count', 100, 200000, label='number of trials'),
        'seed': Param('count', 0, 2**31 - 1, label='random seed'),
    }


@formula(
    owner='planning',
    display_name='Monte Carlo P50 / P80 / P90 (duration)',
    description=('Seeded Monte Carlo of a total duration made of items with a '
                 'user-supplied three-point range each (low, most likely, high; '
                 'triangular): the P50, P80 and P90 totals, the mean, and the chance '
                 'of finishing within the most likely total.'),
    inputs=_three_point_inputs('days', 'duration'),
    outputs={'p50': 'days', 'p80': 'days', 'p90': 'days', 'mean': 'days', 'working': '-'},
)
def monte_carlo_percentiles(
    low: List[float],
    most_likely: List[float],
    high: List[float],
    iterations: int = 10000,
    seed: int = 1,
) -> dict:
    """Duration risk: P50/P80/P90 of a sum of triangular durations."""
    return _monte_carlo_total(low, most_likely, high, iterations, seed)


@formula(
    owner='planning',
    display_name='Monte Carlo P50 / P80 / P90 (cost)',
    description=('Seeded Monte Carlo of a total cost made of items with a '
                 'user-supplied three-point range each (low, most likely, high; '
                 'triangular): the P50, P80 and P90 totals, the mean, and the chance '
                 'of coming in within the most likely total.'),
    inputs=_three_point_inputs('currency', 'cost'),
    outputs={'p50': 'currency', 'p80': 'currency', 'p90': 'currency',
             'mean': 'currency', 'working': '-'},
)
def monte_carlo_cost_percentiles(
    low: List[float],
    most_likely: List[float],
    high: List[float],
    iterations: int = 10000,
    seed: int = 1,
) -> dict:
    """Cost risk: P50/P80/P90 of a sum of triangular costs."""
    return _monte_carlo_total(low, most_likely, high, iterations, seed)
