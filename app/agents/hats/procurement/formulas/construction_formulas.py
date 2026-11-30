"""Formulas from app.lib.construction_formulas owned by the procurement hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula
from app.agents.hats.procurement.formulas.construction_knowledge import _score_number
import json
import math
from typing import Any, Dict, List, Optional, Tuple


@formula(
    owner='procurement',
    display_name='Number of cranes needed',
    description='Number of cranes needed for a lifting demand and crane cycle capacity.',
    inputs={
        'total_lift_demand_tons': Param('t', 0, 1e8, label='total lift demand'),
        'crane_capacity_tons': Param('t', 0, 10000, label='crane capacity'),
        'utilization_pct': Param('%', 0, 100, label='crane utilisation'),
        'shifts_per_day': Param('count', 1, 24, label='shifts per day'),
        'hours_per_shift': Param('h', 1, 24, label='hours per shift'),
        'cycle_time_minutes': Param('min', 1, 600, label='lift cycle time'),
        'working_days': Param('days', 1, 31, label='working days per month'),
        'dry_hire_rate_per_month': Param('currency/month', 0, 1e9, label='dry hire rate per crane per month'),
        'currency': Param('-', label='currency of the rate'),
    },
    outputs={'total_lift_demand_tons': '-', 'crane_capacity_tons': '-', 'utilization_pct': '%', 'shifts_per_day': '-', 'hours_per_shift': '-', 'cycle_time_minutes': '-', 'lifts_per_hour_per_crane': '-', 'daily_tonnage_per_crane': '-', 'cranes_required': '-', 'monthly_rate': 'currency/month', 'total_monthly_cost': 'currency/month', 'currency': '-'},
)
def crane_planning(
    total_lift_demand_tons: float,
    crane_capacity_tons: float,
    utilization_pct: float = 65.0,
    shifts_per_day: int = 2,
    hours_per_shift: float = 9.5,
    cycle_time_minutes: float = 20.0,
    working_days: int = 26,
    dry_hire_rate_per_month: Any = None,
    currency: str = "",
) -> Dict[str, Any]:
    """
    Determine number of cranes needed to service construction lifting demand.

    Formula:
        lifts_per_hour = 60 / cycle_time
        daily_capacity_per_crane = capacity x (util/100) x lifts_per_hour x hours x shifts
        num_cranes = ceil(total_demand / (daily_capacity x working_days))

    Cost: only from the caller's ``dry_hire_rate_per_month`` (the project's
    rate). No rate table is built in; without a rate the crane count is
    returned and the cost lines are omitted with a note.

    Args:
        total_lift_demand_tons: Total tonnage to be lifted over the period
        crane_capacity_tons: Single crane rated capacity (MT)
        utilization_pct: Effective utilization (default 65%)
        shifts_per_day: Number of shifts (default 2)
        hours_per_shift: Hours per shift (default 9.5)
        cycle_time_minutes: Average cycle time per lift (default 20 min)
        working_days: Working days per month (default 26)

    Returns:
        Dict with crane count, monthly cost, and capacity analysis
    """
    if total_lift_demand_tons < 0:
        raise ValueError("total_lift_demand_tons must be >= 0")
    if crane_capacity_tons <= 0 or cycle_time_minutes <= 0 or working_days <= 0:
        raise ValueError("crane_capacity_tons, cycle_time_minutes and working_days must be > 0")
    if hours_per_shift <= 0 or shifts_per_day <= 0:
        raise ValueError("hours_per_shift and shifts_per_day must be > 0")
    lifts_per_hour = 60.0 / cycle_time_minutes
    effective_capacity_per_lift = crane_capacity_tons * (utilization_pct / 100.0)
    daily_lifts_per_crane = lifts_per_hour * hours_per_shift * shifts_per_day
    daily_tonnage_per_crane = effective_capacity_per_lift * daily_lifts_per_crane

    total_working_days = working_days  # Assume 1 month period; scale for longer
    total_capacity_per_crane = daily_tonnage_per_crane * total_working_days

    num_cranes = math.ceil(total_lift_demand_tons / total_capacity_per_crane) if total_capacity_per_crane > 0 else 0

    monthly_rate = None if dry_hire_rate_per_month in (None, "") else float(dry_hire_rate_per_month)
    total_monthly_cost = None if monthly_rate is None else num_cranes * monthly_rate
    cur = f" {currency}" if currency else ""
    notes = [
        f"Each {crane_capacity_tons}T crane handles {daily_tonnage_per_crane:.1f} tons/day",
        f"At {utilization_pct}% utilization, {lifts_per_hour:.1f} lifts/hr, {cycle_time_minutes}min cycle",
    ]
    if monthly_rate is None:
        notes.append(f"Require {num_cranes} crane(s); cost needs the project's dry hire rate per month")
    else:
        notes.append(f"Require {num_cranes} crane(s) @ {monthly_rate:,.0f}{cur}/month each")
        notes.append(f"Total crane cost: {total_monthly_cost:,.0f}{cur}/month")

    return {
        "total_lift_demand_tons": total_lift_demand_tons,
        "crane_capacity_tons": crane_capacity_tons,
        "utilization_pct": utilization_pct,
        "shifts_per_day": shifts_per_day,
        "hours_per_shift": hours_per_shift,
        "cycle_time_minutes": cycle_time_minutes,
        "lifts_per_hour_per_crane": round(lifts_per_hour, 1),
        "daily_tonnage_per_crane": round(daily_tonnage_per_crane, 1),
        "cranes_required": num_cranes,
        "monthly_rate": monthly_rate,
        "total_monthly_cost": total_monthly_cost,
        "currency": currency,
        "notes": notes,
    }


def _weight_or_score(value: object) -> Optional[float]:
    """A weight or a score as a finite float, or None when it is not one
    (read by the hat's own score reader; nan and inf are not numbers here)."""
    number = _score_number(value)
    return number if number is not None and math.isfinite(number) else None


def _shown(value: float) -> str:
    """A figure as used: up to 12 significant figures, no trailing zeros."""
    return f"{value + 0.0:,.12g}"


#: What a set of weights may add up to: 100 as percentages, 1 as fractions.
#: Any other total is refused with the total found; no weight is rescaled.
_WEIGHT_TOTALS = (100.0, 1.0)

#: The one shape the kernel takes, named in every refusal of a shape it
#: cannot read, so each retry hears the same thing.
_SHAPE = (
    'Give the weights as one table of criterion to weight '
    '({"<criterion>": <weight>, ...}) adding to 100, and the bidders as a '
    "list with each bidder's name and a score under each weighted criterion "
    '([{"name": "<bidder>", "<criterion>": <score>, ...}, ...]).'
)


def _decoded(value: Any) -> Any:
    """A JSON object or array sent as text, decoded; anything else as sent."""
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _weight_number(raw: Any) -> Optional[float]:
    """A weight as a number; a weight written as a percent ("60%") is that
    number of percent."""
    number = _weight_or_score(raw)
    if number is None and isinstance(raw, str) and raw.strip().endswith("%"):
        number = _weight_or_score(raw.strip()[:-1])
    return number


def _is_label(value: Any) -> bool:
    """A non-empty piece of text that is not written as a number (a figure
    such as "nan%" or "1,000" that is not a usable weight is still a figure)."""
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        float(value.strip().rstrip("%").replace(",", ""))
    except ValueError:
        return True
    return False


def _criterion_and_weight(entry: Any) -> Optional[Tuple[str, Any]]:
    """One weight given as a pair -- [criterion, weight], or an object of one
    label and one figure -- as (criterion, weight); None when it is not one."""
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        values = list(entry)
    elif isinstance(entry, dict) and len(entry) == 2:
        values = list(entry.values())
    else:
        return None
    labels = [v for v in values if _is_label(v)]
    figures = [v for v in values if not _is_label(v)]
    if len(labels) != 1 or len(figures) != 1:
        return None
    return labels[0].strip(), figures[0]


def _weight_table(weights: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    """The weights as criterion -> weight as given, from a table or a list of
    criterion/weight pairs, or one such pair alone (a list of one pair can
    reach here unwrapped). None and a reason when a criterion is given more
    than once; None and no reason when they cannot be read as any of these.
    An object is read as a table first: as one pair only when it is not a
    table of figures."""
    weights = _decoded(weights)
    if isinstance(weights, dict) and weights and all(
        not _is_label(v) for v in weights.values()
    ):
        return dict(weights), ""
    pair = _criterion_and_weight(weights)
    if pair is not None:
        return {pair[0]: pair[1]}, ""
    if isinstance(weights, dict):
        return (dict(weights), "") if weights else (None, "")
    if isinstance(weights, list) and weights:
        pairs = [_criterion_and_weight(entry) for entry in weights]
        if all(pair is not None for pair in pairs):
            criteria = [criterion for criterion, _ in pairs]
            twice = sorted({c for c in criteria if criteria.count(c) > 1})
            if twice:
                return None, (
                    "No totals are computed: " + ", ".join(twice) + " is given "
                    "more than one weight. Give each criterion one weight."
                )
            return {criterion: raw for criterion, raw in pairs}, ""
    return None, ""


def _what_was_given(value: Any) -> str:
    """The shape of an input in words, for a refusal."""
    if isinstance(value, (list, tuple)):
        return f"a list of {len(value)} entries"
    if isinstance(value, dict):
        return f"an object with {len(value)} fields"
    if isinstance(value, str):
        return "text"
    return f"a {type(value).__name__}"


def _read_weights(weights: Any) -> Tuple[Optional[Dict[str, float]], str]:
    """The supplied weights by criterion, or None and the reason in words."""
    table, twice = _weight_table(weights)
    if twice:
        return None, twice
    if table is None:
        if weights is None or weights == "" or weights == {} or weights == []:
            return None, (
                "No totals are computed without the weights: give a weight for "
                "each criterion. No weights are assumed. " + _SHAPE
            )
        return None, (
            "No totals are computed: the weights could not be read as "
            f"criterion and weight ({_what_was_given(_decoded(weights))} was "
            "given). No weights are assumed. " + _SHAPE
        )
    read: Dict[str, float] = {}
    bad = []
    for criterion, raw in table.items():
        number = _weight_number(raw)
        if number is None or number < 0:
            bad.append(f"{criterion} ({raw})")
            continue
        read[str(criterion)] = number
    if bad:
        return None, (
            "Each weight must be a number of 0 or more; not "
            + ", ".join(bad) + "."
        )
    total = sum(read.values())
    if not math.isfinite(total):
        return None, "The weights add up to more than can be stated as a number."
    if total <= 0:
        return None, "The weights add up to 0, so no weighted total exists."
    if not any(math.isclose(total, want, rel_tol=1e-9) for want in _WEIGHT_TOTALS):
        fractions = all(w <= _WEIGHT_TOTALS[1] for w in read.values())
        want = _WEIGHT_TOTALS[1] if fractions else _WEIGHT_TOTALS[0]
        return None, (
            f"The weights add to {_shown(total)}, not {_shown(want)} ("
            + " + ".join(f"{c} {_shown(w)}" for c, w in read.items())
            + "). No totals are computed and no weight is rescaled: give "
            f"weights that add to {_shown(_WEIGHT_TOTALS[0])}, or to "
            f"{_shown(_WEIGHT_TOTALS[1])} as fractions."
        )
    return read, ""


def _bidder_list(bidders: Any) -> Optional[List[Any]]:
    """The bidders as a list: a list as given, or an object of bidder name ->
    that bidder's scores; None when they are neither."""
    bidders = _decoded(bidders)
    if isinstance(bidders, list):
        return bidders
    if isinstance(bidders, dict) and bidders and all(
        isinstance(v, dict) for v in bidders.values()
    ):
        return [{"name": str(k), **v} for k, v in bidders.items()]
    return None


def _bidder_row(bidder: Dict[str, Any], criteria: Any, position: int) -> Tuple[str, Dict[str, Any]]:
    """A bidder's name and fields, with scores grouped one level down (under
    any key of the bidder's own) brought up beside the name. The name is the
    ``name`` field, else the bidder's one text field that is not a weighted
    criterion, else its place in the list."""
    row: Dict[str, Any] = {}
    for key, value in bidder.items():
        if isinstance(value, dict):
            for inner, score in value.items():
                row.setdefault(inner, score)
        else:
            row[key] = value
    name = str(row.get("name") or "").strip()
    if not name:
        labels = [v.strip() for k, v in row.items() if k not in criteria and _is_label(v)]
        name = labels[0] if len(labels) == 1 else ""
    return (name or f"bidder {position}"), row


@formula(
    owner='procurement',
    display_name='Weighted totals of bid scores',
    description=(
        "Weighted total of each bidder's criterion scores: the sum of weight "
        'times score, divided by the sum of the weights. The weights and every '
        'score are supplied; none is assumed and a missing score is not '
        'counted as 0.'
    ),
    inputs={
        'bidders': Param(label='bidders with a score for each criterion'),
        'weights': Param(label='criterion weights'),
    },
    outputs={'totals': '-', 'weights_applied': '-', 'weight_sum': '-'},
)
def bid_weighted_totals(
    bidders: List[Dict],
    weights: Dict,
) -> Dict[str, Any]:
    """Weighted total = sum(weight x score) / sum(weights), per bidder.

    ``bidders``: one dict per bidder, with ``name`` and a score under each
    weighted criterion's name. ``weights``: criterion -> weight, as the user
    or the tender gives them (fractions or percentages alike: dividing by
    their sum states the total on the scores' own scale).

    The weights are read as a table of criterion -> weight or as a list of
    criterion/weight pairs, a weight as a number or a percent ("60%"); the
    bidders as a list, or as bidder name -> scores, with scores beside the
    name or grouped one level down. A bidder keeps its own name.

    Refused in words, with no total: no weights, a weight that is not a
    number of 0 or more, weights adding up to 0, weights adding to neither
    100 nor 1 (the total found is named; nothing is rescaled), no bidders,
    and any bidder without a number for a weighted criterion (every such gap
    is named). A shape that cannot be read is refused with the one shape
    taken.
    Equal totals share a rank. Nothing is recommended.
    """
    read, reason = _read_weights(weights)
    if read is None:
        return {"error": reason}
    listed = _bidder_list(bidders)
    if listed is None:
        return {"error": (
            "The bidders must be a list, one set of scores per bidder "
            f"({_what_was_given(_decoded(bidders))} was given). " + _SHAPE
        )}
    if not listed:
        return {"error": "No bidders were given, so there is nothing to total."}
    gaps = []
    rows = []
    unread = False
    for position, bidder in enumerate(listed, start=1):
        if not isinstance(bidder, dict):
            gaps.append(f"bidder {position} is not a set of scores")
            unread = True
            continue
        name, fields = _bidder_row(bidder, read, position)
        scores = {}
        for criterion in read:
            raw = fields.get(criterion)
            score = _weight_or_score(raw)
            if score is None and (raw is None or str(raw).strip() == ""):
                gaps.append(f"{name} has no score for {criterion}")
            elif score is None:
                gaps.append(f"{name}'s score for {criterion} is not a number ({raw})")
            else:
                scores[criterion] = score
        unread = unread or not scores
        rows.append((name, scores))
    if gaps:
        return {
            "error": (
                "No totals are computed: " + "; ".join(gaps) + ". A missing "
                "score is not counted as 0; give it, or take the criterion "
                "out of the weights for every bidder."
                + (" " + _SHAPE if unread else "")
            ),
        }
    weight_sum = sum(read.values())
    totals = []
    for name, scores in rows:
        total = sum(read[c] * scores[c] for c in read) / weight_sum
        if not math.isfinite(total):
            return {
                "error": (
                    f"The weighted total for {name} is too large to state as "
                    "a number; check its scores and the weights."
                ),
            }
        terms = " + ".join(f"{_shown(read[c])} x {_shown(scores[c])}" for c in read)
        totals.append({
            "name": name,
            "weighted_total": round(total, 2),
            "working": f"({terms}) / {_shown(weight_sum)} = {_shown(round(total, 2))}",
        })
    for row in totals:
        row["rank"] = 1 + sum(
            1 for other in totals if other["weighted_total"] > row["weighted_total"]
        )
    return {
        "totals": totals,
        "weights_applied": read,
        "weight_sum": weight_sum,
        "note": (
            "Totals of the supplied scores and weights; equal totals share a "
            "rank. This is not an award recommendation."
        ),
    }
