"""Formulas from app.lib.construction_formulas owned by the procurement hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula
from app.agents.hats.procurement.formulas.construction_knowledge import _score_number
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


# The one shape the kernel reads, in the words of its declared input labels;
# every refusal of a shape it cannot read ends with this same sentence.
_SHAPE = (
    " The calculator takes the criterion weights as one object of criterion "
    "name to weight, and the bidders with a score for each criterion as a list "
    "of objects, each with its name and a score under each criterion's name."
)


def _read_weights(weights: Any) -> Tuple[Optional[Dict[str, float]], str]:
    """The supplied weights by criterion, or None and the reason in words."""
    if not isinstance(weights, dict) or not weights:
        return None, (
            "No totals are computed without the weights: give a weight for "
            "each criterion. No weights are assumed." + _SHAPE
        )
    read: Dict[str, float] = {}
    bad = []
    for criterion, raw in weights.items():
        number = _weight_or_score(raw)
        if number is None or number < 0:
            bad.append(f"{criterion} ({raw})")
            continue
        read[str(criterion)] = number
    if bad:
        return None, (
            "Each weight must be a number of 0 or more; not "
            + ", ".join(bad) + "."
        )
    if not math.isfinite(sum(read.values())):
        return None, "The weights add up to more than can be stated as a number."
    if sum(read.values()) <= 0:
        return None, "The weights add up to 0, so no weighted total exists."
    total = sum(read.values())
    if not (math.isclose(total, 100, rel_tol=1e-9) or math.isclose(total, 1, rel_tol=1e-9)):
        given = ", ".join(f"{criterion} {raw}" for criterion, raw in weights.items())
        return None, (
            f"The weights add to {_shown(total)}, not 100 (or 1 as fractions): "
            f"{given}. No totals are computed and no weight is rescaled: give "
            "weights that add to 100, or to 1 as fractions."
        )
    return read, ""


def _bidder_name(bidder: Dict, criteria: Dict[str, float], position: int) -> str:
    """The bidder's name as given: its ``name``, else its one text field that
    is not a weighted criterion, else its place in the list."""
    if str(bidder.get("name") or "").strip():
        return str(bidder["name"]).strip()
    texts = [
        value.strip() for key, value in bidder.items()
        if key not in criteria and isinstance(value, str) and value.strip()
        and _weight_or_score(value) is None
    ]
    return texts[0] if len(texts) == 1 else f"bidder {position}"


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

    Refused in words, with no total: no weights, a weight that is not a
    number of 0 or more, weights not adding to 100 (or to 1 as fractions;
    the sum and each weight as given are named, nothing is rescaled), no
    bidders, and any bidder
    without a number for a weighted criterion (every such gap is named).
    Equal totals share a rank. Nothing is recommended.
    """
    read, reason = _read_weights(weights)
    if read is None:
        return {"error": reason}
    if not isinstance(bidders, list):
        return {"error": "The bidders must be a list, one set of scores per bidder." + _SHAPE}
    if not bidders:
        return {"error": "No bidders were given, so there is nothing to total."}
    gaps = []
    rows = []
    for position, bidder in enumerate(bidders, start=1):
        if not isinstance(bidder, dict):
            gaps.append(f"bidder {position} is not a set of scores")
            continue
        name = _bidder_name(bidder, read, position)
        scores = {}
        for criterion in read:
            raw = bidder.get(criterion)
            score = _weight_or_score(raw)
            if score is None and (raw is None or str(raw).strip() == ""):
                gaps.append(f"{name} has no score for {criterion}")
            elif score is None:
                gaps.append(f"{name}'s score for {criterion} is not a number ({raw})")
            else:
                scores[criterion] = score
        rows.append((name, scores))
    if gaps:
        return {
            "error": (
                "No totals are computed: " + "; ".join(gaps) + ". A missing "
                "score is not counted as 0; give it, or take the criterion "
                "out of the weights for every bidder."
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
