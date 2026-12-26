"""Formulas from app.lib.construction_formulas owned by the procurement hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula, written_in_full, percent_from_fraction
from app.lib.written_number import point_use
from app.agents.hats.procurement.formulas.construction_knowledge import (
    _fraction_scores_refusal,
    _repeated_names_refusal,
    _score_number,
)
import math
from typing import Any, Dict, List, Optional, Tuple


@formula(
    owner='procurement',
    display_name='Number of cranes needed',
    description='Number of cranes needed to lift one month\'s tonnage at the crane\'s cycle capacity.',
    inputs={
        'total_lift_demand_tons': Param('t', 0, 1e8, label='tonnage to lift in one month'),
        'crane_capacity_tons': Param('t', 0, 10000, above_lo=True, label='crane capacity'),
        'utilization_pct': Param('%', 0, 100, above_lo=True, label='crane utilisation, percent'),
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
    utilization_pct: float,
    shifts_per_day: int,
    hours_per_shift: float,
    cycle_time_minutes: float,
    working_days: int,
    dry_hire_rate_per_month: Optional[float] = None,
    currency: str = "",
) -> Dict[str, Any]:
    """
    Number of cranes needed to lift one month's tonnage.

    Formula:
        lifts_per_hour = 60 / cycle_time
        daily_capacity_per_crane = capacity x (util/100) x lifts_per_hour x hours x shifts
        num_cranes = ceil(monthly demand / (daily_capacity x working days in the month))

    The demand is the tonnage to be lifted in ONE month: a total for a
    longer period must be split by month first. Utilisation (percent, 65
    for 65 percent), shifts, hours per shift, cycle time and working days
    are the project's plan, required inputs: none is assumed.

    Cost: only from the caller's ``dry_hire_rate_per_month`` (the project's
    rate). No rate table is built in; without a rate the crane count is
    returned and the cost lines are omitted with a note.
    """
    if total_lift_demand_tons < 0:
        return {"error": "total_lift_demand_tons must be >= 0"}
    for name, value in (("crane_capacity_tons", crane_capacity_tons), ("utilization_pct", utilization_pct),
                        ("shifts_per_day", shifts_per_day), ("hours_per_shift", hours_per_shift),
                        ("cycle_time_minutes", cycle_time_minutes), ("working_days", working_days)):
        if float(value) <= 0:
            return {"error": f"{name} must be more than 0 (given {written_in_full(value)}); a crane plan with 0 there lifts nothing"}
    if 0 < float(utilization_pct) < 1:
        u = float(utilization_pct)
        return {"error": (f"utilization_pct {written_in_full(u)} reads as a fraction, and utilization_pct is in "
                          f"percent: write {percent_from_fraction(u)} for "
                          f"{percent_from_fraction(u)} percent.")}
    lifts_per_hour = 60.0 / cycle_time_minutes
    effective_capacity_per_lift = crane_capacity_tons * (utilization_pct / 100.0)
    daily_lifts_per_crane = lifts_per_hour * hours_per_shift * shifts_per_day
    daily_tonnage_per_crane = effective_capacity_per_lift * daily_lifts_per_crane
    monthly_capacity_per_crane = daily_tonnage_per_crane * working_days

    num_cranes = math.ceil(total_lift_demand_tons / monthly_capacity_per_crane)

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

    out = {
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
    if monthly_rate is None:
        out["needs_input"] = ["dry_hire_rate_per_month"]
        out["not_computed"] = ("Crane cost not computed without the project's dry hire rate per month: "
                               "it was not given, and no rate is assumed.")
    return out


def _weight_or_score(value: object, point_groups: Optional[bool]) -> Optional[float]:
    """A weight or a score as a finite float, or None when it is not one
    (read by the hat's own score reader; nan and inf are not numbers here).
    ``point_groups``: how the figures beside it use their marks (``point_use``)."""
    number = _score_number(value, point_groups)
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
    marks = point_use(weights.values(), given_in_the_call=True)
    for criterion, raw in weights.items():
        number = _weight_or_score(raw, marks)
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
    given = ", ".join(f"{criterion} {raw}" for criterion, raw in weights.items())
    if math.isclose(total, 1, rel_tol=1e-9):
        as_percent = ", ".join(f"{criterion} {_shown(w * 100)}" for criterion, w in read.items())
        return None, (
            f"The weights add to 1, so they read as fractions: {given}. The "
            f"weights are in percent and add to 100: write {as_percent}."
        )
    if not math.isclose(total, 100, rel_tol=1e-9):
        return None, (
            f"The weights add to {_shown(total)}, not 100: {given}. No totals "
            "are computed and no weight is rescaled: give weights in percent "
            "that add to 100."
        )
    return read, ""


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
    weighted criterion's name. ``weights``: criterion -> weight in percent
    (45 for 45 percent), adding to 100, as the user or the tender gives
    them (owner's policy 12 Dec, P4: one unit per field).

    Refused in words, with no total: no weights, a weight that is not a
    number of 0 or more, weights adding to 1 (fractions: the percent form
    is named), weights adding to anything but 100 (the sum and each weight
    as given are named, nothing is rescaled), no
    bidders, any bidder
    without a number for a weighted criterion (every such gap is named),
    a score outside 0 to 100 (bidder and criterion named), and scores that
    are all between 0 and 1 with one above 0, which read as fractions (the
    out-of-100 form is named: 0.8 is 80), for every bidder or for one
    bidder next to bidders scored out of 100 (that bidder is named). One
    low score among a bidder's scores out of 100 stands. Scores are out of
    100.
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
    marks = point_use((bidder.get(criterion) for bidder in bidders if isinstance(bidder, dict) for criterion in read),
                      given_in_the_call=True)
    for position, bidder in enumerate(bidders, start=1):
        if not isinstance(bidder, dict):
            gaps.append(f"bidder {position} is not a set of scores")
            continue
        name = str(bidder.get("name") or f"bidder {position}")
        scores = {}
        for criterion in read:
            raw = bidder.get(criterion)
            score = _weight_or_score(raw, marks)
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
    outside = [
        f"{name}'s {criterion} score {_shown(score)} is outside 0 to 100"
        for name, scores in rows for criterion, score in scores.items()
        if not 0 <= score <= 100
    ]
    if outside:
        return {
            "error": (
                "No totals are computed: " + "; ".join(outside) + ". Scores "
                "are out of 100."
            ),
        }
    repeated = _repeated_names_refusal([name for name, _ in rows])
    if repeated:
        return {"error": "No totals are computed: " + repeated}
    fractions = _fraction_scores_refusal(
        [(name, criterion, score) for name, scores in rows for criterion, score in scores.items()]
    )
    if fractions:
        return {"error": "No totals are computed: " + fractions}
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
