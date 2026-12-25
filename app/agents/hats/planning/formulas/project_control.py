"""Project-control formulas from the owner's planner template pack
(SPEC_09NOV_PROJECT_CONTROL_FORMULAS_AND_RATES.md).

Generic: variable names are the contract, not Excel cells. No sheet data, no
project names, no activity ids. Source: owner-supplied project-control
template, 09 Nov 2026; standard planner practice.
"""
from __future__ import annotations
from app.agents.base.formulas.construction_formulas_planning import CONVERSION_CONTEXT
from app.lib.formula_registry import Constant, Constants

import math

from app.lib.formula_registry import Param, formula, percent_from_fraction, whole_up, written_in_full


def _series(value) -> list:
    """A series input as a list; a single figure becomes a one-element
    series so a user (or a sweep) that gives one number still runs."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


@formula(
    owner="planning",
    display_name="Crew sizing and productivity",
    description=(
        "Crews required, crew-days and man-hours for a quantity at a given "
        "productivity rate, plus the duration a stated number of crews gives."
    ),
    inputs={
        "quantity": Param("count", 0, 1e12, label="quantity"),
        "duration_days": Param("days", 0, 1e9, label="duration in working days"),
        "rate_per_crew_day": Param("count/d", 0, 1e9, label="rate (units per crew-day)"),
        "hours_per_day": Param("h/d", 0, 24, above_lo=True, label="working hours per day"),
        "crew_size": Param("count", 0, 1e6, label=CONVERSION_CONTEXT["crew_size"]),
        "crews": Param("count", 1, 1e6, label="number of crews"),
    },
    outputs={
        "crews_required": "-",
        "crews_required_rounded_up": "-",
        "crew_days": "days",
        "man_hours": "man-hour",
        "duration_for_crews": "days",
        "identity_check": "-",
        "spare_quantity": "-",
    },
)
def crew_sizing(
    quantity: float,
    duration_days: float,
    rate_per_crew_day: float,
    hours_per_day: float | None = None,
    crew_size: float | None = None,
    crews: int | None = None,
) -> dict:
    """Productivity / crew sizing.

    crews_required = Q / (D * R); crew_days = Q / R;
    man_hours = crew_days * h * N, where N is the number of persons in one
    crew and h the working hours per day. A crew-day is one crew of N persons
    working h hours, so h alone is one person's hours, not the crew's. Both
    are the caller's: without either, man-hours are not computed, the result
    is flagged partial and names what is missing (no crew size or working
    day is assumed).
    Fractional crews are reported rounded UP with the rounding shown.
    ``identity_check`` is what those whole crews place in the duration,
    crews_required_rounded_up * D * R: it equals Q only when the crews come
    out whole, and ``spare_quantity`` is what it is above Q by.

    ``crew_size`` is the headcount in one crew, never a count of crews.
    ``crews`` states a number of crews to field: duration_for_crews is then
    crew_days / ``crews``. Without it, the duration is that of the whole
    number of crews the stated duration needs (crews_required_rounded_up).
    R, D, h and N are inputs with no figure baked in.
    """
    q, d, r = float(quantity), float(duration_days), float(rate_per_crew_day)
    if min(q, d, r) <= 0:
        return {"error": "quantity, duration_days and rate_per_crew_day must all be > 0."}
    if crews is not None and (float(crews) <= 0 or not float(crews).is_integer()):
        return {"error": "crews must be a whole number > 0 when given."}
    if crew_size is not None and float(crew_size) <= 0:
        return {"error": "crew_size, the persons in one crew, must be > 0 when given."}
    not_given = [k for k, v in (("hours_per_day", hours_per_day), ("crew_size", crew_size)) if v is None]
    crews_needed = q / (d * r)
    crews_up = whole_up(crews_needed)
    crew_days = q / r
    fielded = int(crews) if crews is not None else crews_up
    duration = crew_days / fielded
    fielded_term = (f"the {fielded} crews stated" if crews is not None
                    else f"the {crews_up} whole crews the stated duration needs")
    placed = round(crews_up * d * r, 2)
    spare = round(placed - q, 2)
    if not_given:
        man_hours = None
        man_hours_note = (f"man-hours not computed: {' and '.join(not_given)} not given, "
                          f"and none is assumed. ")
    else:
        persons, h = float(crew_size), float(hours_per_day)
        man_hours = crew_days * persons * h
        man_hours_note = f"man-hours = crew-days x {persons:g} persons x {h:g} h = {man_hours:.1f}. "
    note = (
        f"crews = {q} / ({d} x {r}) = {crews_needed:.3f}; rounded UP to {crews_up}. "
        f"crew-days = {q} / {r} = {crew_days:.2f}; "
        + man_hours_note +
        f"duration for {fielded_term} = {crew_days:.2f} / {fielded} = {duration:.2f} d. "
        f"Identity check: {crews_up} x {d} x {r} = {placed:.2f} against the stated Q = {q}"
        + (f", {spare:.2f} above it because the crews are rounded up." if spare > 0
           else ": the crews come out whole.")
    )
    out = {
        "crews_required": round(crews_needed, 3),
        "crews_required_rounded_up": crews_up,
        "crew_days": round(crew_days, 2),
        "man_hours": round(man_hours, 1) if man_hours is not None else None,
        "duration_for_crews": round(duration, 2),
        "identity_check": placed,
        "spare_quantity": spare,
        "standard": "owner-supplied project-control template, 09 Nov 2026; standard planner practice",
        "note": note,
    }
    if not_given:
        out["needs_input"] = not_given
    return out


@formula(
    owner="planning",
    display_name="Progress KPI (SPI and variance)",
    description=(
        "Planned and actual percent complete, the progress variance and a "
        "progress-based SPI (earned by schedule, not EVM cost-based)."
    ),
    inputs={
        "planned_cum": Param("count", 0, 1e12, label="planned cumulative to date"),
        "actual_cum": Param("count", 0, 1e12, label="actual cumulative to date"),
        "planned_total": Param("count", 0, 1e12, label="planned total at finish", required=False),
    },
    outputs={
        "planned_pct": "%",
        "actual_pct": "%",
        "variance_pct": "%",
        "spi_progress": "-",
    },
)
def progress_kpi(
    planned_cum: float,
    actual_cum: float,
    planned_total: float | None = None,
) -> dict:
    """Planned vs actual + KPI.

    SPI is progress-based (actual_cum / planned_cum) and needs no total.
    Percent complete is against the baseline total, so ``planned_total`` is
    optional: given it, the formula also reports planned/actual/variance
    percent; without it, it reports the SPI only.
    """
    pc, ac = float(planned_cum), float(actual_cum)
    spi = ac / pc if pc > 0 else None
    if planned_total is None:
        note = (f"SPI (progress-based) = {ac} / {pc} = {spi:.3f}." if spi is not None
                else "SPI undefined (planned_cum = 0).")
        return {
            "planned_pct": None,
            "actual_pct": None,
            "variance_pct": None,
            "spi_progress": round(spi, 3) if spi is not None else None,
            "standard": "progress-based SPI (planner template, not EVM cost-based)",
            "note": note,
        }
    tot = float(planned_total)
    if tot <= 0:
        return {"error": "planned_total must be > 0."}
    planned_pct = pc / tot * 100
    actual_pct = ac / tot * 100
    variance = actual_pct - planned_pct
    note = (
        f"planned = {pc} / {tot} = {planned_pct:.1f}%; actual = {ac} / {tot} = "
        f"{actual_pct:.1f}%; variance = {variance:+.1f}%. SPI (progress-based) = "
        f"{ac} / {pc} = {spi:.3f}." if spi is not None else
        f"planned = {pc} / {tot} = {planned_pct:.1f}%; actual = {ac} / {tot} = "
        f"{actual_pct:.1f}%; variance = {variance:+.1f}%. SPI undefined (planned_cum = 0)."
    )
    return {
        "planned_pct": round(planned_pct, 1),
        "actual_pct": round(actual_pct, 1),
        "variance_pct": round(variance, 1),
        "spi_progress": round(spi, 3) if spi is not None else None,
        "standard": "progress-based SPI (planner template, not EVM cost-based)",
        "note": note,
    }


#: Declared constants of cash_flow (D1 rule C).
_CASH_K = Constants(
    days_per_month=Constant(30.0, "d", "days in a month when a payment lag in days is turned into months",
                            source="calendar convention (30-day month)"),
)


@formula(
    owner="planning",
    display_name="Contractor cash flow (monthly)",
    description=(
        "Advance, retention, certified valuations, net cash and the peak "
        "funding requirement from a monthly value and cost series, with the "
        "cash of every month on to the last payment received."
    ),
    inputs={
        "monthly_value": Param("currency", 0, 1e12, label="projected monthly work value (series), every month of the contract"),
        "monthly_cost": Param("currency", 0, 1e12, label="monthly cost (series)"),
        "advance_percent": Param("%", 0, 100, label="advance, percent of the contract value (the sum of the months given)"),
        "retention_percent": Param("%", 0, 100, label="retention, percent of each valuation"),
        "payment_lag_days": Param("days", 0, 365, label="payment lag in days, from the month's claim to the money received: the time to certify an interim payment plus the time to pay it"),
        "advance_under_one_is_meant": Param("-", required=False, label="true when an advance below 1 is truly less than one percent (0.5 for half a percent)"),
        "retention_under_one_is_meant": Param("-", required=False, label="true when a retention below 1 is truly less than one percent (0.5 for half a percent)"),
    },
    outputs={
        "contract_value": "currency",
        "advance_payment": "currency",
        "retention_total": "currency",
        "peak_funding_requirement": "currency",
        "check_advance_recovery": "currency",
        "check_retention": "currency",
        "check_valuation": "currency",
        "monthly_cash": "-",
    },
    refuses={
        "advance_pct": "advance_pct is not taken: give advance_percent in percent (10 for 10 percent).",
        "retention_pct": "retention_pct is not taken: give retention_percent in percent (5 for 5 percent).",
    },
)
def cash_flow(
    monthly_value: list,
    monthly_cost: list,
    advance_percent: float,
    retention_percent: float,
    payment_lag_days: float,
    advance_under_one_is_meant: bool = False,
    retention_under_one_is_meant: bool = False,
) -> dict:
    """Contractor cash flow.

    advance paid at month 0, recovered pro-rata; retention deducted monthly
    and released in full at completion (last month); payments arrive lagged by
    ceil(payment_lag_days / 30) months, so the certificates of the last that
    many months fall after the last month of work: monthly_cash runs on to the
    last of them, and the peak is the lowest point of all its rows. The
    advance, the retention (each in percent: 10 for 10 percent) and the lag
    are required: none is assumed. An advance or a retention between 0 and 1
    reads as a fraction and is refused, unless its own
    ``advance_under_one_is_meant`` or ``retention_under_one_is_meant`` says it is
    truly less than one percent.
    A 30-day month is the calendar convention that turns the lag into months.
    """
    V = [float(v) for v in _series(monthly_value)]
    C = [float(c) for c in _series(monthly_cost)]
    if not V:
        return {"error": "monthly_value must be a non-empty series."}
    if len(C) != len(V):
        return {"error": "monthly_cost must match monthly_value length."}
    for field, value, said, meant in (
            ("advance_percent", advance_percent, "advance_under_one_is_meant", advance_under_one_is_meant),
            ("retention_percent", retention_percent, "retention_under_one_is_meant", retention_under_one_is_meant)):
        if 0 < float(value) < 1 and str(meant).strip().lower() != "true":
            return {"error": (f"{field} {written_in_full(value)} reads as a fraction, and {field} is in "
                              f"percent: write {percent_from_fraction(float(value))} for "
                              f"{percent_from_fraction(float(value))} percent. If it is truly "
                              f"{written_in_full(value)} percent, give {said} as true.")}
    ap, rp = float(advance_percent) / 100.0, float(retention_percent) / 100.0
    lag = math.ceil(float(payment_lag_days) / _CASH_K.days_per_month)
    contract_value = sum(V)
    advance_payment = ap * contract_value
    retention_total = rp * contract_value
    advance_recovery = [-ap * v for v in V]
    retention_deduction = [-rp * v for v in V]
    certified = [v + ar + rd for v, ar, rd in zip(V, advance_recovery, retention_deduction)]
    certified[-1] += retention_total  # release at completion
    months = len(V) + lag
    after = [0.0] * lag  # the months after the last month of work
    cash_in = after + certified
    net = [cash_in[m] - cost for m, cost in enumerate(C + after)]
    cum = [0.0] * months
    running = advance_payment
    for m in range(months):
        running += net[m]
        cum[m] = running
    peak = max(0.0, -min(cum))
    return {
        "contract_value": round(contract_value, 2),
        "advance_payment": round(advance_payment, 2),
        "retention_total": round(retention_total, 2),
        "peak_funding_requirement": round(peak, 2),
        "check_advance_recovery": round(sum(advance_recovery), 2),
        "check_retention": round(sum(retention_deduction), 2),
        "check_valuation": round(sum(certified), 2),
        "monthly_cash": [
            {"month": m + 1, "work_value": round(value, 2), "certified": round(cert, 2),
             "cash_in": round(cash_in[m], 2), "cost": round(cost, 2),
             "net_cash": round(net[m], 2), "cumulative_cash": round(cum[m], 2)}
            for m, (value, cert, cost) in enumerate(zip(V + after, certified + after, C + after))
        ],
        "standard": "owner-supplied project-control template, 09 Nov 2026; standard planner practice",
        "note": (
            f"contract value = {contract_value:,.2f}; advance {ap * 100:g}% = "
            f"{advance_payment:,.2f} at month 0, recovered pro rata from each "
            f"valuation; retention {rp * 100:g}% = {retention_total:,.2f} held "
            f"from each valuation and released in the last month; payment lag "
            f"{lag} month(s), so the certificates of the last {min(lag, len(V))} "
            f"month(s) are paid after the last month of work, in the months "
            f"that follow it; "
            f"peak funding = {peak:,.2f}."
        ),
    }


@formula(
    owner="planning",
    display_name="Manhours S-curve",
    description=(
        "Planned and actual manhours to date as percentages of the planned "
        "total, and an index of the planned over the actual manhours to date. "
        "No measured progress goes in, so the index shows the rate hours are "
        "spent at against the plan, not work earned."
    ),
    inputs={
        "planned_mh": Param("man-hour", 0, 1e12, label="planned manhours (series)"),
        "actual_mh": Param("man-hour", 0, 1e12, label="actual manhours to date (series)"),
    },
    outputs={
        "cum_planned_pct": "%",
        "cum_actual_pct": "%",
        "productivity_index": "-",
    },
)
def manhours_scurve(planned_mh: list, actual_mh: list) -> dict:
    """Manhours S-curve. Actual is normalised to the PLANNED total, and the
    productivity index is planned over actual manhours to date: above 1 means
    fewer hours were spent than planned, whatever work they produced."""
    planned = [float(x) for x in _series(planned_mh)]
    actual = [float(x) for x in _series(actual_mh)]
    planned_total = sum(planned)
    if planned_total <= 0:
        return {"error": "planned_mh must sum to more than 0."}
    n = min(len(planned), len(actual))
    cum_planned = sum(planned[:n])
    cum_actual = sum(actual[:n])
    cum_planned_pct = cum_planned / planned_total * 100
    cum_actual_pct = cum_actual / planned_total * 100
    prod = (cum_planned_pct / cum_actual_pct) if cum_actual_pct > 0 else None
    note = (
        f"planned {cum_planned:,.0f} / {planned_total:,.0f} = {cum_planned_pct:.1f}%; "
        f"actual {cum_actual:,.0f} / {planned_total:,.0f} = {cum_actual_pct:.1f}%; "
        + (f"productivity index = {cum_planned_pct:.1f} / {cum_actual_pct:.1f} = {prod:.3f}."
           if prod is not None else "productivity index undefined (no actual manhours).")
    )
    return {
        "cum_planned_pct": round(cum_planned_pct, 1),
        "cum_actual_pct": round(cum_actual_pct, 1),
        "productivity_index": round(prod, 3) if prod is not None else None,
        "standard": "owner-supplied project-control template, 09 Nov 2026; standard planner practice",
        "note": note,
    }


@formula(
    owner="planning",
    display_name="Floor-cycle progress weighting",
    description=(
        "Weighted progress across floor/zone elements from completed and total "
        "units per element."
    ),
    inputs={
        "completed_units": Param("count", 0, 1e12, label="completed units (series)"),
        "total_units": Param("count", 0, 1e12, label="total units (series)"),
        "weights": Param("count", 0, 1e12, label="element weights (series, input)"),
    },
    outputs={
        "weighted_progress": "-",
        "element_progress": "-",
    },
)
def floor_cycle_progress(
    completed_units: list,
    total_units: list,
    weights: list,
) -> dict:
    """Floor-cycle weighting. element_progress = completed/total per element;
    weighted_progress = SUM(element_progress * weight) / SUM(weight). Weights are
    inputs (the template used ~0.9 of an activity complete at a stage).
    Completed units above an element's total, or below 0, are refused,
    naming the element by its position."""
    comp = [float(x) for x in _series(completed_units)]
    tot = [float(x) for x in _series(total_units)]
    wt = [float(x) for x in _series(weights)]
    if not (len(comp) == len(tot) == len(wt)) or not comp:
        return {"error": "completed_units, total_units and weights must be non-empty and equal length."}
    if sum(wt) <= 0:
        return {"error": (f"weights add to {sum(wt):g}: give at least one weight of more than 0, "
                          "or no weighted progress exists.")}
    elements = []
    num = 0.0
    den = 0.0
    for position, (c, t, w) in enumerate(zip(comp, tot, wt), start=1):
        if t <= 0:
            return {"error": "total_units must be > 0 for every element."}
        if c < 0 or c > t:
            # An element cannot be more than complete, or less than not
            # started: progress above 1 is refused by name (P6), not reported.
            fault = f"more than its total units {written_in_full(t)}" if c > t else "below 0"
            return {"error": (f"element {position}: completed units {written_in_full(c)} are {fault}; "
                              "completed units run from 0 to the element's total units.")}
        p = c / t
        elements.append(round(p, 3))
        num += p * w
        den += w
    weighted = num / den if den > 0 else None
    note = (
        f"element progress = {elements}; weighted progress = "
        + (f"{weighted:.3f}." if weighted is not None else "undefined (weights sum to 0).")
    )
    return {
        "weighted_progress": round(weighted, 3) if weighted is not None else None,
        "element_progress": elements,
        "standard": "owner-supplied project-control template, 09 Nov 2026; standard planner practice",
        "note": note,
    }

