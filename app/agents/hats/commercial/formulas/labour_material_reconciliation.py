"""One line of a labour productivity report, and the reconciliation of a
material: its wastage percent and its stock at a production unit.

Every figure is an input; none is assumed (no working week, no hours in a
day, no tolerance, no allowed wastage). The results are figures with their
units only: no band, no verdict word. A figure that cannot be worked is left
out with the plain reason, never reported as zero.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from app.lib.formula_registry import Param, formula, written_in_full


def _given(value: Any) -> Optional[float]:
    return None if value in (None, "") else float(value)


@formula(
    owner="commercial",
    display_name="Labour productivity report line",
    description=(
        "One work package's line of a labour productivity report: budget "
        "man-hours for one unit, quantity and hours this period and to date, "
        "actual man-hours for one unit, budget allowance, variance (allowance "
        "less actual, hours saved positive), forecast man-hours, percent "
        "complete and the productivity factor (actual hours over the budget "
        "allowance; below 1 means fewer hours than allowed)."
    ),
    inputs={
        "quantity_to_date": Param("count", 0, 1e12, label="quantity done to date"),
        "quantity_to_date_unit": Param("-", label="unit every quantity of the line is measured in"),
        "quantity_to_date_previous": Param("count", 0, 1e12, label="quantity to date at the previous report (0 at the first)"),
        "hours_this_period": Param("man-hour", 0, 1e12, label="man-hours booked this period"),
        "hours_to_date_previous": Param("man-hour", 0, 1e12, label="man-hours to date at the previous report"),
        "forecast_quantity": Param("count", 0, 1e12, above_lo=True, label="forecast quantity"),
        "budget_hours": Param("man-hour", 0, 1e12, label="budget man-hours"),
        "budget_quantity": Param("count", 0, 1e12, above_lo=True, label="budget quantity"),
        "budget_manhours_per_unit": Param("man-hour", 0, 1e6, above_lo=True, label="budget man-hours for one unit"),
        "forecast_target_manhours_per_unit": Param("man-hour", 0, 1e6, label="forecast target man-hours for one unit"),
        "forecast_quantity_previous": Param("count", 0, 1e12, above_lo=True, label="forecast quantity at the previous report"),
        "project_total_manhours_at_forecast": Param("man-hour", 0, 1e12, above_lo=True, label="project's total man-hours at forecast quantity at budget rate"),
    },
    required_groups=(("budget_manhours_per_unit", "budget_hours"),),
    outputs={
        "budget_manhours_per_unit": "man-hour", "quantity_this_period": "count",
        "hours_to_date": "man-hour", "actual_manhours_per_unit_this_period": "man-hour",
        "actual_manhours_per_unit_to_date": "man-hour", "budget_allowance_this_period": "man-hour",
        "budget_allowance_to_date": "man-hour", "variance_this_period": "man-hour",
        "variance_to_date": "man-hour", "forecast_manhours": "man-hour",
        "manhours_at_forecast_quantity_budget_rate": "man-hour",
        "percent_complete_to_date": "%", "percent_complete_this_period": "%",
        "productivity_factor_this_period": "-", "productivity_factor_to_date": "-",
        "allowance_this_period_percent_of_project": "%", "allowance_to_date_percent_of_project": "%",
        "quantity_unit": "-", "percent_complete_this_period_basis": "-", "not_worked": "-",
    },
    main_output="productivity_factor_to_date",
)
def labour_productivity_report_line(
    quantity_to_date: float,
    hours_this_period: float,
    forecast_quantity: float,
    quantity_to_date_previous: float = 0.0,
    hours_to_date_previous: float = 0.0,
    budget_hours: float | None = None,
    budget_quantity: float | None = None,
    budget_manhours_per_unit: float | None = None,
    forecast_target_manhours_per_unit: float | None = None,
    forecast_quantity_previous: float | None = None,
    project_total_manhours_at_forecast: float | None = None,
    quantity_to_date_unit: str = "",
) -> dict:
    """The reporting chain: allowance = quantity x budget MH/unit; variance =
    allowance - actual; factor = actual / allowance; percent complete =
    quantity to date / forecast quantity x 100."""
    rate = _given(budget_manhours_per_unit)
    if rate is None:
        b_hours, b_qty = _given(budget_hours), _given(budget_quantity)
        if b_hours is None or b_qty is None:
            return {"error": "budget man-hours for one unit not given, and not both budget hours and budget quantity",
                    "needs_input": ["budget_manhours_per_unit"]}
        rate = b_hours / b_qty
    q_now, q_prev = float(quantity_to_date), float(quantity_to_date_previous or 0)
    h_period, h_prev = float(hours_this_period), float(hours_to_date_previous or 0)
    f_qty = float(forecast_quantity)
    q_period = q_now - q_prev
    h_now = h_prev + h_period
    allow_now = q_now * rate
    reasons = []
    out: Dict[str, Any] = {
        "budget_manhours_per_unit": rate, "quantity_this_period": q_period, "hours_to_date": h_now,
        "actual_manhours_per_unit_this_period": None,
        "actual_manhours_per_unit_to_date": (h_now / q_now) if q_now > 0 else None,
        "budget_allowance_this_period": None, "budget_allowance_to_date": allow_now,
        "variance_this_period": None, "variance_to_date": allow_now - h_now,
        "forecast_manhours": None,
        "manhours_at_forecast_quantity_budget_rate": f_qty * rate,
        "percent_complete_to_date": q_now / f_qty * 100,
        "productivity_factor_this_period": None,
        "productivity_factor_to_date": (h_now / allow_now) if allow_now > 0 else None,
    }
    if q_now <= 0:
        reasons.append("no quantity to date, so the to-date man-hours for one unit and factor are not worked")
    if rate <= 0:
        reasons.append("the budget man-hours for one unit are 0, so no hours are allowed and the "
                       "productivity factors (hours over allowance) are not worked")
    if q_period > 0:
        allow_period = q_period * rate
        out["budget_allowance_this_period"] = allow_period
        out["actual_manhours_per_unit_this_period"] = h_period / q_period
        out["variance_this_period"] = allow_period - h_period
        out["productivity_factor_this_period"] = (h_period / allow_period) if allow_period > 0 else None
    else:
        reasons.append(f"the quantity this period is {written_in_full(q_period)} (to date less previous), so this period's "
                       "man-hours for one unit, allowance, variance and factor are not worked")
    prev_f_qty = _given(forecast_quantity_previous)
    if prev_f_qty is None:
        prev_f_qty = f_qty
        if q_prev > 0:
            out["percent_complete_this_period_basis"] = (
                "no forecast quantity at the previous report was given, so the previous percent complete "
                f"is worked on the present forecast quantity ({written_in_full(f_qty)}); if the forecast has moved since, "
                "this period's percent is out by that move")
    out["percent_complete_this_period"] = out["percent_complete_to_date"] - q_prev / prev_f_qty * 100
    target = _given(forecast_target_manhours_per_unit)
    if target is not None:
        out["forecast_manhours"] = f_qty * target
    else:
        reasons.append("no forecast target man-hours for one unit given, so the forecast man-hours are not worked")
    total = _given(project_total_manhours_at_forecast)
    if total is not None:
        if out["budget_allowance_this_period"] is not None:
            out["allowance_this_period_percent_of_project"] = out["budget_allowance_this_period"] / total * 100
        out["allowance_to_date_percent_of_project"] = allow_now / total * 100
    if (quantity_to_date_unit or "").strip():
        out["quantity_unit"] = quantity_to_date_unit.strip()
    if reasons:
        out["not_worked"] = "; ".join(reasons)
    return out


@formula(
    owner="commercial",
    display_name="Material wastage percent of a reconciled item",
    description=(
        "Wastage percent of one reconciled item: the theoretical production "
        "less the agreed production, over the agreed production, times 100."
    ),
    inputs={
        "theoretical_production": Param("count", 0, 1e12, label="theoretical production (from the material used)"),
        "agreed_production": Param("count", 0, 1e12, above_lo=True, label="agreed (measured) production"),
    },
    outputs={"wastage_percent": "%", "difference": "count"},
    main_output="wastage_percent",
)
def material_wastage_percent(theoretical_production: float, agreed_production: float) -> dict:
    """wastage % = (theoretical - agreed) / agreed x 100."""
    diff = float(theoretical_production) - float(agreed_production)
    return {"difference": diff, "wastage_percent": diff / float(agreed_production) * 100}


@formula(
    owner="commercial",
    display_name="Stock reconciliation of a material at a production unit",
    description=(
        "Stock reconciliation of one material at a production unit (a batching "
        "or asphalt plant, a bar yard, a precast yard, a stock of made units): "
        "opening stock plus receipts gives the sub-total; less the closing "
        "stock gives the consumption; less what is accounted for (the "
        "theoretical consumption of what was produced, or the issues) gives "
        "the wastage, and its percent of what is accounted for. With an "
        "allowed wastage percent given, the excess over it."
    ),
    inputs={
        "opening_stock": Param("count", 0, 1e12, label="opening stock"),
        "receipts": Param("count", 0, 1e12, label="receipts (or units produced) in the period"),
        "closing_stock": Param("count", 0, 1e12, label="closing stock (physical count)"),
        "accounted_for": Param("count", 0, 1e12, above_lo=True, label="accounted for: theoretical consumption of what was produced, or the issues"),
        "allowed_wastage_percent": Param("%", 0, 100, label="allowed wastage percent (the project's own)"),
    },
    outputs={
        "sub_total": "count", "consumption": "count", "wastage": "count",
        "wastage_percent": "%", "excess_wastage_percent": "%", "not_worked": "-",
    },
    main_output="wastage_percent",
)
def material_stock_reconciliation(
    opening_stock: float,
    receipts: float,
    closing_stock: float,
    accounted_for: float,
    allowed_wastage_percent: float | None = None,
) -> dict:
    """sub-total = opening + receipts; consumption = sub-total - closing;
    wastage = consumption - accounted for; % = wastage / accounted for x 100."""
    sub_total = float(opening_stock) + float(receipts)
    consumption = sub_total - float(closing_stock)
    wastage = consumption - float(accounted_for)
    pct = wastage / float(accounted_for) * 100
    out: Dict[str, Any] = {"sub_total": sub_total, "consumption": consumption, "wastage": wastage,
                           "wastage_percent": pct, "excess_wastage_percent": None}
    allowed = _given(allowed_wastage_percent)
    if allowed is None:
        out["not_worked"] = "no allowed wastage percent given, so the excess is not worked"
    else:
        out["excess_wastage_percent"] = pct - allowed
    return out
