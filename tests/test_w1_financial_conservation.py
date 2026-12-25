"""W1 financial — conservation laws over the cash-flow forecast.

New test shape (2026-07-26): the forecast is deterministic, so we assert the
ACCOUNTING IDENTITIES that must hold for any inputs — money can't appear or
vanish between the components — plus linearity and single-release invariants.
Golden values can silently rot; conservation laws can't.
"""
import asyncio

import pytest


def _forecast(contract_value=60_000_000, months=18):
    """A bell-shaped programme: progress given at each month end, with every
    payment term given."""
    from app.containers.construction import ConstructionContainer

    progress = [round(100 * (3 * (n / months) ** 2 - 2 * (n / months) ** 3), 6) for n in range(1, months + 1)]
    return asyncio.run(ConstructionContainer().cash_flow_forecast(
        {"contract_value": contract_value, "cumulative_progress_percent": progress},
        {"payment_terms": {"advance_payment": 0.10, "advance_recovery": 0.125, "advance_month": 1,
                           "retention": 0.05, "retention_release": {months: 100}}},
    ))


def test_revenue_conservation_and_s_curve_shape():
    r = _forecast()
    assert r["status"] == "success", r
    curve = r["s_curve_data"]
    assert len(curve) == 18

    # Revenue conservation: sum of monthly values == final cumulative value.
    total = sum(m["monthly_value"] for m in curve)
    assert total == pytest.approx(curve[-1]["cumulative_value"], abs=1.0)
    assert r["summary_metrics"]["total_planned_revenue"] == pytest.approx(total, abs=1.0)
    assert r["summary_metrics"]["contract_value_in_no_month"] == pytest.approx(0, abs=1.0)

    # The curve is the progress given, month by month.
    cums = [m["cumulative_value"] for m in curve]
    assert cums == sorted(cums)
    assert curve[8]["planned_progress_percent"] == pytest.approx(50.0, abs=0.01)
    assert curve[-1]["planned_progress_percent"] == pytest.approx(100.0, abs=0.01)


def test_cash_conservation_identity():
    # Everything that flows in/out must reconcile:
    # sum(net_cash_in) == revenue - retention deducted + retention released
    #                     + advance paid - advance recovered
    curve = _forecast()["s_curve_data"]

    def total(key):
        return sum(m.get(key, 0) for m in curve)

    assert total("net_cash_in") == pytest.approx(
        total("monthly_value") - total("retention_deduction") + total("retention_release")
        + total("advance_paid") - total("advance_recovery"), abs=2.0)
    # The advance is recovered in full and never more than in full.
    assert total("advance_paid") == 6_000_000
    assert total("advance_recovery") == pytest.approx(6_000_000, abs=1.0)
    assert curve[-1]["cumulative_cash"] == pytest.approx(60_000_000, abs=2.0)


def test_retention_released_exactly_once():
    r = _forecast()
    curve = r["s_curve_data"]
    release_months = [m["month"] for m in curve if m.get("retention_release", 0) > 0]
    assert release_months == [18]
    deducted = sum(m["retention_deduction"] for m in curve)
    assert curve[-1]["retention_release"] == pytest.approx(deducted, abs=2.0) == pytest.approx(3_000_000, abs=2.0)
    assert r["not_given"] == ["start date: the months are numbered, not dated"]


def test_linearity_in_contract_value():
    # Double the contract, every monetary series doubles exactly.
    a = _forecast(contract_value=30_000_000)
    b = _forecast(contract_value=60_000_000)
    for ma, mb in zip(a["s_curve_data"], b["s_curve_data"]):
        assert mb["monthly_value"] == pytest.approx(2 * ma["monthly_value"], abs=1.0)
        assert mb["net_cash_in"] == pytest.approx(2 * ma["net_cash_in"], abs=2.0)
    assert b["summary_metrics"]["total_planned_revenue"] == pytest.approx(
        2 * a["summary_metrics"]["total_planned_revenue"], abs=2.0
    )


def test_duration_change_conserves_total_revenue():
    short = _forecast(months=12)
    long = _forecast(months=24)
    assert short["summary_metrics"]["total_planned_revenue"] == pytest.approx(
        long["summary_metrics"]["total_planned_revenue"], rel=1e-6
    )


def test_no_fabricated_ev_ac_series():
    # Earned value, actual cost, funding and other scenarios are not in what
    # was given, so the forecast carries none of them.
    r = _forecast()
    assert not {"chart_data", "earned_value", "actual_cost", "funding_requirements", "scenarios"} & set(r)
    from app.containers.construction import ConstructionContainer

    bare = asyncio.run(ConstructionContainer().cash_flow_forecast({"contract_value": 9e6}, {"duration_months": 18}))
    assert bare["status"] == "error" and "monthly_values" in bare["error"]


def test_missing_contract_value_is_honest_error():
    from app.containers.construction import ConstructionContainer

    c = ConstructionContainer()
    r = asyncio.run(c.cash_flow_forecast({}, {}))
    assert r["status"] == "error"
    assert "contract_value" in r["error"]
