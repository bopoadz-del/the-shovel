"""A payment certificate states what was given and names what was not.

With a gross valuation alone the builder printed that gross as the contract
value, worked a balance from it, and wrote "0.0% complete", contractor
"Contractor" and period "Current Period". With a contract value alone it
issued a certificate for zero. Both sides are held here: nothing is put in the
place of a figure nobody gave, and a full certificate is still built from
given figures. Every figure and name is invented.
"""
from __future__ import annotations

import pytest

from app.agents.runtime import _dispatch_payment_certificate, _format_payment_certificate
from app.containers.construction import ConstructionContainer


async def _cert(given: dict, params: dict | None = None) -> dict:
    return await ConstructionContainer().payment_certificate(given, params or {})


@pytest.mark.parametrize("gross, net", [(3_450_000, 3_277_500.0), (80_000, 76_000.0)])
async def test_a_gross_alone_gives_no_contract_value_balance_or_percentage(gross, net):
    out = await _cert({"gross_valuation": gross, "retention_percent": 5})
    assert out["payment"]["net_due_this_period"] == net
    assert out["valuation"]["contract_value"] is None
    assert out["valuation"]["work_completed_percent"] is None
    assert out["payment"]["remaining_contract_balance"] is None
    assert out["certificate"]["contractor"] is None and out["certificate"]["period"] is None
    said = out["certificate_summary"]
    assert "% complete" not in said
    for name in ("contract value", "percentage of work done", "contractor", "payment period",
                 "amount certified before, taken as nil"):
        assert name in said.split("Not given:")[1], name


@pytest.mark.parametrize("value, percent, before, gross, balance", [
    (9_000_000, 40, 1_200_000, 3_600_000.0, 5_580_000.0),
    (500_000, 12.5, 10_000, 62_500.0, 440_625.0),
])
@pytest.mark.parametrize("by_params", [True, False])
async def test_a_certificate_with_everything_given_is_whole(value, percent, before, gross, balance, by_params):
    given = {"contract_value": value, "work_done_percent": percent, "previous_certified": before,
             "retention_percent": 5, "contractor_name": "Al Noor", "payment_period": "IPC 7"}
    out = await (_cert({}, given) if by_params else _cert(given))
    assert out["valuation"]["contract_value"] == value
    assert out["valuation"]["work_completed_percent"] == percent
    assert out["valuation"]["gross_valuation"] == gross
    assert out["payment"]["remaining_contract_balance"] == balance
    assert out["certificate"]["contractor"] == "Al Noor" and out["certificate"]["period"] == "IPC 7"
    assert f"{float(percent)}% complete" in out["certificate_summary"]
    assert "Not given" not in out["certificate_summary"]


@pytest.mark.parametrize("given", [{"contract_value": 9_000_000},
                                   {"contract_value": 750_000, "work_done_percent": 0}])
async def test_a_contract_value_alone_is_asked_about_not_certified_at_zero(given):
    out = await _cert(given)
    assert out["status"] == "error" and out["needs_input"] is True
    assert out["missing"] == ["work_done_percent", "gross_valuation"]
    assert "percentage" in out["question"]


@pytest.mark.parametrize("rate, recovered", [(12, 60_000.0), (0, 0.0)])
async def test_an_advance_recovery_rate_given_as_data_is_used_and_not_called_assumed(rate, recovered):
    out = await _cert({"gross_valuation": 500_000, "retention_percent": 5,
                       "advance_payment": 300_000, "advance_recovery_percent": rate})
    assert out["deductions"]["advance_recovery"] == recovered
    assert out["defaults_used"] == []


@pytest.mark.parametrize("cert, value, heading, contractor, worth", [
    ({}, None, "period not given", "not given", "not given"),
    ({"period": "IPC 7", "contractor": "Al Noor"}, 9_000_000.0, "IPC 7", "Al Noor", "9000000.0"),
])
def test_the_printed_certificate_says_not_given(cert, value, heading, contractor, worth):
    said = _format_payment_certificate({"certificate": cert, "valuation": {"contract_value": value}})
    assert said.startswith(f"**Interim Payment Certificate — {heading}**")
    assert f"**Contractor:** {contractor}\n" in said
    assert f"- Contract value: {worth}\n" in said


@pytest.mark.parametrize("measured, on_site", [(3_450_000.0, None), (None, 41_250.0), (72_000.0, 8_000.0), (None, None)])
def test_the_printed_certificate_shows_measured_works_and_materials_only_when_given(measured, on_site):
    said = _format_payment_certificate({"valuation": {"measured_works": measured, "materials_on_site": on_site}})
    for label, value in (("Measured works", measured), ("Materials on site", on_site)):
        assert (f"- {label}: {value}\n" in said) is (value is not None)
        assert (label in said) is (value is not None)


@pytest.mark.parametrize("contractor, period", [("Al Noor", "IPC 7"), ("Beta Works", "March 2031")])
async def test_the_contractor_and_the_period_reach_the_certificate_from_a_call(monkeypatch, contractor, period):
    import app.dependencies
    monkeypatch.setattr(app.dependencies, "get_block_instance", lambda name: ConstructionContainer())
    out = await _dispatch_payment_certificate(
        {"gross_valuation": 80_000, "contractor_name": contractor, "payment_period": period},
        user_message="Prepare the payment certificate.")
    assert out["ok"] is True, out
    assert out["result"]["certificate"]["contractor"] == contractor
    assert out["result"]["certificate"]["period"] == period
