"""A calculator returns what it was given and what it worked out. A term of a
contract nobody read (the kind of day, a clause, a cap, the name of the base)
is not its to state: the model reads it as a fact of this project."""
from __future__ import annotations

import json
import re

import pytest

from app.lib.construction_formulas import run_calculation

TERMS = re.compile(r"calendar|working day|sub-clause|accepted contract|\bcap is\b", re.I)


def _said(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False)


@pytest.mark.parametrize("given, daily, total", [
    ({"rate_percent": 0.05, "contract_amount": 100_000_000, "currency": "SAR"}, 50_000.0, None),
    ({"rate_percent": 0.1, "contract_amount": 2_500_000, "days": 12}, 2_500.0, 30_000.0),
    ({"amount_per_day": 7_500, "currency": "AED", "days": 4}, 7_500.0, 30_000.0),
])
def test_delay_damages_name_no_kind_of_day_and_no_clause(given, daily, total):
    envelope = run_calculation("delay_damages_daily", given)
    out = envelope["result"]
    assert (out["daily_amount"], out.get("total_amount")) == (daily, total)
    assert out["per"] == "day"
    assert TERMS.findall(_said(envelope)) == []


@pytest.mark.parametrize("gross, percent, net", [(1_000_000, 10, 900_000.0), (480_000, 7.5, 444_000.0)])
def test_retention_states_no_cap_and_says_none_is_applied(gross, percent, net):
    envelope = run_calculation("calculate_interim_payment",
                               {"gross_valuation": gross, "retention_percent": percent})
    out = envelope["result"]
    assert out["net_payment"] == net
    assert TERMS.findall(_said(envelope)) == []
    assert "No retention limit is applied" in out["note"]


@pytest.mark.parametrize("percent, base", [(0.05, 100_000_000), (0.1, 2_500_000)])
def test_the_source_named_is_the_figures_given(percent, base):
    """The older answer path removes the model's sentences when a calculation
    names no source at all, so the true one is named: what was given."""
    envelope = run_calculation("delay_damages_daily", {"rate_percent": percent, "contract_amount": base})
    assert envelope["standard"] == "Rate × contract amount, both as given"
