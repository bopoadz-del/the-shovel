"""A rough estimate adds overhead, profit and contingency at the percentages
the caller gives; one not given is assumed (10, 8 and 5) and the estimate
says which were given and which assumed (owner, 27 Dec)."""
from __future__ import annotations

import asyncio
import re

import pytest

from app.containers.construction import ConstructionContainer
from app.containers.construction.boq import ESTIMATE_PERCENT_WHEN_NOT_GIVEN

BOQ = [{"description": "concrete C30/37", "quantity": 120, "unit": "m3"}]   # 120 x 150 = 18,000


class _Rates:
    async def process(self, _data, params):
        return {"status": "success", "basis": "supply_and_fix",
                "rates": {"base": 140.0, "adjusted": 150.0, "currency": "USD"},
                "factors": {"location_factor": 1.0}}


@pytest.fixture
def estimate(monkeypatch):
    monkeypatch.setattr(ConstructionContainer, "_get_historical_benchmark_block", lambda self: _Rates())

    def run(**params):
        return asyncio.run(ConstructionContainer().route("estimate_costs", {"message": ""}, params))
    return run


@pytest.mark.parametrize("given, total", [
    ({"overhead_percent": 12, "profit_percent": "6%", "contingency_percent": 0}, 21240.0),
    ({"overhead_percent": 15, "profit_percent": 10, "contingency_percent": 7.5}, 23850.0),
])
def test_the_percentages_given_are_added(estimate, given, total):
    out = estimate(boq=BOQ, **given)
    assert out["summary"]["subtotal"] == 18000.0 and out["summary"]["total_estimate"] == total
    assert all(v["given"] for v in out["percentages"].values())
    assert "assumed" not in out["note"] and "(given)" in out["note"]


@pytest.mark.parametrize("scope", [{"boq": BOQ}, {"quantities": {"concrete C30/37": {"quantity": 120, "unit": "m3"}}}])
def test_with_none_given_the_assumed_percentages_are_added_and_said(estimate, scope):
    out = estimate(**scope)
    assert out["summary"]["total_estimate"] == 22140.0
    assert out["percentages"] == {part: {"percent": pct, "given": False}
                                  for part, pct in ESTIMATE_PERCENT_WHEN_NOT_GIVEN.items()}
    assert out["note"].count("assumed: not given") == 3


@pytest.mark.parametrize("percent, written", [(12.3456789, "12.3456789"), ("0.00001%", "0.00001")])
def test_a_percentage_is_said_with_every_digit_given(estimate, percent, written):
    out = estimate(boq=BOQ, overhead_percent=percent)
    assert f"overhead {written}% (given)" in out["note"]


@pytest.mark.parametrize("bad", ["about ten", ["x", 1]])
def test_a_percentage_that_is_no_number_is_refused_by_its_name(estimate, bad):
    out = estimate(boq=BOQ, profit_percent=bad)
    assert out["status"] == "error" and out["input"] == "profit_percent"


@pytest.mark.parametrize("bad", ["about ten", "SAR 5"])
def test_measurements_given_as_text_are_refused_by_their_name(estimate, bad):
    out = estimate(measurements=bad)
    assert out["status"] == "error" and out["input"] == "measurements"


@pytest.mark.parametrize("part", sorted(ESTIMATE_PERCENT_WHEN_NOT_GIVEN))
def test_the_card_says_what_is_assumed_when_not_given(part):
    from app.agents.driver import routes

    label = routes.cards()["estimate_costs"]["inputs"][f"{part}_percent"]
    assert float(re.search(r"\((\d+(?:\.\d+)?) when not given\)", label).group(1)) == ESTIMATE_PERCENT_WHEN_NOT_GIVEN[part]
