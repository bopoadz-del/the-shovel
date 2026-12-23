"""What a workflow card and the standing rules send the model to is there, and does it.

The payment certificate's card told the model to send a zero for "nothing
certified before", which the certificate refuses on a valuation to date, and
did not say that an earlier amount also comes off a valuation of one period.
The card now names the calculator for each of those two cases, and the
standing rules name the entry that lists a contract item's other names. An id
that does not open, or a calculator that gives another sum than the card says,
sends the model nowhere. Every figure here is invented.
"""
from __future__ import annotations

import re

import pytest

from app.agents.driver import catalogue, context, routes
from app.containers.construction import ConstructionContainer
from app.lib.construction_formulas import run_calculation
from tests.conftest import requires_construction_kit

_ID = re.compile(r"\b(?:formula|knowledge|document_type|skill|tool|workflow):[a-z0-9_.]*[a-z0-9_]")


@requires_construction_kit
@pytest.mark.parametrize("words", [
    lambda: " ".join(routes.card_inputs("payment_certificate").values()),
    context.standing_rules,
], ids=["payment card", "standing rules"])
def test_every_id_the_model_is_sent_to_opens(words):
    named = set(_ID.findall(words()))
    assert named
    assert not named & catalogue.switched_off()
    for entry_id in named:
        found = catalogue.lookup(entry_id)
        assert found["ok"] and not found.get("unknown"), found


@requires_construction_kit
@pytest.mark.parametrize("calculator, figures, key, due", [
    ("calculate_interim_payment",
     {"gross_valuation": 310_000, "retention_percent": 10}, "net_payment", 279_000.0),
    ("interim_payment_to_date",
     {"work_value_to_date": 1_640_000, "retention_percent": 5, "previously_certified": 0},
     "amount_due", 1_558_000.0),
])
def test_the_calculators_the_payment_card_names_give_the_amount_due(calculator, figures, key, due):
    assert f"formula:{calculator}" in routes.card_inputs("payment_certificate")["previous_certified"]
    assert run_calculation(calculator, figures)["result"][key] == due


@pytest.mark.asyncio
@pytest.mark.parametrize("figures, due", [
    # this period's work alone: the earlier amount is left out
    ({"gross_valuation": 310_000, "retention_percent": 10}, 279_000.0),
    # a total to date, as a valuation and as a percentage: given
    ({"gross_valuation": 1_640_000, "retention_percent": 5, "previous_certified": 958_000}, 600_000.0),
    ({"contract_value": 8_200_000, "work_done_percent": 20, "retention_percent": 5,
      "previous_certified": 958_000}, 600_000.0),
])
async def test_the_certificate_filled_as_its_card_says_gives_the_amount_due(figures, due):
    out = await ConstructionContainer().payment_certificate({}, figures)
    assert out["payment"]["net_due_this_period"] == due
