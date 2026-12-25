"""A reply never says work was done that was not.

``record`` answered "Rate sample recorded" and saved nothing; the action is
gone, and an action the block does not have is refused by its name, with
what it has. The variation draft says its contract clause was not looked up.
"""
from __future__ import annotations

import pytest

from app.blocks.historical_benchmark import HistoricalBenchmarkBlock
from tests.conftest import requires_construction_kit


@pytest.mark.asyncio
@pytest.mark.parametrize("action, rate", [
    ("record", {"item": "concrete", "rate": 412.5, "unit": "m3"}),
    ("save_rate", {"item": "tiles", "rate": 96, "unit": "m2"}),
])
@pytest.mark.parametrize("in_params", [True, False])
async def test_a_rate_sent_to_be_saved_is_refused_not_reported_saved(action, rate, in_params):
    block = HistoricalBenchmarkBlock()
    got = await (block.process(rate, {"action": action}) if in_params
                 else block.process({**rate, "action": action}, {}))
    assert got["status"] == "error" and got["action"] == action
    assert action in got["error"] and "nothing was saved" in got["error"]
    assert "lookup" in got["error"] and "list_locations" in got["error"]
    assert "rates" not in got  # never a price in place of the refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("not_a_dict", ["concrete", ["concrete"], None])
async def test_the_action_is_read_whatever_the_input_is(not_a_dict):
    # ``A or B if dict else None`` threw the params' own action away.
    got = await HistoricalBenchmarkBlock().process(not_a_dict, {"action": "list_locations"})
    assert got["action"] == "list_locations" and got["count"] == len(got["locations"]) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("item", ["concrete", "tiles"])
async def test_a_lookup_needs_no_action(item):
    block = HistoricalBenchmarkBlock()
    bare = await block.process({"item": item}, {})
    named = await block.process({"item": item}, {"action": "lookup"})
    assert bare == named and bare["status"] == "success" and bare["rates"]["base"] > 0


@requires_construction_kit
@pytest.mark.parametrize("contract", [{"clauses": ["13.1"]}, {}])
def test_the_variation_draft_says_its_clause_was_not_looked_up(contract):
    from app.containers.construction import ConstructionContainer

    got = ConstructionContainer()._extract_variation_clauses(contract)
    assert got["clause_reference"] is None and "not looked up" in got["note"]
