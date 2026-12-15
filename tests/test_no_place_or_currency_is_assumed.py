"""The platform is universal: a price carries no place or currency nobody gave.

With no location the benchmark gives its base rates and says no factor was
applied. With no currency, a rate card held in two asks which one.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.blocks.historical_benchmark import HistoricalBenchmarkBlock
from app.containers.construction import ConstructionContainer
from app.lib import boq_pricing
from tests.conftest import requires_construction_kit

_ROOT = Path(__file__).resolve().parents[1]
_HELD = {asset: ccys for asset, ccys in boq_pricing.available_assets().items()}
_TWO = [a for a, c in _HELD.items() if len(c) > 1]
_ONE = [a for a, c in _HELD.items() if len(c) == 1]


@pytest.mark.parametrize("item,base", [("concrete", 150.0), ("blockwork", 45.0)])
@pytest.mark.parametrize("given", [{}, {"location": ""}, {"location": None}])
async def test_no_location_gives_the_base_rate_and_says_no_factor_was_applied(item, base, given):
    got = await HistoricalBenchmarkBlock().process({}, {"action": "lookup", "item": item, **given})
    assert base in got["rates"].values()
    assert got["factors"]["location_factor"] == 1.0
    assert not got["factors"]["location"]
    assert "No location was given" in got["source_note"]
    assert "no location factor applied" in got["source_note"]


@pytest.mark.parametrize("location,factor,said", [
    ("Mexico", 0.60, None), ("Tokyo", 1.35, None),
    ("Atlantis", 1.0, "'Atlantis' is not in the location index"),
    ("El Dorado", 1.0, "'El Dorado' is not in the location index"),
])
async def test_a_given_location_is_used_or_named_as_unknown(location, factor, said):
    got = await HistoricalBenchmarkBlock().process(
        {}, {"action": "lookup", "item": "concrete", "location": location})
    assert got["factors"]["location_factor"] == factor
    assert "No location was given" not in got["source_note"]
    assert (said in got["source_note"]) if said else ("NOTE" not in got["source_note"])


@requires_construction_kit
@pytest.mark.parametrize("quantities", [
    {"concrete": {"quantity": 10, "unit": "m3"}}, {"blockwork": {"quantity": 20, "unit": "m2"}}])
async def test_an_estimate_takes_the_location_from_either_place_and_invents_none(quantities):
    container = ConstructionContainer()
    plain = await container.generate_cost_estimate({"quantities": quantities}, {})
    named = await container.generate_cost_estimate({"quantities": quantities, "location": "Mexico"}, {})
    assert plain["status"] == named["status"] == "success"
    assert not plain.get("location")
    assert named["location"] == "Mexico"
    assert "US National Average" not in repr(plain.get("location"))


@requires_construction_kit
@pytest.mark.parametrize("ask", [
    {"item": "Reinforced concrete C40 to raft", "unit": "m3"},
    {"line_items": [{"description": "Blockwork to walls", "unit": "m2", "quantity": 12}]},
])
@pytest.mark.parametrize("asset", _TWO)
async def test_a_card_in_two_currencies_asks_which(asset, ask):
    container = ConstructionContainer()
    got = await container.benchmark_lookup({"asset_type": asset, **ask}, {})
    assert got["status"] == "error"
    assert got["missing"] == ["currency"]
    assert got["currencies"] == _HELD[asset]
    assert all(code in got["error"] for code in _HELD[asset])
    for code in _HELD[asset]:
        priced = await container.benchmark_lookup({"asset_type": asset, "currency": code, **ask}, {})
        assert priced["status"] == "success", priced
        assert f"{asset}/{code}" in priced["rate_basis"]


@requires_construction_kit
@pytest.mark.parametrize("asset", _ONE)
async def test_a_currency_the_card_lacks_is_not_answered_with_the_one_it_has(asset):
    ask = {"line_items": [{"description": "Concrete", "unit": "m3", "quantity": 5}], "asset_type": asset}
    for wanted in ("EGP", "MXN"):
        got = await ConstructionContainer().benchmark_lookup({**ask, "currency": wanted}, {})
        assert got["status"] == "error"
        assert got["missing"] == ["currency"]


_PLACE = re.compile(
    r"\b(KSA|Saudi|Riyadh|UAE|Dubai|Abu Dhabi|Gulf|GCC|Qatar|MOMRA|DEWA|SABIC|SAR|AED)\b")


@pytest.mark.parametrize("path", [
    "app/knowledge/construction_kb.json",
    "app/core/standards_scanner.py",
    "app/agents/hats/planning/formulas/productivity_benchmarks.py",
    "app/agents/configs/project-assistant.md",
    "frontend/src/components/ScheduleBuilder.tsx",
])
def test_the_platform_outside_the_rag_names_no_place(path):
    """A published rate keeps the currency it was published in; nothing else names a place."""
    text = (_ROOT / path).read_text(encoding="utf-8").replace('"AED/degC"', "")
    assert _PLACE.findall(text) == []


@pytest.mark.parametrize("false_words", ["GCC fallbacks", "documented waste factor (5%)"])
def test_the_calculator_is_not_described_as_filling_in_a_figure(false_words):
    from app.agents.runtime import _construction_calc_tool_schema

    assert false_words not in _construction_calc_tool_schema()["function"]["description"]
