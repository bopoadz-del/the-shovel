"""Every reader of money takes its currencies from app/core/currencies.py."""
from __future__ import annotations

import pytest

from app.blocks.validation_pipeline import _check_dimensional, _lookup_range
from app.core.drawing_chunk_classifier import _CURRENCY_RE
from app.core.predefined_reasoning import _MONEY_FIG_RE
from app.core.rag import retriever
from app.lib import construction_formulas, construction_formulas_planning, source_labels
from app.lib.construction_catalog import RATE_CARD_CURRENCY, UnifiedCatalog

#: TWD was in none of the old lists; SAR and USD were in all of them.
BOTH = ["TWD", "SAR", "USD"]


@pytest.mark.parametrize("code", BOTH)
def test_every_reader_knows_the_code(code):
    text = f"{code} 1,200"
    assert _CURRENCY_RE.search(text)
    assert _MONEY_FIG_RE.search(text)
    assert construction_formulas._normalize_ask(text) == "1,200"
    assert construction_formulas_planning._CURRENCY_RE.search(text).group(1) == code
    assert retriever._part_summary_currency(text) == code
    assert code in source_labels._allowed_currencies(text, "", {}, {}, "")
    assert _check_dimensional(5.0, code)["pass"]


@pytest.mark.parametrize("word", ["all 5", "try 3", "top 10"])
def test_an_ordinary_word_in_lower_case_is_not_a_code(word):
    assert not _CURRENCY_RE.search(word)
    assert construction_formulas._normalize_ask(word) == word


@pytest.mark.parametrize("written", ["riyal", "Riyals"])
def test_a_riyal_with_no_country_named_stays_a_riyal(written):
    assert retriever._normalise_currency_token(written) == "riyal"
    assert retriever._part_summary_currency(f"total in {written}") == "riyal"
    assert retriever._part_summary_currency("total") == ""


@pytest.mark.parametrize("material, metric", [("concrete", "rate_per_m3"), ("steel", "rate_per_kg")])
def test_one_band_per_item_and_metric(material, metric):
    assert _lookup_range(material, metric) is not None
    assert _lookup_range(material, f"{metric}.SAR") is None


@pytest.mark.parametrize("description", ["ready mix concrete cast in situ", "certified welder"])
def test_a_catalogue_estimate_carries_its_currency(description):
    estimate = UnifiedCatalog().estimate_cost(description, 2)
    assert estimate["currency"] == RATE_CARD_CURRENCY
    assert estimate["total"] == estimate["rate"] * 2


@pytest.mark.parametrize("item,unit", [("concrete", "m3"), ("rebar", "kg")])
async def test_historical_benchmark_rate_carries_the_tables_currency(item, unit):
    """app.blocks.historical_benchmark: the currency is data beside the figure."""
    from app.blocks import historical_benchmark as hb

    got = await hb.HistoricalBenchmarkBlock().process(
        {}, {"action": "lookup", "item": item, "unit": unit})
    assert got["rates"]["currency"] == hb.BENCHMARK_CURRENCY
    assert set(got["rates"]) == {"base", "adjusted", "currency"}


@pytest.mark.parametrize("currency,suffix", [("TWD", " TWD."), ("MXN", " MXN."), (None, ".")])
async def test_recommendation_states_only_the_currency_given(currency, suffix):
    """app.blocks.recommendation_template: none given, none printed."""
    from app.blocks.recommendation_template import RecommendationTemplateBlock

    item = {"item": "slab", "variance_pct": 25, "cost_impact": 4200}
    if currency:
        item["currency"] = currency
    got = await RecommendationTemplateBlock().process({"variance_data": [item]}, {})
    assert f"excess cost: 4,200{suffix} Immediate" in got["recommendation_text"]


@pytest.mark.parametrize("item,priced", [("concrete", True), ("an unheard of thing", False)])
async def test_cost_estimate_from_the_benchmark_carries_a_currency_only_when_priced(item, priced):
    """app.containers.construction.boq: no priced line, no currency."""
    from app.blocks.historical_benchmark import BENCHMARK_CURRENCY
    from app.containers.construction import ConstructionContainer

    got = await ConstructionContainer().generate_cost_estimate(
        {}, {"quantities": {item: {"quantity": 2, "unit": "m3"}}})
    expected = BENCHMARK_CURRENCY if priced else None
    assert got["currency"] == expected
    assert got["summary"]["currency"] == expected
