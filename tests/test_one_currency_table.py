"""Every non-RAG reader of money takes its currencies from app/core/currencies.py.

The RAG retrieval reader (app/core/rag/retriever.py) and the drawing-indexing
classifier (app/core/drawing_chunk_classifier.py) are out of the one-currency
sweep (owner, 15 Dec: "Leave the RAG out of the sweep"); they keep their own
currency handling on main and are not asserted here.
"""
from __future__ import annotations

import pytest

from app.blocks.validation_pipeline import _check_dimensional, _lookup_range
from app.core.predefined_reasoning import _MONEY_FIG_RE
from app.lib import construction_formulas, construction_formulas_planning, source_labels
from app.lib.construction_catalog import RATE_CARD_CURRENCY, UnifiedCatalog

#: TWD was in none of the old lists; SAR and USD were in all of them.
BOTH = ["TWD", "SAR", "USD"]


@pytest.mark.parametrize("code", BOTH)
def test_every_reader_knows_the_code(code):
    text = f"{code} 1,200"
    assert _MONEY_FIG_RE.search(text)
    assert construction_formulas._normalize_ask(text) == "1,200"
    assert construction_formulas_planning._CURRENCY_RE.search(text).group(1) == code
    assert code in source_labels._allowed_currencies(text, "", {}, {}, "")
    assert _check_dimensional(5.0, code)["pass"]


@pytest.mark.parametrize("word", ["all 5", "try 3", "top 10", "cad 500", "rub 500", "tmt 500"])
def test_an_ordinary_word_in_lower_case_is_not_a_code(word):
    # A code whose lower-case form is an ordinary word or a construction term
    # (WORD_CODES: all/try/top; cad = CAD software; rub; tmt = reinforcement) is
    # money only in capitals -- in lower case it stays the word.
    assert construction_formulas._normalize_ask(word) == word
    assert not construction_formulas_planning._CURRENCY_RE.search(word)


@pytest.mark.parametrize("code,written", [("SAR", "sar 500"), ("JPY", "jpy 1,200")])
def test_a_lower_case_code_is_still_read_as_money(code, written):
    # "Nothing read today stops being read": a lower-case code that is not an
    # ordinary word is still money ("sar 500", "jpy 1,200").
    assert _MONEY_FIG_RE.search(written)
    assert construction_formulas._normalize_ask(written) == written.split()[1]
    assert construction_formulas_planning._CURRENCY_RE.search(written).group(1).upper() == code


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


@pytest.mark.parametrize("amount", [4200, 9900])
async def test_recommendation_reads_the_old_cost_impact_usd_key(amount):
    """Backward-compat: a saved variance item carrying only the old
    cost_impact_usd key is still read as cost_impact (figure keeps its currency)."""
    from app.blocks.recommendation_template import RecommendationTemplateBlock

    item = {"item": "slab", "variance_pct": 25, "cost_impact_usd": amount}  # old key only
    got = await RecommendationTemplateBlock().process({"variance_data": [item]}, {})
    assert f"{amount:,.0f}" in got["recommendation_text"]


@pytest.mark.parametrize("item,priced", [("concrete", True), ("an unheard of thing", False)])
async def test_cost_estimate_from_the_benchmark_carries_a_currency_only_when_priced(item, priced, monkeypatch):
    """app.containers.construction.boq.generate_cost_estimate: a priced line
    carries the benchmark's one currency; an unpriced line leaves it None.

    The targeted-tests CI job runs with no construction kit, so
    ``get_block_instance('historical_benchmark')`` 503s. Load the block the way
    the other construction tests do (instantiate it directly and resolve to it)
    so the priced case has a real rate source — the assertion is not skipped.
    """
    from app.blocks.historical_benchmark import BENCHMARK_CURRENCY, HistoricalBenchmarkBlock
    from app.containers.construction import ConstructionContainer
    from app.dependencies import get_block_instance as _real_get_block

    benchmark = HistoricalBenchmarkBlock()

    def _get(name: str):
        if name == "historical_benchmark":
            return benchmark
        if name == "construction":
            return ConstructionContainer()
        return _real_get_block(name)

    monkeypatch.setattr("app.dependencies.get_block_instance", _get)

    got = await ConstructionContainer().generate_cost_estimate(
        {}, {"quantities": {item: {"quantity": 2, "unit": "m3"}}})
    expected = BENCHMARK_CURRENCY if priced else None
    assert got["currency"] == expected
    assert got["summary"]["currency"] == expected


@pytest.mark.parametrize("item", ["concrete", "an unheard of thing"])
async def test_cost_estimate_without_a_benchmark_block_reports_currency_none(item, monkeypatch):
    """app.containers.construction.boq.generate_cost_estimate: with no benchmark
    block loaded, the estimate says so plainly and still carries currency None
    instead of omitting the key."""
    from app.containers.construction import ConstructionContainer

    # Force the benchmark block to be unavailable regardless of the kit profile.
    monkeypatch.setattr(ConstructionContainer, "_get_historical_benchmark_block", lambda self: None)

    got = await ConstructionContainer().generate_cost_estimate(
        {}, {"quantities": {item: {"quantity": 2, "unit": "m3"}}})
    assert got["status"] == "error"
    assert got["currency"] is None


@pytest.mark.parametrize("line,expected_ccy", [
    ({"item": "steel beams", "quantity": 10, "unit": "t", "adjusted_rate": 900, "currency": "SAR", "total": 9000}, "SAR"),
    ({"item": "steel beams", "quantity": 10, "unit": "t", "unit_price": 900, "total": 9000}, None),
])
async def test_procurement_item_prints_a_currency_only_when_its_row_gives_one(line, expected_ccy):
    """app.containers.construction.boq: the row's own currency is printed, and
    none is written beside a price whose currency nobody gave."""
    from app.containers.construction import ConstructionContainer

    got = await ConstructionContainer().procurement_list_generator({}, {"boq": [line]})
    items = got["procurement_list"]
    assert items and items[0].get("currency") == expected_ccy and items[0]["unit_cost"] == 900


@pytest.mark.parametrize("item,expect_rate", [("concrete", True), ("moon dust", False)])
async def test_lookup_unit_cost_with_currency_carries_the_benchmark_currency(monkeypatch, item, expect_rate):
    """app.containers.construction.boq._lookup_unit_cost_with_currency returns
    (rate, currency) from the benchmark; (None, None) for an unknown item. The
    benchmark block is handed in, so this runs with or without the kit."""
    from app.blocks.historical_benchmark import BENCHMARK_CURRENCY, HistoricalBenchmarkBlock
    from app.containers.construction import ConstructionContainer

    c = ConstructionContainer()
    monkeypatch.setattr(c, "_get_historical_benchmark_block", HistoricalBenchmarkBlock, raising=False)
    rate, ccy = await c._lookup_unit_cost_with_currency(item, "m3")
    if expect_rate:
        assert rate is not None and ccy == BENCHMARK_CURRENCY
    else:
        assert (rate, ccy) == (None, None)
    # no benchmark source at all -> (None, None), not a fabricated rate
    monkeypatch.setattr(c, "_get_historical_benchmark_block", lambda: None)
    assert await c._lookup_unit_cost_with_currency(item, "m3") == (None, None)


@pytest.mark.parametrize("actual,average,impact", [(120, 100, 40), (90, 100, -20)])
def test_cost_impact_names_no_currency(actual, average, impact):
    """app.blocks.sympy_reasoning: _compute_cost_impacts."""
    from app.blocks.sympy_reasoning import SymPyReasoningBlock

    got = SymPyReasoningBlock()._compute_cost_impacts([
        {"item_key": "k", "actual_cost": actual, "benchmark_avg": average,
         "quantity": 2, "severity": "low"}])
    assert got[0]["cost_impact"] == impact
    assert not [key for key in got[0] if key.endswith("_usd")]


@pytest.mark.parametrize("text", ["TWD 750", "750 TWD"])
def test_memory_reads_a_figure_written_with_any_code(text):
    """app.core.shovel_memory: value_figures."""
    from app.core.shovel_memory import value_figures

    assert "750" in " ".join(value_figures(text))
    assert value_figures("chunk 750") == []


@pytest.mark.parametrize("days", [3, 40])
def test_prolongation_asks_for_a_daily_rate_in_no_named_currency(days):
    """app.containers.construction.schedule: _calculate_prolongation_costs."""
    from app.containers.construction import ConstructionContainer

    got = ConstructionContainer()._calculate_prolongation_costs(days, [], None)
    assert got["status"] == "error"
    assert "money per day" in got["error"] and "USD" not in got["error"]


@pytest.mark.parametrize("impacts,total", [([1000.0, 2000.0], 3000.0), ([500.0], 500.0)])
def test_prolongation_sums_real_event_costs_without_a_daily_rate(impacts, total):
    """app.containers.construction.schedule: _calculate_prolongation_costs sums
    per-event cost_impact values (no daily rate needed) — the event-sum branch."""
    from app.containers.construction import ConstructionContainer

    events = [{"cost_impact": v} for v in impacts]
    got = ConstructionContainer()._calculate_prolongation_costs(30, events, None)
    assert got.get("status") != "error"
    assert got["calculation_mode"] == "event_sum"
    assert got["total_claim"] == total


@pytest.mark.parametrize("flat_actual", [100.0, 100.002])
def test_cost_impact_drops_a_near_zero_variance(flat_actual):
    """app.blocks.sympy_reasoning: _compute_cost_impacts leaves out a variance
    whose impact rounds to nothing, and keeps a real one."""
    from app.blocks.sympy_reasoning import SymPyReasoningBlock

    got = SymPyReasoningBlock()._compute_cost_impacts([
        {"item_key": "flat", "actual_cost": flat_actual, "benchmark_avg": 100,
         "quantity": 2, "severity": "low"},
        {"item_key": "real", "actual_cost": 150, "benchmark_avg": 100,
         "quantity": 2, "severity": "low"},
    ])
    keys = [g["item_key"] for g in got]
    assert "flat" not in keys and "real" in keys


@pytest.mark.parametrize("description", ["xyzzy", "zzzzzz"])
def test_estimate_cost_returns_unknown_for_an_unlisted_item(description):
    """app.lib.construction_catalog: estimate_cost returns the UNKNOWN result
    for a description the catalogue does not list, rather than pricing it."""
    from app.lib.construction_catalog import UnifiedCatalog

    got = UnifiedCatalog().estimate_cost(description, 10)
    assert got["group"] == "UNKNOWN" and got["confidence"] == "none"
    assert got["rate"] == 0 and got["total"] == 0


# ── A money figure vs. a capitalised word on a drawing ──────────────────────
# app/core/currencies: a word code (ALL, TOP, CAD, TMT, ...) in capitals on a
# drawing or bill ("TOP 300 MM", "CAD 102") is a word before a measurement, not
# money. The one table reads a figure as money only for a plain code/symbol, or
# a word code with a money-shaped number; a code inside a word never counts.
import re as _re
from app.core.currencies import (
    AFTER_BOUNDARY, BEFORE_BOUNDARY, MONEY_CODE_AFTER_NUMBER, MONEY_CODE_BEFORE_NUMBER,
)

_MONEY_FIGURE = _re.compile(
    rf"{BEFORE_BOUNDARY}{MONEY_CODE_BEFORE_NUMBER}\s*\d[\d,]*(?:\.\d+)?"
    rf"|\d[\d,]*(?:\.\d+)?\s*{MONEY_CODE_AFTER_NUMBER}{AFTER_BOUNDARY}"
)


@pytest.mark.parametrize("text", [
    "TOP 300 MM OF SLAB",
    "ALL 32 MM BARS",
    "CUP 50 MM",
    "TMT 16 MM BARS",
    "CAD 102",
    "the drawing gives 420 N/mm2",   # a code (VES) inside a word is never money
])
def test_a_capital_word_or_an_in_word_code_is_not_money(text):
    assert _MONEY_FIGURE.search(text) is None


@pytest.mark.parametrize("text", ["CAD 1,200.00", "SAR 500", "500 usd", "TWD 1,200", "CAD 850/m3",
                                  "MAD 1200 PER DAY", "12,000 CAD", "TRY 40.50", "40.50 TRY"])
def test_a_real_money_figure_is_still_read_as_money(text):
    assert _MONEY_FIGURE.search(text) is not None
