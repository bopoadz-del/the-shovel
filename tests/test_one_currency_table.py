"""Every reader of money takes its currencies from app/core/currencies.py."""
from __future__ import annotations

import pytest

from app.blocks.validation_pipeline import _check_dimensional, _lookup_range
from app.core import currencies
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


def test_the_table_is_the_only_list():
    assert set(construction_formulas._CURRENCY_CODES) == set(currencies.CODES)


@pytest.mark.parametrize("material, metric", [("concrete", "rate_per_m3"), ("steel", "rate_per_kg")])
def test_one_band_per_item_and_metric(material, metric):
    assert _lookup_range(material, metric) is not None
    assert _lookup_range(material, f"{metric}.SAR") is None


@pytest.mark.parametrize("description", ["ready mix concrete cast in situ", "certified welder"])
def test_a_catalogue_estimate_carries_its_currency(description):
    estimate = UnifiedCatalog().estimate_cost(description, 2)
    assert estimate["currency"] == RATE_CARD_CURRENCY
    assert estimate["total"] == estimate["rate"] * 2
