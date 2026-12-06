"""A progress percent and the value it is applied to are one scope.

The hint is catalogue data. Whether ``catalogue.lookup`` hands the new
words to the model follows the owner's approval: an approved hint is
handed on, an unapproved one is not, and the test checks that both ways.
It reads the four entries through ``catalogue.lookup`` and checks the
hint on each entry's catalogue file:
the scope sentences, a ``fed_by`` link on the value input, and a worked
example that runs and agrees.
"""
from __future__ import annotations

import json

import pytest

from app.agents.driver import catalogue
from app.agents.driver import catalogue_files as cf

#: The value a percent is applied to, by formula. A part's own total, or the
#: work value to date that total times the percent can supply.
_VALUE_INPUT = {
    "formula:calculate_evm": "bac",
    "formula:progress_kpi": "planned_total",
    "formula:interim_payment_to_date": "work_value_to_date",
    "formula:calculate_interim_payment": "gross_valuation",
}

_SCOPE = (
    "The value a progress percent is applied to is the value of the same "
    "scope the percent was reported for."
)
_PART = (
    "A part's value is the total of that part's own rows, named by id, and "
    "never the total of the whole bill unless the percent is reported for "
    "the whole bill."
)
_FROM_PERCENT = (
    "When no measured quantity is printed, the work value to date of a scope "
    "is that scope's value times its reported percent complete, and the "
    "answer says that is how it was valued."
)
_SENTENCES = (_SCOPE, _PART, _FROM_PERCENT)

#: Where a scope's rows, or a percent times that scope's value, are read.
_FROM_ROWS_OR_ARITHMETIC = frozenset({
    "tool:table_rows_aggregate",
    "tool:bill_rows_aggregate",
    "formula:arithmetic_step",
})


def _hint_text(doc):
    return json.dumps(doc["hints"], ensure_ascii=False)


@pytest.mark.parametrize("entry_ids", [
    ("formula:calculate_evm", "formula:progress_kpi"),
    ("formula:interim_payment_to_date", "formula:calculate_interim_payment"),
])
def test_a_percent_and_the_value_it_applies_to_share_a_scope(entry_ids):
    found = {e["id"]: e for e in catalogue.lookup(list(entry_ids))["entries"]}
    files = cf.load()
    assert sorted(found) == sorted(entry_ids)
    for entry_id in entry_ids:
        doc = files[entry_id]
        hints = doc["hints"]
        text = _hint_text(doc)
        for sentence in _SENTENCES:
            assert sentence in text
        value = _VALUE_INPUT[entry_id]
        scope_links = [
            link for link in hints.get("links") or []
            if link.get("role") == "fed_by" and link.get("input") == value
            and link.get("id") in _FROM_ROWS_OR_ARITHMETIC and _SCOPE in link.get("how", "")
        ]
        assert scope_links
        example = hints.get("example") or {}
        assert example.get("inputs") and example.get("outputs")
        assert "3700000" in example.get("chain", "") and "1110000" in example.get("chain", "")
        assert cf.example_problems(doc) == []
        # The owner's approval decides, and the rule is checked both ways:
        # an approved hint's words are handed on by the lookup, an
        # unapproved hint's are not.
        shown = json.dumps(found[entry_id], ensure_ascii=False)
        assert (_SCOPE in shown) is (hints["approved"] is True)


@pytest.mark.parametrize("entry_ids", [
    ("formula:excavation_volume", "formula:backfill_volume"),
    ("formula:rebar_weight", "formula:arithmetic_step"),
])
def test_a_formula_with_no_percent_input_has_no_scope_link(entry_ids):
    found = {e["id"]: e for e in catalogue.lookup(list(entry_ids))["entries"]}
    files = cf.load()
    assert sorted(found) == sorted(entry_ids)
    for entry_id in entry_ids:
        names = [item["name"] for item in files[entry_id]["facts"]["inputs"]]
        assert not any("percent" in name or name.endswith("_pct") for name in names)
        text = _hint_text(files[entry_id])
        assert _SCOPE not in text
        for link in files[entry_id]["hints"].get("links") or []:
            assert _SCOPE not in link.get("how", "")
