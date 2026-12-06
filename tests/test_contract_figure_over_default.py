"""A figure the contract states is used before a general default.

The words live in the catalogue files of the contract-administration
knowledge items (chosen by each file's own purpose) and of
``formula:delay_damages_daily``. ``catalogue.lookup`` is the public read:
an approved hint is handed on there, an unapproved one is not. The test
reads those entries through lookup and the catalogue file the entry is
built from, and checks the rule both ways.

On main, before the hint is written, the rule sentences are absent.
"""
from __future__ import annotations

import json

import pytest

from app.agents.driver import catalogue
from app.agents.driver import catalogue_files as cf

#: The three rules, as the hint must say them. General: no project, document
#: or question is named.
CONTRACT_FIGURE = (
    "A figure the contract states (Contract Data, particular conditions, or the governing clause) "
    "is used first and cited by clause."
)
DEFAULT_FIGURE = (
    "A general or default figure is used only when the contract states none, "
    "and the answer says it is a default."
)
SCOPE = (
    "A damages rate or a milestone is matched to the scope named "
    "(whole works or a named section)."
)
BOTH_CANDIDATES = "If more than one is given, both are shown with the one that governs."
KNOWLEDGE_FIGURE = (
    "When a knowledge entry gives the figure the project documents lack, "
    "the answer uses it and cites it as knowledge, and does not say it is not in the documents."
)
RULES = (CONTRACT_FIGURE, DEFAULT_FIGURE, SCOPE, BOTH_CANDIDATES, KNOWLEDGE_FIGURE)

# Two pairs. The formula is the one changed formula; the knowledge ids are the
# contract-administration items whose own purpose is administering the contract
# or stating the form the contract amends.
_PAIRS = [
    ["knowledge:fidic_2017_administration", "formula:delay_damages_daily"],
    ["knowledge:fidic_contracts_red_white", "knowledge:procurement.interim_payment_flow"],
]


def _hint_words(doc):
    hints = doc["hints"]
    example = hints.get("example") or {}
    return " ".join(part for part in (
        hints.get("when_not") or "",
        example.get("chain") or "",
    ) if part)


@pytest.mark.parametrize("ids", _PAIRS)
def test_lookup_reads_the_entry_and_the_file_carries_the_rule(ids):
    looked = {e["id"]: e for e in catalogue.lookup(ids)["entries"]}
    assert sorted(looked) == sorted(ids)
    files = cf.load()
    for entry_id in ids:
        words = _hint_words(files[entry_id])
        for rule in RULES:
            assert rule in words
        # The owner's approval decides, and the rule is checked both ways:
        # an approved hint is handed on by the lookup, an unapproved one is not.
        approved = files[entry_id]["hints"]["approved"] is True
        assert (DEFAULT_FIGURE in json.dumps(looked[entry_id])) is approved


@pytest.mark.parametrize("entry_id", [
    "formula:delay_damages_daily",
    "knowledge:fidic_2017_administration",
])
def test_the_worked_example_is_on_the_file_and_agrees(entry_id):
    doc = cf.load()[entry_id]
    example = doc["hints"].get("example") or {}
    assert KNOWLEDGE_FIGURE in (example.get("chain") or "")
    # A formula's figures are run; a knowledge document's example is words.
    assert cf.example_problems(doc) == []
    if doc["kind"] == "formula":
        assert example["inputs"]["contract_amount"] == 1500000
        assert example["outputs"]["daily_amount"] == 1500.0
        assert example["outputs"]["total_amount"] == 30000.0


@pytest.mark.parametrize("entry_id", [
    "formula:concrete_volume",
    "knowledge:equipment.cycle_production",
])
def test_an_entry_outside_contract_administration_has_no_such_rule(entry_id):
    # Negative side: a volume formula and a plant-rate entry are not given
    # the contract-figure rule.
    looked = catalogue.lookup([entry_id])["entries"]
    assert [e["id"] for e in looked] == [entry_id]
    words = _hint_words(cf.load()[entry_id])
    assert CONTRACT_FIGURE not in words
    assert KNOWLEDGE_FIGURE not in words
    assert DEFAULT_FIGURE not in json.dumps(looked[0])
