"""app.core.construction_knowledge.enforce_critical_rules checks a text against
the project's own design-review procedure text, read with
design_review_rule_from_text. No procedure is shipped: two unrelated procedures
give two different verdicts on the same text, each naming its own words, and a
procedure that forbids nothing finds nothing.

(19 Dec, Job 4b: the shipped CRITICAL_RULES catalogue -- one organisation's
forbidden status, review period and named role -- left the product.)
"""
from __future__ import annotations

import pytest

from app.core import construction_knowledge as ck

# Two unrelated procedures, written for this test.
_PROC_A = ("Design review procedure. The status word 'APPROVED' is not permitted on "
           "design documents; the reviewer returns them as accepted.")
_PROC_B = ("Drawing review: do not use the word 'REJECTED' on a design drawing status; "
           "return it as revise and resubmit.")


@pytest.mark.parametrize("text, procedure, flagged", [
    ("The drawing package is APPROVED for construction.", _PROC_A, ["APPROVED"]),
    ("The drawing package is APPROVED for construction.", _PROC_B, []),
    ("The second issue of the drawing was rejected by the reviewer.", _PROC_A, []),
    ("The second issue of the drawing was rejected by the reviewer.", _PROC_B, ["REJECTED"]),
])
def test_enforce_critical_rules_checks_only_what_the_given_procedure_states(
        text, procedure, flagged):
    out = ck.enforce_critical_rules(text, procedure)
    assert [v["status"] for v in out] == flagged
    for v in out:
        assert v["status"] in v["message"]
        assert v["procedure"] == "design_review"
        assert v["procedure_id"]


@pytest.mark.parametrize("procedure", [
    "Site induction is held on the first morning for every new worker.",
    "",
])
def test_enforce_critical_rules_finds_nothing_when_the_procedure_forbids_nothing(procedure):
    assert ck.enforce_critical_rules("The drawing package is APPROVED.", procedure) == []


@pytest.mark.parametrize("text", [
    "The drawing was disapproved.",     # the forbidden word inside another word
    "Pre-APPROVEDNESS is not a word.",
])
def test_enforce_critical_rules_matches_the_stated_word_whole(text):
    assert ck.enforce_critical_rules(text, _PROC_A) == []


@pytest.mark.parametrize("text, procedure, flagged", [
    ("The drawing package is APPROVED for construction.", _PROC_A, ["APPROVED"]),
    ("The drawing package is APPROVED for construction.", _PROC_B, []),
])
def test_construction_knowledge_class_passes_the_procedure_through(text, procedure, flagged):
    out = ck.ConstructionKnowledge().enforce_critical_rules(text, procedure)
    assert [v["status"] for v in out] == flagged


def test_no_shipped_rule_catalogue_remains():
    assert not hasattr(ck, "CRITICAL_RULES")
    assert not hasattr(ck.ConstructionKnowledge, "get_critical_rule")
