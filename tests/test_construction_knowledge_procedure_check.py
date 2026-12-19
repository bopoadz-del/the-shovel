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


# -- Job 4c (19 Dec): the reader, the status check and the timeline check -----

@pytest.mark.parametrize("procedure, word", [
    ("Design drawing review: do not use the word 'SIGNED OFF' on a drawing status.",
     "SIGNED OFF"),
    ("Design document review: never use the term 'NOT FOR CONSTRUCTION' on a design document.",
     "NOT FOR CONSTRUCTION"),
])
def test_design_review_rule_from_text_reads_a_quoted_status_whole(procedure, word):
    assert ck.design_review_rule_from_text(procedure)["forbidden_statuses"] == [word]


@pytest.mark.parametrize("procedure, allowed", [
    ("Design review procedure: the review statuses are FOR COMMENT, ACCEPTANCE and BUY-OFF.",
     ["FOR COMMENT", "ACCEPTANCE", "BUY-OFF"]),
    ("Design document status: the statuses are IFC or IFR.", ["IFC", "IFR"]),
])
def test_design_review_rule_from_text_reads_the_allowed_statuses_listed(procedure, allowed):
    assert ck.design_review_rule_from_text(procedure)["allowed_statuses"] == allowed


@pytest.mark.parametrize("raw, token", [("  'SIGNED OFF' ", "SIGNED OFF"), ("\u201cIFC\u201d", "IFC")])
def test_status_token_strips_quotes_and_space(raw, token):
    assert ck._status_token(raw) == token


@pytest.mark.parametrize("a, b", [("for comment", "FOR_COMMENT"), ("Buy-Off", "BUY OFF")])
def test_status_key_reads_spaces_hyphens_and_underscores_alike(a, b):
    assert ck._status_key(a) == ck._status_key(b)


_LISTS = ("Design review procedure: the review statuses are FOR COMMENT and ACCEPTANCE. "
          "The word 'APPROVED' is not permitted on design documents.")
_FORBIDS_REJECTED = "Design drawing review: do not use the word 'REJECTED' on a drawing status."


@pytest.mark.parametrize("status, procedure, valid", [
    ("APPROVED", _LISTS, False),            # forbidden by the first procedure
    ("APPROVED", _FORBIDS_REJECTED, True),  # the second forbids another word, lists none
    ("released", _LISTS, False),            # outside the list the first procedure gives
    ("for-comment", _LISTS, True),
    ("Rejected", _FORBIDS_REJECTED, False),
])
def test_validate_design_status_reads_the_given_procedure(status, procedure, valid):
    ok, message = ck.validate_design_status(status, procedure)
    assert ok is valid
    assert message


@pytest.mark.parametrize("procedure", ["", "Site induction is held on the first morning."])
def test_validate_design_status_gives_no_verdict_without_a_status_rule(procedure):
    ok, message = ck.validate_design_status("APPROVED", procedure)
    assert ok is None and message


_SEVEN = "Design review procedure: the package shall be distributed at least 7 calendar days before the workshop."
_THREE = "Design review procedure: the package shall be distributed at least 3 calendar days before the workshop."
_WORKING = "Design review procedure: the package shall be distributed at least 10 working days before the workshop."


@pytest.mark.parametrize("procedure, compliant", [(_SEVEN, False), (_THREE, True)])
def test_check_review_timeline_reads_the_given_period(procedure, compliant):
    ok, message = ck.check_review_timeline("2026-11-01", "2026-11-05", procedure)
    assert ok is compliant
    assert "4 calendar days" in message


@pytest.mark.parametrize("procedure", [_WORKING, ""])
def test_check_review_timeline_gives_no_verdict_it_cannot_form(procedure):
    ok, message = ck.check_review_timeline("2026-11-01", "2026-11-20", procedure)
    assert ok is None and message


@pytest.mark.parametrize("dist, workshop", [("1 Nov", "2026-11-05"), ("2026-11-01", "soon")])
def test_check_review_timeline_refuses_an_unread_date(dist, workshop):
    ok, message = ck.check_review_timeline(dist, workshop, _SEVEN)
    assert ok is False and "Could not parse dates" in message


@pytest.mark.parametrize("status, procedure, valid", [
    ("APPROVED", _LISTS, False), ("APPROVED", _FORBIDS_REJECTED, True)])
def test_construction_knowledge_class_passes_the_procedure_to_the_status_check(status, procedure, valid):
    assert ck.ConstructionKnowledge().validate_design_status(status, procedure)[0] is valid


@pytest.mark.parametrize("procedure, compliant", [(_SEVEN, False), (_THREE, True)])
def test_construction_knowledge_class_passes_the_procedure_to_the_timeline_check(procedure, compliant):
    assert ck.ConstructionKnowledge().check_review_timeline("2026-11-01", "2026-11-05", procedure)[0] is compliant


def test_no_shipped_design_status_sets_remain():
    assert not hasattr(ck, "VALID_DESIGN_STATUSES")
    assert not hasattr(ck, "FORBIDDEN_DESIGN_STATUSES")
