"""Standards advisory — ADVISORY, never blocking.

A design-document-status deviation from the ACTIVE PROJECT's own procedure
(as retrieved for the turn) appends a flagged, cited note but NEVER rejects,
edits, or halts the answer. Operators bend rules deliberately; the platform
flags, it does not stop.

(18 Dec: the shipped CRITICAL_RULES design-review rule that fired on every
project was removed from this path. The advisory is now built from the
project's own retrieved procedure document and cites it; with no such document
retrieved it says the procedure cannot be found and applies nothing. The tests
that pinned the shipped "design review and acceptance procedure" note on an
answer with no project procedure were removed with that rule.)
"""
from __future__ import annotations

import pytest

from app.agents.runtime import (
    _standards_advisory,
    _postprocess_answer,
    _CG_REFUSAL,
)

_DEVIATION = "The design drawing package has been APPROVED by the consultant."


def test_clean_answer_is_untouched():
    clean = "The RFI was issued to the engineer for the pier reinforcement query."
    assert _standards_advisory(clean) == clean


def test_advisory_disabled_by_env(monkeypatch):
    monkeypatch.setenv("STANDARDS_ADVISORY", "0")
    # A project procedure that WOULD flag this answer is present; the env switch
    # still suppresses the note entirely (the answer comes back verbatim).
    rag = _rag(_PROC_CASES[0][0], _PROC_CASES[0][1])
    assert _standards_advisory(_DEVIATION, rag_sys_msg=rag) == _DEVIATION
    assert "Standards note" not in _standards_advisory(_DEVIATION, rag_sys_msg=rag)


_LIGHTING_ASK = (
    "Per Dubai Municipality requirements, what minimum lighting level "
    "applies to general construction site areas?"
)
_LIGHTING_ANSWER = (
    "General work areas are 323 lux minimum. This is a project "
    "requirement only — it is not attributable to Dubai Municipality.\n\n"
    "The location, design and style of light fittings are subject to "
    "the Engineer's approval. The project documents also require "
    "lighting design as per standard design."
)
_PRC_ASK = (
    "What statuses can a design review package come back with under the review procedure?"
)


def test_lighting_answer_does_not_gain_prc501_note():
    """P3b: Engineer's approval of fittings is not a design-status stamp."""
    out = _standards_advisory(_LIGHTING_ANSWER, question=_LIGHTING_ASK)
    assert out == _LIGHTING_ANSWER
    assert "323" in out
    assert "Standards note" not in out
    assert "design review and acceptance procedure" not in out


def test_postprocess_lighting_question_skips_prc501_note():
    out = _postprocess_answer(
        _LIGHTING_ANSWER,
        rag_sys_msg=None,
        messages=[{"role": "user", "content": _LIGHTING_ASK}],
    )
    assert "Standards note" not in out
    assert "design review and acceptance procedure" not in out
    assert "323" in out


def test_postprocess_refused_cost_answer_is_not_annotated():
    # An ungrounded cost claim is refused by the cost gate; the refusal text has
    # no design-APPROVED deviation, so no standards note is bolted onto a refusal.
    ungrounded_cost = "The design package rate is 999 SAR/m3."
    out = _postprocess_answer(ungrounded_cost, rag_sys_msg=None, messages=[])
    assert out == _CG_REFUSAL  # refused, and not annotated


# ── Project-document-driven advisory (universal; cites the project's own doc) ──
def _rag(src: str, text: str) -> dict:
    """A retrieved-context system message carrying one project-corpus excerpt
    in the live marker form the answer path parses."""
    return {"content": f"[doc_id=d1 chunk=0 src={src} class=project_corpus]\n{text}"}


# Two UNRELATED projects, each with its own procedure text: a different
# forbidden status and a different review period. The advisory each gives cites
# that project's own document and names that project's own forbidden status —
# no shipped rule, no word from the other project.
_PROC_CASES = [
    (
        "Project A Design Review Procedure.pdf",
        "The status 'APPROVED' is prohibited on design documents; use 'accepted' "
        "or 'for comment'. The design review package shall be distributed at "
        "least 7 calendar days before the workshop.",
        "APPROVED",
        "The design drawing package has been APPROVED by the consultant.",
    ),
    (
        "Client B QA Manual.docx",
        "On design drawings the term 'REJECTED' must not be used; mark 'returned "
        "for revision'. The design review package shall be circulated a minimum "
        "of 10 working days before the review.",
        "REJECTED",
        "The design submission was REJECTED at the review meeting.",
    ),
]


@pytest.mark.parametrize("src,procedure,status,answer", _PROC_CASES)
def test_advisory_is_built_from_the_projects_own_procedure(src, procedure, status, answer):
    out = _standards_advisory(answer, question=_PRC_ASK, rag_sys_msg=_rag(src, procedure))
    assert out.startswith(answer)                       # answer preserved, never blocked
    assert "Standards note" in out
    assert "not blocking" in out.lower()
    assert src in out                                   # cites the project's own document
    assert status in out                                # names the status that doc forbids
    # the other project's forbidden status is never borrowed
    other = "REJECTED" if status == "APPROVED" else "APPROVED"
    assert other not in out
    # no shipped rule text
    assert "design review and acceptance procedure" not in out
    assert "contractually prohibited" not in out


@pytest.mark.parametrize("answer", [
    _DEVIATION,
    "The design submission was REJECTED at the review.",
])
def test_no_project_procedure_leaves_the_answer_untouched(answer):
    # Nothing found, nothing added: with the project's procedure not among the
    # retrieved documents, the answer goes back untouched. Saying a procedure
    # "cannot be found" is the model's own answer when the user asks for it, not
    # a line this code bolts onto an unrelated answer.
    out = _standards_advisory(answer, question=_PRC_ASK, rag_sys_msg=None)
    assert out == answer


_PERIOD_PROC = (
    "Project A Design Review Procedure.pdf",
    "The design review package shall be distributed at least 7 calendar days "
    "before the workshop.",
)


@pytest.mark.parametrize("answer,flagged", [
    # A shorter period in a sentence about the review package → flagged, cited.
    ("The design review package was distributed 3 days before the workshop.", True),
    # A smaller "N days before" about something else (a curing time) → untouched.
    ("The approved design drawing must cure 2 days before striking the formwork.", False),
])
def test_review_period_flags_only_the_review_package_sentence(answer, flagged):
    src, proc = _PERIOD_PROC
    out = _standards_advisory(answer, question=_PRC_ASK, rag_sys_msg=_rag(src, proc))
    if flagged:
        assert out.startswith(answer)
        assert "Standards note" in out
        assert src in out
        assert "states 3" in out
    else:
        # nothing in the project's procedure matched this answer → untouched
        assert out == answer


@pytest.mark.parametrize("answer", [
    "The RFI was issued to the engineer for the pier reinforcement query.",
    "The monthly progress report was submitted to the client on time.",
])
def test_answer_without_a_design_status_claim_is_untouched(answer):
    # No design-document status claim in the answer → nothing is checked or
    # appended, even with the procedure retrieved.
    out = _standards_advisory(
        answer, question=_PRC_ASK,
        rag_sys_msg=_rag(_PROC_CASES[0][0], _PROC_CASES[0][1]),
    )
    assert out == answer


# Direct reader test: the rule is whatever the document states, read verbatim.
@pytest.mark.parametrize("text,forbidden,period", [
    (_PROC_CASES[0][1], "APPROVED", (7, "calendar")),
    (_PROC_CASES[1][1], "REJECTED", (10, "working")),
])
def test_design_review_rule_from_text_reads_only_what_the_doc_states(text, forbidden, period):
    from app.core.construction_knowledge import design_review_rule_from_text
    rule = design_review_rule_from_text(text)
    assert forbidden in rule["forbidden_statuses"]
    assert rule["review_period"] == period


@pytest.mark.parametrize("text", [
    "The site diary records the weather and the labour on site each day.",
    "The RFI register lists every request for information and its status.",
])
def test_design_review_rule_absent_when_doc_states_none(text):
    from app.core.construction_knowledge import design_review_rule_from_text
    rule = design_review_rule_from_text(text)
    assert rule["forbidden_statuses"] == []
    assert rule["review_period"] is None
