"""Formula Layer 1, batch 15 (exam 5): the five procedure-rule calculators
that joined the registry on 19 Nov (U-1, #470) -- document number,
critical-rules gate, NCR next status, design status check, design review
timeline check.

These are rule checks with text / status inputs and boolean / string
outputs, not physical formulas, so there is no U (unit) case: the U kind
converts lengths, areas and stresses only, and none of these inputs carries
a physical unit.  The three other kinds stand:

  T  typical -- a normal input and the rule's expected verdict, worked by
     hand from the rule text;
  M  one required input missing -- the calculator must ASK for it by the
     input's declared label and must NOT return the verdict;
  B  boundary -- a value on the rule's limit, a value past it, or an input
     the rule cannot read.

Every expected value is derived by hand from the rule function and written
in the comment beside its parametrize row; none was copied from the
product's output.

  * document number     the register templates: RFI/IR/JR/PR/WP pad to 4,
                        NCR/PDN take an optional year then pad to 3, and the
                        rest (VO/RFM/DD, plus any unknown type) pad to 3;
                        an unknown type falls back to ``TYPE-0000`` with a
                        4-digit pad.
  * critical-rules gate the single rule: the word APPROVED (or approval)
                        in text that also carries a design-context keyword
                        (design / drawing / package / review / consultant /
                        architect / engineer / document) is one violation.
  * NCR next status     the fixed workflow RAISED -> ACKNOWLEDGED ->
                        DISPOSITION_PROPOSED -> DISPOSITION_REVIEWED ->
                        APPROVED -> IMPLEMENTING -> VERIFYING -> CLOSED;
                        CLOSED has no next step.
  * design status       19 Dec (Job 4c): no shipped status set. The rule is
                        the project's own design-review procedure text, given
                        by the caller as procedure_text: a status it forbids
                        is invalid; where it lists the statuses, one outside
                        the list is invalid; spaces, hyphens and underscores
                        read alike; no procedure text is asked for.
  * review timeline     period = workshop - distribution in calendar days,
                        checked against the minimum the caller's procedure
                        text states (19 Dec, Job 4c: no shipped 7/14 days);
                        a period in working days is not judged; an
                        unparseable date is an error.

All inputs are invented; no project, person or document is named.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation
from tests import design_review_procedures as _drp


def _ok(name: str, params: dict) -> dict:
    env = run_calculation(name, params)
    assert env.get("status") == "success", env
    return env["result"]


def _asks(name: str, params: dict, missing: str, withheld: tuple[str, ...]) -> dict:
    """The call must ask for ``missing`` (by its declared label) and withhold
    every key in ``withheld`` -- it must not return the verdict it could not
    have formed without the input."""
    env = run_calculation(name, params)
    assert env.get("status") in ("needs_input", "error"), env
    text = " ".join(str(env.get(k) or "") for k in ("error", "question", "message", "note"))
    text += " " + " ".join(str(m) for m in (env.get("missing") or []))
    assert missing.lower() in text.lower(), (missing, env)
    result = env.get("result") or {}
    for key in withheld:
        assert result.get(key) is None, (key, env)
    return env


def _refuses(name: str, params: dict, withheld: tuple[str, ...]) -> dict:
    """A refusal: not success, no verdict in the withheld keys, no exception."""
    env = run_calculation(name, params)
    assert env.get("status") != "success", env
    result = env.get("result") or {}
    for key in withheld:
        assert result.get(key) is None, (key, env)
    return env


# ---------------------------------------------------------------- G1 document number
G1 = "generate_doc_number"
_G1_OUT = ("document_number", "doc_type")


@pytest.mark.parametrize("doc_type, sequence, year, number", [
    ("RFI", 42, None, "RFI-0042"),        # RFI pads to 4, no year
    ("NCR", 1, 2024, "NCR-2024-001"),     # NCR takes the year, pads to 3
    ("VO", 15, None, "VO-015"),           # VO pads to 3, no year
    ("DD", 23, None, "DD-023"),           # DD pads to 3
    ("WP", 7, None, "WP-0007"),           # WP pads to 4
])
def test_g1_t(doc_type, sequence, year, number):
    params = {"doc_type": doc_type, "sequence": sequence}
    if year is not None:
        params["year"] = year
    assert _ok(G1, params)["document_number"] == number


@pytest.mark.parametrize("missing", ["document type", "sequence number"])
def test_g1_m(missing):
    if missing == "document type":
        params = {"sequence": 42}
    else:
        params = {"doc_type": "RFI"}
    _asks(G1, params, missing, _G1_OUT)


@pytest.mark.parametrize("sequence, number", [
    (1, "RFI-0001"),      # the declared floor (1) still pads to 4
    (99999, "RFI-99999"),  # the declared ceiling (99,999)
])
def test_g1_b_sequence_bounds(sequence, number):
    assert _ok(G1, {"doc_type": "RFI", "sequence": sequence})["document_number"] == number


@pytest.mark.parametrize("sequence", [0, -1, 100000])
def test_g1_b_past_declared_range_refused(sequence):
    _refuses(G1, {"doc_type": "RFI", "sequence": sequence}, _G1_OUT)


# ---------------------------------------------------------------- G2 critical-rules gate
G2 = "enforce_critical_rules"
_G2_OUT = ("compliant", "violation_count", "violations")


# 19 Dec, Job 4b: the gate checks the text against the procedure text the
# caller gives (no procedure is shipped). Two unrelated procedures, written here.
_G2_PROC_A = ("Design review procedure. The status word 'APPROVED' is not permitted on "
              "design documents.")
_G2_PROC_B = "Design drawing review: do not use the word 'REJECTED' on a drawing status."


@pytest.mark.parametrize("body, procedure, count", [
    ("The architect APPROVED the drawing package.", _G2_PROC_A, 1),
    ("The architect APPROVED the drawing package.", _G2_PROC_B, 0),
    ("The drawing was rejected by the engineer.", _G2_PROC_B, 1),
    ("Blockwork to grid C is complete.", _G2_PROC_A, 0),
])
def test_g2_t(body, procedure, count):
    r = _ok(G2, {"document_text": body, "procedure_text": procedure})
    assert r["violation_count"] == count
    assert r["compliant"] is (count == 0)


@pytest.mark.parametrize("body", [
    "The client approved the budget.",
    "Approval of the invoice is complete.",
])
def test_g2_b_a_word_the_procedure_does_not_forbid_is_not_flagged(body):
    r = _ok(G2, {"document_text": body, "procedure_text": _G2_PROC_B})
    assert r["violation_count"] == 0
    assert r["compliant"] is True


def test_g2_m_procedure():
    _asks(G2, {"document_text": "The drawing is APPROVED."}, "procedure text", _G2_OUT)


def test_g2_m():
    _asks(G2, {}, "document text", _G2_OUT)


# ---------------------------------------------------------------- G3 NCR next status
G3 = "next_ncr_status"
_G3_OUT = ("next_status",)


@pytest.mark.parametrize("current, following", [
    ("RAISED", "ACKNOWLEDGED"),            # first step of the workflow
    ("DISPOSITION_REVIEWED", "APPROVED"),  # middle step
    ("IMPLEMENTING", "VERIFYING"),         # near the end
])
def test_g3_t(current, following):
    r = _ok(G3, {"ncr_status": current})
    assert r["next_status"] == following
    assert r["workflow_complete"] is False


def test_g3_b_end_of_sequence():
    # CLOSED is the terminal step: there is no next status and the workflow
    # is flagged complete.
    r = _ok(G3, {"ncr_status": "CLOSED"})
    assert r["next_status"] is None
    assert r["workflow_complete"] is True


@pytest.mark.parametrize("status", ["BOGUS", "CL0SED"])
def test_g3_b_unknown_status_refused(status):
    _refuses(G3, {"ncr_status": status}, _G3_OUT)


def test_g3_m():
    _asks(G3, {}, "current NCR status", _G3_OUT)


# ---------------------------------------------------------------- G4 design status check
G4 = "validate_design_status"
_G4_OUT = ("valid",)


# Each status is given to two unrelated procedures: one that allows it and
# one that refuses it -- the verdict is the procedure's, not the word's.
@pytest.mark.parametrize("given, allows, refuses", [
    ("FOR_COMMENT", _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF, _drp.LISTS_IFC_IFR_IFI),
    # lowercase with a space reads as PENDING DEBRIEF in the list
    ("pending debrief", _drp.LISTS_PENDING_DEBRIEF, _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF),
    ("BUY_OFF", _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF, _drp.LISTS_PENDING_DEBRIEF),
])
def test_g4_t(given, allows, refuses):
    assert _ok(G4, {"design_status": given, "procedure_text": allows})["valid"] is True
    assert _ok(G4, {"design_status": given, "procedure_text": refuses})["valid"] is False


@pytest.mark.parametrize("given, refuses, named, allows", [
    # forbidden by name in one procedure, not forbidden by another
    ("APPROVED", _drp.FORBIDS_APPROVED, "APPROVED", _drp.FORBIDS_REJECTED),
    # sign-off reads as the procedure's SIGN-OFF
    ("sign-off", _drp.FORBIDS_SIGN_OFF, "SIGN-OFF", _drp.FORBIDS_APPROVED),
    # outside one procedure's list; another procedure forbids only REJECTED
    ("BOGUS", _drp.LISTS_IFC_IFR_IFI, "IFC, IFR, IFI", _drp.FORBIDS_REJECTED),
])
def test_g4_b_invalid_or_forbidden(given, refuses, named, allows):
    r = _ok(G4, {"design_status": given, "procedure_text": refuses})
    assert r["valid"] is False
    # the message names the procedure's own word(s), as the caller gave them
    assert named in r["message"]
    assert _ok(G4, {"design_status": given, "procedure_text": allows})["valid"] is True


def test_g4_m():
    _asks(G4, {"procedure_text": _drp.FORBIDS_APPROVED}, "design review status", _G4_OUT)


@pytest.mark.parametrize("params", [
    {"design_status": "APPROVED"},
    {"design_status": "FOR_COMMENT", "procedure_text": "   "},
])
def test_g4_m_procedure_text(params):
    # no procedure text: asked for, no verdict
    _asks(G4, params, "procedure_text", _G4_OUT)


def test_g4_b_procedure_states_no_status_rule():
    _refuses(G4, {"design_status": "APPROVED", "procedure_text": _drp.STATES_NO_RULE}, _G4_OUT)


# ---------------------------------------------------------------- G5 design review timeline
G5 = "check_review_timeline"
_G5_OUT = ("compliant", "distribution_period_days")


# The same dates meet one procedure's minimum and fail another's.
@pytest.mark.parametrize("dist, workshop, days, meets, fails", [
    ("2026-01-01", "2026-01-10", 9, _drp.PERIOD_7_CALENDAR, _drp.PERIOD_14_CALENDAR),
    ("2026-01-01", "2026-01-08", 7, _drp.PERIOD_7_CALENDAR, _drp.PERIOD_14_CALENDAR),  # on 7
    ("2026-01-01", "2026-01-04", 3, _drp.PERIOD_3_CALENDAR, _drp.PERIOD_7_CALENDAR),   # on 3
    ("2026-01-01", "2026-01-15", 14, _drp.PERIOD_14_CALENDAR, None),                   # on 14
])
def test_g5_t_compliant(dist, workshop, days, meets, fails):
    r = _ok(G5, {"distribution_date": dist, "workshop_date": workshop, "procedure_text": meets})
    assert r["distribution_period_days"] == days
    assert r["compliant"] is True
    if fails is not None:
        r = _ok(G5, {"distribution_date": dist, "workshop_date": workshop, "procedure_text": fails})
        assert r["distribution_period_days"] == days
        assert r["compliant"] is False


@pytest.mark.parametrize("dist, workshop, days, fails, meets", [
    ("2026-01-01", "2026-01-07", 6, _drp.PERIOD_7_CALENDAR, _drp.PERIOD_3_CALENDAR),
    ("2026-01-01", "2026-01-14", 13, _drp.PERIOD_14_CALENDAR, _drp.PERIOD_7_CALENDAR),
])
def test_g5_b_under_minimum(dist, workshop, days, fails, meets):
    r = _ok(G5, {"distribution_date": dist, "workshop_date": workshop, "procedure_text": fails})
    assert r["distribution_period_days"] == days
    assert r["compliant"] is False
    assert _ok(G5, {"distribution_date": dist, "workshop_date": workshop,
                    "procedure_text": meets})["compliant"] is True


@pytest.mark.parametrize("procedure", [_drp.PERIOD_3_CALENDAR, _drp.PERIOD_7_CALENDAR])
def test_g5_b_workshop_before_distribution_fails(procedure):
    r = _ok(G5, {"distribution_date": "2026-01-01", "workshop_date": "2025-12-25",
                 "procedure_text": procedure})
    assert r["distribution_period_days"] == -7
    assert r["compliant"] is False


@pytest.mark.parametrize("workshop, days", [
    ("2026-01-20", 19),
    ("2026-01-22", 21),
])
def test_g5_b_working_day_period_is_not_judged(workshop, days):
    # a period in working days: which days are working days is not stated,
    # so no verdict; the same dates under a calendar-day period are judged
    _refuses(G5, {"distribution_date": "2026-01-01", "workshop_date": workshop,
                  "procedure_text": _drp.PERIOD_10_WORKING}, ("compliant",))
    r = _ok(G5, {"distribution_date": "2026-01-01", "workshop_date": workshop,
                 "procedure_text": _drp.PERIOD_14_CALENDAR})
    assert r["distribution_period_days"] == days
    assert r["compliant"] is True


def test_g5_b_unparseable_date_refused():
    _refuses(G5, {"distribution_date": "1st April", "workshop_date": "2026-01-10",
                  "procedure_text": _drp.PERIOD_7_CALENDAR}, _G5_OUT)


def test_g5_b_procedure_states_no_period():
    _refuses(G5, {"distribution_date": "2026-01-01", "workshop_date": "2026-01-10",
                  "procedure_text": _drp.STATES_NO_RULE}, ("compliant",))


@pytest.mark.parametrize("missing", ["distribution date", "workshop date", "procedure_text"])
def test_g5_m(missing):
    params = {"distribution_date": "2026-01-01", "workshop_date": "2026-01-10",
              "procedure_text": _drp.PERIOD_7_CALENDAR}
    params.pop({"distribution date": "distribution_date", "workshop date": "workshop_date",
                "procedure_text": "procedure_text"}[missing])
    _asks(G5, params, missing, _G5_OUT)
