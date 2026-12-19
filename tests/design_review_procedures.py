"""Design-review procedure texts a caller gives the design-review checks.

19 Dec 2026 (Job 4c): ``validate_design_status`` and ``check_review_timeline``
carry no organisation's procedure; each reads the rule from the project's own
procedure text, which the caller passes as ``procedure_text``. These are
example texts of unrelated projects' procedures, written the way a procedure
document states its rule, so a test can give the same status word (or the
same pair of dates) to two procedures and see two different verdicts.
"""
from __future__ import annotations

# Status rules.
FORBIDS_APPROVED = (
    "Design review procedure. The status word 'APPROVED' is not permitted on design documents."
)
FORBIDS_REJECTED = (
    "Design drawing review: do not use the word 'REJECTED' on a drawing status."
)
FORBIDS_SIGN_OFF = (
    "Design review procedure: do not use the word 'SIGN-OFF' on a design document."
)
LISTS_COMMENT_ACCEPTANCE_BUYOFF = (
    "Design review procedure: the review statuses are FOR COMMENT, ACCEPTANCE and BUY-OFF. "
    "The word 'APPROVED' is not permitted on design documents."
)
LISTS_IFC_IFR_IFI = (
    "Design review procedure: the review statuses are IFC, IFR and IFI."
)
LISTS_PENDING_DEBRIEF = (
    "Design review procedure: the review statuses are PENDING DEBRIEF, RELEASED and SUPERSEDED."
)

# Distribution-period rules.
PERIOD_7_CALENDAR = (
    "Design review procedure: the package shall be distributed at least 7 calendar days "
    "before the workshop."
)
PERIOD_3_CALENDAR = (
    "Design review procedure: the package shall be distributed at least 3 calendar days "
    "before the workshop."
)
PERIOD_14_CALENDAR = (
    "Design review procedure: the package shall be distributed at least 14 calendar days "
    "before the workshop."
)
PERIOD_10_WORKING = (
    "Design review procedure: the package shall be distributed at least 10 working days "
    "before the workshop."
)

# A procedure that states no design-review rule at all.
STATES_NO_RULE = "Concrete pour procedure: the slab is cured for 7 days under wet hessian."


# One procedure that states a status list, a forbidden status and a period,
# for the registry-wide calculator tests that fill every text input: a
# procedure text input is a document the check reads, so it is filled with a
# procedure, not with a bare placeholder word that states no rule.
STATES_STATUSES_AND_PERIOD = (
    "Design review procedure: the review statuses are FOR COMMENT and ACCEPTANCE. "
    "The word 'APPROVED' is not permitted on design documents. The package shall be "
    "distributed at least 7 calendar days before the workshop."
)
