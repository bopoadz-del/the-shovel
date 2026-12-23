"""QA/QC hat: the design-review procedure checks, declared as calculators.

The manifest offers these two as formulas. They were plain functions in
``app.core.construction_knowledge`` with no declaration, so the calculator
path answered 'unknown calculation'. Each is declared here, through the same
``@formula`` mechanism every calculator uses, and answers from the rule
function it always meant -- no rule is restated here. Neither carries a
procedure of its own: the caller gives the project's procedure text.

The input is ``design_status``, not ``status``: ``status`` is an envelope
key the calculator path strips before binding.
"""
from __future__ import annotations

from datetime import date

from app.agents.hats.qaqc.results import qaqc_calculator
from app.core import construction_knowledge as _ck
from app.lib.formula_registry import Param, formula


_NEEDS_PROCEDURE = {"error": ("The project's design-review procedure text is needed; no "
                              "procedure is assumed."),
                    "needs_input": ["procedure_text"]}


@formula(
    owner='qaqc',
    display_name='Design status check',
    description=("Whether a status may be written on a design document under the project's own "
                 "design-review procedure text, given by the caller: a status that procedure "
                 "forbids, or one outside the statuses it lists, is not valid. It checks only "
                 "what the given procedure states; with no procedure text it asks for it."),
    inputs={
        'design_status': Param('-', label='design review status'),
        'procedure_text': Param('-', label="the project's design-review procedure text"),
        'forbidden_statuses': Param('-', label="status words the procedure forbids, as it writes them, commas between"),
        'allowed_statuses': Param('-', label="statuses the procedure lists for a design document, as it writes them, commas between"),
    },
    outputs={'design_status': '-', 'valid': '-', 'message': '-', 'primary_result': '-'},
    main_output='valid',
)
@qaqc_calculator
def validate_design_status(design_status: str, procedure_text: str,
                           forbidden_statuses: str = "", allowed_statuses: str = "") -> dict:
    given = str(design_status or "").strip()
    if not given:
        return {"error": "The design review status to check is needed."}
    if not str(procedure_text or "").strip():
        return dict(_NEEDS_PROCEDURE)
    rule, absent = _ck.design_review_rule_given(str(procedure_text), forbidden_statuses, allowed_statuses)
    if absent:
        return {"error": absent}
    valid, message = _ck.validate_design_status(given, str(procedure_text), rule)
    if valid is None:
        return {"error": message + (" When the procedure does state one, give its words in "
                                    "forbidden_statuses or allowed_statuses.")}
    # The verdict leads; a bare boolean is not read as a primary figure.
    return {"design_status": given, "valid": valid, "message": message,
            "primary_result": {"value": "valid" if valid else "not valid", "unit": "-",
                               "label": "design status check"}}


def _iso_date(value: str) -> date:
    return date.fromisoformat(str(value or "").strip())


@formula(
    owner='qaqc',
    display_name='Design review timeline check',
    description=('Whether the period between a design review package distribution and the '
                 "review workshop meets the distribution period the project's own design-review "
                 'procedure text, given by the caller, states. It checks only what the given '
                 'procedure states; with no procedure text it asks for it.'),
    inputs={
        'distribution_date': Param('-', label='distribution date (YYYY-MM-DD)'),
        'workshop_date': Param('-', label='workshop date (YYYY-MM-DD)'),
        'procedure_text': Param('-', label="the project's design-review procedure text"),
    },
    outputs={'compliant': '-', 'distribution_period_days': 'd', 'message': '-'},
    main_output='compliant',
)
@qaqc_calculator
def check_review_timeline(distribution_date: str, workshop_date: str,
                          procedure_text: str) -> dict:
    try:
        days = (_iso_date(workshop_date) - _iso_date(distribution_date)).days
    except ValueError:
        return {"error": (f"The dates must be written YYYY-MM-DD; got distribution "
                          f"'{distribution_date}' and workshop '{workshop_date}'.")}
    if not str(procedure_text or "").strip():
        return dict(_NEEDS_PROCEDURE)
    compliant, message = _ck.check_review_timeline(str(distribution_date).strip(),
                                                   str(workshop_date).strip(),
                                                   str(procedure_text))
    if compliant is None:
        return {"error": message, "distribution_period_days": days}
    return {"compliant": compliant, "distribution_period_days": days, "message": message}
