"""Contracts hat: the procedure rule checks, declared as calculators.

The manifest offers these three as ``construction_calc:<name>``. They were
plain functions in ``app.core.construction_knowledge`` with no declaration,
so the calculator path answered 'unknown calculation'. Each is declared
here, through the same ``@formula`` mechanism every calculator uses, and
answers from the rule function it always meant -- no rule is restated here.
The design-review check carries no procedure of its own: the caller gives the
project's procedure text and only what that text states is checked.

Input names avoid ``text`` and ``status``: those are envelope keys the
calculator path strips before binding, so an input of that name never binds.
"""
from __future__ import annotations

from app.core import construction_knowledge as _ck
from app.lib.formula_registry import Param, formula


@formula(
    owner='contracts',
    display_name='Document number',
    description='The register number of a project document from its type and sequence number.',
    inputs={
        'doc_type': Param('-', label='document type'),
        'sequence': Param('count', 1, 99999, label='sequence number'),
        'year': Param('count', 1900, 2200, label='year'),
    },
    outputs={'document_number': '-', 'doc_type': '-'},
    main_output='document_number',
)
def generate_doc_number(doc_type: str, sequence: int, year: int | None = None) -> dict:
    kind = str(doc_type or "").strip()
    if not kind:
        return {"error": "A document type is needed (for example RFI, NCR or VO)."}
    return {"document_number": _ck.generate_doc_number(kind, int(sequence), year),
            "doc_type": kind.upper()}


@formula(
    owner='contracts',
    display_name='Design-review procedure check',
    description=("Checks a piece of document text against the project's own design-review "
                 "procedure text, given by the caller, and lists each status word that "
                 "procedure forbids on design documents and the text uses. It checks only "
                 "what the given procedure states; with no procedure text it asks for it."),
    inputs={
        'document_text': Param('-', label='document text'),
        'procedure_text': Param('-', label="the project's design-review procedure text"),
        'forbidden_statuses': Param('-', label="status words the procedure forbids, as it writes them, commas between"),
    },
    outputs={'compliant': '-', 'violation_count': '-', 'words_checked': '-',
             'violations': '-', 'procedure_rule': '-'},
    main_output='compliant',
)
def enforce_critical_rules(document_text: str, procedure_text: str,
                           forbidden_statuses: str = "") -> dict:
    body = str(document_text or "")
    if not body.strip():
        return {"error": "The document text to check is needed."}
    procedure = str(procedure_text or "")
    if not procedure.strip():
        return {"error": ("The project's design-review procedure text is needed; no "
                          "procedure is assumed."),
                "needs_input": ["procedure_text"]}
    rule, absent = _ck.design_review_rule_given(procedure, forbidden_statuses)
    if absent:
        return {"error": absent}
    rule = rule or _ck.design_review_rule_from_text(procedure)
    if not rule["forbidden_statuses"]:
        return {"error": ("The procedure text given states no status word that is forbidden "
                          "on design documents, so there is nothing to check the text "
                          "against. When the procedure does forbid one, give the words in "
                          "forbidden_statuses.")}
    violations = _ck.enforce_critical_rules(body, procedure, rule=rule)
    return {"compliant": not violations, "violation_count": len(violations),
            "words_checked": ", ".join(rule["forbidden_statuses"]),
            "violations": violations,
            "procedure_rule": {"forbidden_statuses": rule["forbidden_statuses"]}}


@formula(
    owner='contracts',
    display_name='NCR next status',
    description='The next step of the non-conformance (NCR) workflow after a given status.',
    inputs={'ncr_status': Param('-', label='current NCR status')},
    outputs={'current_status': '-', 'next_status': '-', 'workflow_complete': '-'},
    main_output='next_status',
)
def next_ncr_status(ncr_status: str) -> dict:
    current = str(ncr_status or "").strip().upper().replace(" ", "_").replace("-", "_")
    if current not in _ck.NCR_WORKFLOW_SEQUENCE:
        return {"error": (f"'{ncr_status}' is not an NCR workflow status. The workflow is: "
                          f"{' -> '.join(_ck.NCR_WORKFLOW_SEQUENCE)}.")}
    following = _ck.next_ncr_status(current)
    return {"current_status": current, "next_status": following,
            "workflow_complete": following is None}
