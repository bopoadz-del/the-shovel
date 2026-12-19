"""Every calculator name a hat offers is a DECLARED calculator, and the five
procedure-rule actions (document number, critical-rules gate, NCR next
status, design status, review timeline) answer through the real tool
dispatch instead of 'unknown calculation'.

The old guard checked ``resolve_binding``, which also resolves plain
``construction_knowledge`` functions by bare name, so a name could pass it
and still be unknown to ``construction_calc``. The guard here reads what
``construction_calc`` actually runs: ``formula_registry.calculators()``.

Every input is built by the test; each decision is checked with two inputs.
"""
from __future__ import annotations

import asyncio
import glob
import json

import pytest

import app.agents.runtime as rt
from app.lib import formula_registry
from tests import design_review_procedures as _drp


def _agent():
    return rt.Agent(name="u1", description="u1", system_prompt="u1",
                    allowed_blocks=["construction"])


def _dispatch(name: str, args: dict) -> dict:
    tc = {"id": "c1", "function": {"name": name, "arguments": json.dumps(args)}}
    return asyncio.run(_agent()._run_tool_call(tc))


def _calc(calculation: str, params: dict) -> dict:
    out = _dispatch("construction_calc", {"calculation": calculation, "params": params})
    return out["result"] if isinstance(out.get("result"), dict) else out


def _manifest_calc_names() -> set:
    names = set()
    for path in glob.glob("app/agents/manifests/*.json"):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        for action in data.get("allowed_actions") or []:
            if str(action).startswith("construction_calc:"):
                names.add(str(action).split(":", 1)[1])
    return names


# -- the general guard ---------------------------------------------------

def test_every_manifest_calculator_action_is_a_declared_calculator():
    names = _manifest_calc_names()
    assert names, "no construction_calc:<name> action found in any manifest"
    missing = sorted(names - set(formula_registry.calculators()))
    assert not missing, f"offered as construction_calc but not declared: {missing}"


def test_every_hat_calc_alias_target_is_a_declared_calculator():
    missing = sorted({calc for calc in rt._HAT_CALC_ALIASES.values()}
                     - set(formula_registry.calculators()))
    assert not missing, f"alias targets not declared as calculators: {missing}"


@pytest.mark.parametrize("name, owner", [
    ("generate_doc_number", "contracts"),
    ("enforce_critical_rules", "contracts"),
    ("next_ncr_status", "contracts"),
    ("validate_design_status", "qaqc"),
    ("check_review_timeline", "qaqc"),
])
def test_each_rule_action_is_declared_with_its_owner(name, owner):
    spec = formula_registry.get(name)
    assert spec is not None and spec.owner == owner
    assert spec.display_name and spec.description


def test_the_manifest_binding_names_the_declared_function():
    from app.agents.formulas import resolve_binding
    for path in ("app/agents/manifests/fork.hat.contracts.json",
                 "app/agents/manifests/fork.hat.qaqc.json"):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        for f in data.get("formulas") or []:
            spec = formula_registry.get(f["id"])
            if spec is None or not f.get("implemented_by"):
                continue
            assert resolve_binding(f["implemented_by"]) is spec.fn, f["id"]


# -- each action through the real construction_calc dispatch -------------

@pytest.mark.parametrize("params, number", [
    ({"doc_type": "NCR", "sequence": 7, "year": 2025}, "NCR-2025-007"),
    ({"doc_type": "rfi", "sequence": 42}, "RFI-0042"),
])
def test_document_number_through_dispatch(params, number):
    env = _calc("generate_doc_number", params)
    assert env["status"] == "success", env
    assert env["result"]["document_number"] == number


# Two unrelated procedures, written for this test (19 Dec, Job 4b: the check
# reads the caller's procedure text; no procedure is shipped).
_PROC_A = ("Design review procedure. The status word 'APPROVED' is not permitted on "
           "design documents; the reviewer returns them as accepted.")
_PROC_B = ("Drawing review: do not use the word 'REJECTED' on a design drawing status; "
           "return it as revise and resubmit.")
_DOC = "The drawing package is APPROVED; the earlier issue was not rejected outright."
_DOC_PLAIN = "The drawing package is APPROVED for construction."


@pytest.mark.parametrize("procedure, word", [
    (_PROC_A, "APPROVED"),
    (_PROC_B, "REJECTED"),
])
def test_critical_rules_gate_through_dispatch_names_its_own_procedure(procedure, word):
    env = _calc("enforce_critical_rules", {"document_text": _DOC, "procedure_text": procedure})
    assert env["status"] == "success", env
    result = env["result"]
    assert result["compliant"] is False
    assert [v["status"] for v in result["violations"]] == [word]
    assert result["procedure_rule"]["forbidden_statuses"] == [word]


@pytest.mark.parametrize("procedure, compliant", [
    (_PROC_A, False),
    (_PROC_B, True),
])
def test_two_procedures_give_two_verdicts_on_one_text(procedure, compliant):
    env = _calc("enforce_critical_rules",
                {"document_text": _DOC_PLAIN, "procedure_text": procedure})
    assert env["status"] == "success", env
    assert env["result"]["compliant"] is compliant
    assert env["result"]["violation_count"] == (0 if compliant else 1)


@pytest.mark.parametrize("params", [
    {"document_text": _DOC_PLAIN},
    {"document_text": _DOC_PLAIN, "procedure_text": "   "},
])
def test_critical_rules_gate_without_a_procedure_asks_for_it(params):
    env = _calc("enforce_critical_rules", params)
    assert env["status"] == "needs_input", env
    assert "procedure_text" in str(env.get("missing") or env.get("needs_input") or env)
    assert "violations" not in (env.get("result") or {})


@pytest.mark.parametrize("procedure, wants", [
    ("   ", "needs_input"),
    ("Site induction is held on the first morning for every new worker.", None),
])
def test_enforce_critical_rules_declaration_refuses_without_a_checkable_procedure(
        procedure, wants):
    from app.agents.hats.contracts.formulas.document_rules import enforce_critical_rules
    out = enforce_critical_rules(_DOC_PLAIN, procedure)
    assert isinstance(out.get("error"), str) and out["error"]
    assert "violations" not in out
    assert ("needs_input" in out) is (wants is not None)
    if wants:
        assert out["needs_input"] == ["procedure_text"]


@pytest.mark.parametrize("given, following, done", [
    ("raised", "ACKNOWLEDGED", False),
    ("Verifying", "CLOSED", False),
    ("CLOSED", None, True),
])
def test_ncr_next_status_through_dispatch(given, following, done):
    env = _calc("next_ncr_status", {"ncr_status": given})
    assert env["status"] == "success", env
    assert env["result"]["next_status"] == following
    assert env["result"]["workflow_complete"] is done


@pytest.mark.parametrize("given", ["banana", "OPENED"])
def test_an_unknown_ncr_status_is_an_error_not_a_blank_answer(given):
    env = _calc("next_ncr_status", {"ncr_status": given})
    assert env["status"] == "error"
    assert given in env["error"] and "RAISED" in env["error"]


# 19 Dec (Job 4c): the design-review rule is the project's own procedure
# text, given by the caller; the same status (or dates) under two unrelated
# procedures gives two verdicts, and no procedure text is asked for.
@pytest.mark.parametrize("given, refuses, allows", [
    ("approved", _drp.FORBIDS_APPROVED, _drp.FORBIDS_REJECTED),
    ("for comment", _drp.LISTS_IFC_IFR_IFI, _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF),
])
def test_design_status_through_dispatch(given, refuses, allows):
    for procedure, valid in ((refuses, False), (allows, True)):
        env = _calc("validate_design_status", {"design_status": given, "procedure_text": procedure})
        assert env["status"] == "success", env
        assert env["result"]["valid"] is valid


@pytest.mark.parametrize("dist, workshop, days, fails, meets", [
    ("2026-03-01", "2026-03-05", 4, _drp.PERIOD_7_CALENDAR, _drp.PERIOD_3_CALENDAR),
    ("2026-03-01", "2026-03-10", 9, _drp.PERIOD_14_CALENDAR, _drp.PERIOD_7_CALENDAR),
])
def test_review_timeline_through_dispatch(dist, workshop, days, fails, meets):
    for procedure, compliant in ((fails, False), (meets, True)):
        env = _calc("check_review_timeline",
                    {"distribution_date": dist, "workshop_date": workshop,
                     "procedure_text": procedure})
        assert env["status"] == "success", env
        assert env["result"]["distribution_period_days"] == days
        assert env["result"]["compliant"] is compliant


@pytest.mark.parametrize("calculation, params", [
    ("validate_design_status", {"design_status": "approved"}),
    ("check_review_timeline", {"distribution_date": "2026-03-01", "workshop_date": "2026-03-10"}),
])
def test_a_design_review_check_without_a_procedure_asks_for_it(calculation, params):
    env = _calc(calculation, params)
    assert env["status"] == "needs_input", env
    assert env["missing"] == ["procedure_text"]
    assert "result" not in env


@pytest.mark.parametrize("dist, workshop", [
    ("March 1", "2026-03-10"),
    ("2026-03-01", "next week"),
])
def test_an_unreadable_date_is_an_error(dist, workshop):
    env = _calc("check_review_timeline",
                {"distribution_date": dist, "workshop_date": workshop,
                 "procedure_text": _drp.PERIOD_7_CALENDAR})
    assert env["status"] == "error"
    assert "YYYY-MM-DD" in env["error"]


# -- the two hat aliases through the real dispatch -----------------------

@pytest.mark.parametrize("procedure, compliant", [
    (_PROC_A, False),
    (_PROC_B, True),
])
def test_compliance_gate_checker_alias(procedure, compliant):
    out = _dispatch("compliance_gate_checker",
                    {"params": {"document_text": _DOC_PLAIN, "procedure_text": procedure}})
    assert out["ok"], out
    assert out["result"]["aliased_to"] == "construction_calc:enforce_critical_rules"
    assert out["result"]["result"]["compliant"] is compliant


@pytest.mark.parametrize("given, following", [
    ("APPROVED", "IMPLEMENTING"),
    ("acknowledged", "DISPOSITION_PROPOSED"),
])
def test_ncr_tracker_alias(given, following):
    out = _dispatch("ncr_tracker", {"params": {"ncr_status": given}})
    assert out["ok"], out
    assert out["result"]["aliased_to"] == "construction_calc:next_ncr_status"
    assert out["result"]["result"]["next_status"] == following


# -- the rule functions themselves are unchanged -------------------------

@pytest.mark.parametrize("doc, seq, number, status, procedure, valid, ncr, following", [
    ("VO", 15, "VO-015", "APPROVED", _drp.FORBIDS_APPROVED, False, "CLOSED", None),
    ("JR", 3, "JR-0003", "ACCEPTANCE", _drp.LISTS_COMMENT_ACCEPTANCE_BUYOFF, True,
     "RAISED", "ACKNOWLEDGED"),
])
def test_the_knowledge_functions_keep_their_own_contract(doc, seq, number, status, procedure,
                                                          valid, ncr, following):
    from app.core import construction_knowledge as ck
    assert ck.generate_doc_number(doc, seq) == number
    ok, message = ck.validate_design_status(status, procedure)
    assert ok is valid and isinstance(message, str)
    # a procedure that states no status rule gives no verdict
    ok, message = ck.validate_design_status(status, _drp.STATES_NO_RULE)
    assert ok is None and message
    assert ck.next_ncr_status(ncr) == following
    assert isinstance(ck.enforce_critical_rules("approved design drawing", _PROC_A), list)


# -- the declarations' own input handling ---------------------------------

@pytest.mark.parametrize("given, following", [
    ("disposition proposed", "DISPOSITION_REVIEWED"),
    ("Disposition-Reviewed", "APPROVED"),
])
def test_an_ncr_status_written_with_spaces_or_hyphens_is_read(given, following):
    env = _calc("next_ncr_status", {"ncr_status": given})
    assert env["status"] == "success", env
    assert env["result"]["next_status"] == following


@pytest.mark.parametrize("dist, workshop, days", [
    (" 2026-05-01 ", "2026-05-09", 8),
    ("2026-05-01", " 2026-05-16 ", 15),
])
def test_review_dates_with_surrounding_spaces_are_read(dist, workshop, days):
    from app.agents.hats.qaqc.formulas.design_review_rules import check_review_timeline
    out = check_review_timeline(dist, workshop, _drp.PERIOD_7_CALENDAR)
    assert out["distribution_period_days"] == days
    assert "error" not in out


@pytest.mark.parametrize("blank", ["   ", "\t"])
def test_a_blank_rule_input_is_an_error_never_a_verdict(blank):
    from app.agents.hats.contracts.formulas import document_rules as dr
    from app.agents.hats.qaqc.formulas import design_review_rules as qr
    for out in (dr.generate_doc_number(blank, 3), dr.enforce_critical_rules(blank, _PROC_A),
                dr.next_ncr_status(blank),
                qr.validate_design_status(blank, _drp.FORBIDS_APPROVED),
                qr.validate_design_status("APPROVED", blank),
                qr.check_review_timeline("2026-03-01", "2026-03-10", blank)):
        assert isinstance(out.get("error"), str) and out["error"], out
        assert "valid" not in out and "compliant" not in out, out


# -- a truly unknown name still answers 'unknown calculation' -------------

@pytest.mark.parametrize("name", ["zz_no_such_formula", "flux_capacitor_rating"])
def test_a_truly_unknown_calculation_is_still_unknown_through_dispatch(name):
    assert name not in formula_registry.calculators()
    out = _calc(name, {})
    assert out.get("status") == "error", out
    assert "Unknown calculation" in str(out.get("error")), out
    assert name in str(out.get("error")), out
