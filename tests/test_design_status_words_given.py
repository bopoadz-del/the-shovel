"""The design-review checks take the status words the caller read from the
procedure; the code checks that each stands in the text, then compares."""
import pytest

from app.agents.hats.contracts.formulas.document_rules import enforce_critical_rules
from app.agents.hats.qaqc.formulas.design_review_rules import validate_design_status

_SENTENCE = ("Drawings leave the reviewer with one of these only: {a}, {b}. "
             "{x} shall not be written on a design document.")
_LIST = "Never on a design submission:\n- `{x}`\n- `{y}`\nReturned as: {a}; {b}."


@pytest.mark.parametrize("text", [_SENTENCE, _LIST])
@pytest.mark.parametrize("a, b, x, y", [("FOR COMMENT", "REJECTED", "APPROVED", "SIGN_OFF"),
                                        ("RELEASED", "RETURNED", "PASSED", "CLEARED")])
def test_the_words_given_are_checked_whatever_the_wording(text, a, b, x, y):
    procedure = text.format(a=a, b=b, x=x, y=y)
    out = enforce_critical_rules(f"Sheet 12 is {x} for use.", procedure, x)
    assert out["compliant"] is False and out["violation_count"] == 1 and out["words_checked"] == x
    assert enforce_critical_rules(f"Sheet 12 is {a}.", procedure, x)["compliant"] is True
    assert validate_design_status(x, procedure, x, f"{a}, {b}")["valid"] is False
    assert validate_design_status(a.lower().replace(" ", "-"), procedure, x, [a, b])["valid"] is True
    assert validate_design_status("HELD", procedure, x, [a, b])["valid"] is False


@pytest.mark.parametrize("absent", ["WITHDRAWN", "VOID"])
def test_a_word_the_procedure_does_not_contain_is_named_and_nothing_is_judged(absent):
    procedure = _SENTENCE.format(a="FOR COMMENT", b="REJECTED", x="APPROVED")
    for out in (enforce_critical_rules("Sheet 12 is APPROVED.", procedure, f"APPROVED, {absent}"),
                validate_design_status("APPROVED", procedure, "", absent)):
        assert absent in out["error"] and "APPROVED" not in out["error"]
        assert "compliant" not in out and "valid" not in out


@pytest.mark.parametrize("procedure", ["Drawings: the site copy shall be blue.", "Design drawings are filed by discipline."])
def test_a_text_with_no_rule_says_where_to_give_the_words(procedure):
    assert "forbidden_statuses" in enforce_critical_rules("Sheet 12 is APPROVED.", procedure)["error"]
    assert "forbidden_statuses" in validate_design_status("APPROVED", procedure)["error"]
