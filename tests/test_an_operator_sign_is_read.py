"""An arithmetic step's operator written as a sign or a word is read as the
operator it is; an operator that is none of them is refused in the same words
as before. Every figure below is invented for the test."""
import pytest

from app.agents.base.formulas.arithmetic import OPERATORS, arithmetic_step
from app.agents.driver import sheet as ws

WRITTEN = [("+", "add"), ("plus", "add"), ("-", "subtract"), ("\u2212", "subtract"), ("minus", "subtract"),
           ("*", "multiply"), ("x", "multiply"), ("\u00d7", "multiply"), ("times", "multiply"),
           ("/", "divide"), ("\u00f7", "divide"), ("over", "divide"), ("divided by", "divide")]


@pytest.mark.parametrize("a,b,a_unit,b_unit", [(2_100_000, 110_000, "SAR", "SAR"), (12.5, 2.5, "m", "m")])
@pytest.mark.parametrize("written,operator", WRITTEN)
def test_each_sign_and_word_gives_what_its_operator_gives(written, operator, a, b, a_unit, b_unit):
    assert arithmetic_step(written, a, b, a_unit, b_unit) == arithmetic_step(operator, a, b, a_unit, b_unit)
    assert arithmetic_step(f"  {written.upper()} ", a, b, a_unit, b_unit) == arithmetic_step(
        operator, a, b, a_unit, b_unit)


@pytest.mark.parametrize("written,a,b,b_unit,expected,unit", [("+", 2_100_000, 110_000, "SAR", 2_210_000, "SAR"),
                                                              ("divided by", 48, 4, "-", 12, "h")])
def test_a_sign_reaches_the_result_through_a_sheet_step(written, a, b, b_unit, expected, unit):
    s, problems = ws.apply_update(ws.new_sheet("t", "q"), {
        "givens": [{"id": "g1", "value": a, "unit": unit}],
        "plan": [{"id": "s1", "entry": "formula:arithmetic_step",
                  "inputs": {"operator": written, "a": "g1", "b": b, "a_unit": unit, "b_unit": b_unit}}]})
    assert problems == []
    step = ws.run_step(s, "s1", "c")["steps"][0]
    assert step["status"] == "done"
    assert (step["result"]["value"], step["result"]["unit"]) == (pytest.approx(expected), unit)


@pytest.mark.parametrize("written", ["modulo", "%"])
def test_an_unknown_operator_is_still_refused_in_the_same_words(written):
    assert arithmetic_step(written, 6, 3) == {"error": f"operator must be one of {', '.join(OPERATORS)}"}
