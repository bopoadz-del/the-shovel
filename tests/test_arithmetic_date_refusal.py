"""A date refused by arithmetic_step as not a number names formula:calendar_date_step.

The line is one sentence on the refusal from app.lib.source_labels.input_question.
Nothing is calculated and the date step is not called. Figures are invented.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation

_DATE_STEP = "formula:calendar_date_step"


def _run(a, b, operator="subtract"):
    return run_calculation("arithmetic_step", {"operator": operator, "a": a, "b": b})


@pytest.mark.parametrize("a,b", [
    ("2041-07-14", "2041-02-03"),
    ("2044-01-09", 3),
])
def test_a_date_refused_as_not_a_number_names_the_date_step(a, b):
    out = _run(a, b)
    reasons = [row.get("reason") for row in out.get("rejected") or [] if isinstance(row, dict)]
    text = str(out.get("error") or "")
    assert out.get("needs_input") is True, out
    assert out.get("status") != "success", out
    assert out.get("result") is None, out
    assert out.get("raised") is not True, out
    assert "not_a_number" in reasons
    assert _DATE_STEP in text
    assert text.count(_DATE_STEP) == 1


@pytest.mark.parametrize("a,b", [
    ("abc", 4),
    ("12,5", 3),
    ("1,25,000", 3),
])
def test_a_non_date_stays_not_a_number_without_the_date_step(a, b):
    out = _run(a, b, operator="add")
    reasons = [row.get("reason") for row in out.get("rejected") or [] if isinstance(row, dict)]
    text = str(out.get("error") or "")
    assert out.get("status") != "success", out
    assert "not_a_number" in reasons
    assert _DATE_STEP not in text
    assert "calendar_date_step" not in text


@pytest.mark.parametrize("operator,a,b,expect", [
    ("add", 2, 3, 5),
    ("multiply", 4, 5, 20),
])
def test_a_number_still_computes_exactly_as_before(operator, a, b, expect):
    out = _run(a, b, operator=operator)
    assert out["status"] == "success", out
    assert out["result"]["result"] == expect
    assert "calendar_date_step" not in str(out)
