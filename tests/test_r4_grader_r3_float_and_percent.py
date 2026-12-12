"""Grader r3 (12 Dec 2026) on the sheet 3 and sheet 2 policy PR.

* critical_path_float: the start float (LS - ES) and the finish float
  (LF - EF) are one activity's one total float, so dates where they disagree
  are refused by name with both floats shown (policy P6 and P10).
* the "write N for N percent" refusal writes N in full, not to 6 figures.
"""
from __future__ import annotations

import pytest

from app.agents.hats.planning.formulas import construction_formulas_planning as planning
from app.agents.hats.quantities.formulas import construction_formulas as quantities


@pytest.mark.parametrize("es, ef, ls, lf, start_float, finish_float", [
    (10, 20, 14, 30, "4", "10"),
    (5, 12, 8, 14, "3", "2"),
    (0, 10, 4, 13, "4", "3"),
    (0.5, 2.25, 1, 2.5, "0.5", "0.25"),
])
def test_critical_path_float_refuses_floats_that_disagree(es, ef, ls, lf, start_float, finish_float):
    out = planning.critical_path_float(early_start=es, early_finish=ef,
                                       late_start=ls, late_finish=lf)
    assert set(out) == {"error"}, out
    assert "inconsistent" in out["error"]
    assert f"= {start_float} but the finish float" in out["error"]
    assert out["error"].count(f"= {finish_float}.") == 1


@pytest.mark.parametrize("es, ef, ls, lf, total_float, critical", [
    (10, 20, 14, 24, 4.0, False),
    (10, 20, 10, 20, 0.0, True),
    (8.625, 8.625, 0, 0, -8.625, True),
    (0.1, 0.3, 0.2, 0.4, 0.1, False),
])
def test_critical_path_float_gives_the_float_when_the_dates_agree(es, ef, ls, lf, total_float, critical):
    out = planning.critical_path_float(early_start=es, early_finish=ef,
                                       late_start=ls, late_finish=lf)
    assert "error" not in out, out
    assert out["total_float"] == pytest.approx(total_float)
    assert out["consistency_check_lf_minus_ef"] == pytest.approx(total_float)
    assert out["is_critical"] is critical


@pytest.mark.parametrize("field, value, written", [
    ("waste_percent", 0.123456789, "12.3456789"),
    ("indirect_percent", 0.15, "15"),
    ("margin_percent", 0.075, "7.5"),
])
def test_percent_refusal_writes_the_percent_in_full(field, value, written):
    why = quantities._percent_refusal(field, value)
    assert why is not None
    assert f"write {written} for {written} percent." in why


@pytest.mark.parametrize("es, ef, ls, lf", [
    (10, 5, 10, 5),    # early finish before early start
    (0, 10, 12, 8),    # late finish before late start
])
def test_critical_path_float_refuses_a_finish_before_its_start(es, ef, ls, lf):
    out = planning.critical_path_float(early_start=es, early_finish=ef,
                                       late_start=ls, late_finish=lf)
    assert out == {"error": "finish dates must be >= the matching start dates."}
