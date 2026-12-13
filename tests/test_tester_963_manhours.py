"""Tester finding D-b on PR 963 (TESTER_963_live_44521d9): a man-hour series
is declared in man-hours, so "man-hour", "mh" and clock hours read, and a
count is refused naming the unit wanted. Every figure is invented for the test.
"""
from __future__ import annotations

import pytest

from app.agents.driver import sheet as ws


def _manhours(unit, figures):
    givens = [{"id": f"g{i}", "value": v, "unit": unit} for i, v in enumerate(figures, start=1)]
    s, problems = ws.apply_update(ws.new_sheet("t1", "q"), {"givens": givens, "plan": [
        {"id": "s1", "entry": "formula:manhours_scurve", "output": "cum_actual_pct",
         "inputs": {"planned_mh": ["g1", "g2", "g3", "g4"], "actual_mh": ["g5", "g6"]}}]})
    assert problems == []
    return ws._step(ws.run_step(s, "s1", "c1"), "s1")


@pytest.mark.parametrize("unit", ["man-hour", "mh", "h"])
@pytest.mark.parametrize("figures,actual_pct", [((100, 200, 300, 400, 90, 150), 24.0),
                                                ((50, 50, 100, 200, 40, 70), 27.5)])
def test_a_man_hour_series_reads_man_hours(unit, figures, actual_pct):
    step = _manhours(unit, figures)
    assert step["status"] == "done", step.get("error")
    assert step["result"]["value"] == pytest.approx(actual_pct)


@pytest.mark.parametrize("figures", [(100, 200, 300, 400, 90, 150), (50, 50, 100, 200, 40, 70)])
def test_a_count_on_a_man_hour_series_is_refused_naming_the_unit_wanted(figures):
    step = _manhours("count", figures)
    assert step["status"] == "failed"
    assert "is a labour effort in man-hour" in step["error"]
    assert f"{figures[0]} count is a count" in step["error"]
    assert "wrong_unit" not in step["error"]
