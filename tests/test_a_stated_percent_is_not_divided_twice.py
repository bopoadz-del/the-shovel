"""A figure the user wrote as a percentage is not divided by 100 twice.

Lane 5 on 9c1d155: "bulking 150%" ran as 1.5% (240 m3 -> 243.6 m3). The model
passed 1.5 (150% already as a fraction); the input was declared as a fraction
from 0 to 1, so 1.5 was out of range and the percent rule read it as a bare
percentage and divided again.

Owner's policy 12 Dec 2026 (C3, P4): bulking is a factor, bulking_factor,
1.25 for +25 percent, from 1 to 2. A figure under it is the multiplier as
written: it is never divided by 100 (not once, not twice), and a figure
outside 1 to 2 (150, "150%", a bare 25) is refused by the range, never read
as a percentage. Invented pit dimensions (bank 10 x 8 x 3 = 240 m3).
"""
import pytest

from app.lib import construction_formulas as cf

ASK = "Pit 10 x 8 x 3 m, bulking 150%. Loose volume?"
DIMS = {"length_m": 10, "width_m": 8, "depth_m": 3}


@pytest.mark.parametrize("text, value, shown", [
    (ASK, 150, "(150)"),
    ("Pit 10 x 8 x 3 m, bulking 130%. Loose volume?", 130, "(130)"),
])
def test_a_percentage_under_the_factor_is_refused_by_range_not_shrunk(text, value, shown):
    out = cf.run_calculation("excavation_volume", {"text": text, **DIMS, "bulking_factor": value})
    assert out["status"] == "error", (value, out)
    assert shown in out["error"] and "1 to 2" in out["error"], out["error"]
    assert "loose_volume_m3" not in (out.get("result") or {})


@pytest.mark.parametrize("text, value", [
    (ASK, "150%"),
    ("Pit 10 x 8 x 3 m, bulking 130%. Loose volume?", "130%"),
])
def test_a_percentage_of_a_whole_or_more_on_the_factor_is_refused_with_its_reason(text, value):
    out = cf.run_calculation("excavation_volume", {"text": text, **DIMS, "bulking_factor": value})
    assert out["status"] == "error", (value, out)
    assert "that much more or that much of the whole" in out["error"], out["error"]
    assert "loose_volume_m3" not in (out.get("result") or {})


# 240 x 1.25 = 300 and 240 x 1.4 = 336: a percentage written with its sign
@pytest.mark.parametrize("written, loose", [("25%", 300.0), ("40 %", 336.0)])
def test_a_percentage_written_with_its_sign_reads_as_the_bulking_factor(written, loose):
    out = cf.run_calculation("excavation_volume", {"text": f"Pit 10 x 8 x 3 m, bulking {written}.",
                                                   **DIMS, "bulking_factor": written})
    assert out["status"] == "success", (written, out)
    assert round(out["result"]["loose_volume_m3"], 1) == loose


# 240 x 1.5 = 360 and 240 x 1.25 = 300: the multiplier, not 1.5% or 1.25%
@pytest.mark.parametrize("value, loose", [(1.5, 360.0), (1.25, 300.0), ("1.25", 300.0)])
def test_a_factor_is_taken_as_written_never_divided(value, loose):
    out = cf.run_calculation("excavation_volume", {"text": f"Pit 10 x 8 x 3 m, bulking factor {value}.",
                                                   **DIMS, "bulking_factor": value})
    assert out["status"] == "success", (value, out)
    assert round(out["result"]["loose_volume_m3"], 1) == loose


# the same bulking written as the factor: 240 x 1.25 = 300, 240 x 1.4 = 336
@pytest.mark.parametrize("bare, factor, loose", [(25, 1.25, 300.0), (40, 1.4, 336.0)])
def test_a_bare_percentage_with_no_percent_sign_is_refused_not_read_as_one(bare, factor, loose):
    out = cf.run_calculation("excavation_volume", {"text": f"Pit 10 x 8 x 3 m, bulking {bare}.", **DIMS, "bulking_factor": bare})
    assert out["status"] == "error", out
    assert f"({bare})" in out["error"] and "1 to 2" in out["error"], out["error"]
    assert "loose_volume_m3" not in (out.get("result") or {})
    out = cf.run_calculation("excavation_volume", {"text": f"Pit 10 x 8 x 3 m, bulking factor {factor}.", **DIMS, "bulking_factor": factor})
    assert out["status"] == "success" and round(out["result"]["loose_volume_m3"], 1) == loose


@pytest.mark.parametrize("percent", [25, 30])
def test_a_bulking_percent_is_refused_by_name(percent):
    out = cf.run_calculation("excavation_volume", {**DIMS, "bulking_percent": percent})
    assert out["status"] == "error", out
    assert "bulking_percent is not taken" in out["error"] and "bulking_factor" in out["error"]


def test_stated_percents_are_read_from_the_words():
    assert cf._stated_percents("bulking 150%, waste 12.5 %, 10 per cent, 5 percent") == frozenset({150.0, 12.5, 10.0, 5.0})
