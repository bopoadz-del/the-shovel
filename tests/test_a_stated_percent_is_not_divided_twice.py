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
from app.lib import construction_formulas as cf

ASK = "Pit 10 x 8 x 3 m, bulking 150%. Loose volume?"
DIMS = {"length_m": 10, "width_m": 8, "depth_m": 3}


def test_a_percentage_under_the_factor_is_refused_by_range_not_shrunk():
    for value in (150, "150%"):
        out = cf.run_calculation("excavation_volume", {"text": ASK, **DIMS, "bulking_factor": value})
        assert out["status"] == "error", (value, out)
        assert "(150)" in out["error"] and "1 to 2" in out["error"], out["error"]
        assert "loose_volume_m3" not in (out.get("result") or {})


def test_a_factor_is_taken_as_written_never_divided():
    # 240 x 1.5 = 360 and 240 x 1.25 = 300: the multiplier, not 1.5% or 1.25%
    for value, loose in ((1.5, 360.0), (1.25, 300.0), ("1.25", 300.0)):
        out = cf.run_calculation("excavation_volume", {"text": f"Pit 10 x 8 x 3 m, bulking factor {value}.",
                                                       **DIMS, "bulking_factor": value})
        assert out["status"] == "success", (value, out)
        assert round(out["result"]["loose_volume_m3"], 1) == loose


def test_a_bare_percentage_with_no_percent_sign_is_refused_not_read_as_one():
    out = cf.run_calculation("excavation_volume", {"text": "Pit 10 x 8 x 3 m, bulking 25.", **DIMS, "bulking_factor": 25})
    assert out["status"] == "error", out
    assert "(25)" in out["error"] and "1 to 2" in out["error"], out["error"]
    assert "loose_volume_m3" not in (out.get("result") or {})
    # the same bulking written as the factor: 240 x 1.25 = 300
    out = cf.run_calculation("excavation_volume", {"text": "Pit 10 x 8 x 3 m, bulking factor 1.25.", **DIMS, "bulking_factor": 1.25})
    assert out["status"] == "success" and round(out["result"]["loose_volume_m3"], 1) == 300.0


def test_a_bulking_percent_is_refused_by_name():
    out = cf.run_calculation("excavation_volume", {**DIMS, "bulking_percent": 25})
    assert out["status"] == "error", out
    assert "bulking_percent is not taken" in out["error"] and "bulking_factor" in out["error"]


def test_stated_percents_are_read_from_the_words():
    assert cf._stated_percents("bulking 150%, waste 12.5 %, 10 per cent, 5 percent") == frozenset({150.0, 12.5, 10.0, 5.0})
