"""Tester round 14 on PR 963 (owner's policy 12 Dec, P4 and P6).

D43: text past the 400-digit or 400-exponent cap was read as its float, so a
figure that is not 0 but reads as 0 at float precision lost its sign and its
size: "-1e-401" passed "0 or more" and "1e-401" was refused as "given 0".
Such a figure is now refused by name as too small to read. D42: a fraction
whose terms run past 4,300 digits stopped with Python's own int-to-text
message; a fraction past 400 digits is now read at float precision, as text
past the same size is, and one that reads as 0 is refused by name."""
from __future__ import annotations

from fractions import Fraction

import pytest
import sympy

from app.blocks._knowledge import evaluate

_BITUMEN = {"bitumen_content": 4.45}
_TOO_SMALL = "is too small to read: a figure past 400 decimal places"


# ── D43 ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("typed", [
    "-1e-401", "1e-401", "-1e-10000000000000000000", "-0." + "0" * 450 + "1",
])
def test_text_too_small_to_read_is_refused_by_name_with_its_sign(typed):
    with pytest.raises(ValueError) as refused:
        evaluate("asphalt.theoretical_bitumen", tonnage_laid=typed, **_BITUMEN)
    message = str(refused.value)
    assert message.startswith(f"tonnage_laid {_TOO_SMALL}")
    assert f'(given "{typed}")' in message
    assert "given 0)" not in message


@pytest.mark.parametrize("rule_id,values,name", [
    ("asphalt.haul_ton_km", {"quantity_laid": "-1e-401", "average_haul_distance": 12}, "quantity_laid"),
    ("asphalt.material_overconsumption",
     {"actual_consumption": "-1e-401", "theoretical_consumption": 50}, "actual_consumption"),
    ("earthworks.compaction_water",
     {"daily_quantity": 100, "density": 2, "optimum_moisture": 10, "natural_moisture": "-1e-401"},
     "natural_moisture"),
])
def test_a_negative_past_the_cap_never_passes_zero_or_more(rule_id, values, name):
    with pytest.raises(ValueError, match=f"^{name} {_TOO_SMALL}"):
        evaluate(rule_id, **values)


@pytest.mark.parametrize("typed,reason", [
    # Inside the cap the exact figure is read: its sign is kept.
    ("-1e-399", "tonnage_laid must be at least 0 (given -0.0"),
    ("-1e-400", "tonnage_laid must be at least 0 (given -0.0"),
])
def test_inside_the_cap_the_exact_figure_is_checked(typed, reason):
    with pytest.raises(ValueError) as refused:
        evaluate("asphalt.theoretical_bitumen", tonnage_laid=typed, **_BITUMEN)
    assert str(refused.value).startswith(reason)


@pytest.mark.parametrize("typed,result", [
    # 0 with any exponent is 0, not a figure too small to read.
    ("0e1000000000000000000", 0.0),
    ("-0e-10000000000000000000", 0.0),
])
def test_zero_written_with_a_huge_exponent_is_zero(typed, result):
    assert evaluate("asphalt.theoretical_bitumen", tonnage_laid=typed, **_BITUMEN)["result"] == result


# ── D42 ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("tonnage,result", [
    # 3 + 1e-5000 t at 4.45 % reads at float precision as 3 t: 0.1335 t of bitumen.
    (Fraction(3 * 10**5000 + 1, 10**5000), 0.1335),
    # 1 + 1e-4400 t reads as 1 t: 0.0445 t.
    (Fraction(10**4400 + 1, 10**4400), 0.0445),
])
def test_a_fraction_past_the_cap_is_read_at_float_precision(tonnage, result):
    assert evaluate("asphalt.theoretical_bitumen", tonnage_laid=tonnage, **_BITUMEN)["result"] == result


@pytest.mark.parametrize("tonnage,digits", [
    (Fraction(-1, 10**5000), 5001),
    (sympy.Rational(1, 10**5000), 5001),
])
def test_a_fraction_too_small_to_read_is_refused_by_name(tonnage, digits):
    with pytest.raises(ValueError) as refused:
        evaluate("asphalt.theoretical_bitumen", tonnage_laid=tonnage, **_BITUMEN)
    message = str(refused.value)
    assert message.startswith(f"tonnage_laid {_TOO_SMALL}")
    assert f"a fraction whose denominator runs to about {digits} digits" in message
    assert "int_max_str_digits" not in message
