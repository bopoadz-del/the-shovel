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


# Tester r8 (12 Dec 2026): the percent is written from the exact decimal typed,
# and the tender-weights refusal shows the sum in full.
from app.lib import formula_registry as registry  # noqa: E402
from app.agents.hats.procurement.formulas import construction_knowledge as tender  # noqa: E402


@pytest.mark.parametrize("fraction, written", [
    (0.15, "15"),
    (1e-13, "0.00000000001"),
    (0.123456789012345, "12.3456789012345"),
    (0.9999999999, "99.99999999"),
    (0.5, "50"),
])
def test_percent_from_fraction_writes_the_exact_percent(fraction, written):
    assert registry.percent_from_fraction(fraction) == written


@pytest.mark.parametrize("weights, total", [
    ({"price": 49.99999, "technical": 50}, "99.99999"),
    ({"price": 0.4999999, "technical": 0.5}, "0.9999999"),
    ({"price": 0.6, "technical": 0.3}, "0.9"),
    ({"price": 10.1, "technical": 20.2, "time": 30.3}, "60.6"),
    ({"price": 30, "technical": 30}, "60"),
])
def test_tender_weights_refusal_shows_the_sum_in_full(weights, total):
    _, ok, why = tender._fraction_weights(weights)
    assert ok is False
    assert why.startswith(f"the weights add to {total}: give weights in percent")


@pytest.mark.parametrize("weights, written", [
    ({"price": 1 - 1e-13, "commercial": 1e-13}, "commercial 0.00000000001"),
    ({"price": 0.6, "commercial": 0.4}, "price 60, commercial 40"),
])
def test_tender_weights_as_fractions_are_written_in_percent(weights, written):
    _, ok, why = tender._fraction_weights(weights)
    assert ok is False
    assert written in why


# Tester r9 (12 Dec 2026): evaluate_tender's score and amount refusals and the
# knowledge lines' fraction refusal show the figure exactly as typed.
from app.lib.construction_formulas import run_calculation  # noqa: E402
from app.blocks import _knowledge  # noqa: E402
from fractions import Fraction  # noqa: E402


def _error(env):
    return env.get("error") or (env.get("result") or {}).get("error") or ""


@pytest.mark.parametrize("score, shown", [
    (100.0000001, "100.0000001"),
    (-0.0000001234567, "-0.0000001234567"),
])
def test_tender_score_out_of_range_shows_the_score_typed(score, shown):
    bidders = [{"name": "A", "technical_score": score, "commercial_score": 70},
               {"name": "B", "technical_score": 70, "commercial_score": 90}]
    env = run_calculation("evaluate_tender", {"tenderers": bidders,
                                              "weights": {"technical": 50, "commercial": 50}})
    assert f"A's technical score {shown} is outside 0 to 100" in _error(env)
    assert tender.evaluate_tender is not None


@pytest.mark.parametrize("amount, shown", [
    (-123456.789, "-123456.789"),
    (-1234567.891, "-1234567.891"),
])
def test_tender_amount_refusal_shows_the_amount_typed(amount, shown):
    bidders = [{"name": "A", "technical_score": 80, "price": amount},
               {"name": "B", "technical_score": 70, "price": 1000}]
    env = run_calculation("evaluate_tender", {"tenderers": bidders,
                                              "weights": {"technical": 50, "price": 50}})
    assert f"A's price is {shown}" in _error(env)


@pytest.mark.parametrize("value, given, written", [
    (1e-13, "0.0000000000001", "0.00000000001"),
    (0.0000000016, "0.0000000016", "0.00000016"),
    (0.15, "0.15", "15"),
])
def test_knowledge_fraction_refusal_shows_the_figure_typed(value, given, written):
    with pytest.raises(Exception) as refused:
        _knowledge.evaluate("asphalt.bitumen_budget", tonnage_laid=1000, budget_allowance=value)
    text = str(refused.value)
    assert f"budget_allowance {given} reads as a fraction" in text
    assert f"write {written} for {written} percent" in text


# Tester r10 (12 Dec 2026): a bound set by other inputs (swelling B at most A,
# and at most A * C / 100) is worked out and shown from the figures typed.
@pytest.mark.parametrize("a, b, c, shown", [
    (2.1799999999996, 2.1799999999997, 100, "given B 2.1799999999997, A 2.1799999999996"),
    (1e-13, 1.6, 96, "given B 1.6, A 0.0000000000001"),
    (2.18, 2.1799999999997, 99.99999999998, "given B 2.1799999999997, A * C / 100 2.179999999999564"),
    (1e-11, 1e-11, 50, "A * C / 100 0.000000000005"),
])
def test_swelling_bound_refusal_shows_the_bound_typed(a, b, c, shown):
    with pytest.raises(Exception) as refused:
        _knowledge.evaluate("earthworks.swelling_factor", A=a, B=b, C=c)
    assert shown in str(refused.value)


@pytest.mark.parametrize("a, b, c", [(2.18, 1.6, 96), (2.0, 1.92, 96)])
def test_swelling_within_its_bounds_is_worked_out(a, b, c):
    result = _knowledge.evaluate("earthworks.swelling_factor", A=a, B=b, C=c)
    assert result is not None


# Tester r11 (12 Dec 2026): the bound is written with every digit, and the
# result is worked out from the same exact figures, so a B at its bound gives 1.
@pytest.mark.parametrize("a, b, c", [
    (2.180000000000001, 2.179999999999347, 99.99999999997),
    (2.1999999999999, 2.1999999999, 99.99999999),
])
def test_swelling_bound_is_written_with_every_digit(a, b, c):
    from fractions import Fraction
    exact = Fraction(repr(a)) * Fraction(repr(c)) / 100
    with pytest.raises(Exception) as refused:
        _knowledge.evaluate("earthworks.swelling_factor", A=a, B=b, C=c)
    text = str(refused.value)
    shown = text.split("A * C / 100 ")[-1].split(")")[0]
    assert Fraction(shown) == exact
    assert shown != repr(b)


@pytest.mark.parametrize("a, b, c, d", [
    (2.5, 2.45, 98, 1.0),
    (2.18, 2.18, 100, 1.0),
    (2.0, 1.0, 100, 2.0),
])
def test_swelling_factor_from_exact_figures(a, b, c, d):
    assert _knowledge.evaluate("earthworks.swelling_factor", A=a, B=b, C=c)["result"] == d


@pytest.mark.parametrize("weights, total", [
    ({"price": 99, "technical": 1e-30}, "99.000000000000000000000000000001"),
    ({"price": 1e20, "technical": 0.5}, "100000000000000000000.5"),
])
def test_tender_weights_sum_keeps_every_digit(weights, total):
    _, ok, why = tender._fraction_weights(weights)
    assert ok is False
    assert why.startswith(f"the weights add to {total}: give weights in percent")


# Tester r12 (12 Dec 2026): a figure is taken exactly as given, whole number,
# fraction or text, before it is worked out.
@pytest.mark.parametrize("given, exact", [
    (9007199254740995, (9007199254740995, 1)),
    ("9007199254740995", (9007199254740995, 1)),
    ("1.0000000000000000001", (10000000000000000001, 10000000000000000000)),
    (0.1, (1, 10)),
    ("2.5e3", (2500, 1)),
])
def test_exact_figure_takes_the_figure_as_given(given, exact):
    from fractions import Fraction
    figure = _knowledge._exact_figure(given)
    assert (int(figure.p), int(figure.q)) == exact
    assert _knowledge._exact_figure(Fraction(1, 3)) == registry_rational(1, 3)


def registry_rational(p, q):
    import sympy
    return sympy.Rational(p, q)


@pytest.mark.parametrize("given", ["1e-999999999", "1" * 450 + "e-300"])
def test_exact_figure_reads_overlong_text_at_float_precision(given):
    figure = _knowledge._exact_figure(given)
    assert float(figure) == float(given)


@pytest.mark.parametrize("rate, per_machine, machines, unrounded", [
    (3, Fraction(1, 3), 9, 9.0),
    ("9007199254740995", 5, 1801439850948199, 1801439850948199.0),
])
def test_machines_required_from_figures_as_given(rate, per_machine, machines, unrounded):
    out = _knowledge.evaluate("equipment.machines_required",
                              required_rate=rate, production_per_machine=per_machine)
    assert out["result"] == machines
    assert out["unrounded"] == unrounded


@pytest.mark.parametrize("given", ["320 t/h", "abc", None])
def test_exact_figure_passes_a_non_number_on_as_given(given):
    assert _knowledge._exact_figure(given) == given


# Tester r13 (12 Dec 2026): text with an exponent past what Decimal holds is
# read as its float, and the limit and range checks use the figures exactly
# as given, the same figures the result is worked from.
@pytest.mark.parametrize("given, value", [
    ("0e1000000000000000000", 0.0),
    ("1e-10000000000000000000", 0.0),
])
def test_exact_figure_reads_a_giant_exponent_as_its_float(given, value):
    assert float(_knowledge._exact_figure(given)) == value


@pytest.mark.parametrize("a, b, c, shown", [
    (2.18, "2.18000000000000021", 100, "given B 2.18000000000000021, A 2.18"),
    (Fraction(1, 2), "0.5000000000000000001", 100, "given B 0.5000000000000000001, A 0.5"),
])
def test_bound_check_uses_the_figure_as_given(a, b, c, shown):
    with pytest.raises(Exception) as refused:
        _knowledge.evaluate("earthworks.swelling_factor", A=a, B=b, C=c)
    assert shown in str(refused.value)


@pytest.mark.parametrize("a, b, c, d", [
    (Fraction(2, 3), Fraction(16, 25), 96, 1.0),
    ("2.18", "2.18", "100", 1.0),
])
def test_bound_at_its_exact_limit_is_taken(a, b, c, d):
    assert _knowledge.evaluate("earthworks.swelling_factor", A=a, B=b, C=c)["result"] == d


@pytest.mark.parametrize("c, shown", [
    ("110.0000000000000000001", "C must be at most 110 (given 110.0000000000000000001)"),
    (Fraction(220001, 2000), "C must be at most 110 (given 110.0005)"),
])
def test_range_check_uses_the_figure_as_given(c, shown):
    with pytest.raises(Exception) as refused:
        _knowledge.evaluate("earthworks.swelling_factor", A=2.18, B=1.6, C=c)
    assert shown in str(refused.value)
    assert _knowledge._input_refusal is not None
