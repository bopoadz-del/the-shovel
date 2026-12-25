"""Four calculators the owner ran himself on 26 Dec 2026, each giving a wrong answer.

1. The beam moment missed the peak whenever it fell between load points.
2. Formwork striking gave 8 h with no test result and called it test data.
   Owner's rule: 12 h is the minimum, 8 h only after special approval from the
   Engineer (the site supervision consultant).
3. A rate per man-day was read as a rate per man-hour.
4. 100 of one currency was turned into 100 of another.
"""
import json

import pytest

from app.agents.base.formulas.construction_formulas_planning import _currencies_named, convert_units
from app.agents.hats.design.formulas import beam_solver
from app.agents.hats.planning.formulas import construction_formulas_planning as planning
from app.agents.hats.qaqc.formulas.construction_formulas import formwork_striking_time
from app.lib.construction_formulas import run_calculation


def _result(name, **given):
    out = run_calculation(name, given)
    assert out["status"] == "success", out
    return out["result"]


def _error(name, **given):
    out = run_calculation(name, given)
    assert out["status"] == "error", out
    return out["error"]


# -- 1. the beam ---------------------------------------------------------------

def _peak_by_walking(span, loads):
    """The peak of a simply supported beam by plain statics at 20,001 places."""
    left = sum(p["w"] * (p["b"] - p["a"]) * (span - (p["a"] + p["b"]) / 2) if p["kind"] == "partial_udl"
               else p["w"] * span * span / 2 if p["kind"] == "udl" else p["P"] * (span - p["a"]) for p in loads) / span

    def moment(x):
        m = left * x
        for p in loads:
            if p["kind"] == "point":
                m -= p["P"] * max(0.0, x - p["a"])
            else:
                a, b = p.get("a", 0), p.get("b", span)
                m -= p["w"] * (max(0.0, x - a) ** 2 - max(0.0, x - b) ** 2) / 2
        return m
    return max((moment(span * i / 20000), span * i / 20000) for i in range(20001))


def _partial(w, a, b):
    return {"kind": "partial_udl", "w": w, "a": a, "b": b}


@pytest.mark.parametrize("span, loads, moment, position", [
    (10, [_partial(10, 2, 6)], 76.8, 4.4),                                        # the owner's: it gave 64
    (10, [_partial(10, 0, 10)], 125.0, 5.0),                                      # the owner's: it gave 0
    (8, [_partial(16, 2, 6)], 96.0, 4.0),
    (10, [_partial(20, 0, 4)], 102.4, 3.2),
    (10, [{"kind": "udl", "w": 10}, {"kind": "point", "P": 20, "a": 2}], 145.8, 4.6),   # it gave 112
    (12, [_partial(8, 0, 5), {"kind": "point", "P": 30, "a": 9}], None, None),
    (7.5, [_partial(12.5, 1.25, 6.75), _partial(4, 0, 3)], None, None),
])
def test_the_peak_moment_is_found_wherever_it_falls(span, loads, moment, position):
    got = _result("beam_governing_moment", span_m=span, support="simply_supported", loads=loads)
    walked, at = _peak_by_walking(span, loads)
    assert got["moment_kn_m"] == pytest.approx(walked, rel=1e-5) and got["position_m"] == pytest.approx(at, abs=2e-3)
    if moment is not None:
        assert (got["moment_kn_m"], got["position_m"]) == (moment, position)


@pytest.mark.parametrize("support", ["simply_supported", "fixed_fixed", "cantilever", "propped_cantilever"])
@pytest.mark.parametrize("span, w", [(10, 10), (6, 20)])
def test_a_partial_load_over_the_whole_span_is_the_uniform_load(support, span, w):
    whole = _result("beam_governing_moment", span_m=span, support=support, loads=[{"kind": "udl", "w": w}])
    partial = _result("beam_governing_moment", span_m=span, support=support, loads=[_partial(w, 0, span)])
    assert {k: whole[k] for k in ("moment_kn_m", "position_m", "sense")} == \
           {k: partial[k] for k in ("moment_kn_m", "position_m", "sense")}


@pytest.mark.parametrize("span, w_max", [(10, 10), (6, 24)])
def test_a_triangular_load_on_simple_supports_is_solved(span, w_max):
    """It stopped with a machine error. The peak is w L^2 / (9 sqrt 3)."""
    got = _result("beam_governing_moment", span_m=span, support="simply_supported",
                  loads=[{"kind": "triangular", "w_max": w_max}])
    assert got["moment_kn_m"] == pytest.approx(w_max * span ** 2 / (9 * 3 ** 0.5), abs=1e-3)
    ends = _result("beam_reactions", span_m=span, support="simply_supported",
                   loads=[{"kind": "triangular", "w_max": w_max}])
    assert (ends["reaction_left_kn"], ends["reaction_right_kn"]) == \
           pytest.approx((w_max * span / 3, w_max * span / 6), abs=1e-3)


@pytest.mark.parametrize("at, moment, position", [(6, 12.0, 6.0), (4, 12.0, 4.0)])
def test_a_moment_that_jumps_is_read_on_both_sides_of_the_jump(at, moment, position):
    got = _result("beam_governing_moment", span_m=10, support="simply_supported",
                  loads=[{"kind": "moment", "M": 20, "a": at}])
    assert (abs(got["moment_kn_m"]), got["position_m"]) == (moment, position)


@pytest.mark.parametrize("at, value", [(1, 0), (3, 1), (6, 16)])
def test_a_step_function_is_off_before_its_point_and_a_power_after_it(at, value):
    """_between_load_points and _candidate_moments on their own figures."""
    x = beam_solver.x
    step = beam_solver.sp.SingularityFunction(x, 2, 2)
    assert beam_solver._between_load_points(step, beam_solver.sp.Integer(at)).subs(x, at) == value
    assert beam_solver._between_load_points(beam_solver.sp.SingularityFunction(x, 2, -1), beam_solver.sp.Integer(at)) == 0
    places = [p for p, _m in beam_solver._candidate_moments(5 * x - x ** 2 / 2 * 1, 10.0, [{"kind": "point", "P": 1, "a": 3}])]
    assert places == [0.0, 3.0, 3.0, 10.0, 5.0]


# -- 2. formwork striking --------------------------------------------------------

F = "formwork_striking_time"


@pytest.mark.parametrize("given, hours, based_on", [
    ({}, 12.0, "no_test_data"),                                                   # the owner's: it gave 8, "test_data"
    ({"proposed_hours": 8}, 12.0, "no_test_data"),
    ({"concrete_strength_7h": 7}, 12.0, "test_data"),
    ({"concrete_strength_7h": 7, "proposed_hours": 8}, 12.0, "test_data"),
    ({"concrete_strength_7h": 7, "proposed_hours": 20}, 20, "test_data"),
    ({"concrete_strength_7h": 2, "proposed_hours": 8}, 12.0, "insufficient"),
    ({"engineer_special_approval": True}, 8.0, "no_test_data"),
    ({"engineer_special_approval": "yes", "concrete_strength_7h": 7}, 8.0, "test_data"),
    ({"engineer_special_approval": True, "concrete_strength_7h": 7, "proposed_hours": 10}, 10, "test_data"),
    ({"engineer_special_approval": True, "concrete_strength_7h": 7, "proposed_hours": 5}, 8.0, "test_data"),
    ({"engineer_special_approval": True, "concrete_strength_7h": 2, "proposed_hours": 8}, 12.0, "insufficient"),
    ({"engineer_special_approval": "no", "concrete_strength_7h": 7, "proposed_hours": 8}, 12.0, "test_data"),
    ({"engineer_special_approval": True, "bs8110_minimum_hours": 6}, 6, "no_test_data"),
])
def test_twelve_hours_unless_the_engineer_has_given_special_approval(given, hours, based_on):
    got = _result(F, **given)
    assert (got["recommended_hours"], got["based_on"]) == (hours, based_on)
    said = " ".join(got["notes"])
    under = hours < got["bs8110_minimum_hours"]
    assert ("rests on the special approval of the Engineer" in said) is under or not under
    assert not (under and "stay in place" in got["verdict"])


@pytest.mark.parametrize("given", [{}, {"proposed_hours": 9}])
def test_a_strength_that_was_not_given_is_never_a_figure(given):
    got = _result(F, **given)
    assert got["actual_early_strength_n_mm2"] is None
    assert "No concrete strength result at striking was given." in got["notes"]
    assert "concrete_strength_7h" not in json.dumps(got.get("defaults_used", []))
    assert "needs the special approval of the Engineer (the site supervision consultant)" in " ".join(got["notes"])


@pytest.mark.parametrize("strength, says, basis", [
    (None, "No concrete strength result at striking was given.", "no_test_data"),
    (2.5, "is below the CIRIA surface minimum", "insufficient"), (3.5, "meets the CIRIA surface minimum", "test_data"),
])
def test_the_strength_is_compared_only_when_there_is_one(strength, says, basis):
    got = formwork_striking_time(concrete_strength_7h=strength)
    notes = got["notes"] if isinstance(got, dict) else got.notes
    assert any(says in n for n in notes)
    assert any("surface minimum of" in n for n in notes) is (strength is not None)
    assert (got["based_on"] if isinstance(got, dict) else got.based_on) == basis


# -- 3. a rate per man-day ---------------------------------------------------------

M = "productivity_manpower_duration"


@pytest.mark.parametrize("written", ["{} m2 per man-day", "{} m2/man-day", "{} m2 per man day", "{} m2 per worker per day",
                                     "{} m2 per labour-day", "{} m2 per person-day", "{} m2/md"])
@pytest.mark.parametrize("quantity, rate, mandays", [(100, 10, 10.0), (90, 12, 7.5)])
def test_a_rate_per_man_day_gives_man_days(written, quantity, rate, mandays):
    for field in ("productivity", "productivity_rate"):
        got = _result(M, quantity=quantity, **{field: written.format(rate)})
        assert got["mandays_required"] == mandays
        assert "manhours_required" not in got and "duration" not in got


@pytest.mark.parametrize("given", [{"productivity": 10, "rate_unit": "m2/man-day"},
                                   {"productivity_rate": 10, "rate_unit": "m2 per man-day", "crew_cost_per_day": 500}])
def test_the_unit_given_beside_the_rate_is_read_the_same(given):
    got = _result(M, quantity=100, **given)
    assert got["mandays_required"] == 10.0 and "manhours_required" not in got and "total_cost" not in got


@pytest.mark.parametrize("written, field, value", [
    ("10 m2 per man-hour", "manhours_required", 10.0), ("10", "manhours_required", 10.0),
    ("10 m2 per gang-day", "duration", 10.0), ("10 m2 per day", "duration", 10.0), ("10 m2/crew-day", "duration", 10.0),
    ("10 m2/d", "duration", 10.0), ("10 m2 per working day", "duration", 10.0), ("10 m2/hr", "manhours_required", 10.0),
])
def test_the_other_rates_read_as_before(written, field, value):
    got = _result(M, quantity=100, productivity=written)
    assert got[field] == value and "mandays_required" not in got


@pytest.mark.parametrize("words, daily", [
    ("m2 per day", True), ("m2/d", True), ("m2 per working day", True), ("m2 per hour, 10 hours per day", False),
    ("m2/h at 8 h/day", False), ("m2 per week", False), ("m2", False), ("", False), (None, False),
])
def test_a_rate_that_names_an_hour_is_not_a_day_rate(words, daily):
    assert planning._unit_is_per_day(words) is daily


@pytest.mark.parametrize("quantity, rate, shown", [
    (1234567.5, 2.5, "1234567.5 / 2.5 = 493827 man-days"), (100, 12.3456789, "100 / 12.3456789 = 8.1 man-days"),
])
def test_the_man_day_working_is_written_with_every_digit(quantity, rate, shown):
    assert shown in _result(M, quantity=quantity, productivity=f"{rate} m2 per man-day")["note"]


@pytest.mark.parametrize("period", ["week", "month", "crew-week", "man-week"])
def test_a_rate_per_a_period_it_cannot_read_is_said_not_guessed(period):
    assert f"written per {period}" in _error(M, quantity=100, productivity=f"10 m2 per {period}")


@pytest.mark.parametrize("rate", ["-10 m2 per man-day", "0 m2 per man-day"])
def test_a_man_day_rate_of_nothing_or_less_is_refused(rate):
    for field in ("productivity", "productivity_rate"):
        assert "mandays_required" not in str(run_calculation(M, {"quantity": 100, field: rate}).get("result"))
        assert run_calculation(M, {"quantity": 100, field: rate})["status"] != "success"


@pytest.mark.parametrize("words, effort, unread", [
    ("m2 per man-day", ("man-day", ("hours_per_day",), 1.0), ""), ("m2 per man-hour", ("man-hour", (), 1.0), ""),
    ("m2 per crew-day", None, ""), ("m2 per week", None, "week"), ("m2", None, ""), (None, None, ""),
])
def test_what_a_rate_is_per_comes_from_the_unit_table(words, effort, unread):
    assert planning._labour_rate_effort(words) == effort
    assert planning._rate_period_not_read(words) == unread


# -- 4. two currencies ---------------------------------------------------------------

@pytest.mark.parametrize("value, source, target", [
    (100, "SAR", "USD"), (100, "SAR/m3", "USD/m3"), (250, "USD/t", "AED/kg"), (7, "EUR", "QAR"),
])
def test_one_currency_is_never_relabelled_as_another(value, source, target):
    said = _error("pe_unit_convert", value=value, from_unit=source, to_unit=target)
    assert "different currencies and no exchange rate is given" in said
    assert source[:3] in said and target[:3] in said
    assert "value_out" not in convert_units(value, source, target)


@pytest.mark.parametrize("value, source, target, out", [
    (100, "SAR", "SAR", 100.0), (100, "currency", "USD", 100.0), (100, "SAR/m3", "SAR/ft3", 2.8316846592),
    (5, "AED/t", "AED/kg", 0.005), (3, "m", "mm", 3000.0),
])
def test_one_currency_still_changes_what_it_is_per(value, source, target, out):
    assert _result("pe_unit_convert", value=value, from_unit=source, to_unit=target)["value_out"] == pytest.approx(out)


@pytest.mark.parametrize("unit, named", [("SAR/m3", ["SAR"]), ("AED", ["AED"]), ("currency/t", []), ("kN/m", [])])
def test_the_currencies_a_unit_names(unit, named):
    assert _currencies_named(unit) == named
