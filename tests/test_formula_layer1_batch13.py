"""Formula Layer 1, batch 13 (exam 5): beam moments, payment, cash flow,
concrete mix design, mix proportions, slip-form mix, mass-concrete thermal
check, crane count, electrical programme, LEED level, manhours S-curve,
floor-cycle weighting, interior finishes, simple-beam moment and shear,
fixed-end moments, point-load moment, simple-beam UDL deflection, steel
member tension, post-tensioning force, progress quantity, resource line
cost, embodied carbon of concrete.

Same rules as batches 1-12 (tests/test_formula_layer1_batch1.py):
  T  typical;
  U  different units that must convert to the formula's own unit;
  M  one required input missing -- the calculator must ASK for it and must
     NOT return the figure it would have needed that input for;
  B  boundary -- zero, a value on a limit or cap, a value past it.

Every expected value is a HAND calculation, written in the comment beside
its parametrize row:
  * beam governing moment        standard beam-table results:
                                 simply supported UDL wL^2/8 at L/2;
                                 simply supported point load Pab/L under
                                 the load; cantilever UDL wL^2/2 at the
                                 fixed end (hogging); fixed-fixed UDL
                                 wL^2/12 at the supports (hogging);
                                 propped cantilever UDL wL^2/8 at the fixed
                                 end (hogging)
  * payment due on a claim       retention = certified x rate; net =
                                 certified - retention; disputed = claimed
                                 - certified; cumulative = previous +
                                 certified; % complete = cumulative /
                                 contract x 100
  * contractor cash flow         advance = a x sum V at month 0; each month
                                 certified = V (1 - a - r), retention
                                 released in the last month; cash in lags
                                 ceil(lag days / 30) months; running
                                 balance starts at the advance; peak
                                 funding = the deepest negative balance
  * concrete mix (absolute       1 m3 = W/1 + C/SGc + F/SGf + Cr/SGcr, with
    volume)                      W = (w/c) C, F = f C, Cr = c C (C in t);
                                 so C = 1 / (w/c + 1/SGc + f/SGf + c/SGcr)
  * concrete mix proportions     dry = wet x 1.54 (x (1 + waste));
                                 constituent = dry x parts / sum of parts
  * slip-form mix                the absolute-volume rule above, on the mix
                                 the calculator states (1:2:2.6, w/c 0.42)
  * mass concrete thermal check  stated limits: core <= 70 C and core -
                                 surface <= 20 C; F to C: (F - 32) / 1.8
  * crane count                  lifts/h = 60 / cycle; t/day = capacity x
                                 utilisation x lifts/h x h x shifts; cranes
                                 = ceil(demand / (t/day x working days));
                                 cost = cranes x the caller's rate
  * electrical programme         days per stage = ceil(area x floors /
                                 that stage's m2 per day); total = sum
  * LEED level                   LEED v4 bands: Certified 40, Silver 50,
                                 Gold 60, Platinum 80; scorecard 110 points
  * manhours S-curve             cumulative planned and actual % of the
                                 PLANNED total; index = planned % / actual %
  * floor-cycle weighting        completed / total per element; weighted =
                                 sum(progress x weight) / sum(weight)
  * interior finishes            geometry: face = perimeter x height; paint
                                 = face - doors - windows (floor 0);
                                 blockwork = paint x shared fraction;
                                 skirting = perimeter - door widths
  * simple-beam moment / shear   beam tables: SS UDL wL^2/8; V = wL/2 + P/2
  * fixed-end moments            wL^2/12 at the supports, wL^2/24 midspan
  * point-load moment            SS: Pab/L under the load; central PL/4
  * SS UDL deflection            5wL^4/(384EI), N/mm, mm, MPa, mm4 -> mm
  * steel tension                AISC 360-16 D2: min(0.90 Fy Ag, 0.75 Fu Ae);
                                 EN 1993-1-1 6.2.3: min(A fy, 0.9 Anet fu /
                                 1.25)
  * post-tensioning              load balancing P = w L^2 / (8 e), on the
                                 share the calculator states (0.75 DL)
  * progress quantity            % = qty / total x 100; remaining = total -
                                 actual; variance = actual % - planned %
  * resource line cost           labour = qty / output x day rate; plant =
                                 fraction x labour; material = qty x rate
  * embodied carbon              volume x supplier EPD factor
None was copied from the product's output. A case where the product
disagrees with the hand value would be marked ``xfail(strict=True)`` with a
one-line reason and reported as a suspected defect; the expected value is
never moved to match. Every value test runs on two inputs worked by hand
the same way.

No U case for the payment, cash flow or mix design calculators: they take
money in the project's own currency, or dimensionless ratios. No M or U
case for the slip-form mix (it takes no input), progress quantity or
resource line cost (like quantities and money). A bare "158 F" is refused
as an unrecognised unit (an honest ask, not a defect); the U case writes
"degF".

Unit factors (exact by definition): 1 ft = 0.3048 m; 1 cm = 0.01 m;
1 ft3 = 0.028316846592 m3;
1 in = 25.4 mm; 1 ksi = 6.894757 MPa.

All inputs are invented numbers; no project, person or document is named.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation

_REL = 1e-3   # plan tolerance: 0.1 %


def _ok(name: str, params: dict) -> dict:
    env = run_calculation(name, params)
    assert env.get("status") == "success", env
    return env["result"]


def _asks(name: str, params: dict, missing: str, withheld: tuple[str, ...]) -> dict:
    """The call must ask for ``missing`` and withhold every key in ``withheld``."""
    env = run_calculation(name, params)
    assert env.get("status") in ("needs_input", "error"), env
    text = " ".join(str(env.get(k) or "") for k in ("error", "question", "message", "note"))
    text += " " + " ".join(str(m) for m in (env.get("missing") or []))
    assert missing.lower() in text.lower(), (missing, env)
    result = env.get("result") or {}
    for key in withheld:
        assert result.get(key) is None, (key, env)
    return env


def _refuses(name: str, params: dict, withheld: tuple[str, ...]) -> dict:
    """A refusal: not success, no number in the withheld keys, no exception."""
    env = run_calculation(name, params)
    assert env.get("status") != "success", env
    result = env.get("result") or {}
    for key in withheld:
        assert result.get(key) is None, (key, env)
    return env


# ---------------------------------------------------------------- F80 beam moment
F80 = "beam_governing_moment"
_F80_OUT = ("moment_kn_m", "position_m")


def _udl(w: float) -> list:
    return [{"kind": "udl", "w": w}]


@pytest.mark.parametrize("support, span, w, moment, pos, sense", [
    ("simply_supported", 6, 10, 45.0, 3.0, "sagging"),     # 10 x 36 / 8 = 45 at 3
    ("simply_supported", 8, 20, 160.0, 4.0, "sagging"),    # 20 x 64 / 8 = 160 at 4
    ("cantilever", 4, 10, -80.0, 0.0, "hogging"),          # 10 x 16 / 2 = 80 at the fixed end
    ("cantilever", 6, 5, -90.0, 0.0, "hogging"),           # 5 x 36 / 2 = 90
    ("fixed_fixed", 6, 12, -36.0, 0.0, "hogging"),         # 12 x 36 / 12 = 36 at a support
    ("fixed_fixed", 6, 10, -30.0, 0.0, "hogging"),         # 10 x 36 / 12 = 30
    ("propped_cantilever", 5, 8, -25.0, 0.0, "hogging"),   # 8 x 25 / 8 = 25 at the fixed end
    ("propped_cantilever", 6, 10, -45.0, 0.0, "hogging"),  # 10 x 36 / 8 = 45
])
def test_f80_t_udl(support, span, w, moment, pos, sense):
    r = _ok(F80, {"span_m": span, "support": support, "loads": _udl(w)})
    assert r["moment_kn_m"] == pytest.approx(moment, rel=_REL)
    # the position of a support moment may be either end; read it by magnitude
    if sense == "sagging":
        assert r["position_m"] == pytest.approx(pos, rel=_REL)
    else:
        assert r["position_m"] in (pytest.approx(0.0, abs=1e-6), pytest.approx(span, rel=_REL))
    assert r["sense"] == sense


@pytest.mark.parametrize("span, P, a, moment", [
    (8, 50, 2, 75.0),   # 50 x 2 x 6 / 8 = 75 under the load
    (5, 40, 3, 48.0),   # 40 x 3 x 2 / 5 = 48 under the load
])
def test_f80_t_point(span, P, a, moment):
    r = _ok(F80, {"span_m": span, "support": "simply_supported", "loads": [{"kind": "point", "P": P, "a": a}]})
    assert r["moment_kn_m"] == pytest.approx(moment, rel=_REL)
    assert r["position_m"] == pytest.approx(a, rel=_REL)


@pytest.mark.parametrize("span, moment, pos", [
    ("20 ft", 46.4515, 3.048),   # 6.096 m; 10 x 6.096^2 / 8 = 46.4515 at 3.048
    ("600 cm", 45.0, 3.0),       # 6 m; 10 x 36 / 8 = 45 at 3
])
def test_f80_u_span(span, moment, pos):
    r = _ok(F80, {"span_m": span, "support": "simply_supported", "loads": _udl(10)})
    assert r["moment_kn_m"] == pytest.approx(moment, rel=_REL)
    assert r["position_m"] == pytest.approx(pos, rel=_REL)


@pytest.mark.parametrize("params", [
    {"loads": _udl(10)},
    {"support": "cantilever", "loads": _udl(5)},
])
def test_f80_m_span(params):
    _asks(F80, params, "span", _F80_OUT)


@pytest.mark.parametrize("span", [0, -3])
def test_f80_b_no_span_refused(span):
    _refuses(F80, {"span_m": span, "loads": _udl(10)}, _F80_OUT)


@pytest.mark.parametrize("w", [10, 4])
def test_f80_b_overhang_needs_support_positions(w):
    # the calculator states it does not guess support positions for an overhang
    _refuses(F80, {"span_m": 6, "support": "overhang", "loads": _udl(w)}, _F80_OUT)


# ---------------------------------------------------------------- F81 payment
F81 = "calculate_payment"
_F81_OUT = ("retention_held", "net_payment_due")


@pytest.mark.parametrize("claimed, cert, rate, prev, contract, ret, net, disp, cum, pct", [
    # 100000 x 0.05 = 5000; 95000; 120000 - 100000 = 20000;
    # 300000 + 100000 = 400000; / 1000000 = 40.0 %
    (120000, 100000, 0.05, 300000, 1000000, 5000, 95000, 20000, 400000, 40.0),
    # 48000 x 0.10 = 4800; 43200; 2000; 0 + 48000 = 48000; / 240000 = 20.0 %
    (50000, 48000, 0.10, 0, 240000, 4800, 43200, 2000, 48000, 20.0),
])
def test_f81_t(claimed, cert, rate, prev, contract, ret, net, disp, cum, pct):
    r = _ok(F81, {"claimed_amount": claimed, "certified_amount": cert,
                  "retention_rate": rate, "cumulative_previous_certified": prev,
                  "contract_value": contract})
    assert r["retention_held"] == pytest.approx(ret, rel=_REL)
    assert r["net_payment_due"] == pytest.approx(net, rel=_REL)
    assert r["disputed_amount"] == pytest.approx(disp, rel=_REL)
    assert r["cumulative_certified"] == pytest.approx(cum, rel=_REL)
    assert r["percent_complete"] == pytest.approx(pct, rel=_REL)


@pytest.mark.parametrize("params", [
    {"claimed_amount": 120000, "retention_rate": 0.05},
    {"claimed_amount": 50000, "retention_rate": 0.10, "contract_value": 240000},
])
def test_f81_m_certified(params):
    _asks(F81, params, "certified", _F81_OUT)


@pytest.mark.parametrize("cert, rate, net", [
    (80000, 0.0, 80000),   # no retention: net = certified
    (80000, 1.0, 0),       # all retained: net = 0
])
def test_f81_b_retention_limits(cert, rate, net):
    r = _ok(F81, {"claimed_amount": cert, "certified_amount": cert, "retention_rate": rate})
    assert r["net_payment_due"] == pytest.approx(net, abs=0.01)
    assert r["disputed_amount"] == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("params", [
    {"claimed_amount": 1000, "certified_amount": 1000, "retention_rate": 1.5},   # over 100 %
    {"claimed_amount": 1000, "certified_amount": -1, "retention_rate": 0.05},    # negative certificate
])
def test_f81_b_out_of_range_refused(params):
    _refuses(F81, params, _F81_OUT)


# ---------------------------------------------------------------- F82 cash flow
F82 = "cash_flow"
_F82_OUT = ("peak_funding_requirement", "check_valuation")


@pytest.mark.parametrize("V, C, a, r, lag, contract, adv, ret, valuation, peak", [
    # 300; advance 30; retention 15; certified 85, 85, 85 + 15 = 100 -> 270;
    # lag 15 d = 1 month: cash in 0, 85, 85; net -90, -5, -5;
    # balance 30 -> -60 -> -65 -> -70: peak 70
    ([100, 100, 100], [90, 90, 90], 10, 5, 15, 300, 30, 15, 270, 70),
    # 600; advance 0; retention 60; certified 180, 360 + 60 = 420 -> 600;
    # lag 30 d = 1 month: cash in 0, 180; net -150, -120;
    # balance 0 -> -150 -> -270: peak 270
    ([200, 400], [150, 300], 0, 10, 30, 600, 0, 60, 600, 270),
])
def test_f82_t(V, C, a, r, lag, contract, adv, ret, valuation, peak):
    # advance and retention are percents (10 for 10 percent), required inputs
    res = _ok(F82, {"monthly_value": V, "monthly_cost": C, "advance_percent": a,
                    "retention_percent": r, "payment_lag_days": lag})
    assert res["contract_value"] == pytest.approx(contract, rel=_REL)
    assert res["advance_payment"] == pytest.approx(adv, abs=0.01)
    assert res["retention_total"] == pytest.approx(ret, rel=_REL)
    assert res["check_valuation"] == pytest.approx(valuation, rel=_REL)
    assert res["peak_funding_requirement"] == pytest.approx(peak, rel=_REL)


@pytest.mark.parametrize("V", [[100, 100, 100], [200, 400]])
def test_f82_m_cost(V):
    _asks(F82, {"monthly_value": V}, "monthly_cost", _F82_OUT)


@pytest.mark.parametrize("lag, peak", [
    (30, 70),    # ceil(30/30) = 1 month: as the first T case, peak 70
    (31, 155),   # ceil(31/30) = 2 months: cash in 0, 0, 85; net -90, -90, -5;
                 # balance 30 -> -60 -> -150 -> -155: peak 155
])
def test_f82_b_lag_month_edge(lag, peak):
    res = _ok(F82, {"monthly_value": [100, 100, 100], "monthly_cost": [90, 90, 90],
                    "advance_percent": 10, "retention_percent": 5, "payment_lag_days": lag})
    assert res["peak_funding_requirement"] == pytest.approx(peak, rel=_REL)


@pytest.mark.parametrize("V, C", [
    ([100, 100, 100], [90, 90]),   # one cost month short
    ([200, 400], [150, 300, 10]),  # one cost month too many
])
def test_f82_b_series_length_mismatch_refused(V, C):
    _refuses(F82, {"monthly_value": V, "monthly_cost": C}, _F82_OUT)


# ---------------------------------------------------------------- F83 mix design (SG)
F83 = "concrete_mix_design_sg"
_F83_OUT = ("cement_kg_m3", "water_litres_m3")


@pytest.mark.parametrize("wc, sgc, sgf, sgcr, f, c, cem, wat, fine, coarse", [
    # 0.5 + 1/3.15 + 2/2.67 + 4/2.54 = 0.5 + 0.31746 + 0.74906 + 1.57480
    # = 3.14132; C = 318.3 -> 318 kg; W 159; F 636; Cr 1272
    (0.5, 3.15, 2.67, 2.54, 2.0, 4.0, 318, 159, 636, 1272),
    # 0.45 + 1/3.15 + 1.6/2.6 + 3.2/2.7 = 0.45 + 0.31746 + 0.61538 + 1.18519
    # = 2.56803; C = 389.4 -> 389 kg; W 175.05 -> 175; F 622.4 -> 622;
    # Cr 1244.8 -> 1245
    (0.45, 3.15, 2.6, 2.7, 1.6, 3.2, 389, 175, 622, 1245),
])
def test_f83_t(wc, sgc, sgf, sgcr, f, c, cem, wat, fine, coarse):
    r = _ok(F83, {"w_c_ratio": wc, "cement_sg": sgc, "fine_agg_sg": sgf,
                  "coarse_agg_sg": sgcr, "fine_agg_ratio": f, "coarse_agg_ratio": c})
    # each mass is stated to the whole kilogram
    assert r["cement_kg_m3"] == pytest.approx(cem, abs=1)
    assert r["water_litres_m3"] == pytest.approx(wat, abs=1)
    assert r["fine_aggregate_kg_m3"] == pytest.approx(fine, abs=1)
    assert r["coarse_aggregate_kg_m3"] == pytest.approx(coarse, abs=1)
    assert r["total_weight_kg_m3"] == pytest.approx(cem + wat + fine + coarse, abs=2)


@pytest.mark.parametrize("params", [{}, {"cement_sg": 3.15, "fine_agg_ratio": 2}])
def test_f83_m_wc(params):
    _asks(F83, params, "w_c_ratio", _F83_OUT)


@pytest.mark.parametrize("wc", [0.1, 1.2])
def test_f83_b_wc_outside_range_refused(wc):
    # the calculator states its range: w/c 0.2 to 1
    _refuses(F83, {"w_c_ratio": wc}, _F83_OUT)


@pytest.mark.parametrize("dune, ok", [(0, True), (10, False)])
def test_f83_b_dune_sand_not_applied(dune, ok):
    # no dune-sand SG is defined, so any share other than 0 is refused
    params = {"w_c_ratio": 0.5, "dune_sand_pct": dune}
    if ok:
        assert _ok(F83, params)["cement_kg_m3"] == pytest.approx(318, abs=1)
    else:
        _refuses(F83, params, _F83_OUT)


# ---------------------------------------------------------------- F84 mix proportions
F84 = "concrete_mix_proportions"
_F84_OUT = ("dry_volume", "cement_volume", "sand_volume", "aggregate_volume")


@pytest.mark.parametrize("wet, c, s, a, waste, dry, cem, sand, agg", [
    (10, 1, 2, 4, None, 15.4, 2.2, 4.4, 8.8),     # 10 x 1.54 = 15.4; / 7 parts
    (5, 1, 1.5, 3, None, 7.7, 1.4, 2.1, 4.2),     # 5 x 1.54 = 7.7; / 5.5 parts
    (10, 1, 2, 4, 5, 16.17, 2.31, 4.62, 9.24),     # 5 percent: 15.4 x 1.05 = 16.17; / 7
])
def test_f84_t(wet, c, s, a, waste, dry, cem, sand, agg):
    # waste_percent is a required percent: 0 states no waste
    params = {"wet_volume": wet, "cement_parts": c, "sand_parts": s, "aggregate_parts": a,
              "waste_percent": 0 if waste is None else waste}
    r = _ok(F84, params)
    assert r["dry_volume"] == pytest.approx(dry, rel=_REL)
    assert r["cement_volume"] == pytest.approx(cem, rel=_REL)
    assert r["sand_volume"] == pytest.approx(sand, rel=_REL)
    assert r["aggregate_volume"] == pytest.approx(agg, rel=_REL)


@pytest.mark.parametrize("wet, cem", [
    ("353.1467 ft3", 2.2),    # 353.1467 x 0.0283168 = 10.000 m3 -> as 10 m3
    ("176.5733 ft3", 1.1),    # 5.000 m3; 5 x 1.54 / 7 = 1.1
])
def test_f84_u(wet, cem):
    r = _ok(F84, {"wet_volume": wet, "cement_parts": 1, "sand_parts": 2, "aggregate_parts": 4,
                  "waste_percent": 0})
    assert r["cement_volume"] == pytest.approx(cem, rel=_REL)


@pytest.mark.parametrize("params, missing", [
    ({"wet_volume": 10, "cement_parts": 1, "aggregate_parts": 4}, "sand_parts"),
    ({"cement_parts": 1, "sand_parts": 2, "aggregate_parts": 4}, "wet_volume"),
])
def test_f84_m(params, missing):
    _asks(F84, params, missing, _F84_OUT)


@pytest.mark.parametrize("params", [
    {"wet_volume": 0, "cement_parts": 1, "sand_parts": 2, "aggregate_parts": 4},
    {"wet_volume": 10, "cement_parts": 0, "sand_parts": 0, "aggregate_parts": 0},
])
def test_f84_b_nothing_to_mix_refused(params):
    _refuses(F84, params, _F84_OUT)


# ---------------------------------------------------------------- F85 slip-form mix
F85 = "concrete_mix_slip_form"


@pytest.mark.parametrize("key, kg", [
    # stated mix 1:2:2.6, w/c 0.42, default SGs 3.15 / 2.67 / 2.54:
    # 0.42 + 1/3.15 + 2/2.67 + 2.6/2.54 = 0.42 + 0.31746 + 0.74906 + 1.02362
    # = 2.51014; C = 398.4 -> 398 kg
    ("cement_kg_m3", 398),
    ("water_litres_m3", 167),            # 398 x 0.42 = 167.2 -> 167
    ("fine_aggregate_kg_m3", 796),       # 398 x 2 = 796
    ("coarse_aggregate_kg_m3", 1035),    # 398 x 2.6 = 1034.8 -> 1035
])
def test_f85_t(key, kg):
    assert _ok(F85, {})[key] == pytest.approx(kg, abs=1)


@pytest.mark.parametrize("key, value", [
    ("retarder_20c_lit_m3", 3.8),   # stated in the calculator
    ("retarder_10c_lit_m3", 2.9),
    ("max_concrete_temp_c", 32),
])
def test_f85_t_stated_constants(key, value):
    assert _ok(F85, {})[key] == pytest.approx(value, rel=_REL)


@pytest.mark.parametrize("extra", [{"slump_mm": 200}, {"w_c_ratio": 0.6}])
def test_f85_b_documented_mix_is_locked(extra):
    # the calculator states its constants are locked; a stray input does
    # not move the mix (398 kg as above)
    assert _ok(F85, extra)["cement_kg_m3"] == pytest.approx(398, abs=1)


# ---------------------------------------------------------------- F86 thermal check
F86 = "concrete_thermal_cracking_check"
_F86_OUT = ("delta_t_c", "thermal_cracking_risk")


@pytest.mark.parametrize("core, surface, delta, core_ok, delta_ok", [
    (65, 50, 15, True, True),     # 65 <= 70; 15 <= 20
    (55, 42, 13, True, True),     # 55 <= 70; 13 <= 20
    (75, 60, 15, False, True),    # core over 70
    (60, 35, 25, True, False),    # difference over 20
])
def test_f86_t(core, surface, delta, core_ok, delta_ok):
    r = _ok(F86, {"core_temp_c": core, "surface_temp_c": surface})
    assert r["delta_t_c"] == pytest.approx(delta, abs=0.05)
    assert r["core_ok"] is core_ok
    assert r["delta_ok"] is delta_ok
    assert r["thermal_cracking_risk"] is not (core_ok and delta_ok)


@pytest.mark.parametrize("core, surface, delta, risk", [
    ("158 degF", "122 degF", 20.0, False),   # (158-32)/1.8 = 70; (122-32)/1.8 = 50
    ("140 degF", "86 degF", 30.0, True),     # 60 and 30 C: difference 30 > 20
])
def test_f86_u_fahrenheit(core, surface, delta, risk):
    r = _ok(F86, {"core_temp_c": core, "surface_temp_c": surface})
    assert r["delta_t_c"] == pytest.approx(delta, abs=0.05)
    assert r["thermal_cracking_risk"] is risk


@pytest.mark.parametrize("params", [{"core_temp_c": 65}, {"core_temp_c": 72}])
def test_f86_m_surface(params):
    _asks(F86, params, "surface", _F86_OUT)


@pytest.mark.parametrize("core, surface, risk", [
    (70, 50, False),      # core on the 70 limit, difference on the 20 limit
    (70.1, 60, True),     # core just past 70
    (50, 30, False),      # difference on 20
    (50, 29.5, True),     # difference 20.5, just past 20
])
def test_f86_b_limits(core, surface, risk):
    r = _ok(F86, {"core_temp_c": core, "surface_temp_c": surface})
    assert r["thermal_cracking_risk"] is risk


# ---------------------------------------------------------------- F87 crane count
F87 = "crane_planning"
_F87_OUT = ("cranes_required", "daily_tonnage_per_crane")
_F87_SLOW = {"utilization_pct": 50, "shifts_per_day": 1, "hours_per_shift": 10,
             "cycle_time_minutes": 30, "working_days": 25}
# The plan the calculator used to assume, now passed: none is built in.
_F87_PLAN = {"utilization_pct": 65, "shifts_per_day": 2, "hours_per_shift": 9.5,
             "cycle_time_minutes": 20, "working_days": 26}


@pytest.mark.parametrize("params, lph, daily, n, cost", [
    # plan 65 %, 2 x 9.5 h, 20 min, 26 d: 60/20 = 3 lifts/h;
    # 10 x 0.65 = 6.5 t/lift; 3 x 9.5 x 2 = 57 lifts; 370.5 t/day;
    # x 26 = 9633 t/month; ceil(10000 / 9633) = 2; 2 x 30000 = 60000
    ({"total_lift_demand_tons": 10000, "crane_capacity_tons": 10,
      "dry_hire_rate_per_month": 30000, **_F87_PLAN}, 3.0, 370.5, 2, 60000),
    # 60/30 = 2 lifts/h; 20 x 0.5 = 10 t; 2 x 10 x 1 = 20 lifts; 200 t/day;
    # x 25 = 5000 t/month; ceil(12000 / 5000) = 3; 3 x 25000 = 75000
    ({"total_lift_demand_tons": 12000, "crane_capacity_tons": 20,
      "dry_hire_rate_per_month": 25000, **_F87_SLOW}, 2.0, 200.0, 3, 75000),
])
def test_f87_t(params, lph, daily, n, cost):
    r = _ok(F87, params)
    assert r["lifts_per_hour_per_crane"] == pytest.approx(lph, rel=_REL)
    assert r["daily_tonnage_per_crane"] == pytest.approx(daily, rel=_REL)
    assert r["cranes_required"] == n
    assert r["total_monthly_cost"] == pytest.approx(cost, rel=_REL)


@pytest.mark.parametrize("cap, daily", [
    ("10000 kg", 370.5),   # 10 t: as the first T case
    ("20000 kg", 741.0),   # 20 t: 20 x 0.65 x 57 = 741
])
def test_f87_u_capacity(cap, daily):
    r = _ok(F87, {"total_lift_demand_tons": 10000, "crane_capacity_tons": cap, **_F87_PLAN})
    assert r["daily_tonnage_per_crane"] == pytest.approx(daily, rel=_REL)


@pytest.mark.parametrize("params", [
    {"total_lift_demand_tons": 10000},
    {"total_lift_demand_tons": 12000, **_F87_SLOW},
])
def test_f87_m_capacity(params):
    _asks(F87, params, "crane_capacity", _F87_OUT)


@pytest.mark.parametrize("demand", [10000, 12000])
def test_f87_m_rate_gives_count_without_cost(demand):
    # no rate is built in: the count stands, the cost is withheld
    r = _ok(F87, {"total_lift_demand_tons": demand, "crane_capacity_tons": 10, **_F87_PLAN})
    assert r["cranes_required"] == 2      # ceil(10000 / 9633) = ceil(12000 / 9633) = 2
    assert r["total_monthly_cost"] is None
    assert r["needs_input"] == ["dry_hire_rate_per_month"]


@pytest.mark.parametrize("demand, n", [
    (5000, 1),   # exactly one crane-month at 5000 t: ceil(1.0) = 1
    (5001, 2),   # one tonne past it: ceil(1.0002) = 2
])
def test_f87_b_capacity_edge(demand, n):
    r = _ok(F87, {"total_lift_demand_tons": demand, "crane_capacity_tons": 20, **_F87_SLOW})
    assert r["cranes_required"] == n


@pytest.mark.parametrize("cap", [0, -5])
def test_f87_b_no_capacity_refused(cap):
    _refuses(F87, {"total_lift_demand_tons": 10000, "crane_capacity_tons": cap}, _F87_OUT)


# ---------------------------------------------------------------- F88 electrical programme
F88 = "electrical_installation_sequence"
_F88_OUT = ("stages", "total_days")


@pytest.mark.parametrize("area, floors, rates, stages, total", [
    # 1000 x 5 = 5000 m2; 5000/250 = 20, /500 = 10, /1000 = 5; 35 days
    (1000, 5, {"first_fix": 250, "second_fix": 500, "testing": 1000},
     {"first_fix": 20, "second_fix": 10, "testing": 5}, 35),
    # 800 x 3 = 2400 m2; ceil(2400/300) = 8, ceil(2400/700 = 3.43) = 4; 12
    (800, 3, {"containment": 300, "terminations": 700},
     {"containment": 8, "terminations": 4}, 12),
])
def test_f88_t(area, floors, rates, stages, total):
    r = _ok(F88, {"floor_area_m2": area, "num_floors": floors, "stage_output_rates": rates})
    assert r["total_area_m2"] == pytest.approx(area * floors, rel=_REL)
    assert r["stages"] == stages
    assert r["total_days"] == total


@pytest.mark.parametrize("area, days", [
    ("10763.9104 ft2", 20),   # x 0.09290304 = 1000.0 m2; x 5 / 250 = 20
    ("5381.9552 ft2", 10),    # 500.0 m2; x 5 / 250 = 10
])
def test_f88_u_area(area, days):
    r = _ok(F88, {"floor_area_m2": area, "num_floors": 5, "stage_output_rates": {"first_fix": 250}})
    assert r["total_days"] == days


@pytest.mark.parametrize("params, missing", [
    ({"floor_area_m2": 1000, "num_floors": 5}, "stage_output_rates"),
    ({"num_floors": 5, "stage_output_rates": {"first_fix": 250}}, "floor_area"),
])
def test_f88_m(params, missing):
    _asks(F88, params, missing, _F88_OUT)


@pytest.mark.parametrize("rate, days", [
    (1000, 1),   # 1000 / 1000 = 1 day exactly
    (999, 2),    # 1000 / 999 = 1.001 -> a part day is a whole day: 2
])
def test_f88_b_part_day_rounds_up(rate, days):
    r = _ok(F88, {"floor_area_m2": 1000, "num_floors": 1, "stage_output_rates": {"stage": rate}})
    assert r["total_days"] == days


# A stage whose output rate is 0 cannot be programmed: it is refused by
# name, never dropped from the programme.
@pytest.mark.parametrize("rates", [
    {"first_fix": 250, "second_fix": 0},
    {"containment": 500, "testing": 0, "terminations": 100},
])
def test_f88_b_zero_rate_stage_is_not_dropped(rates):
    env = run_calculation(F88, {"floor_area_m2": 1000, "num_floors": 1, "stage_output_rates": rates})
    assert env.get("status") != "success", env


# ---------------------------------------------------------------- F89 LEED level
# Hand source: the LEED v4 BD+C certification bands -- Certified 40-49,
# Silver 50-59, Gold 60-79, Platinum 80 and over; the scorecard has 110
# points, so a total past 110 cannot exist. No U case: points are a count.
F89 = "leed_points_estimate"
_F89_OUT = ("certification_level",)


@pytest.mark.parametrize("points, level", [
    (45, "Certified"),   # 40 <= 45 <= 49
    (55, "Silver"),      # 50 <= 55 <= 59
    (70, "Gold"),        # 60 <= 70 <= 79
    (85, "Platinum"),    # 85 >= 80
])
def test_f89_t(points, level):
    assert _ok(F89, {"points": points})["certification_level"] == level


def test_f89_m():
    _asks(F89, {}, "points", _F89_OUT)


@pytest.mark.parametrize("points, level", [
    (0, "Not certified"),
    (39, "Not certified"),   # one point under the first band
    (40, "Certified"),       # on the band edge
    (49, "Certified"),
    (50, "Silver"),
    (59, "Silver"),
    (60, "Gold"),
    (79, "Gold"),
    (80, "Platinum"),        # on the top band edge
    (110, "Platinum"),       # the whole scorecard
])
def test_f89_b_band_edges(points, level):
    assert _ok(F89, {"points": points})["certification_level"] == level


@pytest.mark.parametrize("points", [111, -1])
def test_f89_b_off_the_scorecard_refused(points):
    _refuses(F89, {"points": points}, _F89_OUT)


# ---------------------------------------------------------------- F90 manhours S-curve
# Hand source (the calculator's stated planner rule): both cumulative
# percentages are taken against the PLANNED total over the periods reported
# so far; productivity index = cumulative planned % / cumulative actual %.
F90 = "manhours_scurve"
_F90_OUT = ("cum_planned_pct", "cum_actual_pct", "productivity_index")


@pytest.mark.parametrize("planned, actual, cp, ca, pi", [
    # total 1000; 2 periods reported: 300 -> 30 %, 350 -> 35 %; 30/35 = 0.857
    ([100, 200, 300, 400], [120, 230], 30.0, 35.0, 0.857),
    # total 1000; 3 periods: 1000 -> 100 %, 900 -> 90 %; 100/90 = 1.111
    ([250, 250, 500], [200, 300, 400], 100.0, 90.0, 1.111),
])
def test_f90_t(planned, actual, cp, ca, pi):
    r = _ok(F90, {"planned_mh": planned, "actual_mh": actual})
    assert r["cum_planned_pct"] == pytest.approx(cp, abs=0.05)
    assert r["cum_actual_pct"] == pytest.approx(ca, abs=0.05)
    assert r["productivity_index"] == pytest.approx(pi, abs=5e-4)


@pytest.mark.parametrize("params, missing", [
    ({"planned_mh": [100, 200]}, "actual_mh"),
    ({"actual_mh": [100, 200]}, "planned_mh"),
])
def test_f90_m(params, missing):
    _asks(F90, params, missing, _F90_OUT)


@pytest.mark.parametrize("planned", [[0, 0], [0]])
def test_f90_b_no_planned_hours_refused(planned):
    # a percentage of a zero plan does not exist
    _refuses(F90, {"planned_mh": planned, "actual_mh": [10]}, _F90_OUT)


@pytest.mark.parametrize("actual, cp", [
    ([0], 10.0),       # 100 / 1000 planned so far; nothing spent: no index
    ([0, 0], 30.0),    # 300 / 1000
])
def test_f90_b_no_actual_hours_gives_no_index(actual, cp):
    r = _ok(F90, {"planned_mh": [100, 200, 700], "actual_mh": actual})
    assert r["cum_planned_pct"] == pytest.approx(cp, abs=0.05)
    assert r["cum_actual_pct"] == 0
    assert r["productivity_index"] is None


# ---------------------------------------------------------------- F91 floor-cycle weighting
# Hand source: element progress = completed / total; weighted progress =
# sum(progress x weight) / sum(weight).
F91 = "floor_cycle_progress"
_F91_OUT = ("weighted_progress", "element_progress")


@pytest.mark.parametrize("comp, tot, wt, elems, weighted", [
    # 0.9, 0.5, 0; (0.9x1 + 0.5x2 + 0x1) / 4 = 1.9 / 4 = 0.475
    ([9, 5, 0], [10, 10, 10], [1, 2, 1], [0.9, 0.5, 0.0], 0.475),
    # 0.75, 0.5; (0.75x3 + 0.5x1) / 4 = 2.75 / 4 = 0.6875
    ([3, 4], [4, 8], [3, 1], [0.75, 0.5], 0.6875),
])
def test_f91_t(comp, tot, wt, elems, weighted):
    r = _ok(F91, {"completed_units": comp, "total_units": tot, "weights": wt})
    assert r["element_progress"] == pytest.approx(elems, abs=5e-4)
    assert r["weighted_progress"] == pytest.approx(weighted, abs=5e-4)


@pytest.mark.parametrize("params, missing", [
    ({"completed_units": [1], "total_units": [2]}, "weights"),
    ({"completed_units": [1], "weights": [1]}, "total_units"),
])
def test_f91_m(params, missing):
    _asks(F91, params, missing, _F91_OUT)


@pytest.mark.parametrize("tot", [[10, 0], [0]])
def test_f91_b_element_with_no_units_refused(tot):
    comp = [0] * len(tot)
    _refuses(F91, {"completed_units": comp, "total_units": tot, "weights": [1] * len(tot)}, _F91_OUT)


@pytest.mark.parametrize("comp, tot, wt", [
    ([1, 2], [2, 4], [1]),        # two elements, one weight
    ([1], [2, 4], [1, 1]),        # one completed count for two elements
])
def test_f91_b_unequal_series_refused(comp, tot, wt):
    _refuses(F91, {"completed_units": comp, "total_units": tot, "weights": wt}, _F91_OUT)


# Weights adding to 0 give no weighted figure: the call is refused and
# names the weights (owner policy 12 Dec, P6), never a success with null.
@pytest.mark.parametrize("wt", [[0, 0], [0]])
def test_f91_b_zero_weights_give_no_weighted_figure(wt):
    n = len(wt)
    env = _refuses(F91, {"completed_units": [1] * n, "total_units": [2] * n, "weights": wt},
                   _F91_OUT)
    assert "weights add to 0" in env["error"], env


# ---------------------------------------------------------------- F92 interior finishes
# Hand source (geometry): screed = tiling = ceiling = floor area; gross wall
# face = perimeter x height; doors = rooms x doors/room x w x h; paint =
# gross - doors - windows (never below 0); blockwork = paint x shared
# fraction; skirting = perimeter - rooms x doors/room x door width.
F92 = "interior_finishes_takeoff"
_F92_OUT = ("wall_paint_m2", "blockwork_m2", "skirting_m", "gross_wall_face_m2")


@pytest.mark.parametrize("params, exp", [
    # 40 x 3 = 120 face; no doors or windows: paint 120, block 60, skirting 40
    ({"floor_area_m2": 100, "perimeter_m": 40, "room_count": 1, "floor_to_ceiling_m": 3,
      "doors_per_room": 0, "shared_wall_fraction": 0.5, "window_deduction_m2": 0},
     {"floor_screed_m2": 100, "ceiling_finish_m2": 100, "gross_wall_face_m2": 120,
      "door_deduction_m2": 0, "wall_paint_m2": 120, "blockwork_m2": 60, "skirting_m": 40}),
    # 120 x 2.8 = 336; doors 4 x 1 x 0.9 x 2.1 = 7.56; paint 336 - 7.56 - 10
    # = 318.44; block x 0.5 = 159.22; skirting 120 - 4 x 0.9 = 116.4
    ({"floor_area_m2": 250, "perimeter_m": 120, "room_count": 4, "floor_to_ceiling_m": 2.8,
      "door_width_m": 0.9, "door_height_m": 2.1, "doors_per_room": 1,
      "shared_wall_fraction": 0.5, "window_deduction_m2": 10},
     {"floor_screed_m2": 250, "ceiling_finish_m2": 250, "gross_wall_face_m2": 336,
      "door_deduction_m2": 7.56, "wall_paint_m2": 318.44, "blockwork_m2": 159.22,
      "skirting_m": 116.4}),
])
def test_f92_t(params, exp):
    r = _ok(F92, params)
    for key, val in exp.items():
        assert r[key] == pytest.approx(val, abs=0.01), key


@pytest.mark.parametrize("height, paint", [
    ("300 cm", 120.0),   # 3.0 m x 40 m
    ("10 ft", 121.92),   # 3.048 m x 40 m
])
def test_f92_u(height, paint):
    r = _ok(F92, {"floor_area_m2": "1076.391 ft2", "perimeter_m": "131.234 ft",
                  "room_count": 1, "floor_to_ceiling_m": height, "doors_per_room": 0,
                  "shared_wall_fraction": 0.5, "window_deduction_m2": 0})
    # 1076.391 ft2 x 0.09290304 = 100.0 m2; 131.234 ft x 0.3048 = 40.0 m
    assert r["floor_screed_m2"] == pytest.approx(100.0, abs=0.01)
    assert r["wall_paint_m2"] == pytest.approx(paint, abs=0.01)


@pytest.mark.parametrize("params, missing", [
    ({"floor_area_m2": 100, "perimeter_m": 40, "room_count": 1}, "floor_to_ceiling"),
    ({"floor_area_m2": 100, "room_count": 1, "floor_to_ceiling_m": 3}, "perimeter"),
])
def test_f92_m(params, missing):
    _asks(F92, params, missing, _F92_OUT)


@pytest.mark.parametrize("height", [0, -2.8])
def test_f92_b_no_height_refused(height):
    _refuses(F92, {"floor_area_m2": 100, "perimeter_m": 40, "room_count": 1,
                   "floor_to_ceiling_m": height}, _F92_OUT)


@pytest.mark.parametrize("window", [
    120,   # deductions equal the face: 120 - 120 = 0
    200,   # deductions past the face: never a negative paint area
])
def test_f92_b_paint_floors_at_zero(window):
    r = _ok(F92, {"floor_area_m2": 100, "perimeter_m": 40, "room_count": 1,
                  "floor_to_ceiling_m": 3, "window_deduction_m2": window,
                  "doors_per_room": 0, "shared_wall_fraction": 0.5})
    assert r["wall_paint_m2"] == 0
    assert r["blockwork_m2"] == 0


@pytest.mark.parametrize("frac, block", [
    (1.0, 120.0),   # every face is its own wall: 120 x 1
    (0.0, 0.0),     # no wall of its own
])
def test_f92_b_shared_fraction_ends(frac, block):
    r = _ok(F92, {"floor_area_m2": 100, "perimeter_m": 40, "room_count": 1,
                  "floor_to_ceiling_m": 3, "shared_wall_fraction": frac,
                  "doors_per_room": 0, "window_deduction_m2": 0})
    assert r["blockwork_m2"] == pytest.approx(block, abs=0.01)


# ---------------------------------------------------------------- F93 simple beam moment
# Hand source (beam table): simply supported, uniform load: M = w L^2 / 8 at
# midspan.
F93 = "beam_moment_simple"
_F93_OUT = ("max_moment_kn_m",)


@pytest.mark.parametrize("w, span, moment", [
    (10, 6, 45.0),      # 10 x 36 / 8 = 45
    (12.5, 8, 100.0),   # 12.5 x 64 / 8 = 100
])
def test_f93_t(w, span, moment):
    assert _ok(F93, {"udl_w_kn_m": w, "span_m": span})["max_moment_kn_m"] == pytest.approx(moment, abs=1e-3)


@pytest.mark.parametrize("span, moment", [
    ("20 ft", 46.452),   # 6.096 m: 10 x 37.161216 / 8 = 46.4515
    ("600 cm", 45.0),    # 6 m: 10 x 36 / 8 = 45
])
def test_f93_u(span, moment):
    assert _ok(F93, {"udl_w_kn_m": 10, "span_m": span})["max_moment_kn_m"] == pytest.approx(moment, abs=1e-3)


@pytest.mark.parametrize("params, missing", [
    ({"udl_w_kn_m": 10}, "span_m"),
    ({"span_m": 6}, "udl_w_kn_m"),
])
def test_f93_m(params, missing):
    _asks(F93, params, missing, _F93_OUT)


@pytest.mark.parametrize("params", [
    {"udl_w_kn_m": 10, "span_m": 0},     # no span: no beam
    {"udl_w_kn_m": 10, "span_m": -3},
])
def test_f93_b_no_span_refused(params):
    _refuses(F93, params, _F93_OUT)


@pytest.mark.parametrize("span", [6, 9])
def test_f93_b_no_load_gives_zero(span):
    # w = 0 is on the input range: 0 x L^2 / 8 = 0
    assert _ok(F93, {"udl_w_kn_m": 0, "span_m": span})["max_moment_kn_m"] == 0


# ---------------------------------------------------------------- F94 simple beam shear
# Hand source (statics): simply supported; each support reaction is half the
# total load: V = w L / 2 + P / 2 for a central point load P.
F94 = "beam_shear_simple"
_F94_OUT = ("max_shear_kn",)


@pytest.mark.parametrize("params, shear", [
    ({"udl_w_kn_m": 10, "span_m": 6}, 30.0),                                # 10 x 6 / 2
    ({"udl_w_kn_m": 10, "span_m": 6, "central_point_load_kn": 20}, 40.0),   # 30 + 20 / 2
    ({"central_point_load_kn": 50, "span_m": 4}, 25.0),                     # 50 / 2, no UDL
])
def test_f94_t(params, shear):
    assert _ok(F94, params)["max_shear_kn"] == pytest.approx(shear, abs=1e-3)


@pytest.mark.parametrize("span, shear", [
    ("20 ft", 30.48),   # 6.096 m: 10 x 6.096 / 2
    ("500 cm", 25.0),   # 5 m: 10 x 5 / 2
])
def test_f94_u(span, shear):
    assert _ok(F94, {"udl_w_kn_m": 10, "span_m": span})["max_shear_kn"] == pytest.approx(shear, abs=1e-3)


@pytest.mark.parametrize("params, missing", [
    ({"udl_w_kn_m": 10}, "span_m"),
    ({"span_m": 6}, "udl_w_kn_m"),   # neither load given: ask for the load
])
def test_f94_m(params, missing):
    _asks(F94, params, missing, _F94_OUT)


@pytest.mark.parametrize("params", [
    {"udl_w_kn_m": 10, "span_m": -1},
    {"udl_w_kn_m": -10, "span_m": 6},
])
def test_f94_b_negative_refused(params):
    _refuses(F94, params, _F94_OUT)


# ---------------------------------------------------------------- F95 fixed-end beam moments
# Hand source (beam table): fixed both ends, uniform load: hogging w L^2 / 12
# at the supports (the governing value); sagging w L^2 / 24 at midspan.
F95 = "beam_moment_fixed_udl"
_F95_OUT = ("support_moment_kn_m", "midspan_moment_kn_m", "max_moment_kn_m")


@pytest.mark.parametrize("w, span, sup, mid", [
    (12, 6, 36.0, 18.0),     # 12 x 36 / 12 = 36; / 24 = 18
    (10, 4.8, 19.2, 9.6),    # 10 x 23.04 / 12 = 19.2; / 24 = 9.6
])
def test_f95_t(w, span, sup, mid):
    r = _ok(F95, {"udl_w_kn_m": w, "span_m": span})
    assert r["support_moment_kn_m"] == pytest.approx(sup, abs=1e-3)
    assert r["midspan_moment_kn_m"] == pytest.approx(mid, abs=1e-3)
    assert r["max_moment_kn_m"] == pytest.approx(sup, abs=1e-3)


@pytest.mark.parametrize("span, sup", [
    ("480 cm", 19.2),     # 4.8 m
    ("20 ft", 30.968),    # 6.096 m: 10 x 37.161216 / 12 = 30.9677
])
def test_f95_u(span, sup):
    assert _ok(F95, {"udl_w_kn_m": 10, "span_m": span})["support_moment_kn_m"] == pytest.approx(sup, abs=1e-3)


@pytest.mark.parametrize("params, missing", [
    ({"udl_w_kn_m": 10}, "span_m"),
    ({"span_m": 6}, "udl_w_kn_m"),
])
def test_f95_m(params, missing):
    _asks(F95, params, missing, _F95_OUT)


@pytest.mark.parametrize("span", [0, -6])
def test_f95_b_no_span_refused(span):
    _refuses(F95, {"udl_w_kn_m": 10, "span_m": span}, _F95_OUT)


# ---------------------------------------------------------------- F96 point-load moment
# Hand source (beam table): simply supported, one point load P at a from the
# left support: M = P a b / L under the load (b = L - a); central: P L / 4.
F96 = "beam_moment_point_load"
_F96_OUT = ("max_moment_kn_m",)


@pytest.mark.parametrize("params, moment", [
    ({"point_load_kn": 40, "span_m": 8}, 80.0),                                # 40 x 8 / 4
    ({"point_load_kn": 40, "span_m": 8, "distance_from_left_m": 2}, 60.0),     # 40 x 2 x 6 / 8
    ({"point_load_kn": 30, "span_m": 6, "distance_from_left_m": 1.5}, 33.75),  # 30 x 1.5 x 4.5 / 6
])
def test_f96_t(params, moment):
    assert _ok(F96, params)["max_moment_kn_m"] == pytest.approx(moment, abs=1e-3)


@pytest.mark.parametrize("span, moment", [
    ("20 ft", 15.24),    # 10 x 6.096 / 4
    ("800 cm", 20.0),    # 10 x 8 / 4
])
def test_f96_u(span, moment):
    assert _ok(F96, {"point_load_kn": 10, "span_m": span})["max_moment_kn_m"] == pytest.approx(moment, abs=1e-3)


@pytest.mark.parametrize("params, missing", [
    ({"span_m": 8}, "point_load_kn"),
    ({"point_load_kn": 40}, "span_m"),
])
def test_f96_m(params, missing):
    _asks(F96, params, missing, _F96_OUT)


@pytest.mark.parametrize("a", [0, 8])
def test_f96_b_load_on_a_support_gives_zero(a):
    # a = 0 or a = L: one of a, b is 0, so P a b / L = 0
    assert _ok(F96, {"point_load_kn": 40, "span_m": 8, "distance_from_left_m": a})["max_moment_kn_m"] == 0


@pytest.mark.parametrize("a", [8.1, -0.1])
def test_f96_b_load_off_the_span_refused(a):
    _refuses(F96, {"point_load_kn": 40, "span_m": 8, "distance_from_left_m": a}, _F96_OUT)


# ---------------------------------------------------------------- F97 SS UDL deflection
# Hand source (beam table): simply supported, uniform load: midspan
# deflection = 5 w L^4 / (384 E I); w in N/mm (= kN/m), L in mm, E in MPa,
# I in mm4 gives mm. The calculator returns the bare figure as ``value``.
F97 = "beam_deflection_ss_udl"
_F97_OUT = ("value", "deflection")


@pytest.mark.parametrize("w, span, E, I, mm", [
    # 5 x 10 x 6000^4 / (384 x 30000 x 5e8) = 6.48e16 / 5.76e15 = 11.25
    (10, 6, 30000, 5e8, 11.25),
    # 5 x 20 x 5000^4 / (384 x 25000 x 4e8) = 6.25e16 / 3.84e15 = 16.276
    (20, 5, 25000, 4e8, 16.28),
    # twice the I of the row above: half the deflection, 8.138
    (20, 5, 25000, 8e8, 8.14),
])
def test_f97_t(w, span, E, I, mm):
    r = _ok(F97, {"w_kn_m": w, "span_m": span, "ec_mpa": E, "i_mm4": I})
    assert r["value"] == pytest.approx(mm, abs=0.01)


@pytest.mark.parametrize("span, mm", [
    ("500 cm", 16.28),        # 5 m
    ("16.4042 ft", 16.28),    # 16.4042 x 0.3048 = 5.0000 m
])
def test_f97_u(span, mm):
    r = _ok(F97, {"w_kn_m": 20, "span_m": span, "ec_mpa": 25000, "i_mm4": 4e8})
    assert r["value"] == pytest.approx(mm, abs=0.01)


@pytest.mark.parametrize("params, missing", [
    ({"w_kn_m": 10, "span_m": 6, "i_mm4": 5e8}, "ec_mpa"),
    ({"w_kn_m": 10, "span_m": 6, "ec_mpa": 30000}, "i_mm4"),
])
def test_f97_m(params, missing):
    _asks(F97, params, missing, _F97_OUT)


@pytest.mark.parametrize("w, span", [
    (10, 0),   # no span: 5 x 10 x 0 / (384 E I) = 0
    (0, 6),    # no load: 0
])
def test_f97_b_zero_span_or_load_gives_zero(w, span):
    r = _ok(F97, {"w_kn_m": w, "span_m": span, "ec_mpa": 30000, "i_mm4": 5e8})
    assert r["value"] == 0


@pytest.mark.parametrize("E", [0, -30000])
def test_f97_b_no_stiffness_refused(E):
    _refuses(F97, {"w_kn_m": 10, "span_m": 6, "ec_mpa": E, "i_mm4": 5e8}, _F97_OUT)


# ---------------------------------------------------------------- F98 steel tension
# Hand source: AISC 360-16 D2 (LRFD): yield = 0.90 Fy Ag, rupture = 0.75 Fu Ae;
# EN 1993-1-1 6.2.3: yield = A fy / 1.0, rupture = 0.9 Anet fu / 1.25.
# Capacity = the lesser; a tie is reported as yield (yield <= rupture).
F98 = "steel_tension_capacity"
_F98_OUT = ("capacity_kn", "yield_capacity_kn", "rupture_capacity_kn")


@pytest.mark.parametrize("params, cap, governs", [
    # 0.90 x 345 x 2000 = 621.0; 0.75 x 450 x 1700 = 573.75 -> rupture
    ({"gross_area_mm2": 2000, "net_area_mm2": 1700, "fy_mpa": 345, "fu_mpa": 450}, 573.75, "rupture"),
    # no net area: Ae = Ag; 0.75 x 450 x 2000 = 675.0 > 621.0 -> yield
    ({"gross_area_mm2": 2000, "fy_mpa": 345, "fu_mpa": 450}, 621.0, "yield"),
    # EC: 2000 x 355 = 710.0; 0.9 x 1700 x 510 / 1.25 = 624.24 -> rupture
    ({"gross_area_mm2": 2000, "net_area_mm2": 1700, "fy_mpa": 355, "fu_mpa": 510, "code": "EC"},
     624.24, "rupture"),
])
def test_f98_t(params, cap, governs):
    r = _ok(F98, params)
    assert r["capacity_kn"] == pytest.approx(cap, abs=0.01)
    assert r["governing_limit_state"] == governs


@pytest.mark.parametrize("params, cap", [
    # 20 cm2 = 2000 mm2 -> 573.75 as the first T row
    ({"gross_area_mm2": "20 cm2", "net_area_mm2": 1700, "fy_mpa": 345, "fu_mpa": 450}, 573.75),
    # 3.1 in2 = 2000.0 mm2; 2.6 in2 = 1677.42 mm2; 65 ksi = 448.16 MPa:
    # rupture 0.75 x 448.16 x 1677.42 = 563.81 < yield 620.53
    ({"gross_area_mm2": "3.1 in2", "net_area_mm2": "2.6 in2", "fy_mpa": "50 ksi", "fu_mpa": "65 ksi"},
     563.81),
])
def test_f98_u(params, cap):
    assert _ok(F98, params)["capacity_kn"] == pytest.approx(cap, abs=0.05)


@pytest.mark.parametrize("params", [
    {"net_area_mm2": 1700},
    {"fy_mpa": 345, "fu_mpa": 450},
])
def test_f98_m(params):
    _asks(F98, params, "gross_area_mm2", _F98_OUT)


@pytest.mark.parametrize("net, cap, governs", [
    (750, 225.0, "yield"),     # 0.9 x 250 x 1000 = 225 = 0.75 x 400 x 750: a tie
    (740, 222.0, "rupture"),   # 0.75 x 400 x 740 = 222 < 225
])
def test_f98_b_yield_rupture_tie(net, cap, governs):
    r = _ok(F98, {"gross_area_mm2": 1000, "net_area_mm2": net, "fy_mpa": 250, "fu_mpa": 400})
    assert r["capacity_kn"] == pytest.approx(cap, abs=0.01)
    assert r["governing_limit_state"] == governs


@pytest.mark.parametrize("ag", [0, -5])
def test_f98_b_no_area_refused(ag):
    _refuses(F98, {"gross_area_mm2": ag}, _F98_OUT)


# ---------------------------------------------------------------- F99 post-tensioning
# Hand source: load balancing (parabolic tendon): P = w L^2 / (8 e), with the
# share the calculator states it balances: w = 0.75 x dead load; e =
# eccentricity ratio x slab thickness (stated default 0.15); a dead load not
# given is the self-weight h x 25 kN/m3. Area = P / tendon stress (stated
# default 1300 N/mm2); strands = ceil(area / (0.78 x pi x 6.35^2 = 98.81)).
F99 = "post_tensioning_force"
_F99_OUT = ("tendon_force_kn", "tendon_area_mm2", "num_strands")


@pytest.mark.parametrize("params, force, area, strands", [
    # w = 6.0; e = 0.0375; 6 x 100 / 0.3 = 2000; 2e6 / 1300 = 1538.5; 15.57 -> 16
    ({"span_m": 10, "slab_thickness_m": 0.25, "live_load_kn_m2": 3, "dead_load_kn_m2": 8},
     2000.0, 1538.5, 16),
    # DL = 0.2 x 25 = 5; w = 3.75; e = 0.03; 3.75 x 64 / 0.24 = 1000; 769.2; 7.78 -> 8
    ({"span_m": 8, "slab_thickness_m": 0.2, "live_load_kn_m2": 2.5}, 1000.0, 769.2, 8),
])
def test_f99_t(params, force, area, strands):
    r = _ok(F99, params)
    assert r["tendon_force_kn"] == pytest.approx(force, abs=0.1)
    assert r["tendon_area_mm2"] == pytest.approx(area, abs=0.1)
    assert r["num_strands"] == strands


@pytest.mark.parametrize("span, thick", [
    ("1000 cm", "250 mm"),     # 10 m, 0.25 m
    ("32.8084 ft", 0.25),      # 32.8084 x 0.3048 = 10.0000 m
])
def test_f99_u(span, thick):
    r = _ok(F99, {"span_m": span, "slab_thickness_m": thick, "live_load_kn_m2": 3,
                  "dead_load_kn_m2": 8})
    assert r["tendon_force_kn"] == pytest.approx(2000.0, rel=_REL)


@pytest.mark.parametrize("params, missing", [
    ({"slab_thickness_m": 0.25, "live_load_kn_m2": 3}, "span_m"),
    ({"span_m": 10, "live_load_kn_m2": 3}, "slab_thickness_m"),
])
def test_f99_m(params, missing):
    _asks(F99, params, missing, _F99_OUT)


@pytest.mark.parametrize("span, force", [
    (0, 0.0),      # no span: w x 0 / (8 e) = 0
    (4, 320.0),    # 6 x 16 / 0.3 = 320
])
def test_f99_b_span(span, force):
    r = _ok(F99, {"span_m": span, "slab_thickness_m": 0.25, "live_load_kn_m2": 3,
                  "dead_load_kn_m2": 8})
    assert r["tendon_force_kn"] == pytest.approx(force, abs=0.1)


def test_f99_b_negative_span_refused():
    _refuses(F99, {"span_m": -2, "slab_thickness_m": 0.25, "live_load_kn_m2": 3,
                   "dead_load_kn_m2": 8}, _F99_OUT)


@pytest.mark.xfail(strict=True, reason=(
    "suspected defect: with no tendon drape (e = 0) P = w L^2 / (8 e) has no "
    "finite value, so no prestress can balance the load; the calculator "
    "returns success with 0 kN and 0 strands instead of refusing"))
@pytest.mark.parametrize("extra", [
    {"eccentricity_ratio": 0},     # e = 0 x 0.25
    {"slab_thickness_m": 0},       # e = 0.15 x 0
])
def test_f99_b_no_drape_refused(extra):
    params = {"span_m": 10, "slab_thickness_m": 0.25, "live_load_kn_m2": 3,
              "dead_load_kn_m2": 8}
    params.update(extra)
    _refuses(F99, params, _F99_OUT)


# ---------------------------------------------------------------- F100 progress quantity
# Hand source: planned % = planned / total x 100; actual % = actual / total
# x 100; remaining = total - actual; variance = actual % - planned %.
# No U case: every input is a quantity in the same unit, the outputs are
# percentages of like quantities.
F100 = "progress_quantity"
_F100_OUT = ("planned_percent", "actual_percent", "remaining_qty", "progress_variance_percent")


@pytest.mark.parametrize("total, planned, actual, pp, ap, rem, var", [
    (400, 120, 100, 30.0, 25.0, 300.0, -5.0),    # 120/400, 100/400, 400-100, 25-30
    (250, 50, 75, 20.0, 30.0, 175.0, 10.0),      # 50/250, 75/250, 250-75, 30-20
])
def test_f100_t(total, planned, actual, pp, ap, rem, var):
    r = _ok(F100, {"total_qty": total, "planned_qty": planned, "actual_qty": actual})
    assert r["planned_percent"] == pytest.approx(pp)
    assert r["actual_percent"] == pytest.approx(ap)
    assert r["remaining_qty"] == pytest.approx(rem)
    assert r["progress_variance_percent"] == pytest.approx(var)


@pytest.mark.parametrize("params", [
    {"planned_qty": 4},
    {"actual_qty": 4},
])
def test_f100_m_no_total(params):
    _asks(F100, params, "total_qty", _F100_OUT)


@pytest.mark.parametrize("total", [400, 10])
def test_f100_m_no_planned_or_actual(total):
    _asks(F100, {"total_qty": total}, "planned_qty", _F100_OUT)


@pytest.mark.parametrize("total", [0, -1])
def test_f100_b_no_total_refused(total):
    _refuses(F100, {"total_qty": total, "actual_qty": 1}, _F100_OUT)


@pytest.mark.parametrize("actual, ap, rem", [
    (400, 100.0, 0.0),      # on the limit: all done, nothing remains
    (450, 112.5, -50.0),    # past it: an overrun is reported, not capped
])
def test_f100_b_complete_and_overrun(actual, ap, rem):
    r = _ok(F100, {"total_qty": 400, "actual_qty": actual})
    assert r["actual_percent"] == pytest.approx(ap)
    assert r["remaining_qty"] == pytest.approx(rem)
    assert r.get("progress_variance_percent") is None   # no planned qty given


# ---------------------------------------------------------------- F101 resource line cost
# Hand source (estimate build-up): crew days = quantity / daily output;
# labour = crew days x day rate; plant = labour x plant fraction; material =
# quantity x material rate; total = labour + plant + material. A missing
# material rate is never priced: the total is flagged partial.
# No U case: money in the project's own currency, quantities in one unit.
F101 = "resource_line_cost"
_F101_OUT = ("labour_cost", "total_cost", "crew_days")


@pytest.mark.parametrize("params, days, labour, plant, mat, total", [
    # 120/15 = 8; 8 x 800 = 6400; 0.1 x 6400 = 640; 120 x 25 = 3000; 10040
    ({"quantity": 120, "daily_output": 15, "day_rate": 800, "material_rate_per_unit": 25,
      "plant_fraction_of_labour": 0.1}, 8.0, 6400.0, 640.0, 3000.0, 10040.0),
    # 90/12 = 7.5; 7.5 x 1000 = 7500; 0.2 x 7500 = 1500; 90 x 40 = 3600; 12600
    ({"quantity": 90, "daily_output": 12, "day_rate": 1000, "material_rate_per_unit": 40,
      "plant_fraction_of_labour": 0.2}, 7.5, 7500.0, 1500.0, 3600.0, 12600.0),
])
def test_f101_t(params, days, labour, plant, mat, total):
    r = _ok(F101, params)
    assert r["crew_days"] == pytest.approx(days)
    assert r["labour_cost"] == pytest.approx(labour)
    assert r["plant_cost"] == pytest.approx(plant)
    assert r["material_cost"] == pytest.approx(mat)
    assert r["total_cost"] == pytest.approx(total)
    assert r["total_is_partial"] is False


@pytest.mark.parametrize("params, missing", [
    ({"quantity": 120, "daily_output": 15}, "day_rate"),
    ({"quantity": 120, "day_rate": 800}, "daily_output"),
])
def test_f101_m(params, missing):
    _asks(F101, params, missing, _F101_OUT)


@pytest.mark.parametrize("params", [
    {"quantity": 120, "daily_output": 0, "day_rate": 800},
    {"quantity": 120, "daily_output": 15, "day_rate": 0},
])
def test_f101_b_no_output_or_rate_refused(params):
    _refuses(F101, params, _F101_OUT)


@pytest.mark.parametrize("qty, labour", [
    (120, 6400.0),   # 120/15 x 800
    (30, 1600.0),    # 30/15 x 800
])
def test_f101_b_no_material_rate_is_partial(qty, labour):
    r = _ok(F101, {"quantity": qty, "daily_output": 15, "day_rate": 800,
                   "plant_fraction_of_labour": 0})
    assert r["total_cost"] == pytest.approx(labour)
    assert r["total_is_partial"] is True
    assert not isinstance(r["material_cost"], (int, float))


@pytest.mark.parametrize("rate", [25, 40])
def test_f101_b_zero_quantity_costs_nothing(rate):
    r = _ok(F101, {"quantity": 0, "daily_output": 15, "day_rate": 800,
                   "material_rate_per_unit": rate, "plant_fraction_of_labour": 0})
    assert r["total_cost"] == 0


# ---------------------------------------------------------------- F102 embodied carbon
# Hand source: embodied CO2e = volume x the supplier EPD factor (kgCO2e/m3);
# t = kg / 1000. Every T and U row passes its own factor, so no value
# depends on the calculator's indicative grade table.
F102 = "carbon_footprint_concrete"
_F102_OUT = ("total_kgco2e", "total_tco2e")


@pytest.mark.parametrize("vol, factor, kg, t", [
    (50, 300, 15000.0, 15.0),     # 50 x 300
    (12.5, 250, 3125.0, 3.125),   # 12.5 x 250
])
def test_f102_t(vol, factor, kg, t):
    r = _ok(F102, {"volume_m3": vol, "embodied_kgco2e_m3": factor})
    assert r["total_kgco2e"] == pytest.approx(kg, abs=0.1)
    assert r["total_tco2e"] == pytest.approx(t, abs=0.001)


@pytest.mark.parametrize("vol, kg", [
    ("100 ft3", 849.5),        # 2.8316846592 m3 x 300 = 849.505
    ("353.1467 ft3", 3000.0),  # 10.0000 m3 x 300
])
def test_f102_u(vol, kg):
    r = _ok(F102, {"volume_m3": vol, "embodied_kgco2e_m3": 300})
    assert r["total_kgco2e"] == pytest.approx(kg, abs=0.1)


@pytest.mark.parametrize("params", [
    {"embodied_kgco2e_m3": 300},
    {"grade": "c30"},
])
def test_f102_m(params):
    _asks(F102, params, "volume_m3", _F102_OUT)


@pytest.mark.parametrize("vol, kg", [
    (0, 0.0),     # no concrete, no carbon
    (1, 300.0),   # one cubic metre: the factor itself
])
def test_f102_b_volume(vol, kg):
    r = _ok(F102, {"volume_m3": vol, "embodied_kgco2e_m3": 300})
    assert r["total_kgco2e"] == pytest.approx(kg)


@pytest.mark.parametrize("vol", [-1, -50])
def test_f102_b_negative_volume_refused(vol):
    _refuses(F102, {"volume_m3": vol, "embodied_kgco2e_m3": 300}, _F102_OUT)


@pytest.mark.parametrize("grade", ["zz99", "c99"])
def test_f102_b_unknown_grade_without_epd_refused(grade):
    _refuses(F102, {"volume_m3": 10, "grade": grade}, _F102_OUT)
