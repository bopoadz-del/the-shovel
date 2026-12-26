"""Formula Layer 1, batch 14 (exam 5): concrete beam bending capacity,
concrete section shear capacity, reinforcement lap length, nominal shear
stress, bolt shear capacity, fillet weld capacity, precast member erection
demand, plumbing installation programme, BIM clash tolerance, critical
path of an activity network, weighted tender evaluation, mobilisation
cost, productivity benchmark lookup, quantity / productivity / manpower /
duration.

Same rules as batches 1-13 (tests/test_formula_layer1_batch1.py):
  T  typical;
  U  different units that must convert to the formula's own unit;
  M  one required input missing -- the calculator must ASK for it and must
     NOT return the figure it would have needed that input for;
  B  boundary -- zero, a value on a limit or cap, a value past it.

Every expected value is a HAND calculation, written in the comment beside
its parametrize row:
  * beam bending capacity        ACI 318-19 22.2: a = As fy / (0.85 fc b);
                                 phi Mn = 0.9 As fy (d - a/2);
                                 EN 1992-1-1 6.1: fcd = fc/1.5, fyd = fy/1.15,
                                 x = As fyd / (0.8 b fcd), z = d - 0.4 x,
                                 MRd = As fyd z
  * section shear capacity       ACI 318-19 Table 22.5.5.1 (Av < Av,min):
                                 phi Vc = 0.75 x 0.66 ls rho^(1/3) sqrt(fc)
                                 bw d, ls = sqrt(2/(1 + 0.004 d)) <= 1,
                                 sqrt(fc) <= 8.3 MPa;
                                 EN 1992-1-1 6.2.2: VRd,c = 0.12 k
                                 (100 rho fck)^(1/3) bw d, k = 1 +
                                 sqrt(200/d) <= 2, rho <= 0.02
  * lap length                   ACI 318-19 25.4.2: ld = fy ps pg / (1.1
                                 sqrt(fc) (cb+Ktr)/db) x db, ps = 0.8 for
                                 db <= 19 mm else 1.0, pg (Table 25.4.2.5)
                                 1.0 to 420 MPa, 1.15 to 550, 1.3 above;
                                 Class B lap = 1.3 ld;
                                 EN 1992-1-1 8.4/8.7: fctd = 0.7 x 0.3
                                 fck^(2/3) / 1.5, fbd = 2.25 n2 fctd, n2 = 1
                                 for db <= 32 else (132 - db)/100, lb,rqd =
                                 db/4 x fyd/fbd, l0 = 1.5 lb,rqd
  * nominal shear stress         v = V / (b d), kN -> N: x 1000
  * critical path                CPM forward/backward pass: EF = ES + d,
                                 LS = LF - d, TF = LS - ES, FF = min ES of
                                 successors - EF
  * tender evaluation            weighted sum of 0-100 criterion scores
  * mobilisation cost            sum of the project's own rates x people x
                                 months, plus lump sums, x remote factor
  * productivity benchmark       the table in the project-control spec,
                                 section B (owner template, unverified)
  * productivity / duration      qty / man-hours, qty / productivity,
                                 man-hours / available hours, qty / daily
                                 production, remaining qty / remaining days
None was copied from the product's output. A case where the product
disagrees with the hand value would be marked ``xfail(strict=True)`` with a
one-line reason and reported as a suspected defect; the expected value is
never moved to match. Every value test runs on two inputs worked by hand
the same way.

The design code is a word, not a unit, so the U cases convert lengths,
areas and stresses only.

Unit factors (exact by definition): 1 in = 25.4 mm; 1 cm = 10 mm;
1 cm2 = 100 mm2; 1 ksi = 6.894757 MPa; 1 kN = 1000 N.

All inputs are invented numbers; no project, person or document is named.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation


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


# ---------------------------------------------------------------- F103 RC bending
F103 = "rc_beam_moment_capacity"
_F103_OUT = ("moment_capacity_kn_m",)
_F103_BASE = {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300,
              "eff_depth_mm": 500, "fc_mpa": 30}


@pytest.mark.parametrize("params, cap", [
    # a = 1500 x 420 / (0.85 x 30 x 300) = 630000 / 7650 = 82.353;
    # 0.9 x 1500 x 420 x (500 - 41.176) = 567000 x 458.824 = 260.153e6 N.mm
    (_F103_BASE, 260.15),
    # a = 2000 x 500 / (0.85 x 40 x 400) = 1e6 / 13600 = 73.529;
    # 0.9 x 2000 x 500 x (600 - 36.765) = 900000 x 563.235 = 506.912e6
    ({"steel_area_mm2": 2000, "fy_mpa": 500, "width_mm": 400, "eff_depth_mm": 600,
      "fc_mpa": 40}, 506.91),
    # EC: fcd 20, fyd 434.783; x = 652174 / 4800 = 135.870; z = 445.652;
    # 652174 x 445.652 = 290.643e6
    ({**_F103_BASE, "fy_mpa": 500, "code": "EC"}, 290.64),
])
def test_f103_t(params, cap):
    assert _ok(F103, params)["moment_capacity_kn_m"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("params", [
    # 15 cm2 = 1500 mm2, 30 cm = 300 mm, 50 cm = 500 mm -> 260.15 as above
    {**_F103_BASE, "steel_area_mm2": "15 cm2", "width_mm": "30 cm", "eff_depth_mm": "50 cm"},
    # 60.915852 ksi = 420.000 MPa; 19.685039 in = 500.000 mm -> 260.15
    {**_F103_BASE, "fy_mpa": "60.915852 ksi", "eff_depth_mm": "19.685039 in"},
])
def test_f103_u(params):
    assert _ok(F103, params)["moment_capacity_kn_m"] == pytest.approx(260.15, abs=0.02)


@pytest.mark.parametrize("missing", ["steel_area_mm2", "eff_depth_mm"])
def test_f103_m(missing):
    params = {k: v for k, v in _F103_BASE.items() if k != missing}
    _asks(F103, params, missing, _F103_OUT)


@pytest.mark.parametrize("area, cap", [
    (0, 0.0),        # no steel: a = 0, phi Mn = 0 (the declared floor 0 mm2)
    # a = 42000 / 7650 = 5.490; 0.9 x 100 x 420 x (500 - 2.745) = 37800 x
    # 497.255 = 18.796e6 N.mm
    (100, 18.80),
])
def test_f103_b_steel_floor(area, cap):
    r = _ok(F103, {**_F103_BASE, "steel_area_mm2": area})
    assert r["moment_capacity_kn_m"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("area", [-1, -1500])
def test_f103_b_negative_steel_refused(area):
    _refuses(F103, {**_F103_BASE, "steel_area_mm2": area}, _F103_OUT)


# ---------------------------------------------------------------- F104 RC shear
F104 = "rc_beam_shear_capacity"
_F104_OUT = ("shear_capacity_kn",)
_F104_BASE = {"width_mm": 300, "eff_depth_mm": 500, "fc_mpa": 30, "rho_l": 0.01}


@pytest.mark.parametrize("params, cap", [
    # ls = sqrt(2/3) = 0.8165; 0.66 x 0.8165 x 0.21544 x 5.4772 = 0.63591;
    # 0.75 x 0.63591 x 150000 = 71539 N
    (_F104_BASE, 71.54),
    # ls = sqrt(2/3.4) = 0.76696; 0.015^(1/3) = 0.24662; sqrt 40 = 6.3246;
    # 0.66 x 0.76696 x 0.24662 x 6.3246 = 0.78955; 0.75 x 0.78955 x 240000
    ({"width_mm": 400, "eff_depth_mm": 600, "fc_mpa": 40, "rho_l": 0.015}, 142.12),
    # EC: k = 1 + sqrt(0.4) = 1.63246; (100 x 0.01 x 30)^(1/3) = 3.10723;
    # 0.12 x 1.63246 x 3.10723 x 150000 = 91303 N (vmin 59.98 kN lower)
    ({**_F104_BASE, "code": "EC"}, 91.30),
])
def test_f104_t(params, cap):
    assert _ok(F104, params)["shear_capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("params", [
    {**_F104_BASE, "width_mm": "30 cm", "eff_depth_mm": "0.5 m"},           # 300, 500
    {**_F104_BASE, "width_mm": "11.811024 in", "eff_depth_mm": "50 cm"},    # 300.000, 500
])
def test_f104_u(params):
    assert _ok(F104, params)["shear_capacity_kn"] == pytest.approx(71.54, abs=0.02)


@pytest.mark.parametrize("missing", ["width_mm", "eff_depth_mm"])
def test_f104_m(missing):
    params = {k: v for k, v in _F104_BASE.items() if k != missing}
    _asks(F104, params, missing, _F104_OUT)


@pytest.mark.parametrize("fc", [68.89, 80])
def test_f104_b_sqrt_fc_cap(fc):
    # sqrt(68.89) = 8.3 exactly, the cap; 80 is past it and is held at 8.3:
    # 0.75 x 0.66 x 0.8165 x 0.21544 x 8.3 x 150000 = 108408 N for both
    r = _ok(F104, {**_F104_BASE, "fc_mpa": fc})
    assert r["shear_capacity_kn"] == pytest.approx(108.41, abs=0.01)


@pytest.mark.parametrize("d, cap", [
    (250, 43.81),   # ls = sqrt(2/2) = 1, the limit: 0.75 x 0.66 x 0.21544 x 5.4772 x 75000
    (200, 35.05),   # ls = sqrt(2/1.8) = 1.054 held at 1: same stress x 60000
])
def test_f104_b_size_factor_limit(d, cap):
    r = _ok(F104, {**_F104_BASE, "eff_depth_mm": d})
    assert r["shear_capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("rho", [0.02, 0.03])
def test_f104_b_ec_rho_cap(rho):
    # rho held at 0.02: 0.12 x 1.63246 x (60)^(1/3) = 3.91487 x 150000 = 115035 N
    r = _ok(F104, {**_F104_BASE, "rho_l": rho, "code": "EC"})
    assert r["shear_capacity_kn"] == pytest.approx(115.04, abs=0.01)


# ---------------------------------------------------------------- F105 lap length
F105 = "rebar_lap_length"
_F105_OUT = ("lap_length_mm",)
# ACI with the confinement term named: with no code the lap is the platform's
# rule of thumb, and with no confinement term both ends are given (owner, 26 Dec 2026).
_F105_BASE = {"bar_diameter_mm": 25, "fy_mpa": 420, "fc_mpa": 30, "code": "aci", "confinement_ratio": 1.5}


@pytest.mark.parametrize("params, lap", [
    # db 16 (ps 0.8): 420 x 0.8 / (1.1 x 5.47723 x 1.5) x 16 = 594.860; x 1.3
    ({**_F105_BASE, "bar_diameter_mm": 16}, 773.3),
    # db 25 (ps 1.0): 420 / 9.03742 x 25 = 1161.836; x 1.3 = 1510.39
    (_F105_BASE, 1510.4),
    # EC db 16, fy 500, fck 30: fctd = 0.7 x 0.3 x 9.65489 / 1.5 = 1.35168;
    # fbd = 3.04129; lb = 4 x 434.783 / 3.04129 = 571.84; x 1.5 = 857.76
    ({"bar_diameter_mm": 16, "fy_mpa": 500, "fc_mpa": 30, "code": "EC"}, 857.8),
])
def test_f105_t(params, lap):
    assert _ok(F105, params)["lap_length_mm"] == pytest.approx(lap, abs=0.1)


@pytest.mark.parametrize("params, lap", [
    # 0.625 in = 15.875 mm; 4 ksi = 27.579 MPa (sqrt 5.25158):
    # 420 x 0.8 / (1.1 x 5.25158 x 1.5) x 15.875 = 615.573; x 1.3 = 800.24
    ({**_F105_BASE, "bar_diameter_mm": "0.625 in", "fc_mpa": "4 ksi"}, 800.2),
    # 60 ksi = 413.685 MPa (pg 1.0): 773.318 x 413.685 / 420 = 761.69
    ({**_F105_BASE, "bar_diameter_mm": 16, "fy_mpa": "60 ksi"}, 761.7),
])
def test_f105_u(params, lap):
    assert _ok(F105, params)["lap_length_mm"] == pytest.approx(lap, abs=0.1)


@pytest.mark.parametrize("missing", ["bar_diameter_mm", "fy_mpa"])
def test_f105_m(missing):
    params = {k: v for k, v in _F105_BASE.items() if k != missing}
    _asks(F105, params, missing, _F105_OUT)


@pytest.mark.parametrize("db, lap", [
    (19, 918.3),    # ps 0.8 on the limit: 420 x 0.8 / 9.03742 x 19 x 1.3
    (20, 1208.3),   # ps 1.0 past it: 420 / 9.03742 x 20 x 1.3
])
def test_f105_b_bar_size_factor(db, lap):
    r = _ok(F105, {**_F105_BASE, "bar_diameter_mm": db})
    assert r["lap_length_mm"] == pytest.approx(lap, abs=0.1)


@pytest.mark.parametrize("fy, lap", [
    (420, 1510.4),   # pg 1.0 on the limit
    (421, 1741.1),   # pg 1.15: 421 x 1.15 / 9.03742 x 25 x 1.3
    (550, 2274.6),   # pg 1.15 on the next limit: 550 x 1.15 / 9.03742 x 32.5
    (551, 2575.9),   # pg 1.3: 551 x 1.3 / 9.03742 x 32.5
])
def test_f105_b_grade_factor_steps(fy, lap):
    r = _ok(F105, {**_F105_BASE, "fy_mpa": fy})
    assert r["lap_length_mm"] == pytest.approx(lap, abs=0.1)


@pytest.mark.parametrize("db, lap", [
    (32, 1715.5),   # n2 = 1 on the limit: 8 x 434.783 / 3.04129 x 1.5
    (40, 2330.9),   # n2 = 0.92: fbd 2.79799; 10 x 434.783 / 2.79799 x 1.5
])
def test_f105_b_ec_large_bar(db, lap):
    r = _ok(F105, {**_F105_BASE, "bar_diameter_mm": db, "fy_mpa": 500, "code": "EC"})
    assert r["lap_length_mm"] == pytest.approx(lap, abs=0.1)


@pytest.mark.parametrize("conf, lap", [
    (2.5, 906.2),    # the declared cap: 420 / (1.1 x 5.47723 x 2.5) x 25 x 1.3
    (2.0, 1132.8),   # under it: 420 / (1.1 x 5.47723 x 2.0) x 25 x 1.3 = 1132.79
])
def test_f105_b_confinement_on_cap(conf, lap):
    r = _ok(F105, {**_F105_BASE, "confinement_ratio": conf})
    assert r["lap_length_mm"] == pytest.approx(lap, abs=0.1)


@pytest.mark.parametrize("params", [
    {**_F105_BASE, "confinement_ratio": 3.0},   # past the 2.5 cap: ask, never stretch
    {**_F105_BASE, "bar_diameter_mm": 3},       # under the 4 mm floor
])
def test_f105_b_past_declared_range_refused(params):
    _refuses(F105, params, _F105_OUT)


# ---------------------------------------------------------------- F106 shear stress
F106 = "shear_stress_check"
_F106_OUT = ("shear_stress_n_mm2",)


@pytest.mark.parametrize("params, v", [
    ({"v_kn": 150, "b_mm": 300, "d_mm": 500}, 1.0),     # 150000 / 150000
    ({"v_kn": 300, "b_mm": 400, "d_mm": 600}, 1.25),    # 300000 / 240000
])
def test_f106_t(params, v):
    assert _ok(F106, params)["shear_stress_n_mm2"] == pytest.approx(v, abs=1e-3)


@pytest.mark.parametrize("params", [
    {"v_kn": "150000 N", "b_mm": "30 cm", "d_mm": "0.5 m"},              # 150 kN, 300, 500
    {"v_kn": 150, "b_mm": "11.811024 in", "d_mm": "19.685039 in"},       # 300.000, 500.000
])
def test_f106_u(params):
    assert _ok(F106, params)["shear_stress_n_mm2"] == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("params, missing", [
    ({"v_kn": 150, "b_mm": 300}, "d_mm"),
    ({"b_mm": 300, "d_mm": 500}, "v_kn"),
])
def test_f106_m(params, missing):
    _asks(F106, params, missing, _F106_OUT)


@pytest.mark.parametrize("v_kn, v", [
    (0, 0.0),      # no shear force: zero stress
    (75, 0.5),     # 75000 / 150000
])
def test_f106_b_zero_force(v_kn, v):
    r = _ok(F106, {"v_kn": v_kn, "b_mm": 300, "d_mm": 500})
    assert r["shear_stress_n_mm2"] == pytest.approx(v, abs=1e-3)


@pytest.mark.parametrize("b, v", [
    (20, 10.0),   # the declared floor: 100000 / (20 x 500)
    (25, 8.0),    # just above it: 100000 / (25 x 500)
])
def test_f106_b_width_on_floor(b, v):
    assert _ok(F106, {"v_kn": 100, "b_mm": b, "d_mm": 500})["shear_stress_n_mm2"] == pytest.approx(v)


@pytest.mark.parametrize("b", [19, 0])
def test_f106_b_width_under_floor_refused(b):
    # under the 20 mm floor (0 would divide by zero): refused, no stress
    _refuses(F106, {"v_kn": 100, "b_mm": b, "d_mm": 500}, _F106_OUT)


# ---------------------------------------------------------------- F107 bolt shear
# Hand source: AISC 360-16 J3.6 (LRFD): phi Rn = 0.75 Fnv Ab n;
# EN 1993-1-8 Table 3.4: Fv,Rd = av fub A n / 1.25, av 0.6 for classes
# 4.6/5.6/8.8 and 0.5 for 4.8/5.8/6.8/10.9/12.9; ISO 898-1: M20 tensile
# stress area 245 mm2, fub 800 (8.8) and 1000 (10.9).
F107 = "bolt_shear_capacity"
_F107_OUT = ("capacity_kn",)


@pytest.mark.parametrize("params, cap", [
    ({"bolt_area_mm2": 300}, 83.70),                                 # 0.75 x 372 x 300 (stated Fnv)
    ({"bolt_area_mm2": 300, "n_shear_planes": 2}, 167.40),           # x 2 planes
    ({"bolt_area_mm2": "M20", "shear_strength_mpa": 469}, 110.51),   # 0.75 x 469 x 314.16 (AISC body area)
    ({"bolt_area_mm2": "M20", "code": "EC", "grade": "8.8"}, 94.08),   # 0.6 x 800 x 245 / 1.25
    ({"bolt_area_mm2": "M20", "code": "EC", "grade": "10.9"}, 98.0),   # 0.5 x 1000 x 245 / 1.25
])
def test_f107_t(params, cap):
    assert _ok(F107, params)["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("params, cap", [
    # 53.954 ksi = 371.9997 MPa: 0.75 x 372.0 x 300 = 83.70
    ({"bolt_area_mm2": 300, "shear_strength_mpa": "53.954 ksi"}, 83.70),
    # 68.0215 ksi = 468.992 MPa: 0.75 x 468.992 x 314.16 (AISC body area of M20) = 110.50
    ({"bolt_area_mm2": "M20", "shear_strength_mpa": "68.0215 ksi"}, 110.50),
])
def test_f107_u_strength(params, cap):
    assert _ok(F107, params)["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.xfail(strict=True, reason=(
    "suspected defect: a bolt area given with a unit is refused as 'not a "
    "tensile stress area or a nominal metric size'; other area inputs convert it"))
@pytest.mark.parametrize("area", [
    "3 cm2",       # = 300 mm2 -> 0.75 x 372 x 300 = 83.70
    "0.465 in2",   # x 645.16 = 299.999 mm2 -> 83.70
])
def test_f107_u_area_with_unit(area):
    assert _ok(F107, {"bolt_area_mm2": area})["capacity_kn"] == pytest.approx(83.70, abs=0.01)


@pytest.mark.parametrize("params", [{}, {"shear_strength_mpa": 372, "n_shear_planes": 2}])
def test_f107_m(params):
    _asks(F107, params, "bolt_area_mm2", _F107_OUT)


@pytest.mark.parametrize("fub, cap", [
    # 1000 MPa is class 10.9 only: av 0.5 -> 0.5 x 1000 x 245 / 1.25 = 98.0
    (1000, 98.0),
    # 400 MPa is class 4.6 (0.6) and class 4.8 (0.5): no class given, the
    # stated 0.6 stays -> 0.6 x 400 x 245 / 1.25 = 47.04
    (400, 47.04),
])
def test_f107_b_ec_class_from_fub(fub, cap):
    r = _ok(F107, {"bolt_area_mm2": "M20", "code": "EC", "shear_strength_mpa": fub})
    assert r["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("planes, cap", [
    (4, 334.80),   # the declared limit: 0.75 x 372 x 300 x 4
    (3, 251.10),   # under it: 0.75 x 372 x 300 x 3
])
def test_f107_b_four_planes_on_limit(planes, cap):
    r = _ok(F107, {"bolt_area_mm2": 300, "n_shear_planes": planes})
    assert r["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("params", [
    {"bolt_area_mm2": 300, "n_shear_planes": 5},          # past the 4-plane limit
    {"bolt_area_mm2": 0},                                 # no area
    {"bolt_area_mm2": "M21"},                             # not an ISO coarse size
    {"bolt_area_mm2": "M20", "code": "EC", "grade": "9.9"},   # class not in the table
])
def test_f107_b_refused(params):
    _refuses(F107, params, _F107_OUT)


# ---------------------------------------------------------------- F108 fillet weld
# Hand source: throat = 0.707 x leg (equal-leg fillet);
# AISC 360-16 J2.4 (LRFD): phi Rn = 0.75 x 0.60 FEXX x throat x L (stated
# FEXX 490 MPa when none is given);
# EN 1993-1-8 4.5.3.3: fvw,d = fu / (sqrt 3 x bw x 1.25); EN 1993-1-1
# Table 3.1 / EN 1993-1-8 Table 4.1: S235 (360, 0.80), S275 (430, 0.85),
# S355 (510, 0.90).
F108 = "weld_capacity"
_F108_OUT = ("capacity_kn", "capacity_per_mm_kn")


@pytest.mark.parametrize("params, cap", [
    # throat 5.656; 0.45 x 490 x 5.656 = 1247.148 N/mm x 200 = 249.43 kN
    ({"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 490}, 249.43),
    # throat 4.242; 0.45 x 480 x 4.242 = 916.272 x 150 = 137.44
    ({"leg_size_mm": 6, "length_mm": 150, "electrode_strength_mpa": 480}, 137.44),
    # EC: 510 / (1.73205 x 0.9 x 1.25) = 261.729 x 5.656 x 200 = 296.07
    ({"leg_size_mm": 8, "length_mm": 200, "code": "EC", "electrode_strength_mpa": 510,
      "beta_w": 0.9}, 296.07),
])
def test_f108_t(params, cap):
    assert _ok(F108, params)["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("params", [
    {"leg_size_mm": "0.8 cm", "length_mm": "20 cm"},       # 8 mm, 200 mm
    {"leg_size_mm": 8, "length_mm": "7.874016 in"},        # 200.000 mm
])
def test_f108_u(params):
    assert _ok(F108, dict(params, electrode_strength_mpa=490))["capacity_kn"] == pytest.approx(249.43, abs=0.01)


@pytest.mark.parametrize("params, missing", [
    ({"length_mm": 200}, "leg_size_mm"),
    ({"leg_size_mm": 8}, "length_mm"),
])
def test_f108_m(params, missing):
    _asks(F108, params, missing, _F108_OUT)


@pytest.mark.parametrize("grade, cap", [
    # S275: 430 / (1.73205 x 0.85 x 1.25) = 233.659 x 5.656 x 200 = 264.31
    ("S275", 264.31),
    # S235: 360 / (1.73205 x 0.80 x 1.25) = 207.846 x 5.656 x 200 = 235.12
    ("S235", 235.12),
])
def test_f108_b_ec_parent_metal_table(grade, cap):
    r = _ok(F108, {"leg_size_mm": 8, "length_mm": 200, "code": "EC", "steel_grade": grade})
    assert r["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("leg, cap", [
    (2, 62.36),   # the declared floor: 0.45 x 490 x 1.414 x 200
    (3, 93.54),   # above it: 0.45 x 490 x 2.121 x 200 = 93.536
])
def test_f108_b_leg_on_floor(leg, cap):
    r = _ok(F108, {"leg_size_mm": leg, "length_mm": 200, "electrode_strength_mpa": 490})
    assert r["capacity_kn"] == pytest.approx(cap, abs=0.01)


@pytest.mark.parametrize("params", [
    {"leg_size_mm": 1.9, "length_mm": 200, "electrode_strength_mpa": 490},                        # under the 2 mm floor
    {"leg_size_mm": 8, "length_mm": 0, "electrode_strength_mpa": 490},                        # no length
    {"leg_size_mm": 8, "length_mm": 200, "code": "EC", "steel_grade": "S300"},  # grade not tabulated
])
def test_f108_b_refused(params):
    _refuses(F108, params, _F108_OUT)


# ---------------------------------------------------------------- F109 precast erection
# Lift planning practice (BS 7121-1 / ASME B30.5 pick charts): effective
# hook load = (member weight + rigging) x dynamic allowance; utilisation =
# effective / allowable pick weight at the radius x 100; safe while <= 100 %.
F109 = "precast_beam_erection_check"
_F109_OUT = ("effective_lift_weight_t", "utilization_pct", "is_safe")
_F109_BASE = {"beam_weight_t": 12, "beam_length_m": 10, "crane_capacity_t": 25,
              "lift_radius_m": 15}


@pytest.mark.parametrize("params, eff, util", [
    # (12 + 0.5) x 1.25 = 15.625 t; 15.625 / 25 = 62.5 %
    (_F109_BASE, 15.625, 62.5),
    # (20 + 1.0) x 1.1 = 23.1 t; 23.1 / 30 = 77.0 %
    ({"beam_weight_t": 20, "beam_length_m": 14, "crane_capacity_t": 30,
      "lift_radius_m": 18, "rigging_weight_t": 1.0, "dynamic_factor": 1.1}, 23.1, 77.0),
])
def test_f109_t(params, eff, util):
    r = _ok(F109, params)
    assert r["effective_lift_weight_t"] == pytest.approx(eff, abs=0.01)
    assert r["utilization_pct"] == pytest.approx(util, abs=0.1)
    assert r["is_safe"] is True


@pytest.mark.parametrize("params", [
    dict(_F109_BASE, beam_weight_t="12000 kg"),                       # 12 t
    dict(_F109_BASE, crane_capacity_t="25000 kg", beam_length_m="393.7 in"),  # 25 t, 10.0 m
])
def test_f109_u(params):
    r = _ok(F109, params)
    assert r["effective_lift_weight_t"] == pytest.approx(15.625, abs=0.01)
    assert r["utilization_pct"] == pytest.approx(62.5, abs=0.1)


@pytest.mark.parametrize("missing", ["crane_capacity_t", "beam_weight_t"])
def test_f109_m(missing):
    params = {k: v for k, v in _F109_BASE.items() if k != missing}
    _asks(F109, params, missing, _F109_OUT)


@pytest.mark.parametrize("weight, util, safe", [
    # (19.5 + 0.5) x 1.25 = 25.0 t = 100.0 % of 25 t: on the limit, still safe
    (19.5, 100.0, True),
    # (19.6 + 0.5) x 1.25 = 25.125 t = 100.5 %: past it, not safe
    (19.6, 100.5, False),
])
def test_f109_b_on_and_past_capacity(weight, util, safe):
    r = _ok(F109, dict(_F109_BASE, beam_weight_t=weight))
    assert r["utilization_pct"] == pytest.approx(util, abs=0.1)
    assert r["is_safe"] is safe


@pytest.mark.parametrize("params", [
    dict(_F109_BASE, crane_capacity_t=0),       # no allowable pick weight
    dict(_F109_BASE, dynamic_factor=0.9),       # an allowance below 1 lightens the load
])
def test_f109_b_refused(params):
    _refuses(F109, params, _F109_OUT)


# ---------------------------------------------------------------- F110 plumbing programme
# The sequence: submittal, procurement, 1st fix ceil(A/r1), 2nd fix
# ceil(A/r2), final fix ceil(A/r3), water connection, testing ceil(A/r4),
# handover, each worked stage at least 1 d; A = floor area x floors. The
# stage rates and fixed days are the project's (owner policy 12 Dec, P1):
# the plan below passes the figures the calculator used to assume --
# submittal 7 d, procurement 21 d, 1st fix 40, 2nd fix 60, final fix 80,
# testing 50 m2/d, water connection 7 d, handover 3 d; fixed stages
# 7 + 21 + 7 + 3 = 38 d.
F110 = "plumbing_flow_programme"
_F110_OUT = ("total_days", "stages")
_F110_PLAN = {
    "num_floors": 1,
    "stage_output_rates": {"1st_fix_marking_piping": 40, "2nd_fix_sanitary_fittings": 60,
                           "final_fix_pumps_tanks": 80, "testing_commissioning": 50},
    "fixed_stage_days": {"material_submittal": 7, "procurement": 21,
                         "water_connection": 7, "handover": 3},
}


@pytest.mark.parametrize("params, total", [
    # A 2400: 60 + 40 + 30 + 48 + 38 = 216
    ({"floor_area_m2": 1200, "num_floors": 2}, 216),
    # A 900: ceil 22.5 = 23, 15, ceil 11.25 = 12, 18; 23 + 15 + 12 + 18 + 38 = 106
    ({"floor_area_m2": 300, "num_floors": 3}, 106),
])
def test_f110_t(params, total):
    r = _ok(F110, {**_F110_PLAN, **params})
    assert r["total_days"] == total
    last = list(r["stages"].values())[-1]
    assert last["cumulative_days"] == total


@pytest.mark.parametrize("params", [
    # 12000 ft2 x 0.09290304 = 1114.836 m2: 28 + 19 + 14 + 23 + 38 = 122
    {"floor_area_m2": "12000 ft2"},
    # 0.1114836 ha = 1114.836 m2, same programme
    {"floor_area_m2": "0.1114836 ha"},
])
def test_f110_u(params):
    assert _ok(F110, {**_F110_PLAN, **params})["total_days"] == 122


@pytest.mark.parametrize("params", [{}, {"num_floors": 4}])
def test_f110_m(params):
    _asks(F110, params, "floor_area_m2", _F110_OUT)


@pytest.mark.parametrize("area, total", [
    (40, 42),   # every worked stage exactly 1 d: 4 + 38
    (41, 43),   # 1st fix past one day's output: ceil(41/40) = 2; 5 + 38
])
def test_f110_b_one_day_step(area, total):
    assert _ok(F110, {**_F110_PLAN, "floor_area_m2": area})["total_days"] == total


# No area means no work: a floor area of 0 is refused (owner, 12 Dec), as a
# negative one always was.
@pytest.mark.parametrize("params", [
    {"floor_area_m2": 0},
    {"floor_area_m2": 0, "num_floors": 5},
])
def test_f110_b_zero_area_refused(params):
    _refuses(F110, params, _F110_OUT)


# ---------------------------------------------------------------- F111 clash tolerance
# No standard publishes a clash tolerance per LOD: the calculator says the
# project BEP governs. So no tolerance VALUE is asserted here. What is
# checked has a source: the LOD scale itself (BIMForum LOD Specification:
# 100, 200, 300, 350, 400, 500) and that a more developed model is checked
# to a tolerance no looser than a less developed one.
F111 = "bim_clash_tolerance"
_F111_OUT = ("clash_tolerance_mm",)


@pytest.mark.parametrize("lower, higher", [(200, 300), (350, 400)])
def test_f111_t_tolerance_does_not_loosen_with_development(lower, higher):
    lo = _ok(F111, {"lod": lower})["clash_tolerance_mm"]
    hi = _ok(F111, {"lod": higher})["clash_tolerance_mm"]
    assert lo is not None and hi is not None
    assert hi <= lo


@pytest.mark.parametrize("lod", [300, 500])
def test_f111_t_lod_echoed(lod):
    assert _ok(F111, {"lod": lod})["lod"] == lod


def test_f111_m_default_is_disclosed():
    # lod has a default; when omitted the result must say a default was used
    r = _ok(F111, {})
    assert any(d.get("parameter") == "lod" for d in r.get("defaults_used") or [])
    r2 = _ok(F111, {"lod": 400})
    assert not any(d.get("parameter") == "lod" for d in r2.get("defaults_used") or [])


@pytest.mark.parametrize("lod", [
    250,   # inside the range but not a level on the LOD scale
    600,   # past the top of the scale
])
def test_f111_b_refused(lod):
    _refuses(F111, {"lod": lod}, _F111_OUT)


# ---------------------------------------------------------------- F112 CPM network
# Forward pass ES = max EF of predecessors (0 at the start), EF = ES + d;
# backward pass LF = min LS of successors (project end for the last),
# LS = LF - d; TF = LS - ES; FF = min ES of successors - EF. Offsets are
# working days from the start of the first activity.
F112 = "cpm_network"
_F112_OUT = ("project_duration", "critical_path")
_F112_NET1 = [
    {"id": "A", "duration": 3},
    {"id": "B", "duration": 4, "predecessors": ["A"]},
    {"id": "C", "duration": 2, "predecessors": ["A"]},
    {"id": "D", "duration": 5, "predecessors": ["B", "C"]},
]
_F112_NET2 = [
    {"id": "P", "duration": 2},
    {"id": "Q", "duration": 6, "predecessors": ["P"]},
    {"id": "R", "duration": 3, "predecessors": ["P"]},
    {"id": "S", "duration": 4, "predecessors": ["R"]},
    {"id": "T", "duration": 1, "predecessors": ["Q", "S"]},
]


def _f112_rows(result: dict) -> dict:
    return {row["id"]: row for row in result["activities"]}


@pytest.mark.parametrize("net, duration, critical, floats", [
    # A 0-3; B 3-7; C 3-5; D max(7, 5) = 7 -> 12. Backward: D LS 7; B LS 3;
    # C LS 5; A LS 0. TF: A 0, B 0, C 5 - 3 = 2, D 0; FF C = 7 - 5 = 2
    (_F112_NET1, 12, ["A", "B", "D"], {"A": (0, 0), "B": (0, 0), "C": (2, 2), "D": (0, 0)}),
    # P 0-2; Q 2-8; R 2-5; S 5-9; T max(8, 9) = 9 -> 10. Backward: T LS 9;
    # Q LS 3, TF 1; S LS 5; R LS 2; P LS 0. FF Q = 9 - 8 = 1
    (_F112_NET2, 10, ["P", "R", "S", "T"],
     {"P": (0, 0), "Q": (1, 1), "R": (0, 0), "S": (0, 0), "T": (0, 0)}),
])
def test_f112_t(net, duration, critical, floats):
    r = _ok(F112, {"activities": net})
    assert r["project_duration"] == duration
    assert list(r["critical_path"]) == critical
    rows = _f112_rows(r)
    for aid, (tf, ff) in floats.items():
        assert (rows[aid]["total_float"], rows[aid]["free_float"]) == (tf, ff), aid


@pytest.mark.parametrize("params", [
    # predecessors as one comma-separated string instead of a list
    {"activities": [{"id": "A", "duration": 3},
                    {"id": "B", "duration": 4, "predecessors": "A"},
                    {"id": "C", "duration": 2, "predecessors": "A"},
                    {"id": "D", "duration": 5, "predecessors": "B, C"}]},
    # durations as text, the network as one JSON string
    {"activities": '[{"id": "A", "duration": "3"}, '
                   '{"id": "B", "duration": "4", "predecessors": ["A"]}, '
                   '{"id": "C", "duration": "2", "predecessors": ["A"]}, '
                   '{"id": "D", "duration": "5", "predecessors": ["B", "C"]}]'},
])
def test_f112_u_other_forms_same_network(params):
    r = _ok(F112, params)   # same network as _F112_NET1 worked above
    assert r["project_duration"] == 12
    assert list(r["critical_path"]) == ["A", "B", "D"]


@pytest.mark.parametrize("params, missing", [
    ({}, "activities"),
    ({"activities": [{"id": "A", "duration": 3},
                     {"id": "B", "predecessors": ["A"]}]}, "duration"),
])
def test_f112_m(params, missing):
    _asks(F112, params, missing, _F112_OUT)


@pytest.mark.parametrize("net, duration", [
    # a zero-day milestone M between A and B: A 0-3, M 3-3, B 3-5 -> 5
    ([{"id": "A", "duration": 3}, {"id": "M", "duration": 0, "predecessors": ["A"]},
      {"id": "B", "duration": 2, "predecessors": ["M"]}], 5),
    # the same chain without the milestone: still 5
    ([{"id": "A", "duration": 3}, {"id": "B", "duration": 2, "predecessors": ["A"]}], 5),
])
def test_f112_b_zero_duration_milestone(net, duration):
    r = _ok(F112, {"activities": net})
    assert r["project_duration"] == duration
    assert all(row["total_float"] == 0 for row in r["activities"])


@pytest.mark.parametrize("net", [
    # a loop: A waits for B and B waits for A
    [{"id": "A", "duration": 2, "predecessors": ["B"]},
     {"id": "B", "duration": 2, "predecessors": ["A"]}],
    # a duration that is not a whole working day
    [{"id": "A", "duration": 2.5}],
    # a negative duration
    [{"id": "A", "duration": -1}],
])
def test_f112_b_refused(net):
    _refuses(F112, {"activities": net}, _F112_OUT)


# ---------------------------------------------------------------- F113 tender evaluation
# Weighted total = sum(score_c x weight_c). The weights are the user's or
# the tender's (owner policy 12 Dec, P1): the cases pass the figures the
# calculator used to assume -- technical 45, commercial 45, hse 7,
# local_content 3, in percent adding to 100 (owner policy 12 Dec, P4). A missing criterion score is refused, never read as
# 0, so a 0 is written where a case means 0. Highest total ranks first;
# equal totals share a rank.
F113 = "evaluate_tender"
_F113_OUT = ("ranked_tenderers", "recommended")
_F113_W = {"technical": 45, "commercial": 45, "hse": 7, "local_content": 3}
_F113_ZERO = {"hse_score": 0, "local_content_score": 0}
_F113_AB = [
    {"name": "A", "technical_score": 80, "commercial_score": 70, "hse_score": 90,
     "local_content_score": 50},
    {"name": "B", "technical_score": 70, "commercial_score": 85, "hse_score": 80,
     "local_content_score": 100},
]
_F113_CD = [
    {"name": "C", "technical_score": 90, "commercial_score": 60, **_F113_ZERO},
    {"name": "D", "technical_score": 75, "commercial_score": 80, **_F113_ZERO},
]


def _f113_totals(result: dict) -> dict:
    return {t["name"]: t["weighted_total"] for t in result["ranked_tenderers"]}


@pytest.mark.parametrize("params, totals, winner", [
    # A: 36 + 31.5 + 6.3 + 1.5 = 75.3; B: 31.5 + 38.25 + 5.6 + 3.0 = 78.35
    ({"tenderers": _F113_AB, "weights": _F113_W}, {"A": 75.3, "B": 78.35}, "B"),
    # the same weights, hse and local content scored 0: C 40.5 + 27 = 67.5;
    # D 33.75 + 36 = 69.75
    ({"tenderers": _F113_CD, "weights": _F113_W}, {"C": 67.5, "D": 69.75}, "D"),
    # the user's weights 60 / 40 flip the ranking: C 54 + 24 = 78; D 45 + 32 = 77
    ({"tenderers": _F113_CD, "weights": {"technical": 60, "commercial": 40}},
     {"C": 78.0, "D": 77.0}, "C"),
])
def test_f113_t(params, totals, winner):
    r = _ok(F113, params)
    assert _f113_totals(r) == pytest.approx(totals, abs=0.01)
    assert r["recommended"]["name"] == winner
    assert [t["rank"] for t in r["ranked_tenderers"]] == [1, 2]


@pytest.mark.parametrize("tenderers", [
    # bare criterion keys, read when <c>_score is absent (the declared fallback)
    [{"name": "C", "technical": 90, "commercial": 60, "hse": 0, "local_content": 0},
     {"name": "D", "technical": 75, "commercial": 80, "hse": 0, "local_content": 0}],
    # scores written as text
    [{"name": "C", "technical_score": "90", "commercial_score": "60",
      "hse_score": "0", "local_content_score": "0"},
     {"name": "D", "technical_score": "75", "commercial_score": "80",
      "hse_score": "0", "local_content_score": "0"}],
])
def test_f113_u_other_forms_same_scores(tenderers):
    r = _ok(F113, {"tenderers": tenderers, "weights": _F113_W})   # same as _F113_CD worked above
    assert _f113_totals(r) == pytest.approx({"C": 67.5, "D": 69.75}, abs=0.01)


@pytest.mark.parametrize("params", [{}, {"weights": {"technical": 50, "commercial": 50}}])
def test_f113_m(params):
    _asks(F113, params, "tenderers", _F113_OUT)


@pytest.mark.parametrize("low, high, ranks", [
    (0, 100, [1, 2]),   # 0 x 0.45 = 0; 100 x 0.45 = 45.0
    (0, 0, [1, 1]),     # both 0: totals 0 and 0 share rank 1
])
def test_f113_b_scale_ends(low, high, ranks):
    others = {"commercial_score": 0, **_F113_ZERO}
    r = _ok(F113, {"tenderers": [{"name": "L", "technical_score": low, **others},
                                 {"name": "H", "technical_score": high, **others}],
                   "weights": _F113_W})
    assert _f113_totals(r) == pytest.approx({"L": low * 0.45, "H": high * 0.45}, abs=0.01)
    assert sorted(t["rank"] for t in r["ranked_tenderers"]) == ranks
    if low == high:   # a tie at the top recommends nobody
        assert r["recommended"] is None
        assert sorted(r["tie_at_top"]) == ["H", "L"]


@pytest.mark.parametrize("tenderers", [
    # no submission carries any weighted criterion
    [{"name": "X"}, {"name": "Y"}],
    [{"name": "X", "price": 5000}, {"name": "Y", "programme_weeks": 40}],
])
def test_f113_b_no_scores_refused(tenderers):
    _refuses(F113, {"tenderers": tenderers, "weights": _F113_W}, _F113_OUT)


# A weighted criterion a tenderer was not scored on is asked for by name:
# a missing score is never counted as 0 (owner policy 12 Dec, P7).
def test_f113_b_missing_criterion_score_refused():
    cd = [{k: v for k, v in t.items() if k not in _F113_ZERO} for t in _F113_CD]
    env = _refuses(F113, {"tenderers": cd, "weights": _F113_W}, _F113_OUT)
    assert "C has no score for hse" in env["error"]
    assert "a missing score is not counted as 0" in env["error"]


# No weights given: asked for, none assumed.
def test_f113_b_weights_are_asked_for():
    _asks(F113, {"tenderers": _F113_AB}, "weights", _F113_OUT)


# A single scored submission reaches the kernel as a one-item list (the
# envelope's binder used to unwrap every one-item list, which refused it).
@pytest.mark.parametrize("tenderer, total", [
    # 80 x 0.45 + 70 x 0.45 = 67.5
    ({"name": "X", "technical_score": 80, "commercial_score": 70, **_F113_ZERO}, 67.5),
    # 100 x 0.45 = 45.0
    ({"name": "Y", "technical_score": 100, "commercial_score": 0, **_F113_ZERO}, 45.0),
])
def test_f113_b_single_submission_scored(tenderer, total):
    r = _ok(F113, {"tenderers": [tenderer], "weights": _F113_W})
    assert r["recommended"]["weighted_total"] == pytest.approx(total, abs=0.01)


# ---------------------------------------------------------------- F114 mobilisation cost
# Hand formula (the calculator's declared composition; every rate is an input):
#   monthly   = (office + camp + transport + safety) x N x f
#   recurring = monthly x months
#   fixed     = (office set-up + camp set-up + demob + safety set-up
#                + N x IT x months + warehouse) x f
#   total     = recurring + fixed
F114 = "mobilization_cost_estimate"
_F114_OUT = ("grand_total", "total_recurring", "total_fixed")
_F114_A = {
    "num_personnel": 50, "duration_months": 12, "remote_area_factor": 1,
    "office_rate_per_person_month": 100, "camp_rate_per_person_month": 300,
    "transport_rate_per_person_month": 80, "safety_medical_rate_per_person_month": 20,
    "it_rate_per_person_month": 15, "office_setup_cost": 20000, "camp_setup_cost": 50000,
    "safety_setup_cost": 5000, "warehouse_equipment_cost": 10000, "demobilization_cost": 15000,
}
_F114_B = {
    "num_personnel": 20, "duration_months": 6, "remote_area_factor": 1.2,
    "office_rate_per_person_month": 150, "camp_rate_per_person_month": 250,
    "transport_rate_per_person_month": 50, "safety_medical_rate_per_person_month": 30,
    "it_rate_per_person_month": 10, "office_setup_cost": 10000, "camp_setup_cost": 30000,
    "safety_setup_cost": 4000, "warehouse_equipment_cost": 6000, "demobilization_cost": 8000,
}


@pytest.mark.parametrize("params, recurring, fixed, total", [
    # (100+300+80+20) x 50 = 25 000 / month; x 12 = 300 000;
    # IT 50 x 15 x 12 = 9 000; fixed 20 000+50 000+15 000+5 000+9 000+10 000 = 109 000
    (_F114_A, 300000, 109000, 409000),
    # (150+250+50+30) x 20 x 1.2 = 11 520 / month; x 6 = 69 120;
    # IT 20 x 10 x 6 = 1 200; fixed (10 000+30 000+8 000+4 000+1 200+6 000) x 1.2 = 71 040
    (_F114_B, 69120, 71040, 140160),
])
def test_f114_t(params, recurring, fixed, total):
    r = _ok(F114, params)
    assert r["total_recurring"] == pytest.approx(recurring, abs=1)
    assert r["total_fixed"] == pytest.approx(fixed, abs=1)
    assert r["grand_total"] == pytest.approx(total, abs=1)


@pytest.mark.parametrize("params, total", [
    # 1 year = 12 months: same as the 12-month case, 409 000
    ({**_F114_A, "duration_months": "1 year"}, 409000),
    # 0.5 year = 6 months: same as the 6-month case, 140 160
    ({**_F114_B, "duration_months": "0.5 year"}, 140160),
])
def test_f114_u(params, total):
    assert _ok(F114, params)["grand_total"] == pytest.approx(total, abs=1)


@pytest.mark.parametrize("drop", ["demobilization_cost", "camp_rate_per_person_month"])
def test_f114_m(drop):
    params = {k: v for k, v in _F114_A.items() if k != drop}
    _asks(F114, params, drop, _F114_OUT)


@pytest.mark.parametrize("params, total", [
    # camp excluded: its rates are not asked for and add nothing:
    # 200 x 50 x 12 = 120 000; fixed 20 000+15 000+5 000+9 000+10 000 = 59 000
    ({k: v for k, v in {**_F114_A, "include_camp": False}.items()
      if k not in ("camp_rate_per_person_month", "camp_setup_cost")}, 179000),
    # transport excluded: 420 x 50 x 12 = 252 000; fixed unchanged 109 000
    ({k: v for k, v in {**_F114_A, "include_transport": False}.items()
      if k != "transport_rate_per_person_month"}, 361000),
])
def test_f114_b_excluded_item_not_asked(params, total):
    assert _ok(F114, params)["grand_total"] == pytest.approx(total, abs=1)


@pytest.mark.parametrize("factor, total", [
    (1.0, 409000),   # lower end of the declared 1-3 range
    (3.0, 1227000),  # upper end: 900 000 + 109 000 x 3 = 1 227 000
])
def test_f114_b_factor_range_ends(factor, total):
    assert _ok(F114, {**_F114_A, "remote_area_factor": factor})["grand_total"] == pytest.approx(total, abs=1)


@pytest.mark.parametrize("factor", [0.5, 3.5])
def test_f114_b_factor_outside_range_refused(factor):
    _refuses(F114, {**_F114_A, "remote_area_factor": factor}, _F114_OUT)


@pytest.mark.parametrize("people, total", [
    # lower end of the declared 1-100000 range: 500 x 1 x 12 = 6 000;
    # IT 1 x 15 x 12 = 180; fixed 100 000 + 180 = 100 180; total 106 180
    (1, 106180),
    # 500 x 2 x 12 = 12 000; IT 2 x 15 x 12 = 360; fixed 100 360; total 112 360
    (2, 112360),
])
def test_f114_b_smallest_crews_priced(people, total):
    assert _ok(F114, {**_F114_A, "num_personnel": people})["grand_total"] == pytest.approx(total, abs=1)


@pytest.mark.parametrize("people", ["0", -5])
def test_f114_b_below_range_personnel_refused(people):
    # below the declared 1-100000 range, given as text or as a negative number
    _refuses(F114, {**_F114_A, "num_personnel": people}, _F114_OUT)


# A numeric 0, below the declared 1-100000 range, is refused like the text
# '0' and -5 (it used to be replaced by a built-in 100 and priced; no
# figure is assumed since the owner's 12 Dec policy, P1).
@pytest.mark.parametrize("people", [0, 0.0])
def test_f114_b_zero_personnel_refused(people):
    _refuses(F114, {**_F114_A, "num_personnel": people}, _F114_OUT)


# ---------------------------------------------------------------- F115 productivity benchmark
# Hand source: the benchmark table in SPEC_09NOV_PROJECT_CONTROL_FORMULAS_AND_RATES
# section B (owner-supplied planner template, unverified; m2 per crew-day).
# The values below are read from that table, not from the product.
F115 = "productivity_benchmark"
_F115_OUT = ("rate_per_crew_day",)


@pytest.mark.parametrize("item, rate", [
    ("blockwork walls", 12.0),       # table B row 1
    ("ceramic tiles floors", 40.0),  # table B row 7
])
def test_f115_t(item, rate):
    r = _ok(F115, {"work_item": item})
    assert r["rate_per_crew_day"] == pytest.approx(rate)
    assert r["unit"] == "m2"


@pytest.mark.parametrize("item, rate", [
    ("Blockwork (walls)", 12.0),        # the table's own spelling
    ("INTERNAL-WALL  plaster", 20.0),   # case, hyphen and spacing do not matter
])
def test_f115_u_name_forms(item, rate):
    assert _ok(F115, {"work_item": item})["rate_per_crew_day"] == pytest.approx(rate)


@pytest.mark.parametrize("params", [{}, {"work_item": ""}])
def test_f115_m_asks_for_work_item(params):
    _asks(F115, params, "work item", _F115_OUT)


@pytest.mark.parametrize("item", ["curtain wall glazing", "structural steel erection"])
def test_f115_m_unlisted_item_gets_no_rate(item):
    r = _ok(F115, {"work_item": item})
    assert r["rate_per_crew_day"] is None
    assert "project" in r["flag"].lower()


@pytest.mark.parametrize("item", ["ceiling plaster", "epoxy paint floors"])
def test_f115_b_never_a_project_figure(item):
    # section B: tier GENERAL, confidence MEDIUM at most, provenance says unverified
    r = _ok(F115, {"work_item": item})
    assert r["tier"] == "GENERAL"
    assert r["confidence"] == "MEDIUM"
    assert "unverified" in r["provenance"].lower()


@pytest.mark.parametrize("item, flagged", [
    ("ceramic tiles walls", True),    # table B note: "optimistic vs floor; flag"
    ("ceramic tiles floors", False),  # same rate, no note in the table
])
def test_f115_b_wall_tiling_flag(item, flagged):
    flag = _ok(F115, {"work_item": item})["flag"] or ""
    assert ("optimistic" in flag.lower()) is flagged


# ---------------------------------------------------------------- F116 productivity / manpower / duration
# Hand formulas (planner's sheet): productivity = qty / man-hours;
# man-hours = qty / productivity; manpower = man-hours / available hours;
# duration = qty / daily production; cost = duration x crew cost per day;
# daily required production = remaining qty / remaining days.
F116 = "productivity_manpower_duration"
_F116_OUT = ("duration", "productivity", "manhours_required", "required_manpower",
             "daily_required_production", "total_cost")


@pytest.mark.parametrize("params, duration, cost", [
    # 3000 / 120 = 25 d; 25 x 1500 = 37 500
    ({"quantity": 3000, "daily_production": 120, "crew_cost_per_day": 1500}, 25.0, 37500.0),
    # 1800 / 90 = 20 d; 20 x 2000 = 40 000
    ({"quantity": 1800, "daily_production": 90, "crew_cost_per_day": 2000}, 20.0, 40000.0),
])
def test_f116_t_duration_and_cost(params, duration, cost):
    r = _ok(F116, params)
    assert r["duration"] == pytest.approx(duration)
    assert r["total_cost"] == pytest.approx(cost)


@pytest.mark.parametrize("params, manhours, crew", [
    # 1200 / 2.5 = 480 mh; 480 / 80 = 6
    ({"quantity": 1200, "productivity": 2.5, "available_hours": 80}, 480.0, 6.0),
    # 900 / 1.5 = 600 mh; 600 / 120 = 5
    ({"quantity": 900, "productivity": 1.5, "available_hours": 120}, 600.0, 5.0),
])
def test_f116_t_manpower(params, manhours, crew):
    r = _ok(F116, params)
    assert r["manhours_required"] == pytest.approx(manhours)
    assert r["required_manpower"] == pytest.approx(crew)


@pytest.mark.parametrize("params, daily", [
    ({"remaining_qty": 3000, "remaining_days": 15}, 200.0),  # 3000 / 15
    ({"remaining_qty": 1000, "remaining_days": 8}, 125.0),   # 1000 / 8
])
def test_f116_t_daily_required(params, daily):
    assert _ok(F116, params)["daily_required_production"] == pytest.approx(daily)


@pytest.mark.parametrize("params, prod", [
    # 15 000 min = 250 h; 500 / 250 = 2
    ({"quantity_executed": 500, "man_hours": "15000 min"}, 2.0),
    # 10 800 min = 180 h; 720 / 180 = 4
    ({"quantity_executed": 720, "man_hours": "10800 min"}, 4.0),
])
def test_f116_u_minutes(params, prod):
    assert _ok(F116, params)["productivity"] == pytest.approx(prod)


@pytest.mark.parametrize("rate, field, value", [
    # a rate written per gang-day is daily production: 3000 / 120 = 25 d
    ("120 m2 per gang-day", "duration", 25.0),
    # a rate written per hour is productivity: 3000 / 2.5 = 1200 mh
    ("2.5 m2 per hour", "manhours_required", 1200.0),
])
def test_f116_u_unit_on_the_rate_decides(rate, field, value):
    r = _ok(F116, {"quantity": 3000, "productivity": rate})
    assert r[field] == pytest.approx(value)


@pytest.mark.parametrize("params", [{"quantity": 3000}, {"manpower": 12}])
def test_f116_m_no_pair_no_figure(params):
    _refuses(F116, params, _F116_OUT)


@pytest.mark.parametrize("params, missing", [
    ({"quantity_executed": 500, "man_hours": 0}, "man_hours"),
    ({"remaining_qty": 3000, "remaining_days": 0}, "remaining_days"),
])
def test_f116_b_zero_divisor_asks(params, missing):
    _asks(F116, params, missing, _F116_OUT)


@pytest.mark.parametrize("params, field, value", [
    # 500 / 0.5 = 1000
    ({"quantity_executed": 500, "man_hours": 0.5}, "productivity", 1000.0),
    # 3000 / 1 = 3000
    ({"remaining_qty": 3000, "remaining_days": 1}, "daily_required_production", 3000.0),
])
def test_f116_b_smallest_divisor_computes(params, field, value):
    assert _ok(F116, params)[field] == pytest.approx(value)
