"""Masonry wall capacity and beam support reactions, each beside a hand calculation
from the code equation on two sets of figures (owner, 26 Dec: "Cross check all these
formulas"). The hand side is worked here from the equation itself, not from the
calculator: TMS 402 and EN 1996-1-1 Annex G for the wall, statics and the fixed-end
formulas for the beam."""
from __future__ import annotations

import math

import pytest

from app.lib.construction_formulas import run_calculation


def _run(name, inputs):
    envelope = run_calculation(name, dict(inputs))
    assert envelope["status"] == "success", envelope
    return envelope["result"]


# -- masonry: TMS 402 by default ------------------------------------------------------

def _tms_402(fm, area, height, thickness):
    r = thickness / math.sqrt(12)
    slender = height / r
    reduction = 1 - (slender / 140) ** 2 if slender <= 99 else (70 * r / height) ** 2
    return 0.25 * fm * area * reduction / 1000


@pytest.mark.parametrize("fm,area,height,thickness", [(10, 200000, 3000, 200), (15, 300000, 4000, 250),
                                                     (10, 200000, 8000, 200)])
def test_masonry_to_tms_402_is_the_hand_figure(fm, area, height, thickness):
    got = _run("masonry_wall_capacity", {"masonry_strength_mpa": fm, "net_area_mm2": area,
                                         "height_mm": height, "thickness_mm": thickness})
    assert got["capacity_kn"] == pytest.approx(_tms_402(fm, area, height, thickness), abs=0.1)


# -- masonry: EN 1996-1-1 Annex G, gamma_m 2.7, E = 1000 fk, e = 0.05 t ----------------

def _annex_g(fk, area, height, thickness):
    fd = fk / 2.7
    lam = (height / thickness) * math.sqrt(fk / (1000 * fk))
    a1 = 1 - 2 * 0.05
    u = (lam - 0.063) / (0.73 - 1.17 * 0.05)
    return a1 * math.exp(-u * u / 2) * area * fd / 1000


@pytest.mark.parametrize("fk,area,height,thickness", [(10, 200000, 3000, 200), (15, 300000, 4000, 250)])
def test_masonry_to_en_1996_is_the_hand_figure(fk, area, height, thickness):
    got = _run("masonry_wall_capacity", {"masonry_strength_mpa": fk, "net_area_mm2": area, "height_mm": height,
                                         "thickness_mm": thickness, "code": "EC 6"})
    assert got["capacity_kn"] == pytest.approx(_annex_g(fk, area, height, thickness), abs=0.1)


# -- beam reactions -------------------------------------------------------------------

@pytest.mark.parametrize("span,w", [(6, 20), (8, 15)])
def test_a_simply_supported_udl_is_half_the_load_each_side(span, w):
    got = _run("beam_reactions", {"span_m": span, "support": "simply_supported", "loads": [{"kind": "udl", "w": w}]})
    assert (got["reaction_left_kn"], got["reaction_right_kn"]) == pytest.approx((w * span / 2, w * span / 2))


@pytest.mark.parametrize("span,p,a", [(6, 50, 2), (9, 40, 6)])
def test_a_point_load_by_statics_and_fixed_end_formulas(span, p, a):
    b = span - a
    simple = _run("beam_reactions", {"span_m": span, "support": "simply_supported",
                                     "loads": [{"kind": "point", "P": p, "a": a}]})
    assert (simple["reaction_left_kn"], simple["reaction_right_kn"]) == pytest.approx(
        (p * b / span, p * a / span), abs=0.001)
    fixed = _run("beam_reactions", {"span_m": span, "support": "fixed_fixed",
                                    "loads": [{"kind": "point", "P": p, "a": a}]})
    assert fixed["reaction_left_kn"] == pytest.approx(p * b * b * (3 * a + b) / span ** 3, abs=0.001)
    assert fixed["reaction_right_kn"] == pytest.approx(p * a * a * (a + 3 * b) / span ** 3, abs=0.001)
    assert fixed["moment_left_kn_m"] == pytest.approx(-p * a * b * b / span ** 2, abs=0.001)
    assert fixed["moment_right_kn_m"] == pytest.approx(-p * a * a * b / span ** 2, abs=0.001)


@pytest.mark.parametrize("span,w", [(6, 20), (5, 12)])
def test_a_cantilever_and_a_propped_cantilever_udl(span, w):
    cantilever = _run("beam_reactions", {"span_m": span, "support": "cantilever", "loads": [{"kind": "udl", "w": w}]})
    assert (cantilever["reaction_left_kn"], cantilever["moment_left_kn_m"]) == pytest.approx(
        (w * span, -w * span * span / 2))
    propped = _run("beam_reactions", {"span_m": span, "support": "propped_cantilever",
                                      "loads": [{"kind": "udl", "w": w}]})
    assert (propped["reaction_left_kn"], propped["reaction_right_kn"], propped["moment_left_kn_m"]) == pytest.approx(
        (5 * w * span / 8, 3 * w * span / 8, -w * span * span / 8))


@pytest.mark.parametrize("span,left,right,w", [(8, 2, 6, 20), (6, 1, 5, 20)])
def test_a_symmetric_overhang_udl(span, left, right, w):
    got = _run("beam_reactions", {"span_m": span, "support": "overhang", "support_positions_m": [left, right],
                                  "loads": [{"kind": "udl", "w": w}]})
    assert (got["reaction_left_kn"], got["reaction_right_kn"]) == pytest.approx((w * span / 2, w * span / 2))
    assert got["moment_left_kn_m"] == pytest.approx(-w * left * left / 2)
