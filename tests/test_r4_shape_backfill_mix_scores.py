"""Tester round 3 defects D21, D22, D23, D19 and D15-residual.

D21: a shape the caller names is obeyed; the sizes pick the shape only when
no shape is named. D22: an unknown shape name is refused, naming the shapes
taken; only an unambiguous other name (circular, cylindrical, circle, round,
rectangle, trapezoid) maps to a shape. D23: a structure larger than its
excavation is refused naming both volumes. D19: a cement, aggregate or water
content outside what a real mix takes is refused naming its unit and range.
D15-residual: one bidder scored as fractions next to bidders scored out of
100 is refused by name in both tender lines (owner's policy 12 Dec, P4, P6,
P7, P10).

Every expected figure below was worked by hand (shown beside it).
"""
from __future__ import annotations

import pytest

from app.agents.base.formulas.construction_formulas_earthwork import backfill_volume
from app.agents.base.formulas.construction_formulas_quantities import (
    _concrete_dimension_refusal,
    _concrete_shape,
    concrete_volume,
)
from app.agents.hats.procurement.formulas.construction_formulas import bid_weighted_totals
from app.agents.hats.procurement.formulas.construction_knowledge import (
    _fraction_scores_refusal,
    evaluate_tender,
)
from app.agents.hats.quantities.formulas.construction_formulas import (
    _mix_content_refusal,
    cost_buildup_concrete,
)
from app.lib.construction_formulas import run_calculation

_RECT_NEEDS = "width_m not given: a rectangular element needs length_m, width_m and thickness_m."
_SHAPES_TAKEN = ("rectangular (length_m, width_m, thickness_m), cylinder (diameter_m, "
                 "height_m) or trapezoidal (top_width_m, bottom_width_m, depth_m, length_m).")


# -- D21: a named shape is obeyed ---------------------------------------------

@pytest.mark.parametrize("sizes", [
    # the other shape's sizes are given, the named shape's width is not
    {"length_m": 12, "thickness_m": 0.25, "diameter_m": 0.6, "height_m": 3},
    {"length_m": 12, "thickness_m": 0.25, "top_width_m": 2, "bottom_width_m": 1, "depth_m": 1},
])
def test_named_rectangular_without_width_is_refused_by_name(sizes):
    assert concrete_volume(shape="rectangular", **sizes) == {"error": _RECT_NEEDS}
    env = run_calculation("concrete_volume", {"shape": "rectangular", **sizes})
    assert env["status"] != "success"
    assert _RECT_NEEDS in env["error"]


@pytest.mark.parametrize("sizes, shape, net", [
    # no shape named: pi x (0.6/2)^2 x 3 = 0.848; (2+1)/2 x 1 x 12 = 18.0
    ({"diameter_m": 0.6, "height_m": 3}, "cylinder", 0.848),
    ({"top_width_m": 2, "bottom_width_m": 1, "depth_m": 1, "length_m": 12}, "trapezoidal", 18.0),
    # 12 x 6 x 0.25 = 18.0, with a stray diameter and height left unused
    ({"length_m": 12, "width_m": 6, "thickness_m": 0.25, "diameter_m": 0.6, "height_m": 3},
     "rectangular", 18.0),
])
def test_sizes_pick_the_shape_only_when_none_is_named(sizes, shape, net):
    r = concrete_volume(**sizes)
    assert (r["shape"], r["net_volume_m3"]) == (shape, net)
    env = run_calculation("concrete_volume", dict(sizes))
    assert (env["result"]["shape"], env["result"]["net_volume_m3"]) == (shape, net)


@pytest.mark.parametrize("named, sizes, shape, net", [
    # 12 x 6 x 0.25 = 18.0
    ("rectangular", {"length_m": 12, "width_m": 6, "thickness_m": 0.25}, "rectangular", 18.0),
    # pi x 0.3^2 x 3 = 0.848
    ("cylinder", {"diameter_m": 0.6, "height_m": 3}, "cylinder", 0.848),
])
def test_concrete_shape_obeys_a_named_shape(named, sizes, shape, net):
    given = {key: None for key in ("length_m", "width_m", "thickness_m", "diameter_m",
                                   "height_m", "top_width_m", "bottom_width_m", "depth_m")}
    given.update({key: float(value) for key, value in sizes.items()})
    assert _concrete_shape(named, given) == (shape, None)
    assert concrete_volume(shape=named, **sizes)["net_volume_m3"] == net


@pytest.mark.parametrize("shape, given, refusal", [
    ("rectangular", {"length_m": 12.0, "width_m": None, "thickness_m": 0.25}, _RECT_NEEDS),
    ("cylinder", {"diameter_m": 0.6, "height_m": None},
     "height_m not given: a cylinder needs diameter_m and height_m."),
])
def test_dimension_refusal_names_the_missing_size(shape, given, refusal):
    needs = tuple(given)
    assert _concrete_dimension_refusal(shape, needs, given) == refusal
    assert concrete_volume(shape=shape, **{k: v for k, v in given.items() if v is not None}) == {
        "error": refusal}


@pytest.mark.parametrize("sizes, bad", [
    ({"length_m": -12, "width_m": 6, "thickness_m": 0.25}, "length_m"),
    ({"length_m": 12, "width_m": 6, "thickness_m": -0.25}, "thickness_m"),
])
def test_concrete_volume_refuses_a_size_below_zero(sizes, bad):
    assert concrete_volume(**sizes) == {
        "error": f"concrete_volume dimensions must be >= 0: {bad} below 0."}


# -- D22: an unknown shape name is refused; unambiguous other names map ----------

@pytest.mark.parametrize("shape, sizes", [
    ("sphere", {"length_m": 12, "width_m": 6, "thickness_m": 0.25}),
    ("column", {"length_m": 0.4, "width_m": 0.4, "thickness_m": 3}),
])
def test_unknown_shape_is_refused_naming_the_shapes_taken(shape, sizes):
    refusal = f"shape {shape!r} is not a shape concrete_volume takes: give {_SHAPES_TAKEN}"
    assert concrete_volume(shape=shape, **sizes) == {"error": refusal}
    env = run_calculation("concrete_volume", {"shape": shape, **sizes})
    assert env["status"] != "success"
    assert refusal in env["error"]


@pytest.mark.parametrize("shape, sizes, canonical, net", [
    # pi x 0.3^2 x 3 = 0.848 (a stray length is not used)
    ("circular", {"diameter_m": 0.6, "height_m": 3, "length_m": 3}, "cylinder", 0.848),
    ("Cylindrical", {"diameter_m": 0.6, "height_m": 3}, "cylinder", 0.848),
    # pi x 0.2^2 x 3 = 0.377
    ("round", {"diameter_m": 0.4, "height_m": 3}, "cylinder", 0.377),
    ("circle", {"diameter_m": 0.4, "height_m": 3}, "cylinder", 0.377),
    # (2+1)/2 x 1 x 12 = 18.0
    ("trapezoid", {"top_width_m": 2, "bottom_width_m": 1, "depth_m": 1, "length_m": 12},
     "trapezoidal", 18.0),
    # 12 x 6 x 0.25 = 18.0
    ("rectangle", {"length_m": 12, "width_m": 6, "thickness_m": 0.25}, "rectangular", 18.0),
])
def test_unambiguous_other_shape_names_map(shape, sizes, canonical, net):
    r = concrete_volume(shape=shape, **sizes)
    assert (r["shape"], r["net_volume_m3"]) == (canonical, net)


# -- D23: a structure larger than its excavation --------------------------------

@pytest.mark.parametrize("bank, structure, swell", [(9, 36, 1.15), (9, 36, None), (40.5, 41, None)])
def test_structure_larger_than_excavation_is_refused(bank, structure, swell):
    r = backfill_volume(excavation_bank_m3=bank, structure_volume_m3=structure, swell_factor=swell)
    assert r == {"error": (f"structure_volume_m3 {structure} is larger than excavation_bank_m3 "
                           f"{bank}: the structure cannot be larger than the excavation it "
                           f"stands in. Check both volumes.")}


@pytest.mark.parametrize("bank, structure, void, loose", [
    (36, 36, 0.0, 0.0),        # equal: void 36 - 36 = 0, loose 0 x 1.15 = 0
    (36, 9, 27.0, 31.05),      # 36 - 9 = 27, 27 x 1.15 = 31.05
])
def test_backfill_equal_volumes_leave_a_void_of_zero(bank, structure, void, loose):
    r = backfill_volume(excavation_bank_m3=bank, structure_volume_m3=structure, swell_factor=1.15)
    assert (r["void_volume_m3"], r["loose_backfill_needed_m3"]) == (void, loose)


@pytest.mark.parametrize("bank, structure", [(150, -5), (-80, 20)])
def test_backfill_refuses_a_volume_below_zero(bank, structure):
    assert backfill_volume(excavation_bank_m3=bank, structure_volume_m3=structure) == {
        "error": "excavation_bank_m3 and structure_volume_m3 must be >= 0."}


# -- D19: batch contents in the wrong unit -------------------------------------

_MIX = dict(quantity_m3=18.9, cement_kg_m3=400, cement_price_per_t=300, aggregate_price_per_t=40,
            water_price_per_m3=5, microsilica_kg_m3=12, microsilica_price_per_kg=2,
            plasticizer_lit_m3=5, plasticizer_price_per_lit=3, plant_cost_per_m3=20,
            labour_cost_per_m3=35, erection_per_m3=10, power_per_m3=4, indirect_per_m3=8,
            waste_percent=3, indirect_percent=18, margin_percent=15)


@pytest.mark.parametrize("field, value, refusal, accepts", [
    ("aggregate_kg_m3", 1.839,
     "aggregate_kg_m3 1.839 is outside what a real mix takes: combined aggregate is in kg per m3 "
     "of concrete, 300 to 4000. If that figure is in t per m3, it is 1839 kg per m3.",
     "(300 kg/m³ to 4,000 kg/m³). If that figure is in t/m3, it is 1,839 kg/m³ (multiply by 1e3)."),
    ("water_l_m3", 0.16,
     "water_l_m3 0.16 is outside what a real mix takes: mixing water is in litres per m3 of "
     "concrete, 50 to 400. If that figure is in m3 per m3, it is 160 litres per m3.",
     "(50 L/m³ to 400 L/m³). If that figure is in m3/m3, it is 160 L/m³ (multiply by 1e3)."),
    ("cement_kg_m3", 0.4,
     "cement_kg_m3 0.4 is outside what a real mix takes: cement content is in kg per m3 of "
     "concrete, 50 to 1000. If that figure is in t per m3, it is 400 kg per m3.",
     "(50 kg/m³ to 1,000 kg/m³). If that figure is in t/m3, it is 400 kg/m³ (multiply by 1e3)."),
    ("cement_kg_m3", 20,
     "cement_kg_m3 20 is outside what a real mix takes: cement content is in kg per m3 of "
     "concrete, 50 to 1000.",
     "(50 kg/m³ to 1,000 kg/m³). What cement content should I use?"),
])
def test_wrong_unit_batch_content_is_refused(field, value, refusal, accepts):
    assert _mix_content_refusal(field, value) == refusal
    assert cost_buildup_concrete(**{**_MIX, field: value}) == {"error": refusal}
    # Through the calculator the field's declared range, the same bounds as
    # the words above, refuses it first, names that one range and, for a
    # figure a thousand times too small, the kg or litre figure it would be.
    env = run_calculation("cost_buildup_concrete", {**_MIX, field: value})
    assert env["status"] != "success"
    assert accepts in env["error"]


@pytest.mark.parametrize("given, selling, value", [
    # stored line example: 440.57 per m3, 18.9 x 440.57 = 8327 (rounded)
    ({"aggregate_kg_m3": 1839, "water_l_m3": 160}, 440.57, 8327.0),
    # the constants applied when not given: the same figures
    ({}, 440.57, 8327.0),
])
def test_stored_concrete_build_up_stands(given, selling, value):
    r = cost_buildup_concrete(**_MIX, **given)
    assert (r["selling_price_per_m3"], r["total_project_value"]) == (selling, value)
    assert _mix_content_refusal("aggregate_kg_m3", 1839) is None
    assert _mix_content_refusal("water_l_m3", 160) is None


# -- D15-residual: one bidder scored as fractions ------------------------------

_W = {"technical": 60, "commercial": 40}


@pytest.mark.parametrize("a, b, written", [
    ((0.8, 0.7), (60, 90), "A technical 80, A commercial 70"),
    ((1, 0.5), (100, 0.9), "A technical 100, A commercial 50"),
])
def test_one_bidder_in_fractions_is_refused_by_name(a, b, written):
    rows = [{"name": "A", "technical": a[0], "commercial": a[1]},
            {"name": "B", "technical": b[0], "commercial": b[1]}]
    refusal = (f"the scores of A read as fractions: each is between 0 and 1 (A technical "
               f"{a[0]}, A commercial {a[1]}), while the others are scored out of 100. Scores "
               f"are out of 100: write {written}.")
    given = [("A", "technical", a[0]), ("A", "commercial", a[1]),
             ("B", "technical", b[0]), ("B", "commercial", b[1])]
    assert _fraction_scores_refusal(given) == refusal
    assert bid_weighted_totals(rows, _W) == {"error": "No totals are computed: " + refusal}
    assert evaluate_tender(rows, weights=_W) == {"error": refusal}


@pytest.mark.parametrize("a, b, totals", [
    # one low score among normal ones stands: 0.6 x 80 + 0.4 x 0.7 = 48.28;
    # 0.6 x 60 + 0.4 x 0.9 = 36.36
    ((80, 0.7), (60, 0.9), (48.28, 36.36)),
    # 0.6 x 80 + 0.4 x 70 = 76.0; 0.6 x 60 + 0.4 x 90 = 72.0
    ((80, 70), (60, 90), (76.0, 72.0)),
])
def test_scores_out_of_100_are_ranked(a, b, totals):
    rows = [{"name": "A", "technical": a[0], "commercial": a[1]},
            {"name": "B", "technical": b[0], "commercial": b[1]}]
    assert _fraction_scores_refusal([("A", "technical", a[0]), ("A", "commercial", a[1]),
                                     ("B", "technical", b[0]), ("B", "commercial", b[1])]) is None
    got = bid_weighted_totals(rows, _W)["totals"]
    assert tuple(t["weighted_total"] for t in got) == totals
    ranked = evaluate_tender(rows, weights=_W)["ranked_tenderers"]
    assert {t["name"]: t["weighted_total"] for t in ranked} == {"A": totals[0], "B": totals[1]}


@pytest.mark.parametrize("a, b, written", [
    ((0.8, 0.7), (0.6, 0.9), "A technical 80, A commercial 70, B technical 60, B commercial 90"),
    ((0.5, 0), (0, 0.25), "A technical 50, A commercial 0, B technical 0, B commercial 25"),
])
def test_every_score_in_fractions_is_refused(a, b, written):
    rows = [{"name": "A", "technical": a[0], "commercial": a[1]},
            {"name": "B", "technical": b[0], "commercial": b[1]}]
    refusal = (f"the scores read as fractions: every score given is between 0 and 1 (A technical "
               f"{a[0]}, A commercial {a[1]}, B technical {b[0]}, B commercial {b[1]}). Scores are "
               f"out of 100: write {written}.")
    assert evaluate_tender(rows, weights=_W) == {"error": refusal}
    assert bid_weighted_totals(rows, _W) == {"error": "No totals are computed: " + refusal}
