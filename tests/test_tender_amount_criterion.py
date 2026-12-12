"""evaluate_tender: a weighted tender sum is scored, not added as a score.

A criterion whose own name says it is a tender sum (price, cost, sum,
amount) and whose tenderers carry the amount itself is scored
lowest / amount x 100. Before, the raw amount was added as if it were a
0-100 score, so the dearest tender won. Weights that sum to 100 are read
as percentages. Every input below is invented.
"""
from __future__ import annotations

import pytest

from app.agents.hats.procurement.formulas.construction_knowledge import evaluate_tender
from app.lib.construction_formulas import run_calculation


def _names(result):
    return [row["name"] for row in result["ranked_tenderers"]]


def _totals(result):
    return {row["name"]: row["weighted_total"] for row in result["ranked_tenderers"]}


@pytest.mark.parametrize(
    "criterion, tenderers, weights, order, totals, scores", [
        # K 3.0/3.0 = 100, L 3.0/6.0 = 50
        # K 0.8*100 + 0.2*50 = 90.0; L 0.8*50 + 0.2*90 = 58.0 -> K, L
        ("price",
         [{"name": "K", "price": 3_000_000, "quality": 50},
          {"name": "L", "price": 6_000_000, "quality": 90}],
         {"price": 80, "quality": 20},
         ["K", "L"], {"K": 90.0, "L": 58.0}, {"K": 100.0, "L": 50.0}),
        # R 1.2/1.6 = 75, S 100, T 1.2/2.4 = 50
        # R 0.5*75 + 0.5*88 = 81.5; S 50 + 30 = 80.0; T 25 + 49 = 74.0 -> R, S, T
        ("tender_cost",
         [{"name": "R", "tender_cost": 1.6, "technical": 88},
          {"name": "S", "tender_cost": 1.2, "technical": 60},
          {"name": "T", "tender_cost": 2.4, "technical": 98}],
         {"tender_cost": 50, "technical": 50},
         ["R", "S", "T"], {"R": 81.5, "S": 80.0, "T": 74.0},
         {"R": 75.0, "S": 100.0, "T": 50.0}),
    ])
def test_amount_criterion_scored_lowest_over_amount(criterion, tenderers, weights,
                                                    order, totals, scores):
    result = evaluate_tender(tenderers, weights)
    assert _names(result) == order
    assert _totals(result) == pytest.approx(totals, abs=0.01)
    derived = result["derived_scores"][criterion]
    assert "lowest" in derived["rule"]
    assert derived["scores"] == pytest.approx(scores, abs=0.01)


@pytest.mark.parametrize(
    "tenderers, weights, amount_key", [
        ([{"name": "K", "price": 3_000_000, "quality": 50},
          {"name": "L", "price": 6_000_000, "quality": 90}],
         {"price": 80, "quality": 20}, "price"),
        ([{"name": "U", "bid_amount": 900, "hse": 40},
          {"name": "V", "bid_amount": 450, "hse": 70}],
         {"bid_amount": 60, "hse": 40}, "bid_amount"),
    ])
def test_dearer_tender_does_not_gain_from_its_amount(tenderers, weights, amount_key):
    """Raising the dearest tender's amount, all else equal, lowers its total."""
    before = _totals(evaluate_tender(tenderers, weights))
    dearest = max(tenderers, key=lambda t: t[amount_key])["name"]
    raised = [dict(t) for t in tenderers]
    for row in raised:
        if row["name"] == dearest:
            row[amount_key] = row[amount_key] * 1.5
    after = _totals(evaluate_tender(raised, weights))
    assert after[dearest] < before[dearest]


@pytest.mark.parametrize(
    "percent, fraction, written, totals", [
        # A1 price 4/5 = 80: 0.7*80 + 0.3*70 = 77.0; B1 0.7*100 + 0.3*55 = 86.5
        ({"price": 70, "quality": 30}, {"price": 0.7, "quality": 0.3},
         "price 70, quality 30", {"A1": 77.0, "B1": 86.5}),
        # A1 0.40*60 + 0.45*80 + 0.15*90 = 73.5; B1 0.40*85 + 0.45*65 + 0.15*75 = 74.5
        ({"technical": 40, "commercial": 45, "hse": 15},
         {"technical": 0.40, "commercial": 0.45, "hse": 0.15},
         "technical 40, commercial 45, hse 15", {"A1": 73.5, "B1": 74.5}),
    ])
def test_weights_summing_to_100_read_as_percent(percent, fraction, written, totals):
    # Weights are in percent and add to 100 (owner's policy 12 Dec, P4);
    # the same weights written as fractions (adding to 1) are refused with
    # the percent form named, never applied.
    tenderers = [
        {"name": "A1", "price": 5.0, "quality": 70, "technical": 60,
         "commercial": 80, "hse": 90},
        {"name": "B1", "price": 4.0, "quality": 55, "technical": 85,
         "commercial": 65, "hse": 75},
    ]
    as_percent = evaluate_tender(tenderers, percent)
    as_fraction = evaluate_tender(tenderers, fraction)
    assert _totals(as_percent) == pytest.approx(totals, abs=0.01)
    assert as_percent["weights_read_as_percent"] is True
    assert as_percent["weights_applied"] == pytest.approx(fraction)
    assert "read as fractions" in as_fraction["error"]
    assert f"write {written}" in as_fraction["error"]
    assert "ranked_tenderers" not in as_fraction and "weights_applied" not in as_fraction


@pytest.mark.parametrize(
    "weights", [
        {"technical": 30, "commercial": 30},
        {"technical": 0.6, "commercial": 0.3},
    ])
def test_weights_not_summing_to_100_are_left_as_given(weights):
    # Weights that add to neither 100 (percents) nor 1 (fractions) are
    # refused with their sum named, never rescaled and never applied as given
    # (owner's policy 12 Dec 2026).
    tenderers = [{"name": "W", "technical": 50, "commercial": 70}]
    result = evaluate_tender(tenderers, weights)
    total = weights["technical"] + weights["commercial"]
    assert f"add to {total:g}" in result["error"]
    assert "none is rescaled" in result["error"]
    assert "ranked_tenderers" not in result and "weights_applied" not in result


@pytest.mark.parametrize(
    "tenderers, weights, totals", [
        # given price scores win over the bare amounts: 0.6*100 + 0.4*40 = 76; 0.6*70 + 0.4*90 = 78
        ([{"name": "M", "price": 2.0, "price_score": 100, "quality": 40},
          {"name": "N", "price": 2.9, "price_score": 70, "quality": 90}],
         {"price": 60, "quality": 40}, {"M": 76.0, "N": 78.0}),
        ([{"name": "P", "cost": 10, "cost_score": 55, "technical": 80},
          {"name": "Q", "cost": 12, "cost_score": 95, "technical": 20}],
         {"cost": 50, "technical": 50}, {"P": 67.5, "Q": 57.5}),
    ])
def test_stated_scores_are_not_replaced(tenderers, weights, totals):
    result = evaluate_tender(tenderers, weights)
    assert _totals(result) == pytest.approx(totals, abs=0.01)
    assert "derived_scores" not in result


@pytest.mark.parametrize(
    "tenderers, weights, totals", [
        ([{"name": "G", "commercial": 80, "technical": 60},
          {"name": "H", "commercial": 60, "technical": 90}],
         {"commercial": 50, "technical": 50}, {"G": 70.0, "H": 75.0}),
        ([{"name": "E", "delivery": 30, "quality": 90},
          {"name": "F", "delivery": 95, "quality": 35}],
         {"delivery": 25, "quality": 75}, {"E": 75.0, "F": 50.0}),
    ])
def test_criteria_not_named_as_amounts_stay_scores(tenderers, weights, totals):
    result = evaluate_tender(tenderers, weights)
    assert _totals(result) == pytest.approx(totals, abs=0.01)
    assert "derived_scores" not in result


@pytest.mark.parametrize(
    "amounts", [
        (0, 3.0),
        (-1.0, 2.0),
    ])
def test_non_positive_amount_is_not_scored_as_an_amount(amounts):
    # A tender amount of 0 or less is refused, naming the tenderer (owner's
    # policy 12 Dec); it is never scored.
    tenderers = [
        {"name": "Z1", "price": amounts[0], "quality": 50},
        {"name": "Z2", "price": amounts[1], "quality": 50},
    ]
    result = evaluate_tender(tenderers, {"price": 50, "quality": 50})
    assert f"Z1's price is {amounts[0]:g}" in result["error"]
    assert "Z2" not in result["error"]
    assert "derived_scores" not in result and "ranked_tenderers" not in result


@pytest.mark.parametrize(
    "params, winner", [
        ({"tenderers": [{"name": "K", "price": 3_000_000, "quality": 50},
                        {"name": "L", "price": 6_000_000, "quality": 90}],
          "weights": {"price": 80, "quality": 20}}, "K"),
        ({"tenderers": [{"name": "R", "tender_cost": 1.6, "technical": 88},
                        {"name": "S", "tender_cost": 1.2, "technical": 60}],
          "weights": {"tender_cost": 50, "technical": 50}}, "R"),
    ])
def test_calculator_entry_ranks_on_derived_scores(params, winner):
    envelope = run_calculation("evaluate_tender", params)
    result = envelope.get("result", envelope)
    assert result["recommended"]["name"] == winner
    assert result["weights_read_as_percent"] is True


@pytest.mark.parametrize(
    "tenderers, weights", [
        ([], {"price": 70, "quality": 30}),
        (None, None),
    ])
def test_no_tenderers_is_named_as_such(tenderers, weights):
    """No tenderers is its own error, not a missing-score question."""
    result = evaluate_tender(tenderers, weights)
    assert result == {"error": "evaluate_tender requires at least one tenderer."}


# D14/D15: scores are out of 100, one convention (owner's policy 12 Dec, P4).
@pytest.mark.parametrize("a,b,named", [
    # 0.8/0.7 and 0.6/0.9 used to total 0.76 and 0.72 with no word.
    ((0.8, 0.7), (0.6, 0.9),
     "(A technical 0.8, A commercial 0.7, B technical 0.6, B commercial 0.9). "
     "Scores are out of 100: write A technical 80, A commercial 70, B technical 60, "
     "B commercial 90."),
    ((0.5, 1), (0.25, 0.75),
     "(A technical 0.5, A commercial 1, B technical 0.25, B commercial 0.75). "
     "Scores are out of 100: write A technical 50, A commercial 100, B technical 25, "
     "B commercial 75."),
])
def test_scores_all_between_0_and_1_are_refused_as_fractions(a, b, named):
    result = evaluate_tender(
        [{"name": "A", "technical": a[0], "commercial": a[1]},
         {"name": "B", "technical": b[0], "commercial": b[1]}],
        {"technical": 60, "commercial": 40})
    assert result == {"error": (
        "the scores read as fractions: every score given is between 0 and 1 " + named)}


@pytest.mark.parametrize("low,expected_a", [
    (0.7, 32.42),   # 0.6 x 0.7 + 0.4 x 80 = 0.42 + 32 = 32.42
    (0.5, 32.3),    # 0.6 x 0.5 + 0.4 x 80 = 0.3 + 32 = 32.3
])
def test_one_low_score_among_scores_out_of_100_stands(low, expected_a):
    # 0.6 x 60 + 0.4 x 90 = 36 + 36 = 72
    result = evaluate_tender(
        [{"name": "A", "technical": low, "commercial": 80},
         {"name": "B", "technical": 60, "commercial": 90}],
        {"technical": 60, "commercial": 40})
    assert [(r["name"], r["weighted_total"], r["rank"]) for r in result["ranked_tenderers"]] == [
        ("B", 72.0, 1), ("A", expected_a, 2)]


def test_fraction_scores_beside_a_price_amount_are_refused():
    # The price amounts are scored lowest / amount x 100 by the platform; the
    # scores the caller gave (technical) are all fractions, and are refused.
    result = evaluate_tender(
        [{"name": "A", "price": 1000000, "technical": 0.8},
         {"name": "B", "price": 800000, "technical": 0.6}],
        {"price": 40, "technical": 60})
    assert "the scores read as fractions" in result["error"]
    assert "write A technical 80, B technical 60" in result["error"]


@pytest.mark.parametrize("score", [101, -1])
def test_score_outside_0_to_100_is_refused_by_name(score):
    result = evaluate_tender(
        [{"name": "A", "technical": score, "commercial": 70},
         {"name": "B", "technical": 60, "commercial": 90}],
        {"technical": 60, "commercial": 40})
    assert result["error"] == f"A's technical score {score} is outside 0 to 100"
