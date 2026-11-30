"""Weighted totals of bid scores in chains: panel scores into the totals
into a comparison.

``bid_weighted_totals`` is sum(weight x score) / sum(weights) per bidder,
with the weights and each score supplied. Every test here is a chain (owner
rule: no test of one formula alone): a criterion score is the mean of two
panel members' marks, worked with ``arithmetic_step``; the totals are taken
on those scores; the totals are then compared with ``arithmetic_step``.
Each step runs through ``run_calculation`` (the entry ``construction_calc``
uses) and the named output of one step is typed into the next.

Every expected value is a hand calculation written beside its row; none was
copied from the product's output. All inputs are invented numbers; no
project, bidder or document is named. Each decision has one input each way.
"""
from __future__ import annotations

import pytest

from app.lib.construction_formulas import run_calculation
from app.agents.hats.procurement.formulas import construction_formulas as procurement_formulas

_TOTALS = "bid_weighted_totals"


def _ok(name: str, params: dict) -> dict:
    env = run_calculation(name, params)
    assert env.get("status") == "success", (name, env)
    return env["result"]


def _panel_mean(a: float, b: float) -> float:
    """A criterion score: two panel members' marks, added then halved."""
    both = _ok("arithmetic_step", {"operator": "add", "a": a, "b": b})["result"]
    return _ok("arithmetic_step", {"operator": "divide", "a": both, "b": 2})["result"]


def _bidder(name: str, marks: dict) -> dict:
    return {"name": name, **{c: _panel_mean(*pair) for c, pair in marks.items()}}


# ------------------------------- panel marks -> totals -> the gap between two
@pytest.mark.parametrize("weights, marks_a, marks_b, want_a, want_b, gap", [
    # A: technical (70 + 90) / 2 = 80, commercial (60 + 80) / 2 = 70
    # B: technical (50 + 70) / 2 = 60, commercial (100 + 80) / 2 = 90
    # A = (0.6 x 80 + 0.4 x 70) / 1 = 76; B = (0.6 x 60 + 0.4 x 90) / 1 = 72
    # gap = 76 - 72 = 4
    ({"technical": 0.6, "commercial": 0.4},
     {"technical": (70, 90), "commercial": (60, 80)},
     {"technical": (50, 70), "commercial": (100, 80)}, 76.0, 72.0, 4.0),
    # A: technical (40 + 60) / 2 = 50, commercial (85 + 95) / 2 = 90
    # B: technical (100 + 100) / 2 = 100, commercial (30 + 50) / 2 = 40
    # A = (30 x 50 + 70 x 90) / 100 = 78; B = (30 x 100 + 70 x 40) / 100 = 58
    # gap = 78 - 58 = 20
    ({"technical": 30, "commercial": 70},
     {"technical": (40, 60), "commercial": (85, 95)},
     {"technical": (100, 100), "commercial": (30, 50)}, 78.0, 58.0, 20.0),
])
def test_panel_marks_into_totals_into_the_gap(weights, marks_a, marks_b, want_a, want_b, gap):
    bidders = [_bidder("A", marks_a), _bidder("B", marks_b)]
    got = _ok(_TOTALS, {"bidders": bidders, "weights": weights})
    totals = {t["name"]: t["weighted_total"] for t in got["totals"]}
    assert totals == {"A": pytest.approx(want_a), "B": pytest.approx(want_b)}
    assert [t["rank"] for t in got["totals"]] == [1, 2]
    diff = _ok("arithmetic_step", {"operator": "subtract", "a": totals["A"], "b": totals["B"]})
    assert diff["result"] == pytest.approx(gap)
    # the kernel the envelope calls is the one the procurement hat defines
    direct = procurement_formulas.bid_weighted_totals(bidders, weights)
    assert [t["weighted_total"] for t in direct["totals"]] == [want_a, want_b]
    # totals only: no bidder is recommended
    assert "recommended" not in got


# ------------------- the weights as fractions or as percentages: same totals
@pytest.mark.parametrize("fractions, percents, marks, want", [
    # (0.3 x 50 + 0.7 x 90) / 1 = 78 = (30 x 50 + 70 x 90) / 100
    ({"t": 0.3, "c": 0.7}, {"t": 30, "c": 70}, {"t": (50, 50), "c": (80, 100)}, 78.0),
    # (0.25 x 40 + 0.75 x 80) / 1 = 70 = (25 x 40 + 75 x 80) / 100
    ({"t": 0.25, "c": 0.75}, {"t": 25, "c": 75}, {"t": (30, 50), "c": (80, 80)}, 70.0),
])
def test_fractions_and_percents_give_one_total(fractions, percents, marks, want):
    bidders = [_bidder("A", marks)]
    a = _ok(_TOTALS, {"bidders": bidders, "weights": fractions})
    b = _ok(_TOTALS, {"bidders": bidders, "weights": percents})
    assert a["totals"][0]["weighted_total"] == pytest.approx(want)
    assert b["totals"][0]["weighted_total"] == pytest.approx(want)
    ratio = _ok("arithmetic_step", {"operator": "divide", "a": b["weight_sum"],
                                    "b": a["weight_sum"]})
    assert ratio["result"] == pytest.approx(100)


# ------------------------------------ the shown working adds up, ties share
@pytest.mark.parametrize("weights, bidders, rows", [
    # (50 x 80 + 50 x 70) / 100 = 75 and (50 x 60 + 50 x 90) / 100 = 75: a tie, rank 1 each
    ({"t": 50, "c": 50},
     [{"name": "A", "t": 80, "c": 70}, {"name": "B", "t": 60, "c": 90}],
     [("A", 75.0, 1, "(50 x 80 + 50 x 70) / 100 = 75"),
      ("B", 75.0, 1, "(50 x 60 + 50 x 90) / 100 = 75")]),
    # (60 x 90 + 40 x 30) / 100 = (5,400 + 1,200) / 100 = 66;
    # (60 x 50 + 40 x 90) / 100 = (3,000 + 3,600) / 100 = 66;
    # (60 x 50 + 40 x 50) / 100 = (3,000 + 2,000) / 100 = 50
    ({"t": 60, "c": 40},
     [{"name": "A", "t": 90, "c": 30}, {"name": "B", "t": 50, "c": 90},
      {"name": "C", "t": 50, "c": 50}],
     [("A", 66.0, 1, "(60 x 90 + 40 x 30) / 100 = 66"),
      ("B", 66.0, 1, "(60 x 50 + 40 x 90) / 100 = 66"),
      ("C", 50.0, 3, "(60 x 50 + 40 x 50) / 100 = 50")]),
])
def test_working_and_ranks(weights, bidders, rows):
    got = _ok(_TOTALS, {"bidders": bidders, "weights": weights})
    assert [(t["name"], t["weighted_total"], t["rank"], t["working"])
            for t in got["totals"]] == rows
    top, low = rows[0][1], rows[-1][1]
    diff = _ok("arithmetic_step", {"operator": "subtract", "a": top, "b": low})
    assert diff["result"] == pytest.approx(top - low)


# ------------------------------------- refusals: the chain stops in words
@pytest.mark.parametrize("params, status, words", [
    # no weights: asked for, never assumed
    ({"bidders": [{"name": "A", "t": 80}]}, "needs_input", "criterion weights"),
    ({"bidders": [{"name": "A", "t": 80}, {"name": "B", "t": 50}]}, "needs_input",
     "criterion weights"),
    # no bidders: asked for
    ({"weights": {"t": 1}}, "needs_input", "bidders"),
    ({"weights": {"t": 1, "c": 2}}, "needs_input", "bidders"),
    # a missing score is named, never counted as 0
    ({"bidders": [{"name": "A", "t": 80, "c": 70}, {"name": "B", "c": 95}],
      "weights": {"t": 0.6, "c": 0.4}}, "error", "B has no score for t"),
    ({"bidders": [{"name": "P", "t": 1, "c": ""}, {"name": "Q", "t": 2, "c": None}],
      "weights": {"t": 0.5, "c": 0.5}}, "error", "P has no score for c; Q has no score for c"),
    # a score that is not a number is named as such
    ({"bidders": [{"name": "A", "t": float("nan")}], "weights": {"t": 1}}, "error",
     "A's score for t is not a number (nan)"),
    ({"bidders": [{"name": "B", "t": "high"}], "weights": {"t": 1}}, "error",
     "B's score for t is not a number (high)"),
    # weights below 0, adding to 0, too large, or not a table of weights
    ({"bidders": [{"name": "A", "t": 1, "c": 1}], "weights": {"t": -1, "c": 2}}, "error",
     "not t (-1)"),
    ({"bidders": [{"name": "A", "t": 1, "c": 1}], "weights": {"t": 0, "c": 0}}, "error",
     "add up to 0"),
    ({"bidders": [{"name": "A", "t": 1, "c": 1}], "weights": {"t": 1e308, "c": 1e308}},
     "error", "more than can be stated"),
    ({"bidders": [{"name": "A", "t": 1}], "weights": [0.6, 0.4]}, "error",
     "No weights are assumed"),
    # bidders that are not a list, or not sets of scores
    ({"bidders": {"name": "A", "t": 1}, "weights": {"t": 1}}, "error", "must be a list"),
    ({"bidders": ["A", "B"], "weights": {"t": 1}}, "error", "bidder 2 is not a set of scores"),
    # a total too large for a float
    ({"bidders": [{"name": "Z", "t": 1e308, "c": 1e308}], "weights": {"t": 50, "c": 50}},
     "error", "total for Z is too large"),
])
def test_refusals_name_the_gap(params, status, words):
    env = run_calculation(_TOTALS, params)
    assert env["status"] == status, env
    said = str(env.get("error", "")) + " " + str(env.get("question", ""))
    assert words in said, said
    assert not (env.get("result") or {}).get("totals")


# --------------------------------- edges that must NOT be refused
@pytest.mark.parametrize("weights, bidders, want", [
    # a zero weight leaves that criterion out: (0 x 10 + 1 x 70) / 1 = 70
    ({"t": 0, "c": 1}, [{"name": "A", "t": 10, "c": 70}], [70.0]),
    # a score of "0" as text is a score of 0, not a missing one:
    # (0.5 x 0 + 0.5 x 90) / 1 = 45
    ({"t": 0.5, "c": 0.5}, [{"name": "A", "t": "0", "c": 90}], [45.0]),
    # one bidder alone is totalled: (0.5 x 40 + 0.5 x 60) / 1 = 50
    ({"t": 0.5, "c": 0.5}, [{"name": "A", "t": 40, "c": 60}], [50.0]),
    # an unnamed bidder is named by its place: (1 x 30) / 1 = 30, (1 x 20) / 1 = 20
    ({"t": 1}, [{"t": 30}, {"t": 20}], [30.0, 20.0]),
])
def test_edges_still_total(weights, bidders, want):
    got = _ok(_TOTALS, {"bidders": bidders, "weights": weights})
    assert [t["weighted_total"] for t in got["totals"]] == want
    names = [t["name"] for t in got["totals"]]
    assert all(isinstance(n, str) and n for n in names)
    both = _ok("arithmetic_step", {"operator": "add", "a": want[0], "b": want[-1]})
    assert both["result"] == pytest.approx(want[0] + want[-1])


# ---------- weights that add to neither 100 nor 1: refused with the sum found
_REFUSAL_HEAD = "No totals are computed and no weight is rescaled"


def _said(env: dict) -> str:
    return str(env.get("error", "")) + " " + str(env.get("question", ""))


@pytest.mark.parametrize("weights, sum_words", [
    # 60 + 30 + 20 = 110 as percentages
    ({"price": 60, "technical": 30, "programme": 20}, "add to 110, not 100"),
    # 0.5 + 0.6 = 1.1 as fractions
    ({"price": 0.5, "technical": 0.6}, "add to 1.1, not 1"),
    # 1 + 1 = 2: relative weights are not rescaled
    ({"price": 1, "technical": 1}, "add to 2, not 1"),
    # 1e-13 + 3e-13 = 4e-13: tiny weights are named as given, not rounded
    ({"price": 1e-13, "technical": 3e-13}, "add to 4e-13, not 1"),
    # 33.3 x 3 = 99.9: just below 100 is still not 100
    ({"price": 33.3, "technical": 33.3, "programme": 33.3}, "add to 99.9, not 100"),
    # 0.5 + 60 = 60.5: one weight above 1 means percentages, so the want is 100
    ({"price": 0.5, "technical": 60}, "add to 60.5, not 100"),
])
def test_weights_off_100_are_refused_naming_the_sum_then_corrected(weights, sum_words):
    marks = {c: (70, 90) for c in weights}
    bidders = [_bidder("Bidder A", marks), _bidder("Bidder B", marks)]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": weights})
    assert env["status"] == "error", env
    assert sum_words in _said(env) and _REFUSAL_HEAD in _said(env), _said(env)
    assert not (env.get("result") or {}).get("totals")
    # every weight is named beside the sum it was taken from
    for criterion in weights:
        assert criterion in _said(env)
    # the same marks under weights that add to 100: each criterion scores
    # (70 + 90) / 2 = 80, so every bidder totals 80
    even = {c: 100 / len(weights) for c in weights}
    got = _ok(_TOTALS, {"bidders": bidders, "weights": even})
    assert [t["weighted_total"] for t in got["totals"]] == [80.0, 80.0]


@pytest.mark.parametrize("weights", [
    # 0.1 + 0.2 + 0.7 is 1.0000000000000002 in floating point: still 1
    {"t": 0.1, "c": 0.2, "p": 0.7},
    # 33.33 + 33.33 + 33.34 is 100.00000000000001 in floating point: still 100
    {"t": 33.33, "c": 33.33, "p": 33.34},
])
def test_weights_at_100_or_1_in_floating_point_are_not_refused(weights):
    bidders = [{"name": "A", "t": 50, "c": 50, "p": 50},
               {"name": "B", "t": 90, "c": 90, "p": 90}]
    got = _ok(_TOTALS, {"bidders": bidders, "weights": weights})
    # an even score of 50 (or 90) on every criterion totals 50 (or 90)
    assert [t["weighted_total"] for t in got["totals"]] == [50.0, 90.0]


# ------ every shape the kernel can read gives the table's totals and names
def _shapes(weights: dict, rows: list) -> dict:
    """The same weights and bidders in each shape a caller sends them."""
    import json
    named = [{"name": n, **s} for n, s in rows]
    return {
        "table": (weights, named),
        "pairs": ([{"criterion": c, "weight": w} for c, w in weights.items()], named),
        "two_item_lists": ([[c, w] for c, w in weights.items()], named),
        "percent_text": ({c: f"{w}%" for c, w in weights.items()}, named),
        "json_text": (json.dumps(weights), json.dumps(named)),
        "bidder_key": (weights, [{"bidder": n, **s} for n, s in rows]),
        "nested_scores": (weights, [{"name": n, "scores": s} for n, s in rows]),
        "name_to_scores": (weights, {n: s for n, s in rows}),
    }


_SHAPE_NAMES = list(_shapes({"a": 1}, [("x", {"a": 1})]))


@pytest.mark.parametrize("shape", _SHAPE_NAMES)
@pytest.mark.parametrize("weights, rows, want", [
    # A = (50 x 80 + 30 x 70 + 20 x 90) / 100 = (4,000 + 2,100 + 1,800) / 100 = 79
    # B = (50 x 75 + 30 x 85 + 20 x 70) / 100 = (3,750 + 2,550 + 1,400) / 100 = 77
    ({"price": 50, "technical": 30, "programme": 20},
     [("Bidder A", {"price": 80, "technical": 70, "programme": 90}),
      ("Bidder B", {"price": 75, "technical": 85, "programme": 70})],
     [("Bidder A", 79.0), ("Bidder B", 77.0)]),
    # North = (0.25 x 40 + 0.75 x 60) / 1 = 10 + 45 = 55
    # South = (0.25 x 100 + 0.75 x 20) / 1 = 25 + 15 = 40
    ({"quality": 0.25, "cost": 0.75},
     [("North Co", {"quality": 40, "cost": 60}),
      ("South Co", {"quality": 100, "cost": 20})],
     [("North Co", 55.0), ("South Co", 40.0)]),
])
def test_each_readable_shape_totals_and_keeps_names(shape, weights, rows, want):
    w, b = _shapes(weights, rows)[shape]
    got = _ok(_TOTALS, {"bidders": b, "weights": w})
    assert [(t["name"], t["weighted_total"]) for t in got["totals"]] == want
    gap = _ok("arithmetic_step", {"operator": "subtract",
                                  "a": want[0][1], "b": want[1][1]})
    assert gap["result"] == pytest.approx(want[0][1] - want[1][1])


@pytest.mark.parametrize("shape", _SHAPE_NAMES)
@pytest.mark.parametrize("weights, words", [
    ({"price": 60, "technical": 30, "programme": 20}, "add to 110, not 100"),
    ({"quality": 0.5, "cost": 0.6}, "add to 1.1, not 1"),
])
def test_each_readable_shape_hears_the_same_sum_refusal(shape, weights, words):
    rows = [("Bidder A", {c: 70 for c in weights}), ("Bidder B", {c: 80 for c in weights})]
    w, b = _shapes(weights, rows)[shape]
    table = run_calculation(_TOTALS, {"bidders": [{"name": n, **s} for n, s in rows],
                                      "weights": weights})
    env = run_calculation(_TOTALS, {"bidders": b, "weights": w})
    assert env["status"] == "error" and words in _said(env), _said(env)
    # whatever the shape, the caller hears exactly what the table shape hears
    assert env["error"] == table["error"]


# ------- a shape the kernel cannot read: refused naming the one shape taken
_SHAPE_WORDS = "Give the weights as one table of criterion to weight"


@pytest.mark.parametrize("params, given", [
    # weights as bare numbers: no criterion to pair each with
    ({"bidders": [{"name": "A", "t": 80}], "weights": [60, 40]}, "a list of 2 entries"),
    ({"bidders": [{"name": "A", "t": 80}], "weights": [[60, 40, 1], [1, 2]]},
     "a list of 2 entries"),
    # a pair of two labels has no weight in it
    ({"bidders": [{"name": "A", "t": 80}],
      "weights": [{"criterion": "t", "note": "high"}, {"criterion": "c", "note": "low"}]},
     "a list of 2 entries"),
    # bidders as one object of scores, not one per bidder
    ({"bidders": {"name": "A", "t": 80}, "weights": {"t": 100}}, "an object with 2 fields"),
    ({"bidders": "A 80, B 70", "weights": {"t": 100}}, "text was given"),
    # scores under keys that are not the weighted criteria
    ({"bidders": [{"name": "A", "x": 80}, {"name": "B", "y": 70}], "weights": {"t": 100}},
     "A has no score for t; B has no score for t"),
])
def test_unreadable_shape_names_the_one_shape(params, given):
    env = run_calculation(_TOTALS, params)
    assert env["status"] == "error", env
    assert _SHAPE_WORDS in _said(env) and given in _said(env), _said(env)
    assert not (env.get("result") or {}).get("totals")


@pytest.mark.parametrize("bidders, names", [
    # two text fields beside the scores: no guess, the place is the name
    ([{"bidder": "Bidder A", "region": "North", "t": 80},
      {"bidder": "Bidder B", "region": "South", "t": 70}], ["bidder 1", "bidder 2"]),
    # the one text field is the name, whatever its key
    ([{"ref": "Q-1", "t": 80}, {"ref": "Q-2", "t": 70}], ["Q-1", "Q-2"]),
])
def test_name_is_the_one_text_field_else_the_place(bidders, names):
    got = _ok(_TOTALS, {"bidders": bidders, "weights": {"t": 100}})
    assert [t["name"] for t in got["totals"]] == names
    # (100 x 80) / 100 = 80; (100 x 70) / 100 = 70
    assert [t["weighted_total"] for t in got["totals"]] == [80.0, 70.0]


@pytest.mark.parametrize("weights, score, want", [
    # one criterion alone, as a pair object: (100 x 64) / 100 = 64
    ([{"criterion": "t", "weight": 100}], 64, 64.0),
    # one criterion alone, as a two-item list: (1 x 37) / 1 = 37
    ([["t", 1]], 37, 37.0),
])
def test_a_single_weight_pair_is_read(weights, score, want):
    got = _ok(_TOTALS, {"bidders": [{"name": "A", "t": score}], "weights": weights})
    assert [(t["name"], t["weighted_total"]) for t in got["totals"]] == [("A", want)]
    # a pair whose weight is not 100 or 1 is still refused with its sum
    off = [{"criterion": "t", "weight": 90}]
    env = run_calculation(_TOTALS, {"bidders": [{"name": "A", "t": score}], "weights": off})
    assert "add to 90, not 100" in _said(env), _said(env)


@pytest.mark.parametrize("weights, words", [
    # a two-entry table with a figure that is not a usable weight is still a
    # table: the weight is named, it is not read as one criterion/weight pair
    ({"t": "nan%", "c": "100%"}, "not t (nan%)"),
    ({"t": "inf", "c": "50"}, "not t (inf)"),
    # the same criterion given twice as pairs is refused, not merged
    ([["t", 50], ["t", 50]], "t is given more than one weight"),
    ([{"criterion": "c", "weight": 40}, {"criterion": "t", "weight": 20},
      {"criterion": "c", "weight": 40}], "c is given more than one weight"),
])
def test_tables_with_bad_figures_and_repeated_criteria_are_refused(weights, words):
    bidders = [{"name": "A", "t": 80, "c": 60}, {"name": "B", "t": 50, "c": 90}]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": weights})
    assert env["status"] == "error" and words in _said(env), _said(env)
    assert not (env.get("result") or {}).get("totals")
    # the same bidders on one weight per criterion, adding to 100:
    # A = (50 x 80 + 50 x 60) / 100 = 70; B = (50 x 50 + 50 x 90) / 100 = 70
    got = _ok(_TOTALS, {"bidders": bidders, "weights": [["t", 50], ["c", 50]]})
    assert [t["weighted_total"] for t in got["totals"]] == [70.0, 70.0]
