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
    # (1 x 80 + 1 x 70) / 2 = 75 and (1 x 60 + 1 x 90) / 2 = 75: a tie, rank 1 each
    ({"t": 1, "c": 1},
     [{"name": "A", "t": 80, "c": 70}, {"name": "B", "t": 60, "c": 90}],
     [("A", 75.0, 1, "(1 x 80 + 1 x 70) / 2 = 75"),
      ("B", 75.0, 1, "(1 x 60 + 1 x 90) / 2 = 75")]),
    # (2 x 90 + 1 x 30) / 3 = 70; (2 x 60 + 1 x 90) / 3 = 70; (2 x 50 + 1 x 50) / 3 = 50
    ({"t": 2, "c": 1},
     [{"name": "A", "t": 90, "c": 30}, {"name": "B", "t": 60, "c": 90},
      {"name": "C", "t": 50, "c": 50}],
     [("A", 70.0, 1, "(2 x 90 + 1 x 30) / 3 = 70"),
      ("B", 70.0, 1, "(2 x 60 + 1 x 90) / 3 = 70"),
      ("C", 50.0, 3, "(2 x 50 + 1 x 50) / 3 = 50")]),
    # tiny weights are shown as given, not rounded to 0:
    # (1e-13 x 80 + 3e-13 x 70) / 4e-13 = (8e-12 + 2.1e-11) / 4e-13 = 72.5
    ({"t": 1e-13, "c": 3e-13},
     [{"name": "A", "t": 80, "c": 70}, {"name": "B", "t": 60, "c": 90}],
     [("A", 72.5, 2, "(1e-13 x 80 + 3e-13 x 70) / 4e-13 = 72.5"),
      ("B", 82.5, 1, "(1e-13 x 60 + 3e-13 x 90) / 4e-13 = 82.5")]),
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
      "weights": {"t": 1, "c": 1}}, "error", "P has no score for c; Q has no score for c"),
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
    ({"bidders": [{"name": "Z", "t": 1e308, "c": 1e308}], "weights": {"t": 1, "c": 1}},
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
