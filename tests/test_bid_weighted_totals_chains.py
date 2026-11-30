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
    # (75 x 90 + 25 x 30) / 100 = (6,750 + 750) / 100 = 75;
    # (75 x 60 + 25 x 90) / 100 = (4,500 + 2,250) / 100 = 67.5;
    # (75 x 50 + 25 x 50) / 100 = 50
    ({"t": 75, "c": 25},
     [{"name": "A", "t": 90, "c": 30}, {"name": "B", "t": 60, "c": 90},
      {"name": "C", "t": 50, "c": 50}],
     [("A", 75.0, 1, "(75 x 90 + 25 x 30) / 100 = 75"),
      ("B", 67.5, 2, "(75 x 60 + 25 x 90) / 100 = 67.5"),
      ("C", 50.0, 3, "(75 x 50 + 25 x 50) / 100 = 50")]),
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
      "weights": {"t": 50, "c": 50}}, "error", "P has no score for c; Q has no score for c"),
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


# ------ weights not adding to 100 (or 1): refused naming the sum and each
# weight as given; the corrected weight (worked with arithmetic_step) totals
_SUM_TAIL = ("No totals are computed and no weight is rescaled: give weights "
             "that add to 100, or to 1 as fractions.")


@pytest.mark.parametrize("weights, fix, said, want_a, want_b", [
    # 60 + 30 + 20 = 110; s corrected 20 - 10 = 10:
    # A = (60 x 80 + 30 x 70 + 10 x 90) / 100 = (4,800 + 2,100 + 900) / 100 = 78
    # B = (60 x 75 + 30 x 85 + 10 x 70) / 100 = (4,500 + 2,550 + 700) / 100 = 77.5
    ({"p": 60, "g": 30, "s": 20}, ("s", 20, 10),
     "The weights add to 110, not 100 (or 1 as fractions): p 60, g 30, s 20. ",
     78.0, 77.5),
    # 0.5 + 0.3 + 0.3 = 1.1 as fractions; g corrected 0.3 - 0.1 = 0.2:
    # A = (0.5 x 80 + 0.2 x 70 + 0.3 x 90) / 1 = 40 + 14 + 27 = 81
    # B = (0.5 x 75 + 0.2 x 85 + 0.3 x 70) / 1 = 37.5 + 17 + 21 = 75.5
    ({"p": 0.5, "g": 0.3, "s": "0.3"}, ("g", 0.3, 0.1),
     "The weights add to 1.1, not 100 (or 1 as fractions): p 0.5, g 0.3, s 0.3. ",
     81.0, 75.5),
])
def test_weights_off_100_refused_naming_sum_then_corrected(weights, fix, said, want_a, want_b):
    bidders = [_bidder("A", {"p": (70, 90), "g": (60, 80), "s": (90, 90)}),
               _bidder("B", {"p": (75, 75), "g": (80, 90), "s": (60, 80)})]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": weights})
    assert env["status"] == "error", env
    assert env["error"] == said + _SUM_TAIL
    assert not (env.get("result") or {}).get("totals")
    key, was, less = fix
    right = _ok("arithmetic_step", {"operator": "subtract", "a": was, "b": less})["result"]
    got = _ok(_TOTALS, {"bidders": bidders, "weights": {**weights, key: right}})
    assert [t["weighted_total"] for t in got["totals"]] == [want_a, want_b]


@pytest.mark.parametrize("weights, total", [
    ({"t": 1, "c": 1}, "2"),        # relative 1:1 is not taken as 50/50
    ({"t": 99.9, "c": 0}, "99.9"),  # just under 100
    ({"t": 0.5, "c": 0.4}, "0.9"),  # fractions short of 1
])
def test_sums_near_and_relative_are_refused(weights, total):
    bidders = [_bidder("A", {"t": (80, 80), "c": (60, 60)})]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": weights})
    assert env["status"] == "error", env
    assert env["error"].startswith(f"The weights add to {total}, not 100 (or 1 as fractions): ")


@pytest.mark.parametrize("scores_a, scores_b, want", [
    # ten weights of 0.1 add to 0.9999999999999999 in floating point: taken as 1.
    # (0.1 x 50 x 10) / 1 = 50; (0.1 x 90 x 10) / 1 = 90
    ([50] * 10, [90] * 10, [50.0, 90.0]),
    # 0.1 x (10 + 20 + ... + 100) = 55; 0.1 x (100 x 5 + 0 x 5) = 50
    ([10 * k for k in range(1, 11)], [100] * 5 + [0] * 5, [55.0, 50.0]),
])
def test_float_sum_of_fractions_is_one(scores_a, scores_b, want):
    names = [f"c{k}" for k in range(10)]
    weights = {n: 0.1 for n in names}
    assert sum(weights.values()) != 1  # the case: not exactly 1 as a float
    bidders = [{"name": "A", **dict(zip(names, scores_a))},
               {"name": "B", **dict(zip(names, scores_b))}]
    got = _ok(_TOTALS, {"bidders": bidders, "weights": weights})
    assert [t["weighted_total"] for t in got["totals"]] == want
    gap = _ok("arithmetic_step", {"operator": "subtract", "a": want[0], "b": want[1]})
    assert gap["result"] == pytest.approx(want[0] - want[1])


# ------ a two-criterion table with one weight that is not a number is
# answered as before: that weight is named, no sum is claimed
@pytest.mark.parametrize("good", [70, 100])
@pytest.mark.parametrize("bad", ["TBD", "40 points", "n/a"])
def test_two_criteria_one_bad_weight_names_it(bad, good):
    bidders = [_bidder("A", {"price": (80, 80), "technical": (60, 70)})]
    env = run_calculation(_TOTALS, {"bidders": bidders,
                                    "weights": {"price": good, "technical": bad}})
    assert env["status"] == "error", env
    assert env["error"] == f"Each weight must be a number of 0 or more; not technical ({bad})."


# ------ a shape the kernel cannot read: its refusal ends with one sentence,
# the same every time, in the words of the inputs' declared labels
def _shape_sentence() -> str:
    return procurement_formulas._SHAPE.strip()


@pytest.mark.parametrize("params", [
    {"bidders": [{"name": "A", "t": 80}], "weights": [["t", 60], ["c", 40]]},
    {"bidders": [{"name": "A", "t": 80}], "weights": [0.6, 0.4]},
    {"bidders": {"A": {"t": 80}}, "weights": {"t": 100}},
    {"bidders": "A 80", "weights": {"t": 1}},
])
def test_unread_shape_ends_with_one_sentence(params):
    env = run_calculation(_TOTALS, params)
    assert env["status"] == "error", env
    assert env["error"].endswith(" " + _shape_sentence())
    assert env["error"].count(_shape_sentence()) == 1


@pytest.mark.parametrize("params", [
    # a readable shape with a bad value is not told about shapes
    {"bidders": [{"name": "A", "t": "high"}], "weights": {"t": 1}},
    {"bidders": [{"name": "A", "t": 1}], "weights": {"t": 60, "c": 30}},
])
def test_shape_sentence_uses_declared_labels_and_readable_shapes_do_not_get_it(params):
    import json
    from pathlib import Path
    entry = json.loads(Path("catalogue/formulas/bid_weighted_totals.json")
                       .read_text(encoding="utf-8"))
    for field in entry["facts"]["inputs"]:
        assert field["label"] in _shape_sentence(), field["label"]
    env = run_calculation(_TOTALS, params)
    assert env["status"] == "error", env
    assert _shape_sentence() not in env["error"]


# ------ naming is main's: the ``name`` field, else the place in the list.
# Another text column (a status, a currency, a remark) is never taken as a
# name, so two unnamed bidders are never given one label.
@pytest.mark.parametrize("bidders, names", [
    ([{"t": 80, "status": "compliant"}, {"t": 60, "status": "compliant"}],
     ["bidder 1", "bidder 2"]),
    ([{"t": 80, "currency": "SAR"}, {"name": "Q", "t": 60, "currency": "SAR"}],
     ["bidder 1", "Q"]),
])
def test_unnamed_bidders_keep_their_place_not_a_text_column(bidders, names):
    # (100 x 80) / 100 = 80, (100 x 60) / 100 = 60; 80 - 60 = 20
    got = _ok(_TOTALS, {"bidders": bidders, "weights": {"t": 100}})
    assert [(t["name"], t["weighted_total"]) for t in got["totals"]] == list(zip(names, [80.0, 60.0]))
    gap = _ok("arithmetic_step", {"operator": "subtract",
                                  "a": got["totals"][0]["weighted_total"],
                                  "b": got["totals"][1]["weighted_total"]})
    assert gap["result"] == pytest.approx(20.0)


@pytest.mark.parametrize("remark", ["compliant", "late submission"])
def test_missing_score_refusal_names_the_place_not_a_text_column(remark):
    env = run_calculation(_TOTALS, {"bidders": [{"status": remark},
                                                {"t": 60, "status": remark}],
                                    "weights": {"t": 100}})
    assert env["status"] == "error", env
    assert "bidder 1 has no score for t" in env["error"]
    assert f"{remark} has no score" not in env["error"]


# ------ the sum tolerance is float noise only (rel 1e-9), on both sides
@pytest.mark.parametrize("weight, refused", [
    (100.0000002, True), (99.9999998, True),
    (100.00000005, False), (99.99999995, False),
])
def test_sum_tolerance_is_float_noise_only(weight, refused):
    bidders = [_bidder("A", {"t": (80, 80)}), _bidder("B", {"t": (60, 60)})]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": {"t": weight}})
    if refused:
        assert env["status"] == "error", env
        assert env["error"].startswith(f"The weights add to {weight}, not 100")
    else:
        # (w x 80) / w = 80, (w x 60) / w = 60
        assert env["status"] == "success", env
        assert [t["weighted_total"] for t in env["result"]["totals"]] == [80.0, 60.0]


# ------ each weight is named as the user wrote it, not as it was read
@pytest.mark.parametrize("weights, said", [
    ({"p": "1,000", "g": 30, "s": 10}, "The weights add to 1,040, not 100 (or 1 as fractions): p 1,000, g 30, s 10. "),
    ({"p": "60.0", "g": " 30", "s": 20}, "The weights add to 110, not 100 (or 1 as fractions): p 60.0, g  30, s 20. "),
])
def test_sum_refusal_names_weights_as_written(weights, said):
    env = run_calculation(_TOTALS, {"bidders": [_bidder("A", {"p": (1, 1), "g": (1, 1), "s": (1, 1)})],
                                    "weights": weights})
    assert env["status"] == "error", env
    assert env["error"] == said + _SUM_TAIL


# ------ an empty bidders list is readable: refused in words, no shape sentence
@pytest.mark.parametrize("weights", [{"t": 100}, {"t": 0.4, "c": 0.6}])
def test_empty_bidders_refused_without_shape_sentence(weights):
    env = run_calculation(_TOTALS, {"bidders": [], "weights": weights})
    assert env["status"] == "error", env
    assert env["error"] == "No bidders were given, so there is nothing to total."
