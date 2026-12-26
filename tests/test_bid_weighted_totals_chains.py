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
from app.agents.hats.procurement.formulas.construction_knowledge import _fraction_weights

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
    # A = (60 x 80 + 40 x 70) / 100 = 76; B = (60 x 60 + 40 x 90) / 100 = 72
    # gap = 76 - 72 = 4
    ({"technical": 60, "commercial": 40},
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


# ------- weights as fractions are refused naming the percent form; the
# percent form (each fraction x 100, worked with arithmetic_step) totals.
# Weights are in percent only (owner's policy 12 Dec, P4).
@pytest.mark.parametrize("fractions, percents, said, marks, want", [
    # 0.3 x 100 = 30, 0.7 x 100 = 70; (30 x 50 + 70 x 90) / 100 = 78
    ({"t": 0.3, "c": 0.7}, {"t": 30, "c": 70},
     "The weights add to 1, so they read as fractions: t 0.3, c 0.7. The weights "
     "are in percent and add to 100: write t 30, c 70.",
     {"t": (50, 50), "c": (80, 100)}, 78.0),
    # 0.25 x 100 = 25, 0.75 x 100 = 75; (25 x 40 + 75 x 80) / 100 = 70
    ({"t": 0.25, "c": 0.75}, {"t": 25, "c": 75},
     "The weights add to 1, so they read as fractions: t 0.25, c 0.75. The weights "
     "are in percent and add to 100: write t 25, c 75.",
     {"t": (30, 50), "c": (80, 80)}, 70.0),
])
def test_fractions_refused_naming_percents_and_percents_total(fractions, percents, said, marks, want):
    bidders = [_bidder("A", marks)]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": fractions})
    assert env["status"] == "error", env
    assert env["error"] == said
    assert not (env.get("result") or {}).get("totals")
    as_percent = {c: _ok("arithmetic_step", {"operator": "multiply", "a": w, "b": 100})["result"]
                  for c, w in fractions.items()}
    assert as_percent == {c: pytest.approx(w) for c, w in percents.items()}
    b = _ok(_TOTALS, {"bidders": bidders, "weights": percents})
    assert b["totals"][0]["weighted_total"] == pytest.approx(want)
    assert b["weight_sum"] == pytest.approx(100)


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
      "weights": {"t": 60, "c": 40}}, "error", "B has no score for t"),
    ({"bidders": [{"name": "P", "t": 1, "c": ""}, {"name": "Q", "t": 2, "c": None}],
      "weights": {"t": 50, "c": 50}}, "error", "P has no score for c; Q has no score for c"),
    # a score that is not a number is named as such
    ({"bidders": [{"name": "A", "t": float("nan")}], "weights": {"t": 100}}, "error",
     "A's score for t is not a number (nan)"),
    ({"bidders": [{"name": "B", "t": "high"}], "weights": {"t": 100}}, "error",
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
    ({"bidders": {"name": "A", "t": 1}, "weights": {"t": 100}}, "error", "must be a list"),
    ({"bidders": ["A", "B"], "weights": {"t": 100}}, "error", "bidder 2 is not a set of scores"),
    # a score outside 0 to 100 is refused, naming the bidder and the criterion
    # (D14: 101 gave 88.4 and -1 gave 47.6); a score of 1e308 can no longer
    # make a total too large to state, it is refused here first
    ({"bidders": [{"name": "Z", "t": 1e308, "c": 1e308}], "weights": {"t": 50, "c": 50}},
     "error", "Z's t score 1e+308 is outside 0 to 100; Z's c score 1e+308 is outside 0 to 100"),
    ({"bidders": [{"name": "A", "t": 101, "c": 70}, {"name": "B", "t": 60, "c": 90}],
      "weights": {"t": 60, "c": 40}}, "error", "A's t score 101 is outside 0 to 100"),
    ({"bidders": [{"name": "A", "t": -1, "c": 70}, {"name": "B", "t": 60, "c": 90}],
      "weights": {"t": 60, "c": 40}}, "error", "A's t score -1 is outside 0 to 100"),
    # scores all between 0 and 1 read as fractions (D15: they gave 0.76 and
    # 0.72 with no word): refused, with the out-of-100 form named
    ({"bidders": [{"name": "A", "t": 0.8, "c": 0.7}, {"name": "B", "t": 0.6, "c": 0.9}],
      "weights": {"t": 60, "c": 40}}, "error",
     "the scores read as fractions: every score given is between 0 and 1 "
     "(A t 0.8, A c 0.7, B t 0.6, B c 0.9). Scores are out of 100: write "
     "A t 80, A c 70, B t 60, B c 90."),
    # fraction weights are refused with the percent form named (D10)
    ({"bidders": [{"name": "A", "t": 80, "c": 70}, {"name": "B", "t": 60, "c": 90}],
      "weights": {"t": 0.6, "c": 0.4}}, "error",
     "The weights add to 1, so they read as fractions: t 0.6, c 0.4. The weights "
     "are in percent and add to 100: write t 60, c 40."),
])
def test_refusals_name_the_gap(params, status, words):
    env = run_calculation(_TOTALS, params)
    assert env["status"] == status, env
    said = str(env.get("error", "")) + " " + str(env.get("question", ""))
    assert words in said, said
    assert not (env.get("result") or {}).get("totals")


# --------------------------------- edges that must NOT be refused
@pytest.mark.parametrize("weights, bidders, want", [
    # a zero weight leaves that criterion out: (0 x 10 + 100 x 70) / 100 = 70
    ({"t": 0, "c": 100}, [{"name": "A", "t": 10, "c": 70}], [70.0]),
    # a score of "0" as text is a score of 0, not a missing one:
    # (50 x 0 + 50 x 90) / 100 = 45
    ({"t": 50, "c": 50}, [{"name": "A", "t": "0", "c": 90}], [45.0]),
    # one bidder alone is totalled: (50 x 40 + 50 x 60) / 100 = 50
    ({"t": 50, "c": 50}, [{"name": "A", "t": 40, "c": 60}], [50.0]),
    # an unnamed bidder is named by its place: (100 x 30) / 100 = 30, (100 x 20) / 100 = 20
    ({"t": 100}, [{"t": 30}, {"t": 20}], [30.0, 20.0]),
])
def test_edges_still_total(weights, bidders, want):
    got = _ok(_TOTALS, {"bidders": bidders, "weights": weights})
    assert [t["weighted_total"] for t in got["totals"]] == want
    names = [t["name"] for t in got["totals"]]
    assert all(isinstance(n, str) and n for n in names)
    both = _ok("arithmetic_step", {"operator": "add", "a": want[0], "b": want[-1]})
    assert both["result"] == pytest.approx(want[0] + want[-1])


# ------ weights not adding to 100: refused naming the sum and each weight
# as given; the corrected weight (worked with arithmetic_step) totals.
# Weights are in percent only (owner's policy 12 Dec, P4).
_SUM_TAIL = ("No totals are computed and no weight is rescaled: give weights "
             "in percent that add to 100.")


@pytest.mark.parametrize("weights, fix, said, want_a, want_b", [
    # 60 + 30 + 20 = 110; s corrected 20 - 10 = 10:
    # A = (60 x 80 + 30 x 70 + 10 x 90) / 100 = (4,800 + 2,100 + 900) / 100 = 78
    # B = (60 x 75 + 30 x 85 + 10 x 70) / 100 = (4,500 + 2,550 + 700) / 100 = 77.5
    ({"p": 60, "g": 30, "s": 20}, ("s", 20, 10),
     "The weights add to 110, not 100: p 60, g 30, s 20. ",
     78.0, 77.5),
    # 50 + 30 + 30 = 110 (the old 0.5 + 0.3 + 0.3 in percent); g corrected 30 - 10 = 20:
    # A = (50 x 80 + 20 x 70 + 30 x 90) / 100 = (4,000 + 1,400 + 2,700) / 100 = 81
    # B = (50 x 75 + 20 x 85 + 30 x 70) / 100 = (3,750 + 1,700 + 2,100) / 100 = 75.5
    ({"p": 50, "g": 30, "s": "30"}, ("g", 30, 10),
     "The weights add to 110, not 100: p 50, g 30, s 30. ",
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
    assert env["error"].startswith(f"The weights add to {total}, not 100: ")


@pytest.mark.parametrize("scores_a, scores_b, want", [
    # ten weights of 0.1 add to 0.9999999999999999 in floating point: still read
    # as fractions (1) and refused naming the percent form, 10 each.
    # (10 x 50 x 10) / 100 = 50; (10 x 90 x 10) / 100 = 90
    ([50] * 10, [90] * 10, [50.0, 90.0]),
    # 10 x (10 + 20 + ... + 100) / 100 = 55; 10 x (100 x 5 + 0 x 5) / 100 = 50
    ([10 * k for k in range(1, 11)], [100] * 5 + [0] * 5, [55.0, 50.0]),
])
def test_float_sum_of_fractions_is_one(scores_a, scores_b, want):
    names = [f"c{k}" for k in range(10)]
    weights = {n: 0.1 for n in names}
    assert sum(weights.values()) != 1  # the case: not exactly 1 as a float
    bidders = [{"name": "A", **dict(zip(names, scores_a))},
               {"name": "B", **dict(zip(names, scores_b))}]
    env = run_calculation(_TOTALS, {"bidders": bidders, "weights": weights})
    assert env["status"] == "error", env
    assert env["error"] == (
        "The weights add to 1, so they read as fractions: "
        + ", ".join(f"{n} 0.1" for n in names)
        + ". The weights are in percent and add to 100: write "
        + ", ".join(f"{n} 10" for n in names) + ".")
    tenth = _ok("arithmetic_step", {"operator": "multiply", "a": 0.1, "b": 100})["result"]
    got = _ok(_TOTALS, {"bidders": bidders, "weights": {n: tenth for n in names}})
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
    {"bidders": "A 80", "weights": {"t": 100}},
])
def test_unread_shape_ends_with_one_sentence(params):
    env = run_calculation(_TOTALS, params)
    assert env["status"] == "error", env
    assert env["error"].endswith(" " + _shape_sentence())
    assert env["error"].count(_shape_sentence()) == 1


@pytest.mark.parametrize("params", [
    # a readable shape with a bad value is not told about shapes
    {"bidders": [{"name": "A", "t": "high"}], "weights": {"t": 100}},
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
    ({"p": "1,000.0", "g": 30, "s": 10}, "The weights add to 1,040, not 100: p 1,000.0, g 30, s 10. "),
    ({"p": "1,000", "g": "30.0", "s": 10}, "The weights add to 1,040, not 100: p 1,000, g 30.0, s 10. "),
    ({"p": "1.000", "g": "30,0", "s": 10}, "The weights add to 1,040, not 100: p 1.000, g 30,0, s 10. "),
    ({"p": "60.0", "g": " 30", "s": 20}, "The weights add to 110, not 100: p 60.0, g  30, s 20. "),
])
def test_sum_refusal_names_weights_as_written(weights, said):
    env = run_calculation(_TOTALS, {"bidders": [_bidder("A", {"p": (1, 1), "g": (1, 1), "s": (1, 1)})],
                                    "weights": weights})
    assert env["status"] == "error", env
    assert env["error"] == said + _SUM_TAIL


# ------ one mark with three digits after it is not guessed: the weight is named, and nothing is totalled
@pytest.mark.parametrize("weights, named", [
    ({"p": "1,000", "g": 30, "s": 10}, "p (1,000)"), ({"p": 60, "g": "30.000", "s": 10}, "g (30.000)")])
def test_a_weight_that_reads_two_ways_is_named_and_not_used(weights, named):
    env = run_calculation(_TOTALS, {"bidders": [_bidder("A", {"p": (1, 1), "g": (1, 1), "s": (1, 1)})],
                                    "weights": weights})
    assert env["status"] == "error" and env["error"] == f"Each weight must be a number of 0 or more; not {named}."


# ------ the figures beside it show how the marks are used, for a score and for both bid calculators
@pytest.mark.parametrize("a, b, totals", [("85.500", "72.5", [85.5, 72.5]), ("85,500", "72,5", [85.5, 72.5])])
def test_a_score_is_read_as_the_scores_beside_it(a, b, totals):
    ask = {"weights": {"t": 100}, "bidders": [{"name": "A", "t": a}, {"name": "B", "t": b}]}
    assert [row["weighted_total"] for row in run_calculation(_TOTALS, ask)["result"]["totals"]] == totals
    alone = {**ask, "bidders": [{"name": "A", "t": a}, {"name": "B", "t": 72.5}]}
    assert f"A's score for t is not a number ({a})" in run_calculation(_TOTALS, alone)["error"]


@pytest.mark.parametrize("weights, read", [({"t": "60.000", "c": "40.0"}, {"t": 0.6, "c": 0.4}), ({"t": "55,000", "c": "45,0"}, {"t": 0.55, "c": 0.45})])
def test_the_weights_of_a_tender_are_read_as_one_list(weights, read):
    assert _fraction_weights(weights) == (read, True, None)
    assert "is not a number of 0 or more" in _fraction_weights({**weights, "c": 40})[2]


@pytest.mark.parametrize("weights, reason", [({}, "no criterion weights given"), ({"t": True, "c": 99}, "weight for t is not a number of 0 or more: True")])
def test_a_tender_weight_that_is_absent_or_a_yes_is_not_a_number(weights, reason):
    assert _fraction_weights(weights) == (weights, False, reason)


# ------ an empty bidders list is readable: refused in words, no shape sentence
@pytest.mark.parametrize("weights", [{"t": 100}, {"t": 40, "c": 60}])
def test_empty_bidders_refused_without_shape_sentence(weights):
    env = run_calculation(_TOTALS, {"bidders": [], "weights": weights})
    assert env["status"] == "error", env
    assert env["error"] == "No bidders were given, so there is nothing to total."


# ---------------------------- one low score among scores out of 100 stands
@pytest.mark.parametrize("low,expected_a", [
    # (60 x 0.7 + 40 x 80) / 100 = (42 + 3,200) / 100 = 32.42
    (0.7, 32.42),
    # (60 x 0.5 + 40 x 80) / 100 = (30 + 3,200) / 100 = 32.3
    (0.5, 32.3),
])
def test_one_low_score_among_scores_out_of_100_is_a_score(low, expected_a):
    # (60 x 60 + 40 x 90) / 100 = 72: not every score is between 0 and 1,
    # so the low one is a score out of 100, not a fraction
    got = _ok(_TOTALS, {"bidders": [{"name": "A", "t": low, "c": 80},
                                    {"name": "B", "t": 60, "c": 90}],
                        "weights": {"t": 60, "c": 40}})
    assert [(t["name"], t["weighted_total"], t["rank"]) for t in got["totals"]] == [
        ("A", expected_a, 2), ("B", 72.0, 1)]


@pytest.mark.parametrize("t,c,expected", [
    (0, 100, 40.0),   # (60 x 0 + 40 x 100) / 100 = 40
    (100, 0, 60.0),   # (60 x 100 + 40 x 0) / 100 = 60
    (0, 0, 0.0),      # all scores 0 gives 0, not a fraction refusal
])
def test_scores_of_0_and_100_are_taken_and_all_zero_is_not_a_fraction(t, c, expected):
    got = _ok(_TOTALS, {"bidders": [{"name": "A", "t": t, "c": c}], "weights": {"t": 60, "c": 40}})
    assert got["totals"][0]["weighted_total"] == expected
