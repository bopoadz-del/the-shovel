"""
S-K1 -- the procurement hat's skill playbooks (P1 tender comparison matrix,
P2 bid coverage, P3 responsiveness and defects, P4 gates before scores),
imported through the loader #507 merged.

Two kinds of test:

* The procurement block renders exactly the advisor's playbook text (every
  heading, purpose, refusal, step in order, output, done-when and credit
  line), so a dropped or reordered clause is red. The expected text lives
  here, in the test, never in product code.
* P4's step that computes weighted totals names a registered calculator as
  ``construction_calc:<name>`` (it used to send the model to the free-form
  executor). That calculator must be allowed by the hat, reachable by every
  agent wearing the hat, ask for what is not given, and -- run as a chain
  from panel marks to totals to a comparison -- keep the playbook's binding
  rules: a missing score is never filled, no weight is proposed, and no
  bidder is recommended.

All bidders, criteria and figures below are invented; every expected value
is a hand calculation written beside its row.
"""
from __future__ import annotations

import re

import pytest

import app.lib.construction_formulas  # noqa: F401  (registers the formulas)
from app.agents import catalog
from app.agents.models import Discipline
from app.agents.procedures import render_procedures
from app.lib import formula_registry
from app.lib.construction_formulas import run_calculation

_CALC_REF = re.compile(r"\bconstruction_calc:([a-z0-9_]+)")

_APACHE = "Attribution: Apache-2.0 -- see NOTICE"

_RULES = (
    "Binding rules: bids are recorded as submitted and never corrected; a "
    "missing line is MISSING or NOT PRICED, never filled; no normalisation "
    "unless the user supplies the adjustment rule; the hat compares and "
    "proposes, a person decides; no award recommendation unless asked, and "
    "then labelled as a recommendation, not an award."
)

_EXPECTED = {
    "p1": "\n".join([
        "### p1. Tender comparison matrix",
        "Purpose: an apples-to-apples matrix of bidder returns against the issued documents, "
        "highlighting gaps, without picking a winner.",
        "Refusals: building the spine from the cheapest bidder; silently adding numbers; "
        "hiding a qualification in a footnote; sending anything to a bidder.",
        "Steps:",
        "1. build the common spine from the issued bill or work breakdown",
        "2. one column per bidder",
        "3. rows for lump sum, key bill lines, provisional sums, prime-cost items, preliminaries, "
        "inclusions, exclusions, programme weeks, start constraints, insurances, bond or security, "
        "validity, qualifications, non-conformances",
        "4. flag non-conforming returns at the top (late, wrong specification, missing schedule)",
        "5. money as stated in the return's currency with tax treatment noted",
        '6. end with "gaps to close before award" as questions',
        "Output: the matrix, the non-conformance list, the gap questions, the line "
        '"HOLD POINT, not an award recommendation".',
        "Done when: every missing line is visible, qualifications are on the matrix, "
        "no winner is selected by default.",
    ]),
    "p2": "\n".join([
        "### p2. Bid coverage and completeness",
        "Purpose: map every bid against every requirement of the tender with an explicit status "
        "and an evidence note.",
        "Refusals: scoring before every requirement row has an evidence reference or an explicit "
        "MISSING; inferring that silence means inclusion.",
        "Steps:",
        "1. for each requirement and bidder set one status: INCLUDED (explicit), EXCLUDED (explicit), "
        "SILENT (not addressed), PARTIAL (with limitation), DIFFERENT (substitution offered)",
        "2. attach a one-line evidence note citing the bid page",
        "3. run the inventory both ways so extra bid items with no requirement are listed as EXTRA",
        "4. flag every SILENT on a mandatory requirement",
        "Output: the coverage grid, the EXTRA list, the SILENT-on-mandatory list, the per-bid "
        "clarification questions.",
        "Done when: no cell is empty, every mandatory SILENT is flagged.",
    ]),
    "p3": "\n".join([
        "### p3. Responsiveness and defects",
        "Purpose: separate curable from non-curable defects in a bid before any ranking.",
        "Refusals: curing a defect by assumption; presenting a derived figure as read.",
        "Steps:",
        "1. curable defects (addenda not acknowledged, an illegible line that reconciles to the "
        "stated total, validity shorter than required, bond not mentioned where required) keep "
        "the bid in the ranking with each cure as a named condition",
        "2. a figure derived for an illegible line is allowed only when it reconciles exactly to "
        'the stated total and is labelled "derived, confirm"',
        "3. non-curable defects (budgetary pricing only, a stale drawing basis not reconfirmed, "
        "mandatory scope the bidder will not carry) make the bid \"not awardable as submitted\", "
        "ranked but not recommended",
        "Output: per bid, the defect list with class and condition, the awardability line.",
        "Done when: every defect is classed, every cure is a named condition.",
    ]),
    "p4": "\n".join([
        "### p4. Gates before scores",
        "Purpose: apply pass or fail gates before any weighted scoring, and score only with "
        "user-supplied weights and anchors.",
        "Refusals: scoring a bidder who fails a gate; proposing weights or anchors; computing "
        "totals outside construction_calc:bid_weighted_totals.",
        "Steps:",
        "1. evaluate each gate as PASS, FAIL or UNRESOLVED with evidence",
        "2. stop scoring for any UNRESOLVED gate and list what resolves it",
        "3. for passing bidders, record each score with its anchor and the evidence page",
        "4. mark each input as supplied, proposed or approved",
        "5. compute weighted totals via construction_calc:bid_weighted_totals with the supplied "
        "weights and show the working",
        "6. run a weight-sensitivity check only if the user asks",
        "Output: gate table, score table with provenance, totals with working, the sensitivity note.",
        "Done when: no score exists for a failed or unresolved gate, every score has an anchor "
        "and a source.",
        _APACHE,
    ]),
}


def _procurement():
    return catalog.get_hat(Discipline.PROCUREMENT)


def _named_calculators(hat) -> list[str]:
    names: list[str] = []
    for proc in hat.playbook.procedures or []:
        for text in [proc.purpose, proc.refusals, *proc.steps]:
            names.extend(_CALC_REF.findall(text or ""))
    return names


def _the_calculator() -> str:
    (name,) = set(_named_calculators(_procurement()))
    return name


def _ok(name: str, params: dict) -> dict:
    env = run_calculation(name, params)
    assert env.get("status") == "success", (name, env)
    return env["result"]


def _panel_mean(a: float, b: float) -> float:
    """A criterion score: two panel members' marks, added then halved."""
    both = _ok("arithmetic_step", {"operator": "add", "a": a, "b": b})["result"]
    return _ok("arithmetic_step", {"operator": "divide", "a": both, "b": 2})["result"]


# ---------------------------------------------------------------- rendered text
@pytest.mark.parametrize("key", ["rules", *sorted(_EXPECTED)])
def test_each_procurement_block_renders_the_playbook_text_whole(key):
    out = render_procedures(_procurement())
    block = _RULES if key == "rules" else _EXPECTED[key]
    assert block in out, f"{key} differs from the playbook text"
    # The block ends where the next one (or the prompt) begins: nothing extra
    # is appended to it.
    end = out.index(block) + len(block)
    assert out[end:end + 2] in ("", "\n\n")
    # Only the playbook's procedures ship on the procurement hat.
    assert out.count("\n### ") == len(_EXPECTED)


@pytest.mark.parametrize("earlier, later", [("p1", "p2"), ("p2", "p3"), ("p3", "p4")])
def test_rules_render_once_and_procedures_in_playbook_order(earlier, later):
    out = render_procedures(_procurement())
    assert out.count(_RULES) == 1
    first, second = (out.index(_EXPECTED[k].split("\n", 1)[0]) for k in (earlier, later))
    assert out.index(_RULES) < first < second
    ids = [p.id for p in _procurement().playbook.procedures]
    assert ids.index(earlier) + 1 == ids.index(later)


@pytest.mark.parametrize("off, on", [("0", "1"), ("false", "true"), ("False", "yes")])
def test_procurement_procedures_are_off_with_the_kill_switch(monkeypatch, off, on):
    monkeypatch.setenv("SKILL_PLAYBOOKS", off)
    assert render_procedures(_procurement()) == ""
    monkeypatch.setenv("SKILL_PLAYBOOKS", on)
    assert "### p4. Gates before scores" in render_procedures(_procurement())


# ------------------------------------------------ the calculator P4 names
def test_no_procurement_step_sends_the_model_to_the_free_form_executor():
    for proc in _procurement().playbook.procedures:
        for text in [proc.purpose, proc.refusals, *proc.steps]:
            assert "executor" not in text.lower(), f"{proc.id}: {text!r}"


@pytest.mark.parametrize("proc_id, names", [
    ("p1", []), ("p2", []), ("p3", []), ("p4", ["bid_weighted_totals", "bid_weighted_totals"]),
])
def test_only_p4_names_a_calculator_and_it_is_registered_and_allowed(proc_id, names):
    hat = _procurement()
    (proc,) = [p for p in hat.playbook.procedures if p.id == proc_id]
    assert _named_calculators_in(proc) == names
    for name in names:
        assert formula_registry.get(name) is not None, f"{name} is not a registered formula"
        assert f"construction_calc:{name}" in hat.allowed_actions
        assert name in {f.id for f in hat.playbook.formulas}


def _named_calculators_in(proc) -> list[str]:
    return [n for t in [proc.purpose, proc.refusals, *proc.steps] for n in _CALC_REF.findall(t or "")]


def test_every_agent_wearing_the_hat_can_reach_the_calculator():
    from app.agents.runtime import load_agents

    hat_id = _procurement().id
    agents = [a for a in load_agents().values() if hat_id in a.hats]
    assert agents, f"no agent wears {hat_id}"
    for agent in agents:
        assert "construction" in agent.allowed_blocks, f"{agent.name} wears {hat_id} without the construction block"


@pytest.mark.parametrize("params, missing", [
    ({}, {"bidders", "weights"}),
    # Scores given, no weights: the calculator asks; it never proposes one.
    ({"bidders": [{"name": "A", "t": 80}, {"name": "B", "t": 60}]}, {"weights"}),
    ({"weights": {"t": 0.5, "c": 0.5}}, {"bidders"}),
])
def test_p4_calculator_asks_for_what_is_not_given(params, missing):
    out = run_calculation(_the_calculator(), dict(params))
    assert out["status"] == "needs_input"
    assert set(out["missing"]) == missing
    assert "result" not in out


# ------------------------- P4 chain: panel marks -> totals -> the gap, shown
@pytest.mark.parametrize("weights, marks_a, marks_b, want_a, want_b, gap", [
    # A: technical (70 + 90) / 2 = 80, commercial (60 + 80) / 2 = 70
    # B: technical (50 + 70) / 2 = 60, commercial (100 + 80) / 2 = 90
    # A = (0.6 x 80 + 0.4 x 70) / 1 = 76; B = (0.6 x 60 + 0.4 x 90) / 1 = 72; gap 4
    ({"technical": 0.6, "commercial": 0.4},
     {"technical": (70, 90), "commercial": (60, 80)},
     {"technical": (50, 70), "commercial": (100, 80)}, 76.0, 72.0, 4.0),
    # Weights given as percentages:
    # A: technical (20 + 40) / 2 = 30, commercial (90 + 90) / 2 = 90
    # B: technical (80 + 100) / 2 = 90, commercial (40 + 60) / 2 = 50
    # A = (25 x 30 + 75 x 90) / 100 = 75; B = (25 x 90 + 75 x 50) / 100 = 60; gap 15
    ({"technical": 25, "commercial": 75},
     {"technical": (20, 40), "commercial": (90, 90)},
     {"technical": (80, 100), "commercial": (40, 60)}, 75.0, 60.0, 15.0),
])
def test_p4_chain_panel_marks_to_totals_to_gap(weights, marks_a, marks_b, want_a, want_b, gap):
    bidders = [
        {"name": "A", **{c: _panel_mean(*m) for c, m in marks_a.items()}},
        {"name": "B", **{c: _panel_mean(*m) for c, m in marks_b.items()}},
    ]
    got = _ok(_the_calculator(), {"bidders": bidders, "weights": weights})
    totals = {t["name"]: t for t in got["totals"]}
    assert totals["A"]["weighted_total"] == pytest.approx(want_a)
    assert totals["B"]["weighted_total"] == pytest.approx(want_b)
    # "show the working": each total carries its own sum with the weights given.
    for name, want in (("A", want_a), ("B", want_b)):
        working = totals[name]["working"]
        assert working.endswith(f"= {want:g}")
        for w in weights.values():
            assert f"{w:g} x " in working
    # Binding rule: no award recommendation unless asked.
    assert "recommended" not in got
    assert "not an award recommendation" in got["note"]
    diff = _ok("arithmetic_step", {"operator": "subtract", "a": totals["A"]["weighted_total"],
                                   "b": totals["B"]["weighted_total"]})
    assert diff["result"] == pytest.approx(gap)


@pytest.mark.parametrize("bidders, who, criterion", [
    # B's commercial score is MISSING: never filled, never counted as 0.
    ([{"name": "A", "technical": 80, "commercial": 70}, {"name": "B", "technical": 60}], "B", "commercial"),
    ([{"name": "A", "commercial": 70}, {"name": "B", "technical": 60, "commercial": 90}], "A", "technical"),
])
def test_p4_chain_a_missing_score_stops_the_totals(bidders, who, criterion):
    out = run_calculation(_the_calculator(), {"bidders": bidders,
                                              "weights": {"technical": 0.6, "commercial": 0.4}})
    assert out["status"] != "success"
    assert "result" not in out
    assert who in out["error"] and criterion in out["error"]
    assert "not counted as 0" in out["error"]
