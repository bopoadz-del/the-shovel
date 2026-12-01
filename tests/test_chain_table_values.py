"""A chain input or example figure may be a literal table (a list, or an
object that is not a link): it is passed to the calculator as written,
checked item by item against what the formulas give, and shown as written.
Only an object holding ``from`` is a link. Every test builds its own chain
from the shipped procurement pack and changes one thing; two inputs each."""
from __future__ import annotations

import copy
import json
import os

import pytest

from app.agents.driver import context, kernel_packs as kp

SKILL = "skill:procurement.p4"
FORMULA = "formula:bid_weighted_totals"
BIDDERS = [{"name": "A", "technical": 80, "commercial": 70},
           {"name": "B", "technical": 60, "commercial": 90}]
# weights -> each bidder's weighted total and rank, worked by hand:
# (0.6 x 80 + 0.4 x 70) = 76, (0.6 x 60 + 0.4 x 90) = 72;
# (30 x 80 + 70 x 70) / 100 = 73, (30 x 60 + 70 x 90) / 100 = 81.
CASES = [({"technical": 0.6, "commercial": 0.4}, [("A", 76, 1), ("B", 72, 2)]),
         ({"technical": 30, "commercial": 70}, [("A", 73, 2), ("B", 81, 1)])]


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


@pytest.fixture(scope="module")
def pack():
    return kp.load()["kernel:procurement"]


def _gates_chain(pack, weights, totals):
    """The shipped chain whose first step is the skill, with ``weights``
    and the example ``totals`` written in."""
    chain = copy.deepcopy(next(c for c in pack["chains"] if c["steps"][0].get("skill") == SKILL))
    chain["steps"][1]["inputs"] = {"bidders": copy.deepcopy(BIDDERS), "weights": dict(weights)}
    chain["example"] = [{"step": 1, "output": "totals",
                         "value": [{"name": n, "weighted_total": t, "rank": r} for n, t, r in totals]}]
    return chain


def _with(pack, chain):
    """``pack`` with ``chain`` in place of its chain of the same id."""
    return {**pack, "chains": [chain if c["id"] == chain["id"] else c for c in pack["chains"]]}


def _use(monkeypatch, tmp_path, packs):
    with open(os.path.join(kp.packs_dir(), kp.SCHEMA_FILE), encoding="utf-8") as f:
        (tmp_path / kp.SCHEMA_FILE).write_text(f.read(), encoding="utf-8")
    for p in packs:
        (tmp_path / (p["kernel"].split(":", 1)[1] + ".json")).write_text(json.dumps(p), encoding="utf-8")
    real = kp.load
    monkeypatch.setattr(kp, "load", lambda root=None: real(str(tmp_path)))


@pytest.mark.parametrize("weights, totals", CASES)
def test_a_table_input_goes_to_the_calculator_as_written(pack, entries, weights, totals):
    shipped = next(c for c in pack["chains"] if c["steps"][0].get("skill") == SKILL)
    assert [s.get("skill") or s.get("formula") for s in shipped["steps"]] == [SKILL, FORMULA]
    assert shipped["approved"] is False and kp.problems(pack, entries) == []
    assert shipped["fingerprint"] == kp.line_fingerprint(entries, "chains", shipped)
    assert kp.example_problems(shipped, entries) == []
    chain = _gates_chain(pack, weights, totals)
    assert kp.schema_problems(_with(pack, chain)) == []
    assert kp._chain_problems(chain, entries) == []
    results = kp.run_chain(chain, entries)
    assert results[0] == {}
    assert results[1]["weights_applied"] == weights
    assert [(t["name"], t["weighted_total"], t["rank"]) for t in results[1]["totals"]] == totals
    assert kp.example_problems(chain, entries) == []


@pytest.mark.parametrize("weights, totals", CASES)
@pytest.mark.parametrize("spoil", ["figure", "name", "length", "key", "type"])
def test_a_written_table_that_is_not_what_the_formulas_give_is_a_problem(pack, entries, weights, totals, spoil):
    chain = _gates_chain(pack, weights, totals)
    rows = chain["example"][0]["value"]
    if spoil == "figure":
        rows[0]["weighted_total"] += 1
    elif spoil == "name":
        rows[1]["name"] = "C"
    elif spoil == "length":
        rows.pop()
    elif spoil == "key":
        rows[0]["score"] = rows[0]["weighted_total"]
    else:
        chain["example"][0]["value"] = {"name": "A"}
    found = kp.example_problems(chain, entries)
    assert len(found) == 1 and "step 1 totals" in found[0]


@pytest.mark.parametrize("weights, totals", CASES)
def test_a_written_table_may_leave_out_keys_the_formulas_also_give(pack, entries, weights, totals):
    chain = _gates_chain(pack, weights, totals)
    for row in chain["example"][0]["value"]:
        del row["rank"]
    assert kp.example_problems(chain, entries) == []


@pytest.mark.parametrize("extra", [{"note": "x"}, {"step": 0}])
def test_an_object_holding_from_is_a_link_or_refused(pack, extra):
    chain = copy.deepcopy(pack["chains"][0])
    link = next(v for v in chain["steps"][1]["inputs"].values() if isinstance(v, dict))
    assert kp.schema_problems(_with(pack, chain)) == []
    link.update(extra)
    assert kp.schema_problems(_with(pack, chain)) != []


@pytest.mark.parametrize("weights, totals", CASES)
@pytest.mark.parametrize("hat, shown", [("procurement", True), ("commercial", False)])
def test_the_approved_gates_chain_is_shown_with_its_tables_under_its_own_hat_alone(
        monkeypatch, tmp_path, pack, entries, weights, totals, hat, shown):
    chain = _gates_chain(pack, weights, totals)
    chain["fingerprint"] = kp.line_fingerprint(entries, "chains", chain)
    chain["approved"] = True
    _use(monkeypatch, tmp_path, [_with(copy.deepcopy(pack), chain)])
    text = context.system_message(None, None, hat)["content"]
    rendered = kp.render_chain(chain)
    assert (rendered in text) is shown
    lines = rendered.splitlines()
    assert lines[1].startswith(f"1. {SKILL}: ")
    assert lines[2] == (f"2. {FORMULA}(bidders = {json.dumps(BIDDERS)}, "
                        f"weights = {json.dumps(weights)})")
    assert lines[3] == f"Example: step 2 totals = {json.dumps(chain['example'][0]['value'])}"


@pytest.mark.parametrize("named", ["formula:no_such_formula", SKILL])
def test_run_chain_refuses_a_formula_step_that_names_no_catalogue_formula(pack, entries, named):
    chain = _gates_chain(pack, *CASES[0])
    chain["steps"][1]["formula"] = named
    with pytest.raises(kp.KernelPackError, match="is not a catalogue formula"):
        kp.run_chain(chain, entries)
    assert "is not a catalogue formula" in kp.example_problems(chain, entries)[0]
