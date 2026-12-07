"""The commercial pack's links and neighbour parts say what their sources say.

Each is restated from a file the repository already holds: the hat file, a
catalogue file's hints, a chain of the pack, or the calculator itself.
"""
import json
from pathlib import Path

import pytest

from app.lib.construction_formulas import run_calculation

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


PACK = _load("catalogue_packs/commercial.json")
LINES = {line["id"]: line for part in ("formulas", "knowledge", "skills")
         for line in PACK[part]}
FLOW = "knowledge:procurement.interim_payment_flow"
NOTE = "knowledge:evm_thresholds_and_traffic_lights"


def _hints(item):
    kind, name = item.split(":")
    folder = {"formula": "formulas", "knowledge": "knowledge"}[kind]
    return _load(f"catalogue/{folder}/{name}.json")["hints"]


def test_the_formulas_the_hat_lists_from_quantities_are_a_link():
    hat = _load("app/agents/manifests/fork.hat.commercial.json")
    away = {line["id"] for line in _load("catalogue_packs/quantities.json")["formulas"]}
    listed = [f for f in hat["playbook"]["formulas"] if f"formula:{f['id']}" in away]
    assert len(listed) == 3
    assert [x for x in PACK["links"] if x["to"] == "kernel:quantities"] == [{
        "to": "kernel:quantities",
        "when": "the work needs: " + "; ".join(f["description"] for f in listed),
        "carry": ", ".join(f"formula:{f['id']}" for f in listed)}]


@pytest.mark.parametrize("formula", [
    "formula:calculate_payment", "formula:interim_payment_to_date",
    "formula:calculate_interim_payment"])
def test_the_payment_flow_feeds_what_the_catalogue_links(formula):
    assert formula in [x["id"] for x in LINES[FLOW]["feeds"]]
    forward = [x["id"] for x in _hints(FLOW)["links"] if x["role"] == "feeds"]
    back = [x["id"] for x in _hints(formula).get("links", []) if x["role"] == "fed_by"]
    assert formula in forward or FLOW in back


def test_the_return_is_fed_as_the_packs_own_chain_feeds_it():
    chain = next(c for c in PACK["chains"] if c["id"] == "risk_cost_to_return")
    source, target = chain["steps"]
    assert target["inputs"]["cost"] == {"from": {"step": 0, "output": "p80"}}
    assert target["formula"] == "formula:roi_calculator"
    assert [x["id"] for x in LINES[target["formula"]]["fed_by"]] == [source["formula"]]


@pytest.mark.parametrize("earned,cost,cpi,spi", [(85, 100, 0.85, 0.85),
                                                 (105, 150, 0.7, 1.05)])
def test_the_note_is_fed_the_two_indices_the_calculator_gives(earned, cost, cpi, spi):
    assert [x["id"] for x in LINES[NOTE]["fed_by"]] == ["formula:calculate_evm"]
    answer = run_calculation("calculate_evm", {"pv": 100, "ev": earned, "ac": cost})
    answer = answer.get("result", answer)
    assert (answer["CPI"], answer["SPI"]) == (cpi, spi)


@pytest.mark.parametrize("line,other", [("skill:commercial.q1", "skill:commercial.q4"),
                                        ("skill:commercial.q4", "skill:commercial.q1")])
def test_the_two_waiting_skills_name_each_other(line, other):
    assert [x["id"] for x in LINES[line]["not_to_be_confused_with"]] == [other]
    assert LINES[line]["approved"] is False
