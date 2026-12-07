"""The kernel-level parts of a pack say what their sources say.

``guidance``, ``rules``, ``links`` and ``sources`` are carried from the hat
file; a ``craft`` worked case is what the registered calculator gives.
"""
import json
import re
from pathlib import Path

import pytest

from app.lib.construction_formulas import run_calculation

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def _pairs():
    for path in sorted((ROOT / "catalogue_packs").glob("*.json")):
        name = path.stem
        if name != "schema" and "guidance" in _load(f"catalogue_packs/{name}.json"):
            yield name


KERNELS = list(_pairs())
CRAFT = [(name, entry) for name in KERNELS
         for entry in _load(f"catalogue_packs/{name}.json").get("craft", [])
         if entry["kind"] == "example"]


def _both(name):
    return (_load(f"catalogue_packs/{name}.json"),
            _load(f"app/agents/manifests/fork.hat.{name}.json"))


@pytest.mark.parametrize("name", KERNELS)
def test_guidance_and_rules_are_the_hat_files_words(name):
    pack, hat = _both(name)
    for sentence in re.split(r"(?<=\.) ", pack["guidance"]):
        assert sentence in hat["system_prompt_guidance"]
    assert "; ".join(pack["rules"]) == hat["playbook"]["rules"]


@pytest.mark.parametrize("name", KERNELS)
def test_every_hand_off_of_the_hat_is_a_link(name):
    pack, hat = _both(name)
    links = [(x["to"], x["when"], x["carry"]) for x in pack["links"]]
    for off in hat["handoffs"]:
        assert (f"kernel:{off['to']}", off["when"], ", ".join(off["carry"])) in links


@pytest.mark.parametrize("name", KERNELS)
def test_sources_are_the_hat_files_sources(name):
    pack, hat = _both(name)
    assert pack["sources"]["context"] == [
        f"{c['kind']} (weight {c['weight']}, filters {json.dumps(c['filters'])}, "
        f"at most {c['max_items']} items)" for c in hat["context_sources"]]
    assert json.loads(pack["sources"]["verification"]) == hat["verification"]
    assert json.loads(pack["sources"]["failure_policy"]) == hat["failure_policy"]


@pytest.mark.parametrize("name,entry", CRAFT, ids=[e["id"] for _, e in CRAFT])
def test_a_craft_worked_case_is_what_the_calculator_gives(name, entry):
    found = re.fullmatch(
        r"Worked case for formula:(\w+): given (\{.*\}) the calculator gives (\{.*\})\.",
        entry["text"])
    assert found, entry["text"]
    formula, given, stated = found[1], json.loads(found[2]), json.loads(found[3])
    answer = run_calculation(formula, given)
    answer = answer.get("result", answer)
    assert {key: answer[key] for key in stated} == stated
    assert entry["approved"] is False
