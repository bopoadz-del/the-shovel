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


# Named, so that a part deleted from a pack fails rather than drops its cases.
KERNELS = ["commercial", "planning", "quantities"]
#: Craft entries the owner switched on: sheet 2's two with nothing in the way
#: (owner, 12 Dec). Every other craft entry stays off.
# A worked case is named by its subject, the calculator it shows, so the list
# of contents a turn carries says what it holds.
APPROVED_CRAFT = {f"planning.craft.worked_case_{formula}_{n}"
                  for formula in ("monte_carlo_cost_percentiles", "monte_carlo_percentiles") for n in (1, 2)}
# The two of crew_days_from_rate_row are off with that calculator's own line,
# whose code was repaired on 26 Dec; they come back on the owner's word.
# The worked cases of the two rate formulas, on with them (the owner's word, 22 Dec).
APPROVED_CRAFT |= {f"planning.craft.{case}" for case in (
    "two_sources_one_unit_different_rates", "stated_manhours_taken_as_given",
    "crew_missing_rate_not_worked", "method_document_gives_no_rate",
    "scenario_rate_kept_beside_not_chosen", "units_differ_spread_not_worked",
    "finished_item_is_sum_of_its_stages")}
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
    rest = hat["playbook"]["rules"]
    for rule in pack["rules"]:
        words = rule if rule in rest else re.sub(r"^(the hat|it) ", "", rule)
        assert words in rest, rule
        rest = rest.replace(words, "", 1)
    # nothing of the hat's rules is left out: only joining words remain
    assert set(re.findall(r"\w+", rest)) <= {"the", "hat", "it", "and"}, rest


@pytest.mark.parametrize("name", KERNELS)
def test_every_hand_off_of_the_hat_is_a_link(name):
    pack, hat = _both(name)
    links = [(x["to"], x["when"], x["carry"]) for x in pack["links"]]
    for off in hat["handoffs"]:
        assert (f"kernel:{off['to']}", off["when"], ", ".join(off["carry"])) in links


@pytest.mark.parametrize("name", KERNELS)
def test_a_listed_formula_homed_elsewhere_is_a_link_to_its_home(name):
    pack, hat = _both(name)
    homes = {}
    for path in (ROOT / "catalogue_packs").glob("*.json"):
        other = _load(f"catalogue_packs/{path.name}")
        for line in other.get("formulas", []) if path.stem != "schema" else []:
            homes[line["id"]] = other["kernel"]
    away = {}
    for formula in hat["playbook"]["formulas"]:
        home = homes[f"formula:{formula['id']}"]
        if home != pack["kernel"]:
            away.setdefault(home, []).append(formula)
    stated = [(x["to"], x["when"], x["carry"]) for x in pack["links"]
              if x["carry"].startswith("formula:")]
    assert sorted(stated) == sorted(
        (home, "the work needs: " + "; ".join(f["description"] for f in listed),
         ", ".join(f"formula:{f['id']}" for f in listed))
        for home, listed in away.items())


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
    assert entry["approved"] is (entry["id"] in APPROVED_CRAFT)


@pytest.mark.parametrize("part", ["guidance", "sources"])
def test_a_pack_that_carries_a_hat_part_is_held_here(part):
    carrying = [path.stem for path in sorted((ROOT / "catalogue_packs").glob("*.json"))
                if part in _load(f"catalogue_packs/{path.name}")
                and path.stem != "schema"]
    assert carrying == KERNELS


@pytest.mark.parametrize("formula", ["crew_days_from_rate_row", "monte_carlo_percentiles",
                                     "monte_carlo_cost_percentiles"])
def test_every_hand_value_of_a_planning_formula_is_a_craft_case(formula):
    texts = [entry["text"] for name, entry in CRAFT if name == "planning"]
    for case in _load(f"tests/hand_values/{formula}.json"):
        opening = f"formula:{formula}: given {json.dumps(case['inputs'])} "
        assert any(opening in text for text in texts), opening


# The working homes of the knowledge files added to the quantities pack.
QUANTITIES_HOMES = [f"asphalt.{name}" for name in (
    "bitumen_budget", "bitumen_content", "compaction_trial_30m", "haul_ton_km",
    "marshall_stiffness", "material_overconsumption", "material_stock",
    "paving_hours", "plant_layout", "rolling_rules", "theoretical_bitumen")] + [
    f"earthworks.{name}" for name in (
        "compacted_material", "compaction_water", "fill_layers",
        "material_properties_table")]


@pytest.mark.parametrize("name", QUANTITIES_HOMES)
def test_a_quantities_knowledge_file_has_its_home_line(name):
    lines = _load("catalogue_packs/quantities.json")["knowledge"]
    assert [line["id"] for line in lines].count(f"knowledge:{name}") == 1
