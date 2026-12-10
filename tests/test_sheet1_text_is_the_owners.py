"""Sheet 1 (base, commercial, contracts packs): the pack text is the owner's text.

The owner's final sheet is kept beside the tests (tests/fixtures/sheet1_owner_final_35.md).
Every line of it is compared, character for character, with the pack line that
carries it: purpose, each neighbour's difference, each chain step and its example
figures. Data only: no pack line here is approved by this test or by the change that
adds it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "sheet1_owner_final_35.md"
SHEET_PACKS = ("base", "commercial", "contracts")
PARTS = ("formulas", "knowledge", "skills", "chains")

#: The owner's text names a formula and a skill as neighbours of each other
#: (score_risk <-> contracts.c6). The pack check (app/agents/driver/kernel_packs.py)
#: accepts a neighbour of the line's own kind only, so these two cannot be stored
#: until that check is changed by the lane that owns it. Listed so the gap is a
#: stated one, and so the test fails when it is closed without this list being emptied.
CROSS_KIND_NEIGHBOURS_NOT_STORED = {
    ("formula:score_risk", "skill:contracts.c6"),
    ("skill:contracts.c6", "formula:score_risk"),
}

#: Names a sheet line points at that are neither approved nor on the sheet, with the
#: pack that holds them and the sheet lines that wait on them.
WAITING_ON_AN_UNAPPROVED_NAME = {
    "formula:monte_carlo_cost_percentiles": (
        "planning", {"risk_cost_to_return", "delay_range_to_damages_exposure", "formula:score_risk"}),
    "formula:validate_design_status": ("qaqc", {"formula:enforce_critical_rules"}),
}


def _owner_items():
    text = FIXTURE.read_text(encoding="utf-8")
    items, cur = [], None
    for block in re.findall(r"```\n(.*?)```", text, re.S):
        for line in block.split("\n"):
            if not line.strip():
                continue
            if line.startswith("- "):
                ident, _, purpose = line[2:].partition(": ")
                cur = {"id": ident, "purpose": purpose, "neighbours": [], "steps": [], "gives": None}
                items.append(cur)
            elif line.startswith("  not to be confused with "):
                ident, _, diff = line[len("  not to be confused with "):].partition(": ")
                cur["neighbours"].append((ident, diff))
            elif re.match(r"  step \d+: ", line):
                cur["steps"].append(line.strip())
            elif line.startswith("  gives: "):
                cur["gives"] = line[len("  gives: "):]
            else:
                raise AssertionError(f"unread line in the owner's sheet: {line!r}")
    return items


def _packs(names):
    out = {}
    for name in names:
        data = json.loads((ROOT / "catalogue_packs" / f"{name}.json").read_text(encoding="utf-8"))
        for part in PARTS:
            for line in data[part]:
                out[line["id"]] = (name, part, line)
    return out


def _render_steps(chain):
    rows = []
    for n, step in enumerate(chain["steps"]):
        args = []
        for key, value in step["inputs"].items():
            if isinstance(value, dict):
                ref = value["from"]
                value = f"step {ref['step']}'s {ref['output']}"
            args.append(f"{key}={value}")
        rows.append(f"step {n}: {step['formula']}({', '.join(args)})")
    return rows


def _render_gives(chain):
    return "; ".join(f"step {e['step']} {e['output']} = {e['value']}" for e in chain["example"])


OWNER = _owner_items()
PACKS = _packs(SHEET_PACKS)
ELSEWHERE = _packs(("planning", "qaqc"))      # where the names a sheet line points at, off the sheet, are held


def test_the_owner_sheet_has_35_lines_19_4_9_3():
    kinds = [("formula" if o["id"].startswith("formula:") else o["id"].split(":")[0] if ":" in o["id"] else "chain")
             for o in OWNER]
    assert len(OWNER) == 35
    assert [kinds.count(k) for k in ("formula", "knowledge", "skill", "chain")] == [19, 4, 9, 3]


@pytest.mark.parametrize("owner", OWNER, ids=[o["id"] for o in OWNER])
def test_the_pack_line_is_the_owners_text_character_for_character(owner):
    name, part, line = PACKS[owner["id"]]
    assert line["purpose"] == owner["purpose"]
    stored = [(n["id"], n["difference"]) for n in line.get("not_to_be_confused_with", [])]
    wanted = [n for n in owner["neighbours"] if (owner["id"], n[0]) not in CROSS_KIND_NEIGHBOURS_NOT_STORED]
    assert stored == wanted
    if part == "chains":
        assert _render_steps(line) == owner["steps"]
        assert _render_gives(line) == owner["gives"]
    else:
        assert not owner["steps"] and owner["gives"] is None


def test_the_cross_kind_neighbours_stay_listed_until_the_pack_check_takes_them():
    owner_pairs = {(o["id"], n[0]) for o in OWNER for n in o["neighbours"]}
    assert CROSS_KIND_NEIGHBOURS_NOT_STORED <= owner_pairs
    for ident, other in CROSS_KIND_NEIGHBOURS_NOT_STORED:
        assert other not in [n["id"] for n in PACKS[ident][2]["not_to_be_confused_with"]]


@pytest.mark.parametrize("pack", SHEET_PACKS)
def test_the_stage_50_set_of_each_pack_is_the_sheet_and_nothing_else(pack):
    data = json.loads((ROOT / "catalogue_packs" / f"{pack}.json").read_text(encoding="utf-8"))
    staged = set()
    for part in ("formulas", "knowledge", "skills"):
        staged |= {l["id"] for l in data[part] if l.get("stage") == 50}
    # a chain has no id prefix and no stage
    assert staged == {o["id"] for o in OWNER if ":" in o["id"] and PACKS[o["id"]][0] == pack}
    assert "formula:leed_points_estimate" not in staged


def test_the_stage_50_set_of_the_three_packs_is_32_lines():
    assert len([o for o in OWNER if ":" in o["id"]]) == 32


@pytest.mark.parametrize("owner", OWNER, ids=[o["id"] for o in OWNER])
def test_no_sheet_line_is_approved(owner):
    assert not PACKS[owner["id"]][2].get("approved")


@pytest.mark.parametrize("dropped", ["package_cost_per_area", "monthly_values_to_delay_damages",
                                     "formula:leed_points_estimate"])
def test_a_line_dropped_or_moved_off_the_sheet_is_not_on_it_and_stays_unapproved(dropped):
    assert dropped not in {o["id"] for o in OWNER}
    line = PACKS[dropped][2]
    assert line["approved"] is False
    assert "stage" not in line


def _names_a_line_points_at(line):
    names = {n["id"] for n in line.get("not_to_be_confused_with", [])}
    names |= {s["formula"] for s in line.get("steps", [])}
    return names


def _unapproved_names_off_the_sheet():
    on_sheet = {o["id"] for o in OWNER}
    found = {}
    for o in OWNER:
        _, _, line = PACKS[o["id"]]
        # the owner's text, not only what is stored: the cross-kind neighbours count too
        names = _names_a_line_points_at(line) | {n[0] for n in o["neighbours"]}
        for name in names:
            if name in on_sheet:
                continue
            pack, _, target = {**PACKS, **ELSEWHERE}[name]
            if not target.get("approved"):
                found.setdefault(name, (pack, set()))[1].add(o["id"])
    return found


def test_no_unapproved_name_off_the_sheet_is_pointed_at_without_being_listed():
    assert set(_unapproved_names_off_the_sheet()) == set(WAITING_ON_AN_UNAPPROVED_NAME)


@pytest.mark.parametrize("name", sorted(WAITING_ON_AN_UNAPPROVED_NAME))
def test_a_sheet_line_that_points_at_an_unapproved_name_off_the_sheet_is_listed_with_where_that_name_waits(name):
    assert _unapproved_names_off_the_sheet()[name] == WAITING_ON_AN_UNAPPROVED_NAME[name]
