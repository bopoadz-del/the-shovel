"""Sheet 1 (base, commercial, contracts packs): the pack text is the owner's text.

The owner's final sheet is kept beside the tests (tests/fixtures/sheet1_owner_final_35.md).
Every line of it is compared, character for character, with the pack line that
carries it: purpose, each neighbour's difference, each chain step and its example
figures. The owner approved the 35 lines on 11 Dec, with the two formulas they
pointed at off the sheet (monte_carlo_cost_percentiles, validate_design_status).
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

#: Names a sheet line points at that are off the sheet, with the pack that holds
#: them and the sheet lines that point at them: approved with the sheet (owner,
#: 11 Dec), so no sheet line points at an unapproved name.
APPROVED_WITH_THE_SHEET = {
    "formula:monte_carlo_cost_percentiles": (
        "planning", {"risk_cost_to_return", "delay_range_to_damages_exposure", "formula:score_risk"}),
    "formula:validate_design_status": ("qaqc", {"formula:enforce_critical_rules"}),
}

#: Names off the sheet, approved with it (above), whose words a later order
#: changed: with their pack, the sheet lines that point at them and the order.
#: They are off until re-approved, so a sheet line may point at them unapproved.
#: None now: formula:validate_design_status (changed 19 Dec, Job 4c) was
#: approved again on the owner's word, 22 Dec.
OFF_SHEET_CHANGED_SINCE_THE_SHEET = {}

#: Sheet lines whose words a later order changed, with the order: their pack text
#: no longer equals the owner's 11 Dec text. Approved again with the changed
#: words on the owner's word, 22 Dec.
CHANGED_SINCE_THE_SHEET = {
    "formula:enforce_critical_rules": ("19 Dec, Job 4b: the check lost the shipped procedure "
                                       "and reads the caller's procedure text"),
    "formula:calendar_date_step": ("24 Dec, the owner's order: the date step counts forward in "
                                   "working days, and a duration in days is stepped to its end date"),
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


@pytest.mark.parametrize("kind,count", [("formula", 19), ("knowledge", 4), ("skill", 9), ("chain", 3)])
def test_the_owner_sheet_has_this_many_lines_of_each_kind_and_35_in_all(kind, count):
    kinds = [("formula" if o["id"].startswith("formula:") else o["id"].split(":")[0] if ":" in o["id"] else "chain")
             for o in OWNER]
    assert kinds.count(kind) == count
    assert len(OWNER) == 35


@pytest.mark.parametrize("owner", OWNER, ids=[o["id"] for o in OWNER])
def test_the_pack_line_is_the_owners_text_character_for_character(owner):
    name, part, line = PACKS[owner["id"]]
    if owner["id"] in CHANGED_SINCE_THE_SHEET:
        assert line["purpose"] != owner["purpose"]
        return
    assert line["purpose"] == owner["purpose"]
    stored = [(n["id"], n["difference"]) for n in line.get("not_to_be_confused_with", [])]
    assert stored == owner["neighbours"]   # all of them, a neighbour of another kind included
    if part == "chains":
        assert _render_steps(line) == owner["steps"]
        assert _render_gives(line) == owner["gives"]
    else:
        assert not owner["steps"] and owner["gives"] is None


@pytest.mark.parametrize("pack", SHEET_PACKS)
def test_the_stage_50_set_of_each_pack_is_the_sheet_and_nothing_else(pack):
    data = json.loads((ROOT / "catalogue_packs" / f"{pack}.json").read_text(encoding="utf-8"))
    staged = set()
    for part in ("formulas", "knowledge", "skills"):
        staged |= {l["id"] for l in data[part] if l.get("stage") == 50}
    # a chain has no id prefix and no stage
    assert staged == {o["id"] for o in OWNER if ":" in o["id"] and PACKS[o["id"]][0] == pack}
    assert "formula:leed_points_estimate" not in staged


@pytest.mark.parametrize("pack,count", [("base", 11), ("commercial", 7), ("contracts", 14)])
def test_the_stage_50_set_of_each_pack_has_this_many_lines_and_the_three_make_32(pack, count):
    staged = [o for o in OWNER if ":" in o["id"]]
    assert len([o for o in staged if PACKS[o["id"]][0] == pack]) == count
    assert len(staged) == 32


@pytest.mark.parametrize("owner", OWNER, ids=[o["id"] for o in OWNER])
def test_every_sheet_line_is_approved(owner):
    assert PACKS[owner["id"]][2].get("approved") is True


@pytest.mark.parametrize("dropped", ["package_cost_per_area", "monthly_values_to_delay_damages"])
def test_a_line_dropped_off_the_sheet_is_not_on_it_and_is_on_by_the_owners_word(dropped):
    # Dropped from sheet 1 by the owner; switched on by him on 27 Dec ("these too"). It is
    # still no line of sheet 1's own text and carries no stage.
    assert dropped not in {o["id"] for o in OWNER}
    line = PACKS[dropped][2]
    assert line["approved"] is True
    assert "stage" not in line


def test_the_line_moved_off_the_sheet_is_not_on_it_and_is_on_by_the_owners_word():
    # leed_points_estimate moved to the design sheet (owner, 11 Dec) and is on
    # with every formula (owner, 26 Dec): its words were run and hold.
    assert "formula:leed_points_estimate" not in {o["id"] for o in OWNER}
    line = PACKS["formula:leed_points_estimate"][2]
    assert line["approved"] is True
    assert "stage" not in line


def _names_a_line_points_at(line):
    names = {n["id"] for n in line.get("not_to_be_confused_with", [])}
    # a chain's steps name formulas; a skill's steps are sentences and name none
    names |= {s["formula"] for s in line.get("steps", []) if isinstance(s, dict)}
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


@pytest.mark.parametrize("owner", OWNER, ids=[o["id"] for o in OWNER])
def test_no_sheet_line_points_at_an_unapproved_name_off_the_sheet(owner):
    found = {n for n, (_, who) in _unapproved_names_off_the_sheet().items() if owner["id"] in who}
    # only a name a later order changed and switched off (OFF_SHEET_CHANGED_SINCE_THE_SHEET)
    allowed = {n for n, (_, who, _) in OFF_SHEET_CHANGED_SINCE_THE_SHEET.items() if owner["id"] in who}
    assert found == allowed


@pytest.mark.parametrize("view", ["names", "pack_and_pointers"])
def test_the_unapproved_names_off_the_sheet_are_exactly_the_ones_changed_since(view):
    found = _unapproved_names_off_the_sheet()
    if view == "names":
        assert set(found) == set(OFF_SHEET_CHANGED_SINCE_THE_SHEET)
        return
    for name, (pack, who, _) in OFF_SHEET_CHANGED_SINCE_THE_SHEET.items():
        assert found[name] == (pack, who), name


@pytest.mark.parametrize("name", sorted(APPROVED_WITH_THE_SHEET))
def test_a_name_off_the_sheet_that_sheet_lines_point_at_is_approved_in_its_own_pack(name):
    pack, who = APPROVED_WITH_THE_SHEET[name]
    holder, _, line = {**PACKS, **ELSEWHERE}[name]
    # approved with the sheet, unless a later order changed it and it is off
    assert holder == pack and line["approved"] is (name not in OFF_SHEET_CHANGED_SINCE_THE_SHEET)
    if name in OFF_SHEET_CHANGED_SINCE_THE_SHEET:
        assert OFF_SHEET_CHANGED_SINCE_THE_SHEET[name][:2] == (pack, who)
    pointing = {o["id"] for o in OWNER
                if name in _names_a_line_points_at(PACKS[o["id"]][2]) | {n[0] for n in o["neighbours"]}}
    assert pointing == who
