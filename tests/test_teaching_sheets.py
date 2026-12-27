"""Teaching sheets by subject (AGREED_LIST K9): a switched-on pack line past
the every-turn stage reaches the model on its kernel's sheet, whole when the
sheet's point of view is picked and whole from catalogue_lookup; the base
kernel and lines up to the every-turn stage stay on every turn. Lines are
picked from the shipped packs by their stage and kernel only."""
from __future__ import annotations

import importlib.util
import json
import os

import pytest

from app.agents.driver import catalogue, context, kernel_packs, sheets

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROOT, "scripts", f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rt = _script("reach_table")
budget = _script("sheet_budget")


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")


def _layout_file(tmp_path, doc):
    f = tmp_path / "teaching_sheets.json"
    f.write_text(json.dumps(doc))
    return str(f)


def _later_lines(layout, on_sheet=True):
    """(kernel id, line) of every pack line past the every-turn stage, on a
    sheet or (``on_sheet=False``) on none."""
    out = []
    for kid, pack in kernel_packs.load().items():
        for part in kernel_packs.LINE_PARTS:
            for line in pack.get(part) or []:
                stage = line.get("stage")
                if stage is not None and stage > layout["every_turn_up_to_stage"] \
                        and stage <= 50 and (sheets.sheet_of(kid, layout) is not None) == on_sheet:
                    out.append((kid, line))
    return out


def _carried(kid, line):
    """Whether a turn's message carries this pack line's words, or only lists
    it in the table of contents to be opened (``kernel_packs.in_the_message``)."""
    if not _PART_OF:   # which part a line sits in does not change with the stage: read once
        for k, pack in kernel_packs.load().items():
            for p in kernel_packs.LINE_PARTS:
                for x in pack.get(p) or []:
                    _PART_OF[(k, x["id"])] = p
    return kernel_packs.in_the_message(kid, _PART_OF[(kid, line["id"])], line)


_PART_OF: dict = {}


# -- the layout -------------------------------------------------------------------

_SHIPPED_SHEETS = [s["id"] for s in sheets.load()["sheets"]]


@pytest.mark.parametrize("sheet_id", _SHIPPED_SHEETS)
def test_each_shipped_sheet_holds_real_kernels_found_on_no_other_sheet(sheet_id):
    layout = sheets.load()
    sheet = sheets.by_id(sheet_id, layout)
    others = [k for s in layout["sheets"] if s["id"] != sheet_id for k in s["kernels"]]
    packs = kernel_packs.load()
    assert sheet["kernels"] and all(k in packs and k not in others for k in sheet["kernels"])
    assert all(sheets.sheet_of(k, layout)["id"] == sheet_id for k in sheet["kernels"])
    assert layout["budget_chars"] is None


@pytest.mark.parametrize("doc,fault", [
    ({"schema": "x"}, "schema"),
    ({"schema": sheets.SCHEMA_NAME, "every_turn_up_to_stage": 10, "budget_chars": None,
      "sheets": [{"id": "sheet:a", "title": "A", "kernels": ["kernel:x"]},
                 {"id": "sheet:b", "title": "B", "kernels": ["kernel:x"]}]}, "already on sheet:a"),
    ({"schema": sheets.SCHEMA_NAME, "every_turn_up_to_stage": 10, "budget_chars": 0, "sheets": []}, "budget_chars"),
    ({"schema": sheets.SCHEMA_NAME, "every_turn_up_to_stage": 10, "budget_chars": None,
      "sheets": [{"id": "a", "title": "A", "kernels": ["kernel:x"]}]}, "must start with"),
])
def test_a_broken_layout_is_refused_by_name(tmp_path, doc, fault):
    with pytest.raises(sheets.SheetError) as exc:
        sheets.load(_layout_file(tmp_path, doc))
    assert fault in str(exc.value)


_TOY = {"every_turn_up_to_stage": 10,
        "sheets": [{"id": "sheet:a", "title": "A", "kernels": ["kernel:on"]}]}


@pytest.mark.parametrize("kernel,line,every", [
    ("kernel:on", {}, True),               # stage 1 lines carry no stage
    ("kernel:on", {"stage": 10}, True),    # up to the every-turn stage
    ("kernel:on", {"stage": 50}, False),   # past it, on a sheet
    ("kernel:off", {"stage": 50}, True),   # past it, on no sheet
])
def test_every_turn_by_stage_and_sheet(kernel, line, every):
    assert sheets.every_turn(kernel, line, _TOY) is every


@pytest.mark.parametrize("discipline,sheet_id", [("on", "sheet:a"), (None, None), ("off", None)])
def test_a_point_of_view_finds_its_kernels_sheet(discipline, sheet_id):
    found = sheets.sheet_for_point_of_view(discipline, _TOY)
    assert (found or {}).get("id") == sheet_id


# -- as shipped: sheets 1 (owner, 11 Dec) and 2 (owner, 12 Dec) are on --------------

#: How many switched-on items each shipped sheet holds: sheet 1's commercial and
#: contracts formula, knowledge and skill lines on money and contract, and the two
#: formulas they wait on, on the sheets of their own kernels; sheet 2's 19 ready
#: formula, knowledge and skill lines on time and supply, with crane_planning
#: under the 12 Dec policy; sheet 3's 33 formula, knowledge and skill lines on
#: measurement. The base lines, the chains and the craft (no stage) teach every turn.
#: 15 Dec: every line whose own check passed is on (tests/test_kernel_packs.py, APPROVED_LINES).
# Switched-on lines past the every-turn stage, per sheet, as shipped. The
# construction kit gates the container's workflow/tool teaching lines, so a
# profile without the kit holds fewer of them; both counts are pinned.
# (19 Dec, Job 4b: money_and_contract lost formula:enforce_critical_rules, off
# after its words changed; 45 -> 44 with the kit, 31 -> 30 without.)
# (19 Dec, Job 4c: site_quality_and_safety lost formula:check_review_timeline and
# formula:validate_design_status, off after their words changed when the shipped
# design-review procedure went; 69 -> 67 with the kit, 63 -> 61 without.)
# (20 Dec, switch-on after the seat run: the lines the owner had held off or that waited
# on a door came on. time_and_supply 64 -> 67 with the kit, 56 -> 58 without;
# measurement 35 -> 36 both ways; site_quality_and_safety 67 -> 68 with the kit.)
# (22 Dec, the owner's word: 17 lines on. money_and_contract 44 -> 47 with the kit,
# 30 -> 33 without; time_and_supply 67 -> 71 and 58 -> 62; site_quality_and_safety
# 68 -> 70 and 61 -> 62.)
# (27 Dec, eight container actions offered after each ran through route() and answered,
# each with its approved line; with the kit only, as they are kit workflows:
# money_and_contract 49 -> 52 (benchmark_lookup, estimate_costs, process_contract);
# time_and_supply 71 -> 73 (progress_tracker, procurement_analysis);
# site_quality_and_safety 73 -> 76 (safety_briefing, spec_analyze, process_specification_full).)
_SHIPPED_ON_SHEET_KIT = {"sheet:money_and_contract": 52,
                         "sheet:time_and_supply": 73,
                         "sheet:measurement": 36, "sheet:design": 87, "sheet:site_quality_and_safety": 76}
_SHIPPED_ON_SHEET_NO_KIT = {"sheet:money_and_contract": 34,
                            "sheet:time_and_supply": 62,
                            "sheet:measurement": 36, "sheet:design": 86, "sheet:site_quality_and_safety": 64}


def _held_lines(sheet, packs, basis, layout):
    """(kernel id, part, line) of every switched-on line the sheet holds."""
    out = []
    for kid in sheet["kernels"]:
        let = set(kernel_packs.approved_lines(packs[kid], basis))
        for part in kernel_packs.LINE_PARTS:
            for line in packs[kid].get(part) or []:
                if f"{part}/{line['id']}" in let and not sheets.every_turn(kid, line, layout):
                    out.append((kid, part, line))
    return out


def _held(sheet, packs, basis, layout):
    return [line["id"] for _kid, _part, line in _held_lines(sheet, packs, basis, layout)]


@pytest.mark.parametrize("sheet_id", _SHIPPED_SHEETS)
def test_as_shipped_a_sheet_holds_its_switched_on_lines_and_no_turn_carries_them_whole_without_it(sheet_id):
    layout = sheets.load()
    sheet = sheets.by_id(sheet_id, layout)
    packs = kernel_packs.load()
    basis = kernel_packs._entries()
    held = _held(sheet, packs, basis, layout)
    pinned = (_SHIPPED_ON_SHEET_KIT if "workflow:value_engineering" in basis
              else _SHIPPED_ON_SHEET_NO_KIT)
    assert len(held) == pinned[sheet_id]
    block = kernel_packs.sheet_block(sheet, packs, basis)
    every = kernel_packs.teaching_block(packs, basis)
    opened = "\n".join(kernel_packs.sheet_teaching(sheet, packs, basis)).splitlines()
    carried = 0
    for kid, part, line in _held_lines(sheet, packs, basis, layout):
        start = f"- {line['id']}: "
        if kernel_packs.in_the_message(kid, part, line):
            # carried with the sheet's point of view, and by no turn without it
            own_row = next(r for r in block.splitlines() if r.startswith(start))
            assert own_row not in every.splitlines()
            carried += 1
        else:
            # listed in the table (below), in no turn's message, whole when the sheet is opened
            assert not any(r.startswith(start) for r in block.splitlines() + every.splitlines()), line["id"]
            assert any(r.startswith(start) for r in opened), line["id"]
    assert block != "" or not carried
    # The table of contents names each held line once, under this sheet.
    table = catalogue.master_table()
    rows = _table_ids(table)
    section = _table_ids("\n".join(_table_section(table, sheet)))
    assert all(rows.count(line_id) == 1 and line_id in section for line_id in held)


# -- as if stage 50 were on --------------------------------------------------------

@pytest.fixture
def stage50():
    with rt.as_if_stage(50):
        yield sheets.load()


def test_a_sheet_line_waits_on_its_sheet_and_comes_whole_with_its_point_of_view(stage50):
    later = _later_lines(stage50)
    assert later, "no shipped line past the every-turn stage on a sheet"
    plain = context.system_message(None, None, None)["content"]
    every_turn = kernel_packs.teaching_block()
    table = _table_ids(catalogue.master_table())
    worn_as: dict = {}   # one message per point of view, built once
    for kid, line in later:
        text = kernel_packs.line_text(line)
        # (The same item may also reach every turn as a catalogue file's
        # hints; the packs' every-turn teaching must not carry it.)
        assert text not in every_turn, line["id"]
        sheet = sheets.sheet_of(kid, stage50)
        for discipline in (k.split(":", 1)[1] for k in sheet["kernels"]):
            if discipline not in worn_as:
                worn_as[discipline] = context.system_message(None, None, discipline)["content"]
            worn = worn_as[discipline]
            # a line the message carries comes whole with its point of view; one that
            # opens on lookup is in no message and is listed in the table by its id
            assert (text in worn) is _carried(kid, line), (line["id"], discipline)
        assert _carried(kid, line) or line["id"] in table, line["id"]
    # Every turn's table of contents heads each sheet that holds switched-on items.
    for sheet in stage50["sheets"]:
        if kernel_packs.sheet_teaching(sheet):
            assert f"\nSheet {sheet['id']}: {sheet['title']}\n" in plain


def test_a_line_of_a_kernel_on_no_sheet_stays_on_every_turn(stage50):
    plain = context.system_message(None, None, None)["content"]
    table = _table_ids(catalogue.master_table())
    for kid, line in _later_lines(stage50, on_sheet=False):
        # carried on every turn, or (a line that opens on lookup) listed on every turn
        assert (kernel_packs.line_text(line) in plain) is _carried(kid, line), line["id"]
        assert _carried(kid, line) or line["id"] in table, line["id"]


def test_a_point_of_view_carries_only_its_own_sheet(stage50):
    later = _later_lines(stage50)
    for discipline in ("planning", "design"):
        own = sheets.sheet_for_point_of_view(discipline, stage50)
        own_text = "\n".join(kernel_packs.sheet_teaching(own))
        worn = context.system_message(None, None, discipline)["content"]
        plain = context.system_message(None, None, None)["content"]
        for kid, line in later:
            text = kernel_packs.line_text(line)
            # An item on two kernels' packs, or also a catalogue file's
            # switched-on hints, may reach by that other road.
            if sheets.sheet_of(kid, stage50)["id"] != own["id"] and text not in own_text and text not in plain:
                assert text not in worn, (discipline, line["id"])


@pytest.mark.parametrize("limit", [6000, 20000])
def test_a_sheet_lookup_comes_in_whole_parts_and_none_is_cut(stage50, limit):
    for sheet in stage50["sheets"]:
        want = kernel_packs.sheet_teaching(sheet)
        if not want:
            continue
        got, result = [], catalogue.lookup([sheet["id"]], limit=limit)
        while True:
            assert len(json.dumps(result, default=str)) <= limit or len(result["entries"][0]["teaching"]) == 1
            entry = result["entries"][0]
            assert entry["parts_total"] == len(want)
            assert entry["parts_from"] == len(got) + 1
            got += entry["teaching"]
            if not result.get("next"):
                break
            assert result["next"]["from_part"] == len(got) + 1
            result = catalogue.lookup(result["next"]["ids"], limit=limit, from_part=result["next"]["from_part"])
        assert got == want


@pytest.mark.parametrize("limit", [6000, 20000])
def test_a_kernel_lookup_still_returns_every_line_of_the_kernel(stage50, limit):
    packs = kernel_packs.load()
    for kid in packs:
        want = kernel_packs.kernel_teaching(packs[kid])
        if not want:
            continue
        got, result = [], catalogue.lookup([kid], limit=limit)
        got += result["entries"][0].get("teaching") or []
        while result.get("next"):
            result = catalogue.lookup(result["next"]["ids"], limit=limit, from_part=result["next"]["from_part"])
            got += result["entries"][0]["teaching"]
        assert got == want, kid


def _table_section(table, sheet):
    """The rows the table of contents carries under ``sheet``'s heading."""
    lines = table.splitlines()
    start = lines.index(next(line for line in lines if line.startswith(f"Sheet {sheet['id']}: ")))
    out = []
    for line in lines[start + 1:]:
        if line.startswith("Sheet ") or line == "kernels":
            break
        out.append(line)
    return out


def _table_ids(text):
    """The id of every item row (an index row, a chain or a note) in ``text``."""
    return [row.strip().split(" | ")[0].split(": ")[0] for row in text.splitlines() if row.startswith("    ")]


def _sheet_items(sheet, packs, entries):
    """Every switched-on item the sheet's kernels hold: the catalogue ids
    their approved lines name, their approved chains and craft notes."""
    held = kernel_packs._held(packs, entries)
    listed = {e["id"] for e in catalogue.entries()}
    wanted = []
    for kid in sheet["kernels"]:
        let = set(kernel_packs.approved_lines(packs[kid], entries)) - {f"chains/{c}" for c in held.get(kid) or ()}
        wanted += [line["id"] for part, line in kernel_packs._lines(packs[kid])
                   if f"{part}/{line['id']}" in let and (part == "chains" or line["id"] in listed)]
        wanted += [e["id"] for e in packs[kid].get("craft") or [] if e.get("approved") is True]
    return wanted


@pytest.mark.parametrize("sheet_id", [s["id"] for s in sheets.load()["sheets"]])
def test_the_table_lists_each_item_of_a_sheet_once_and_under_the_sheet_only_its_own(sheet_id):
    """Every switched-on item a sheet's kernels hold is in the one table of
    contents exactly once; under the sheet's heading there is nothing the
    sheet's kernels do not hold. An item two packs name sits under the
    first of them in the table's order, so it may stand above this sheet."""
    layout, packs, entries = sheets.load(), kernel_packs.load(), kernel_packs._entries()
    sheet = sheets.by_id(sheet_id, layout)
    table = catalogue.master_table()
    rows = _table_ids(table)
    wanted = _sheet_items(sheet, packs, entries)
    assert [i for i in wanted if rows.count(i) != 1] == []
    section = _table_ids("\n".join(_table_section(table, sheet))) if f"Sheet {sheet_id}: " in table else []
    assert set(section) <= set(wanted) and len(section) == len(set(section))
    assert bool(section) == bool(wanted)


def test_a_sheet_item_switched_off_leaves_the_table_and_one_switched_on_enters(stage50, monkeypatch):
    """Two inputs, one rule: the table follows the switch, with no list kept in code."""
    layout, packs, entries = stage50, kernel_packs.load(), kernel_packs._entries()
    switched_on = [(k, ln) for k, ln in _later_lines(layout)
                   if f"knowledge/{ln['id']}" in kernel_packs.approved_lines(packs[k], entries)
                   or f"formulas/{ln['id']}" in kernel_packs.approved_lines(packs[k], entries)]
    assert len(switched_on) >= 2, "fewer than two switched-on sheet lines to try"
    for kid, line in (switched_on[0], switched_on[-1]):
        _off_leaves_the_table(kid, line, layout, packs, monkeypatch)


def _off_leaves_the_table(kid, line, layout, packs, monkeypatch):
    import copy

    sheet = sheets.sheet_of(kid, layout)
    before = _table_ids("\n".join(_table_section(catalogue.master_table(), sheet)))
    off = copy.deepcopy(packs)
    for part in kernel_packs.LINE_PARTS:
        for other in off[kid].get(part) or []:
            if other["id"] == line["id"]:
                other["approved"] = False
    # A line off is gone from the pack's teaching; the index entry it named,
    # if no other pack names it, stays in the table under "not in a kernel".
    named_elsewhere = any(o["id"] == line["id"] for k, p in off.items() for part, o in kernel_packs._lines(p)
                          if o.get("approved") is True and k != kid)
    monkeypatch.setattr(catalogue, "_packs_or_empty", lambda: off)
    table = catalogue.master_table()
    after = _table_ids("\n".join(_table_section(table, sheet))) if f"Sheet {sheet['id']}: " in table else []
    loose = _table_ids("\n".join(_table_section_named(table, "not in a kernel")))
    monkeypatch.undo()
    assert (line["id"] in before, line["id"] in after) == (True, False)
    assert named_elsewhere or line["id"] in loose


def _table_section_named(table, heading):
    lines = table.splitlines()
    if heading not in lines:
        return []
    out = []
    for line in lines[lines.index(heading) + 1:]:
        if not line.startswith(" "):
            break
        out.append(line)
    return out


def test_an_unknown_sheet_id_is_unknown():
    result = catalogue.lookup(["sheet:not_a_sheet"])
    assert result["unknown"] == ["sheet:not_a_sheet"] and not result["ok"]


# -- the budget script -------------------------------------------------------------

@pytest.mark.parametrize("budget_chars,code,said", [
    (None, 0, "unset (report only)"),   # K9: no budget until the stage 1 use table exists
    (1000, 1, "OVER budget 1000"),      # once set, a sheet over it fails the build
])
def test_the_budget_fails_the_build_only_once_set_and_exceeded(monkeypatch, capsys, budget_chars, code, said):
    real = sheets.load()
    monkeypatch.setattr(sheets, "load", lambda file=None: dict(real, budget_chars=budget_chars))
    assert budget.main(["--as-if-stage", "50"]) == code
    assert said in capsys.readouterr().out
