"""What a turn's system message carries and what it only lists. The body of a
formula line, of a knowledge line outside the base pack, of a worked case and
of every worked chain but the one its sheet names opens with
catalogue_lookup; every other item reaches the model as before."""
import copy
import re

import pytest

from app.agents.driver import catalogue, catalogue_files, context, kernel_packs, sheets

HATS = [None] + [h["discipline"] for h in context.hats()]


def _items():
    """(kernel, part, item, its text) of everything the packs switch on."""
    packs, entries, layout = kernel_packs.load(), kernel_packs._entries(), sheets.load()
    held = kernel_packs._held(packs, entries)
    text = {"chains": kernel_packs.chain_text, "craft": kernel_packs.craft_text}
    for kid, pack in packs.items():
        let = set(kernel_packs.approved_lines(pack, entries)) - {f"chains/{c}" for c in held.get(kid, ())}
        for part in ("formulas", "knowledge", "skills", "chains", "craft"):
            for item in pack.get(part) or []:
                if item.get("approved") is True if part == "craft" else f"{part}/{item['id']}" in let:
                    yield kid, part, item, text.get(part, kernel_packs.line_text)(item), layout


ITEMS = list(_items())


@pytest.mark.parametrize("hat", HATS)
def test_a_turn_carries_no_body_that_opens_on_lookup_and_everything_else(hat):
    message = context.system_message(None, None, hat)["content"]
    picked = sheets.sheet_for_point_of_view(hat, ITEMS[0][4])
    for kid, part, item, text, layout in ITEMS:
        listed_only = part == "formulas" or (part == "knowledge" and kid != kernel_packs.base_kernel_id()) or (
            part == "craft" and item["kind"] == "example") or (
            part == "chains" and not sheets.chain_every_turn(kid, item["id"], layout))
        reaches = sheets.every_turn(kid, item, layout) or (picked is not None and kid in picked["kernels"])
        assert (text in message) is (reaches and not listed_only), (kid, part, item["id"])
    for doc in catalogue_files.load().values():
        if doc["hints"].get("approved"):
            carried = catalogue_files.teaching_text(doc) in message
            rule = doc.get("every_turn") is True
            assert carried is (doc["kind"] not in ("formula", "knowledge") or rule), doc["id"]


@pytest.mark.parametrize("kind", ["formula", "knowledge"])
@pytest.mark.parametrize("rule, approved, carried", [(True, True, True), (False, True, False), (True, False, False)])
def test_a_hint_declared_a_rule_for_every_turn_is_carried_while_approved(kind, rule, approved, carried):
    import copy

    files = copy.deepcopy(catalogue_files.load())
    eid = next(i for i, d in sorted(files.items()) if d["kind"] == kind and d["hints"].get("purpose"))
    files[eid]["hints"]["approved"] = approved
    files[eid]["every_turn"] = rule
    assert catalogue_files.problems(files[eid]) == []
    assert catalogue_files.carried_every_turn(files[eid]) is carried
    assert (catalogue_files.teaching_text(files[eid]) in catalogue_files.teaching_block(files)) is carried
    # a kind the message carries anyway needs no declaration
    other = next(d for d in files.values() if d["kind"] not in catalogue_files.OPENED_ON_LOOKUP and d["hints"].get("approved"))
    assert catalogue_files.carried_every_turn(other) is True


def test_every_kind_the_message_leaves_out_and_keeps_is_really_in_the_packs():
    parts = {(part, item.get("kind") if part == "craft" else "") for _, part, item, _, _ in ITEMS}
    assert {("formulas", ""), ("knowledge", ""), ("craft", "example"), ("skills", ""), ("chains", ""), ("craft", "note")} <= parts


@pytest.mark.parametrize("part, kinds", [("formulas", {""}), ("knowledge", {""}), ("craft", {"example"})])
def test_what_is_left_out_opens_whole_by_its_id(part, kinds):
    left = [(i, t) for _k, p, i, t, _l in ITEMS if p == part and (i.get("kind") if part == "craft" else "") in kinds]
    assert left
    for item, _text in left:
        entry, = catalogue.lookup([item["id"]])["entries"]
        told = re.sub(r"\s+", " ", " ".join(entry.get("teaching") or [entry.get("text") or ""]))
        for words in kernel_packs.sent_words(item) if part != "craft" else [item["text"]]:
            assert re.sub(r"\s+", " ", words) in told, (item["id"], words[:80])


def test_every_id_of_the_table_opens():
    ids = [line.split(" | ")[0].lstrip("- ").strip() for line in catalogue.master_table_block().splitlines()[1:] if " | " in line]
    assert len(ids) > 300
    for i in ids:
        got = catalogue.lookup([i])
        assert got["ok"] and not got["unknown"], i


@pytest.mark.parametrize("kernel, part, item, carried", [
    ("kernel:qaqc", "formulas", {}, False), ("kernel:qaqc", "knowledge", {}, False), ("kernel:qaqc", "skills", {}, True),
    ("kernel:qaqc", "craft", {"kind": "example"}, False),
    ("kernel:qaqc", "craft", {"kind": "trick"}, True), ("kernel:design", "craft", {"kind": "rule_of_thumb"}, True)])
def test_the_schemas_part_decides_never_the_id(kernel, part, item, carried):
    assert kernel_packs.in_the_message(kernel, part, item) is carried
    assert kernel_packs.in_the_message(kernel_packs.base_kernel_id(), "knowledge", item) is True


# -- worked chains: one per sheet, named by the layout ---------------------------------

def _chains():
    return [(kid, item, text, layout) for kid, part, item, text, layout in ITEMS if part == "chains"]


@pytest.mark.parametrize("sheet_id", [s["id"] for s in sheets.load()["sheets"]])
def test_every_sheet_names_one_approved_chain_of_its_own_kernels(sheet_id):
    sheet = sheets.by_id(sheet_id, sheets.load())
    on = {(kid, item["id"]) for kid, item, _t, _l in _chains()}
    owners = [kid for kid in sheet["kernels"] if (kid, sheet.get("chain")) in on]
    assert len(owners) == 1, sheet_id


@pytest.mark.parametrize("hat", HATS)
def test_a_turn_carries_one_chain_per_sheet_and_lists_the_rest(hat):
    message = context.system_message(None, None, hat)["content"]
    layout = sheets.load()
    named = {s["chain"] for s in layout["sheets"]}
    table = catalogue.master_table_block()
    carried = left = 0
    for kid, item, text, _l in _chains():
        on_a_sheet = sheets.sheet_of(kid, layout) is not None
        expect = item["id"] in named or not on_a_sheet
        assert (text in message) is expect, item["id"]
        carried += expect
        left += not expect
        if not expect:
            assert f"{item['id']}: " in table, item["id"]
            entry, = catalogue.lookup([item["id"]])["entries"]
            assert entry["text"] == text
    assert carried >= len(named) and left >= 2


@pytest.mark.parametrize("pick", [0, -1])
def test_the_layout_alone_decides_which_chain_is_carried(pick):
    layout = copy.deepcopy(sheets.load())
    on_sheets = [(kid, item) for kid, item, _t, _l in _chains() if sheets.sheet_of(kid, layout)]
    kid, item = [c for c in on_sheets if c[1]["id"] not in {s["chain"] for s in layout["sheets"]}][pick]
    sheet = sheets.sheet_of(kid, layout)
    was = sheet["chain"]
    assert kernel_packs.in_the_message(kid, "chains", item, layout) is False
    sheet["chain"] = item["id"]
    assert kernel_packs.in_the_message(kid, "chains", item, layout) is True
    assert kernel_packs.in_the_message(kid, "chains", {"id": was}, layout) is False
    del sheet["chain"]   # a sheet that names none carries none
    assert kernel_packs.in_the_message(kid, "chains", item, layout) is False
    assert kernel_packs.in_the_message("kernel:on-no-sheet", "chains", item, layout) is True


@pytest.mark.parametrize("bad", ["", 7])
def test_a_sheets_chain_must_be_an_id(bad):
    layout = copy.deepcopy(sheets.load())
    layout["sheets"][0]["chain"] = bad
    assert any("chain" in p for p in sheets._problems(layout))
    layout["sheets"][0]["chain"] = "any_chain_id"
    assert sheets._problems(layout) == []


def test_the_rule_line_sends_the_model_to_the_table():
    assert ("Before answering, find in the table the skills, notes and knowledge of the question's subject and open "
            "them with catalogue_lookup, whether or not a hat is picked.") in context.standing_rules()
