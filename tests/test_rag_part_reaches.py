"""The parts of a pack whose lines reach the model are the ones the pack
schema declares as line-holding (``kernel_packs.schema_line_parts``), not a
list typed in code. A pack's ``rag`` part is one: an approved, not stale rag
line reaches every turn and the lookup of its id; an unapproved one reaches
neither. Each pack here is a copy of a shipped pack with the approved flag
set by the test; nothing is written."""
from __future__ import annotations

import copy
import json

import pytest

from app.agents.driver import catalogue, context, kernel_packs as kp


@pytest.fixture(autouse=True)
def _no_sheets(monkeypatch):
    """Where a line reaches by stage and subject sheet is tested in
    tests/test_teaching_sheets.py; with no sheets every approved line is
    every-turn teaching, which is what this file reads."""
    from app.agents.driver import sheets
    layout = dict(sheets.load(), sheets=[])
    monkeypatch.setattr(sheets, "load", lambda *a, **k: layout)


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


def _schema():
    with open(f"{kp.packs_dir()}/{kp.SCHEMA_FILE}", encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("read", [kp._shipped_schema, _schema])
def test_line_parts_are_what_the_shipped_schema_declares(read):
    schema = read()
    assert schema == _schema()
    assert kp.LINE_PARTS == kp.schema_line_parts(schema) == ("formulas", "knowledge", "skills", "rag")


LINE = {"required": list(kp.LINE_REQUIRES), "properties": {"id": {"$ref": "#/definitions/id"}}}


def _mini(**items):
    """A schema with one part per keyword: an array of the given items
    (inline or a definition reference), or a plain string part for None."""
    defs = {"id": {"type": "string"},
            "named": {"type": "object", "required": list(kp.LINE_REQUIRES),
                      "properties": {"id": {"$ref": "#/definitions/id"}}}}
    return {"definitions": defs,
            "properties": {name: ({"type": "array", "items": it} if it is not None else {"type": "string"})
                           for name, it in items.items()}}


@pytest.mark.parametrize("schema,parts", [
    (_mini(a=LINE, b={"$ref": "#/definitions/named"}), ("a", "b")),
    (_mini(b={"$ref": "#/definitions/named"}, a=LINE), ("b", "a")),
    # an own-name id (a chain's) is not a catalogue id
    (_mini(a=LINE, c={"required": list(kp.LINE_REQUIRES), "properties": {"id": {"type": "string"}}}), ("a",)),
    # items with no fingerprint (craft) hold no stamped line
    (_mini(a=LINE, c={"required": ["id", "approved", "purpose"],
                      "properties": {"id": {"$ref": "#/definitions/id"}}}), ("a",)),
    # a part that is not an array holds no lines
    (_mini(a=LINE, s=None), ("a",)),
    (_mini(), ()),
])
def test_schema_line_parts_reads_each_rule(schema, parts):
    assert kp.schema_line_parts(schema) == parts


@pytest.mark.parametrize("kind", ["object", "string"])
def test_schema_line_parts_needs_an_array_not_just_line_shaped_items(kind):
    schema = _mini(a=LINE)
    schema["properties"]["o"] = {"type": kind, "items": LINE}
    assert kp.schema_line_parts(schema) == ("a",)
    schema["properties"]["o"]["type"] = "array"
    assert kp.schema_line_parts(schema) == ("a", "o")


@pytest.mark.parametrize("first", [0, 1])
def test_a_part_the_schema_declares_later_is_a_line_part_without_a_code_edit(first):
    schema = _schema()
    model = kp.LINE_PARTS[first]
    grown = copy.deepcopy(schema)
    grown["properties"]["later_part"] = copy.deepcopy(schema["properties"][model])
    assert kp.schema_line_parts(grown) == kp.LINE_PARTS + ("later_part",)
    no_print = copy.deepcopy(grown)
    no_print["properties"]["later_part"] = {"type": "array", "items": {"$ref": "#/definitions/craft_entry"}}
    assert kp.schema_line_parts(no_print) == kp.LINE_PARTS


def _pack_with_rag(shipped):
    for kid in sorted(shipped):
        if shipped[kid].get("rag"):
            return copy.deepcopy(shipped[kid])
    pytest.skip("no shipped pack has a rag line")


@pytest.mark.parametrize("bad_id", ["tool:no_such_tool_here", "workflow:no_such_workflow_here"])
def test_problems_checks_rag_ids_against_the_catalogue(shipped, bad_id):
    pack = _pack_with_rag(shipped)
    assert kp.problems(pack) == []
    pack["rag"][0] = dict(pack["rag"][0], id=bad_id)
    assert f"rag/{bad_id}: not a catalogue entry" in kp.problems(pack)
    pack["rag"].append(copy.deepcopy(pack["rag"][0]))
    assert any(p.startswith("rag: more than one line for") for p in kp.problems(pack))


@pytest.mark.parametrize("drop", [True, False])
def test_problems_takes_a_pack_with_or_without_a_rag_part(shipped, drop):
    pack = _pack_with_rag(shipped)
    if drop:
        del pack["rag"]
    assert kp.problems(pack) == []


def _a_rag_line(shipped):
    """The first shipped rag line whose named ids this profile loads (a line
    naming a workflow of a kit the profile does not load cannot reach here;
    see ``kp.not_loaded``)."""
    entries = kp._entries()
    for kid in sorted(shipped):
        for line in shipped[kid].get("rag") or []:
            if all(i in entries for i in kp._line_ids("rag", line)):
                return kid, line["id"]
    pytest.skip("no shipped rag line this profile loads")


def _packs_with(shipped, kid, line_id, approved):
    out = copy.deepcopy(shipped)
    for pack in out.values():
        for part in kp.LINE_PARTS + ("chains",):
            for line in pack.get(part) or []:
                line["approved"] = False
    for line in out[kid]["rag"]:
        if line["id"] == line_id:
            line["approved"] = approved
    return out


def _reach(monkeypatch, packs, line_id):
    monkeypatch.setattr(kp, "load", lambda root=None: packs)
    catalogue._CACHE.clear()
    context._TEACHING.clear()
    try:
        msgs = context.messages("a question", None, None, None, None)
        system = "\n".join(m["content"] for m in msgs if m.get("role") == "system")
        looked = json.dumps(catalogue.lookup([line_id]), default=str)
    finally:
        catalogue._CACHE.clear()
        context._TEACHING.clear()
    return system, looked


@pytest.mark.parametrize("approved", [True, False])
def test_a_rag_line_reaches_only_when_approved(monkeypatch, shipped, approved):
    kid, line_id = _a_rag_line(shipped)
    packs = _packs_with(shipped, kid, line_id, approved)
    line = next(x for x in packs[kid]["rag"] if x["id"] == line_id)
    assert kp.stale(packs[kid]) == [], "the shipped rag line must be fresh for this test"
    assert (f"rag/{line_id}" in kp.approved_lines(packs[kid])) is approved
    system, looked = _reach(monkeypatch, packs, line_id)
    head = kp.line_text(line).splitlines()[0]
    assert (head in system) is approved
    assert (json.dumps(line["purpose"])[1:-1] in looked) is approved


@pytest.mark.parametrize("broken", ["rag line with no id", "pack with no kernel"])
def test_problems_gives_the_schema_faults_of_a_broken_pack_and_stops(shipped, broken):
    pack = _pack_with_rag(shipped)
    if broken == "pack with no kernel":
        del pack["kernel"]
    else:
        del pack["rag"][0]["id"]
    found = kp.problems(pack)
    assert found and found == kp.schema_problems(pack)


# -- a rag line names a declared workflow, loaded or not -----------------------------

def _rag_pack(shipped):
    """A shipped pack with a rag part and the line of its first workflow."""
    for pack in shipped.values():
        for line in pack.get("rag") or []:
            if line["id"].startswith("workflow:"):
                return copy.deepcopy(pack), line["id"]
    pytest.skip("no shipped rag line names a workflow")


@pytest.mark.parametrize("pick", [0, -1])
def test_a_declared_workflow_a_profile_does_not_load_is_still_a_rag_line_id(shipped, pick):
    """A profile without the workflow's kit has no entry for it; the line is
    still valid, because the workflow catalogue declares it."""
    from app.agents.driver import routes

    pack, _ = _rag_pack(shipped)
    name = sorted(routes.cards())[pick]
    wid = catalogue._entry("workflow", name)["id"]
    line = dict(pack["rag"][0], id=wid, not_to_be_confused_with=[])
    pack["rag"] = [line]
    entries = {i: e for i, e in kp._entries().items() if e["kind"] != "workflow"}
    assert wid not in entries and wid in kp.declared_ids(entries)
    assert not [p for p in kp.problems(pack, entries) if p.startswith("rag/")]
    # Its facts are not loaded here: not judged stale here, never approved here.
    assert f"rag/{wid}" not in kp.stale(pack, entries)
    assert kp.not_loaded(pack, entries) == [f"rag/{wid}"]
    line["approved"] = True
    assert f"rag/{wid}" not in kp.approved_lines(pack, entries)
    assert kp.stamp(pack, entries) == [] and line["approved"] is True


@pytest.mark.parametrize("suffix", ["_undeclared", "_nowhere"])
def test_a_workflow_no_card_declares_is_not_a_rag_line_id(shipped, suffix):
    from app.agents.driver import routes

    pack, wid = _rag_pack(shipped)
    bad = wid + suffix
    assert bad.split(":", 1)[1] not in routes.cards()
    pack["rag"] = [dict(pack["rag"][0], id=bad, not_to_be_confused_with=[])]
    found = kp.problems(pack, kp._entries())
    assert f"rag/{bad}: not a catalogue entry" in found, found
    pack["rag"] = [dict(pack["rag"][0], id=wid, not_to_be_confused_with=[{"id": bad, "difference": "d"}])]
    found = kp.problems(pack, kp._entries())
    assert any(f"neighbour {bad!r}" in p for p in found), found
