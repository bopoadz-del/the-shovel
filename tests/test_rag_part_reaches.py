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


def test_line_parts_are_what_the_schema_declares():
    schema = _schema()
    assert kp.LINE_PARTS == kp.schema_line_parts(schema)
    assert "rag" in kp.LINE_PARTS
    assert "chains" not in kp.LINE_PARTS and "craft" not in kp.LINE_PARTS


def test_a_part_the_schema_declares_later_is_a_line_part_without_a_code_edit():
    schema = _schema()
    first = kp.LINE_PARTS[0]
    grown = copy.deepcopy(schema)
    grown["properties"]["later_part"] = copy.deepcopy(schema["properties"][first])
    assert kp.schema_line_parts(grown) == kp.LINE_PARTS + ("later_part",)
    no_print = copy.deepcopy(grown)
    no_print["properties"]["later_part"] = {"type": "array", "items": {"$ref": "#/definitions/craft_entry"}}
    assert kp.schema_line_parts(no_print) == kp.LINE_PARTS


def _a_rag_line(shipped):
    for kid in sorted(shipped):
        for line in shipped[kid].get("rag") or []:
            return kid, line["id"]
    pytest.skip("no shipped pack has a rag line")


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
