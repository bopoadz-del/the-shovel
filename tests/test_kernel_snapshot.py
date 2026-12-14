"""scripts/kernel_snapshot.py: every approved teaching item the product serves,
whole, with its fingerprint; every approved item it does not serve, left out
with the reason. Every input here is built in the test, except the last
test, which runs the script on the shipped catalogue and packs."""
from __future__ import annotations

import importlib.util
import json
import os
import re

import pytest

from app.agents.driver import catalogue_files, kernel_packs, tools

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "kernel_snapshot.py")
_spec = importlib.util.spec_from_file_location("kernel_snapshot", _PATH)
ks = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ks)

LONG_A = "Gives the volume of a trench from its length, width and depth, all in metres, never guessed."
LONG_B = "Reads the rows of a priced table one by one and returns each row's own text with its cited page."
STAMP = re.compile(r"^sha256:[0-9a-f]{16}$")
NO_SHEETS = {"every_turn_up_to_stage": 10, "sheets": []}


def _skill(i, words):
    return {"id": i, "kind": "skill", "name": words, "for": words, "inputs": [], "outputs": [],
            "code": {}, "source": "s"}


def _basis():
    return {"skill:a": _skill("skill:a", "first"), "skill:b": _skill("skill:b", "second")}


def _line(basis, i, purpose, approved=True, stage=50, neighbour=None):
    line = {"id": i, "approved": approved, "purpose": purpose, "stage": stage,
            "not_to_be_confused_with": [{"id": neighbour, "difference": LONG_B}] if neighbour else []}
    line["fingerprint"] = kernel_packs.line_fingerprint(basis, "skills", line)
    return line


@pytest.mark.parametrize("own,words,want", [
    ("skill:a", {"not_to_be_confused_with": [{"id": "skill:b", "difference": "d"}], "informs": ["formula:c"]},
     ["skill:a", "skill:b", "formula:c"]),
    (None, {"steps": [{"formula": "formula:f"}, {"formula": "formula:g"}, {"formula": "formula:f"}]},
     ["formula:f", "formula:g"]),
    ("formula:x", {"fed_by": [{"id": "formula:y", "what": "w"}], "feeds": [{"id": "formula:x", "what": "w"}],
                   "steps": ["a step in words names no id"]}, ["formula:x", "formula:y"]),
])
def test_named_ids_once_each_in_order(own, words, want):
    assert ks.named_ids(own, words) == want


@pytest.mark.parametrize("a,b,same", [
    ({"text": LONG_A}, {"text": LONG_A}, True),
    ({"text": LONG_A}, {"text": LONG_B}, False),
    ({"kind": "note", "text": LONG_A}, {"text": LONG_A, "kind": "note"}, True),
])
def test_words_fingerprint_follows_every_word_not_their_order(a, b, same):
    assert STAMP.match(ks.words_fingerprint(a))
    assert (ks.words_fingerprint(a) == ks.words_fingerprint(b)) is same


@pytest.mark.parametrize("edited", [False, True])
def test_an_approved_line_is_served_whole_and_a_stale_one_left_out(edited):
    basis = _basis()
    line = _line(basis, "skill:a", LONG_A, neighbour="skill:b")
    off = _line(basis, "skill:b", LONG_B, approved=False)
    if edited:
        basis["skill:b"] = _skill("skill:b", "second, changed")
    items, left = ks.pack_items({"kernel:k": {"kernel": "kernel:k", "skills": [line, off]}}, basis, NO_SHEETS)
    key = "pack kernel:k|skills/skill:a"
    if edited:
        assert (items, [(x["key"], x["why"]) for x in left]) == ([], [(key, ks.STALE)])
        return
    assert left == [] and [i["key"] for i in items] == [key]
    item = items[0]
    assert (item["fingerprint"], item["text"], item["names"]) == (
        line["fingerprint"], kernel_packs.line_text(line), ["skill:a", "skill:b"])
    assert "fingerprint" not in item["words"] and "approved" not in item["words"]
    assert (item["kind"], item["kernel"], item["part"], item["stage"]) == ("skill", "kernel:k", "skills", 50)


@pytest.mark.parametrize("stale_listed,why", [(True, ks.STALE), (False, ks.EXAMPLE)])
def test_a_line_not_let_through_is_left_out_with_its_reason(monkeypatch, stale_listed, why):
    chain = {"id": "c1", "approved": True, "fingerprint": "sha256:0000000000000000", "purpose": LONG_A,
             "steps": [{"formula": "formula:f", "inputs": {"a": 1}}]}
    monkeypatch.setattr(kernel_packs, "approved_lines", lambda pack, entries: [])
    monkeypatch.setattr(kernel_packs, "stale", lambda pack, entries: ["chains/c1"] if stale_listed else [])
    items, left = ks.pack_items({"kernel:k": {"kernel": "kernel:k", "chains": [chain]}}, {}, NO_SHEETS)
    assert (items, [(x["key"], x["kind"], x["why"]) for x in left]) == (
        [], [("pack kernel:k|chains/c1", "kernel", why)])


@pytest.mark.parametrize("approved,on_sheet", [(True, False), (True, True), (False, False)])
def test_a_craft_entry_is_served_by_its_flag_and_reaches_by_the_sheets(approved, on_sheet):
    entry = {"id": "craft_1", "kind": "note", "text": LONG_A, "source": "s", "date": "2026-12-01",
             "validated": True, "stage": 50, "approved": approved}
    layout = {"every_turn_up_to_stage": 10,
              "sheets": [{"id": "sheet:x", "title": "X", "kernels": ["kernel:k"]}] if on_sheet else []}
    items, left = ks.pack_items({"kernel:k": {"kernel": "kernel:k", "craft": [entry]}}, {}, layout)
    assert left == []
    if not approved:
        assert items == []
        return
    words = {k: v for k, v in entry.items() if k != "approved"}
    assert [(i["key"], i["fingerprint"], i["every_turn"], i["text"]) for i in items] == [
        ("pack kernel:k|craft/craft_1", ks.words_fingerprint(words), not on_sheet, kernel_packs.craft_text(entry))]


def _file(approved=True):
    return {"id": "formula:x", "kind": "formula", "facts": {"name": "x"},
            "hints": {"approved": approved, "purpose": LONG_A, "not_to_be_confused_with": []}}


@pytest.mark.parametrize("case,why", [("served", None), ("unregistered", ks.UNREGISTERED),
                                      ("drifted", ks.DRIFTED), ("unapproved", None)])
def test_a_catalogue_file_is_served_only_when_registered_and_agreeing(monkeypatch, case, why):
    entry = {"id": "formula:x", "kind": "formula", "name": "x"}
    monkeypatch.setattr(catalogue_files, "facts",
                        lambda kind, e: {"name": "x", "changed": True} if case == "drifted" else {"name": "x"})
    doc = _file(approved=case != "unapproved")
    held = {} if case == "unregistered" else {"formula:x": entry}
    items, left = ks.file_items({"formula:x": doc}, held, {"formula:x": entry})
    assert [(x["key"], x["why"]) for x in left] == ([("catalogue file|formula:x", why)] if why else [])
    if case != "served":
        assert items == []
        return
    words = {k: v for k, v in doc["hints"].items() if k != "approved"}
    assert [(i["fingerprint"], i["text"], i["kind"], i["every_turn"]) for i in items] == [
        (kernel_packs.fingerprint({"formula:x": entry}, ["formula:x"], words),
         catalogue_files.teaching_text(doc), "formula", True)]


def _row(key, kind="skill"):
    return {"key": key, "kind": kind}


@pytest.mark.parametrize("items,left,approved,want", [
    ([_row("s|a")], [_row("s|b")], [("s", "a", "approved"), ("s", "b", "stale")], []),
    ([_row("s|a")], [], [("s", "a", "approved"), ("s", "c", "approved")],
     ["approved but neither served nor left out: s|c"]),
    ([_row("s|a"), _row("s|d")], [], [("s", "a", "approved")], ["not an approved item of the reach table: s|d"]),
    ([_row("s|a"), _row("s|a")], [], [("s", "a", "approved")], ["listed twice: s|a"]),
    ([_row("s|a")], [], [("s", "a", "stale")], ["served, but the reach table marks it stale: s|a"]),
    ([_row("s|x", kind="craft")], [], [], []),
])
def test_check_names_every_disagreement_with_the_reach_table(items, left, approved, want):
    snap = {"items": items, "left_out": left}
    reach = [{"source": source, "id": i, "state": state} for source, i, state in approved]
    assert ks.check(snap, reach) == want


@pytest.mark.parametrize("hats,want", [
    (["a", "b"], [("calc", ["a"]), ("calc", ["no hat", "b"]), ("read", ["no hat", "a", "b"])]),
    (["b"], [("calc", ["no hat", "b"]), ("read", ["no hat", "b"])]),
])
def test_offered_tools_one_row_per_distinct_schema(monkeypatch, hats, want):
    def offered(agent, project_id, hat, disciplines):
        calc = {"function": {"name": "calc", "parameters": {"hat": hat == "a"}}}
        return [calc, {"function": {"name": "read", "parameters": {}}}]

    monkeypatch.setattr(tools, "offered", offered)
    rows = ks.offered_tools(None, [{"discipline": h} for h in hats])
    assert [(r["name"], r["turns"]) for r in rows] == want


@pytest.mark.parametrize("items,want", [
    ([{"kind": "formula", "source": "catalogue file"}, {"kind": "formula", "source": "pack kernel:k"}],
     {"formula": {"catalogue file": 1, "pack": 1}}),
    ([{"kind": "skill", "source": "pack kernel:k"}, {"kind": "skill", "source": "pack kernel:j"},
      {"kind": "kernel", "source": "pack kernel:k"}], {"kernel": {"pack": 1}, "skill": {"pack": 2}}),
])
def test_counts_per_kind_and_source(items, want):
    assert ks.counts(items) == want


@pytest.mark.parametrize("purpose,edit", [(LONG_A, LONG_B), (LONG_B, LONG_A)])
def test_the_snapshot_is_the_same_twice_and_its_digest_follows_the_words(purpose, edit):
    basis = _basis()

    def snap(text):
        pack = {"kernel": "kernel:k", "skills": [_line(basis, "skill:a", text, neighbour="skill:b")]}
        return ks.snapshot({}, {"kernel:k": pack}, basis, {}, NO_SHEETS, [], [], "head")

    first, again, edited = snap(purpose), snap(purpose), snap(edit)
    assert ks.canonical(first) == ks.canonical(again)
    assert first["items_digest"] != edited["items_digest"]
    assert sorted(first["facts"]) == ["skill:a", "skill:b"]
    assert (first["schema"], first["counts"]) == (ks.SCHEMA, {"skill": {"pack": 1}})


@pytest.mark.parametrize("write", [True, False])
def test_the_shipped_catalogue_has_every_approved_item_served_or_left_out(tmp_path, capsys, write):
    out = tmp_path / "snapshot.json"
    assert ks.main(["--out", str(out)] if write else []) == 0
    assert "items served" in capsys.readouterr().out
    assert out.exists() is write
    if write:
        snap = json.loads(out.read_text(encoding="utf-8"))
        assert snap["schema"] == ks.SCHEMA
        assert all(STAMP.match(i["fingerprint"]) for i in snap["items"])
        assert {i["key"] for i in snap["items"]}.isdisjoint({x["key"] for x in snap["left_out"]})
