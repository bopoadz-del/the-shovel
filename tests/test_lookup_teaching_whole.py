"""Lookup hands the model the approved teaching whole: a catalogue file's and
a pack line's own words, as every turn tells them, never cut to the one-line
``for`` and never dropped because the registry already declares when to use
an entry. An item switched on in both a file and a pack is told once. Every
test builds its own file / pack line against the live catalogue; two inputs
per decision."""
from __future__ import annotations

import pytest

from app.agents.driver import catalogue, catalogue_files, kernel_packs as kp


@pytest.fixture(scope="module")
def registry():
    return {e["id"]: e for e in catalogue.registry_entries()}


def _declared(registry, count):
    """Formula entries, one whose registry declares its own when_to_use
    first (a file hint can never fill that field, so only ``teaching`` can
    carry the hint there), then one that declares none."""
    formulas = [e for e in registry.values() if e["kind"] == "formula"]
    out = [e for e in formulas if e["when_to_use"]][:1] + [e for e in formulas if not e["when_to_use"]]
    assert len(out) >= count
    return out[:count]


def _doc(entry, purpose, neighbour, approved=True, when_not=""):
    hints = {"approved": approved, "purpose": purpose,
             "not_to_be_confused_with": [{"id": neighbour, "difference": f"invented difference from {neighbour}"}],
             "question_kinds": [{"kind": "invented_kind", "role": "leads", "how": f"invented how for {entry['id']}"},
                                {"kind": "other_kind", "role": "not_for", "how": "invented not-for words"}]}
    if when_not:
        hints["when_not"] = when_not
    return {"id": entry["id"], "kind": "formula", "facts": catalogue_files.facts("formula", entry), "hints": hints}


def _long(n):
    return (f"Invented purpose {n} that runs well past one index line: " + "word " * 60).strip()


def _line(basis, entry_id, purpose, differences, approved=True):
    line = {"id": entry_id, "fingerprint": "", "approved": approved, "purpose": purpose,
            "not_to_be_confused_with": [{"id": i, "difference": d} for i, d in differences]}
    line["fingerprint"] = kp.line_fingerprint(basis, "formulas", line)
    return line


def _pack(*lines):
    return {"kernel": "kernel:invented", "formulas": list(lines), "knowledge": [], "skills": [], "chains": []}


# -- a file's teaching on the entry ---------------------------------------------------

@pytest.mark.parametrize("index", [0, 1])
def test_an_approved_file_puts_its_teaching_whole_on_the_entry(registry, index):
    target, other = _declared(registry, 2)[index], _declared(registry, 2)[1 - index]
    doc = _doc(target, _long(index), other["id"], when_not=f"invented when-not {index}")
    out = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {target["id"]: doc})}
    entry = out[target["id"]]
    assert entry["teaching"] == [catalogue_files.teaching_text(doc)]
    said = " ".join(entry["teaching"])
    for words in (_long(index), f"invented difference from {other['id']}", f"invented when-not {index}",
                  f"invented how for {target['id']}", "invented not-for words"):
        assert words in said
    # a registry's own when_to_use still stands; the purpose is not whole in ``for``
    if target["when_to_use"]:
        assert entry["when_to_use"] == target["when_to_use"]
    assert _long(index) not in entry["for"]
    assert "teaching" not in out[other["id"]]


@pytest.mark.parametrize("break_it", ["unapproved", "facts"])
def test_a_file_that_is_not_applied_puts_no_teaching(registry, break_it):
    target, other = _declared(registry, 2)
    doc = _doc(target, _long(0), other["id"], approved=break_it != "unapproved")
    if break_it == "facts":
        doc["facts"] = {"invented": "facts the code does not say"}
    out = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {target["id"]: doc})}
    assert "teaching" not in out[target["id"]]


# -- a pack line's teaching, told once --------------------------------------------------

@pytest.mark.parametrize("index", [0, 1])
def test_a_pack_line_puts_its_text_on_the_entry(registry, index):
    basis = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {})}
    target, other = _declared(registry, 2)[index], _declared(registry, 2)[1 - index]
    line = _line(basis, target["id"], _long(index + 5), [(other["id"], f"pack difference {index}")])
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(basis.values()), {"k": _pack(line)})}
    assert out[target["id"]]["teaching"] == [kp.line_text(line)]
    assert "teaching" not in out[other["id"]]


@pytest.mark.parametrize("index", [0, 1])
def test_a_line_whose_every_part_the_file_already_says_is_told_once(registry, index):
    target, other = _declared(registry, 2)[index], _declared(registry, 2)[1 - index]
    doc = _doc(target, _long(index), other["id"])
    basis = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {target["id"]: doc})}
    same = _line(basis, target["id"], _long(index), [(other["id"], f"invented difference from {other['id']}")])
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(basis.values()), {"k": _pack(same)})}
    assert out[target["id"]]["teaching"] == [catalogue_files.teaching_text(doc)]
    # one part the file does not say: the line is told
    new = _line(basis, target["id"], _long(index), [(other["id"], f"a difference only the pack says {index}")])
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(basis.values()), {"k": _pack(new)})}
    assert out[target["id"]]["teaching"] == [catalogue_files.teaching_text(doc), kp.line_text(new)]
    # the purpose alone differs: told too
    other_purpose = _line(basis, target["id"], _long(index + 7), [(other["id"], f"invented difference from {other['id']}")])
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(basis.values()), {"k": _pack(other_purpose)})}
    assert out[target["id"]]["teaching"][-1] == kp.line_text(other_purpose)


@pytest.mark.parametrize("break_it", ["unapproved", "stale"])
def test_an_unapproved_or_stale_line_puts_no_teaching(registry, break_it):
    basis = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {})}
    target, other = _declared(registry, 2)
    line = _line(basis, target["id"], _long(3), [(other["id"], "d")], approved=break_it != "unapproved")
    if break_it == "stale":
        line["purpose"] += " changed after stamping"
    out = {e["id"]: e for e in catalogue_files.apply_pack_lines(list(basis.values()), {"k": _pack(line)})}
    assert "teaching" not in out[target["id"]]


# -- the teaching is not what a line is stamped against --------------------------------

@pytest.mark.parametrize("index", [0, 1])
def test_teaching_on_an_entry_does_not_make_a_line_stale(registry, index):
    target, other = _declared(registry, 2)[index], _declared(registry, 2)[1 - index]
    bare = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {})}
    line = _line(bare, target["id"], _long(index), [(other["id"], "d")])
    taught = dict(bare)
    taught[target["id"]] = dict(bare[target["id"]], teaching=[f"invented teaching {index}"])
    assert kp.line_fingerprint(taught, "formulas", line) == line["fingerprint"]
    # a real fact still moves the stamp
    moved = dict(bare)
    moved[target["id"]] = dict(bare[target["id"]], when_to_use=f"changed {index}")
    assert kp.line_fingerprint(moved, "formulas", line) != line["fingerprint"]


# -- the public path -----------------------------------------------------------------

@pytest.mark.parametrize("index", [0, 1])
def test_lookup_returns_the_file_teaching_whole(registry, monkeypatch, index):
    targets = _declared(registry, 2)
    docs = {t["id"]: _doc(t, _long(n + 10), targets[1 - n]["id"]) for n, t in enumerate(targets)}
    monkeypatch.setattr(catalogue_files, "load", lambda *a, **k: docs)
    monkeypatch.setattr(kp, "load", lambda *a, **k: {})
    catalogue._CACHE.clear()
    try:
        result = catalogue.lookup([targets[index]["id"]])
        [entry] = result["entries"]
        assert entry["teaching"] == [catalogue_files.teaching_text(docs[targets[index]["id"]])]
        assert _long(index + 10) in entry["teaching"][0]
        assert _long(1 - index + 10) not in " ".join(entry["teaching"])
    finally:
        catalogue._CACHE.clear()


@pytest.mark.parametrize("purpose", ["", "   "])
def test_a_line_with_nothing_to_say_leaves_no_empty_teaching(registry, purpose):
    entry = dict(_declared(registry, 1)[0])
    entry.pop("teaching", None)
    catalogue_files._add_teaching(entry, {"purpose": purpose, "not_to_be_confused_with": []}, "- x: ")
    assert "teaching" not in entry
    # and a line with words is told on the same bare entry
    catalogue_files._add_teaching(entry, {"purpose": f"words {purpose!r}"}, "told")
    assert entry["teaching"] == ["told"]


@pytest.mark.parametrize("index", [0, 1])
def test_a_file_doc_without_its_own_id_is_named_by_the_entry(registry, index):
    target, other = _declared(registry, 2)[index], _declared(registry, 2)[1 - index]
    doc = _doc(target, _long(index), other["id"])
    del doc["id"]
    out = {e["id"]: e for e in catalogue_files.enrich(list(registry.values()), {target["id"]: doc})}
    assert out[target["id"]]["teaching"][0].startswith(f"- {target['id']}: ")
