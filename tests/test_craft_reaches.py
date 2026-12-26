"""A pack's craft entry (a worked case, trick, rule of thumb or note) reaches
the model by the same rule as a line: every field the pack schema declares
for ``craft_entry`` is rendered under its ``x-label``, only the fields named
in ``CRAFT_NOT_SENT`` stay out, and an entry goes out only when its owner's
flag is true. Every test builds its own invented entry; two inputs per
decision."""
from __future__ import annotations

import copy
import json
import os

import pytest

from app.agents.driver import kernel_packs as kp


def _craft_props():
    with open(os.path.join(kp.packs_dir(), kp.SCHEMA_FILE), encoding="utf-8") as f:
        return json.load(f)["definitions"]["craft_entry"]["properties"]


def _entry(tag, kind="example", approved=True, **extra):
    entry = {"id": f"k.craft.{tag}", "kind": kind, "text": f"invented worked case {tag}",
             "source": f"invented/source_{tag}.json", "date": "2026-12-01", "validated": False,
             "validated_by": f"invented checker {tag}", "validated_on": "2026-12-02",
             "stage": 50, "approved": approved}
    entry.update(extra)
    return entry


def _pack(*entries):
    return {"schema": "kernel-pack/2", "kernel": "kernel:invented", "formulas": [], "knowledge": [],
            "skills": [], "craft": list(entries)}


# -- the schema is the one list of what is sent ------------------------------------

@pytest.mark.parametrize("name", list(_craft_props()))
def test_every_craft_field_is_labelled_or_named_not_sent(name):
    assert ("x-label" in _craft_props()[name]) != (name in kp.CRAFT_NOT_SENT)


@pytest.mark.parametrize("name", kp.CRAFT_NOT_SENT)
def test_every_not_sent_name_is_a_craft_field(name):
    assert name in _craft_props()


@pytest.mark.parametrize("missing", ["kind", "text"])
def test_an_unlabelled_field_not_named_not_sent_raises(monkeypatch, missing):
    schema = copy.deepcopy(kp._line_schema()[0])
    schema["definitions"]["craft_entry"]["properties"][missing].pop("x-label")
    monkeypatch.setattr(kp, "_line_schema", lambda: (schema, schema["definitions"]["line"]["properties"]))
    with pytest.raises(kp.KernelPackError, match=missing):
        kp.craft_fields()


# -- what one entry reads as ---------------------------------------------------------

@pytest.mark.parametrize("tag,kind", [("a1", "example"), ("b2", "rule_of_thumb")])
def test_craft_text_holds_the_id_kind_and_words_whole(tag, kind):
    text = kp.craft_text(_entry(tag, kind))
    assert text.splitlines()[0] == f"- k.craft.{tag}"
    assert f"  kind: {kind}" in text.splitlines()
    assert f"  text: invented worked case {tag}" in text.splitlines()


@pytest.mark.parametrize("tag", ["c3", "d4"])
def test_craft_text_keeps_provenance_and_flags_out(tag):
    text = kp.craft_text(_entry(tag))
    for kept_out in (f"invented/source_{tag}.json", "2026-12-01", "2026-12-02",
                     f"invented checker {tag}", "approved", "stage", "validated"):
        assert kept_out not in text


@pytest.mark.parametrize("empty", ["", None])
def test_an_empty_text_adds_no_row(empty):
    text = kp.craft_text(_entry("e5", text=empty))
    assert text.splitlines() == ["- k.craft.e5", "  kind: example"]


# -- which entries a turn carries ----------------------------------------------------

@pytest.mark.parametrize("tags", [("f6",), ("g7", "h8")])
def test_every_approved_entry_is_carried(tags):
    body = kp.kernel_teaching(_pack(*[_entry(t) for t in tags]), {})
    assert body == [kp.craft_text(_entry(t)) for t in tags]


@pytest.mark.parametrize("flag", [False, None, "true", 1])
def test_an_entry_not_approved_true_is_not_carried(flag):
    pack = _pack(_entry("i9", approved=flag), _entry("j0"))
    body = kp.kernel_teaching(pack, {})
    assert body == [kp.craft_text(_entry("j0"))]
    assert "invented worked case i9" not in "\n".join(body)


@pytest.mark.parametrize("craft", [None, []])
def test_a_pack_with_no_craft_entries_carries_nothing_for_craft(craft):
    pack = _pack()
    if craft is None:
        del pack["craft"]
    else:
        pack["craft"] = craft
    assert kp.kernel_teaching(pack, {}) == []


@pytest.mark.parametrize("tag,kind", [("k1", "rule_of_thumb"), ("l2", "trick"), ("o5", "note")])
def test_the_teaching_block_carries_an_approved_entry_under_its_kernel(monkeypatch, tag, kind):
    monkeypatch.setattr(kp, "base_kernel_id", lambda: "kernel:base")
    block = kp.teaching_block({"kernel:invented": _pack(_entry(tag, kind=kind))}, {})
    assert f"kernel:invented\n- k.craft.{tag}\n  kind: {kind}\n  text: invented worked case {tag}" in block


@pytest.mark.parametrize("tag", ["p6", "q7"])
def test_a_worked_case_is_in_no_turn_and_comes_whole_when_its_kernel_is_opened(monkeypatch, tag):
    monkeypatch.setattr(kp, "base_kernel_id", lambda: "kernel:base")
    pack = _pack(_entry(tag), _entry(tag + "r", kind="rule_of_thumb"))
    block = kp.teaching_block({"kernel:invented": pack}, {})
    assert f"invented worked case {tag}r" in block
    assert f"k.craft.{tag}\n" not in block and f"invented worked case {tag}\n" not in block + "\n"
    opened = "\n".join(kp.kernel_teaching(pack, {}))
    assert f"- k.craft.{tag}\n  kind: example\n  text: invented worked case {tag}" in opened


@pytest.mark.parametrize("tag", ["m3", "n4"])
def test_the_teaching_block_is_empty_when_no_entry_is_approved(monkeypatch, tag):
    monkeypatch.setattr(kp, "base_kernel_id", lambda: "kernel:base")
    assert kp.teaching_block({"kernel:invented": _pack(_entry(tag, approved=False))}, {}) == ""
