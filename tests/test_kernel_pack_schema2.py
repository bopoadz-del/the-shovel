"""kernel-pack/2: the layout's new parts are accepted by the schema, read by
no one yet. Each decision is tested on two different inputs and has a
negative case."""
import copy

import pytest

from app.agents.driver import kernel_packs as kp


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


NEW_PARTS = [
    ("point_of_view", {"name": "x", "line": "One line."}, {"name": "x"}),
    ("point_of_view", {"name": "y", "line": "Another line."}, {"line": "No name."}),
    ("guidance", "Working guidance.", ""),
    ("guidance", "Other guidance.", 5),
    ("rules", ["One rule.", "Another rule."], "one long text"),
    ("rules", ["Only rule."], [""]),
    ("links", [{"to": "kernel:contracts", "when": "w", "carry": "c"}], [{"to": "kernel:contracts"}]),
    ("links", [{"to": "kernel:qaqc", "when": "w2", "carry": "c2"}], [{"to": "bad id", "when": "w", "carry": "c"}]),
    ("sources", {"context": ["a"], "verification": "v", "failure_policy": "f"}, {"context": "a"}),
    ("sources", {"verification": "v2"}, {"unknown": "x"}),
    ("rag", [{"id": "tool:t1", "fingerprint": "sha256:0123456789abcdef", "stage": 50,
              "approved": False, "purpose": "p"}],
     [{"id": "tool:t1", "fingerprint": "sha256:0123456789abcdef", "approved": False, "purpose": "p"}]),
    ("rag", [{"id": "rag:t2", "fingerprint": "sha256:fedcba9876543210", "stage": 10,
              "approved": False, "purpose": "p", "question_kinds": ["q"]}],
     [{"id": "rag:t2", "fingerprint": "sha256:fedcba9876543210", "stage": 7, "approved": False, "purpose": "p"}]),
    ("craft", [{"id": "k.craft.001", "kind": "trick", "text": "t", "source": "s", "date": "2026-12-06",
                "validated": False, "validated_by": None, "validated_on": None, "stage": 50,
                "approved": False}],
     [{"id": "k.craft.001", "kind": "gossip", "text": "t", "source": "s", "date": "2026-12-06",
       "validated": False, "stage": 50, "approved": False}]),
    ("craft", [{"id": "k.craft.002", "kind": "note", "text": "n", "source": "s2", "date": "2026-12-07",
                "validated": True, "validated_by": "o", "validated_on": "2026-12-08", "stage": 100,
                "approved": False}],
     [{"id": "k.craft.002", "kind": "note", "text": "n", "source": "s", "date": "6 Dec",
       "validated": False, "stage": 50, "approved": False}]),
]


def _pack(shipped, kernel="kernel:quantities"):
    return copy.deepcopy(shipped[kernel])


@pytest.mark.parametrize("part,good,bad", NEW_PARTS)
def test_a_new_part_is_accepted_when_well_formed_and_refused_when_not(shipped, part, good, bad):
    ok = _pack(shipped)
    ok["schema"] = "kernel-pack/2"
    ok[part] = good
    assert kp.schema_problems(ok) == []
    off = _pack(shipped)
    off["schema"] = "kernel-pack/2"
    off[part] = bad
    assert any(p.startswith(part) for p in kp.schema_problems(off))


@pytest.mark.parametrize("version,ok", [("kernel-pack/1", True), ("kernel-pack/2", True),
                                        ("kernel-pack/3", False), ("kernel-pack/0", False)])
def test_only_schema_one_and_two_are_named(shipped, version, ok):
    pack = _pack(shipped)
    pack["schema"] = version
    assert (kp.schema_problems(pack) == []) is ok


@pytest.mark.parametrize("kernel", ["kernel:quantities", "kernel:commercial"])
def test_a_part_the_schema_does_not_name_is_still_refused(shipped, kernel):
    pack = _pack(shipped, kernel)
    pack["notes"] = "free text"
    assert any(p.startswith("pack: Additional properties") for p in kp.schema_problems(pack))


@pytest.mark.parametrize("stage,ok", [(10, True), (50, True), (100, True), (7, False), ("10", False)])
def test_a_line_may_carry_a_stage_of_the_three(shipped, stage, ok):
    pack = _pack(shipped)
    pack["formulas"][0]["stage"] = stage
    assert (kp.schema_problems(pack) == []) is ok


@pytest.mark.parametrize("field,value", [("when_not", "w"), ("done_when", "d"), ("steps", ["a", "b"]),
                                         ("refusals", ["r"]), ("question_kinds", ["q"]),
                                         ("informs", ["formula:x"]),
                                         ("fed_by", [{"id": "tool:a", "what": "w"}]),
                                         ("example", {"given": "g", "result": "r"})])
def test_a_line_may_carry_the_teaching_fields_of_schema_two(shipped, field, value):
    pack = _pack(shipped)
    pack["formulas"][0][field] = value
    assert kp.schema_problems(pack) == []


@pytest.mark.parametrize("kernel", ["kernel:quantities", "kernel:commercial"])
def test_the_loader_reads_nothing_of_the_new_parts(shipped, entries, kernel):
    plain = _pack(shipped, kernel)
    full = _pack(shipped, kernel)
    full["schema"] = "kernel-pack/2"
    # A part the schema declares as a line part (rag) is read by design:
    # test_rag_part_reaches holds it. This test holds every other new part.
    # Craft is read only where an entry is switched on (test_craft_reaches
    # holds that), so the new entries, switched off, go beside the pack's own.
    for part, good, _bad in NEW_PARTS[::2]:
        if part == "craft":
            full[part] = list(plain.get(part) or []) + good
        elif part not in kp.LINE_PARTS:
            full[part] = good
    assert kp.problems(full, entries) == kp.problems(plain, entries) == []
    assert kp.approved_lines(full, entries) == kp.approved_lines(plain, entries)
    assert kp.stale(full, entries) == kp.stale(plain, entries)
    assert kp.teaching_block({kernel: full}, entries) == kp.teaching_block({kernel: plain}, entries)
    assert kp.teaching_block({kernel: plain}, entries).strip()
