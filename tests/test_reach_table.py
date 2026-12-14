"""scripts/reach_table.py: every approved item cut into parts, and each part
found whole, cut or absent in a turn's input. Every input here is built in
the test; nothing reads the shipped catalogue or packs."""
from __future__ import annotations

import importlib.util
import os

import pytest

from app.agents.driver import kernel_packs

_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "reach_table.py")
_spec = importlib.util.spec_from_file_location("reach_table", _PATH)
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)

LONG_A = "Gives the volume of a trench from its length, width and depth, all in metres, never guessed."
LONG_B = "Reads the rows of a priced table one by one and returns each row's own text with its cited page."


def _turn(system, blocks=(), tools=()):
    text = rt.norm(system)
    return {"system": text, "spans": rt.sections(text, list(blocks)), "tools": [(n, rt.norm(t)) for n, t in tools]}


@pytest.mark.parametrize("text", [LONG_A, LONG_B])
def test_whole_cut_and_absent(text):
    whole = _turn("lead\n\n" + text + "\n\ntail")
    assert rt.find(text, whole) == ("whole", "system: system message")
    cut = _turn("lead " + text[:rt.OPENING + 5] + "…")
    assert rt.find(text, cut)[0] == "cut"
    assert rt.find(text, _turn("lead only, nothing of it")) == ("absent", "-")


@pytest.mark.parametrize("text", [LONG_A, LONG_B])
def test_the_opening_alone_is_cut_one_char_short_is_absent(text):
    opening = text[:rt.OPENING].rstrip()
    assert rt.find(text, _turn("x " + opening + "…"))[0] == "cut"
    assert rt.find(text, _turn("x " + opening[:-1]))[0] == "absent"


@pytest.mark.parametrize("text", [LONG_A, LONG_B])
def test_whitespace_is_collapsed_both_sides(text):
    spaced = text.replace(" ", "\n   ", 3)
    assert rt.find(spaced, _turn(text))[0] == "whole"
    assert rt.find(text, _turn(spaced))[0] == "whole"


@pytest.mark.parametrize("name,other", [("index", "rules"), ("rules", "index")])
def test_the_section_is_the_block_holding_the_text(name, other):
    turn = _turn("intro\n\nblock one " + LONG_A + "\n\nblock two " + LONG_B,
                 blocks=[(name, "block one " + LONG_A), (other, "block two " + LONG_B)])
    assert rt.find(LONG_A, turn) == ("whole", f"system: {name}")
    assert rt.find(LONG_B, turn) == ("whole", f"system: {other}")


@pytest.mark.parametrize("text", [LONG_A, LONG_B])
def test_the_narrowest_block_wins(text):
    outer = "outer " + text + " end"
    turn = _turn(outer, blocks=[("outer", outer), ("inner", text)])
    assert rt.find(text, turn)[1] == "system: inner"
    assert rt.section_at(turn["spans"], 0) == "outer"
    assert rt.section_at([], 3) == "system message"


@pytest.mark.parametrize("text,tool", [(LONG_A, "calc"), (LONG_B, "rows")])
def test_a_part_in_a_tool_schema_names_the_tool(text, tool):
    turn = _turn("no teaching here", tools=[("other", "unrelated words"), (tool, "desc " + text)])
    assert rt.find(text, turn) == ("whole", f"tool {tool}")
    turn = _turn("no teaching here", tools=[(tool, "desc " + text[:rt.OPENING + 3])])
    assert rt.find(text, turn) == ("cut", f"tool {tool}")


def _item(kind, text, entry=None):
    return {"kind": kind, "source": "s", "id": f"{kind}:x", "state": "approved", "entry": entry,
            "parts": [("purpose", text)]}


def test_every_turn_some_turns_cut_absent():
    full = {"a": _turn(LONG_A), "b": _turn(LONG_A)}
    some = {"a": _turn(LONG_A), "b": _turn("nothing")}
    cut = {"a": _turn(LONG_A[:50]), "b": _turn(LONG_A)}
    none = {"a": _turn("nothing"), "b": _turn("nothing at all")}
    rows = {k: rt.table([_item("formula", LONG_A)], t)[0] for k, t in
            (("full", full), ("some", some), ("cut", cut), ("none", none))}
    assert rows["full"]["every_turn"] == "whole" and rows["full"]["whole_on"] == ["every turn"]
    assert rows["some"]["every_turn"] == "some turns" and rows["some"]["whole_on"] == ["a"]
    assert rows["cut"]["every_turn"] == "cut" and rows["cut"]["whole_on"] == ["b"]
    assert rows["none"]["every_turn"] == "absent" and rows["none"]["whole_on"] == []
    assert rows["none"]["where"] == [] and rows["full"]["where"] == ["system: system message"]
    assert all(r["lookup"] == "n/a" for r in rows.values())  # no entry id: not looked up


def test_summary_counts_per_kind():
    turns = {"a": _turn(LONG_A)}
    rows = rt.table([_item("formula", LONG_A), _item("formula", LONG_B), _item("skill", LONG_B)], turns)
    s = rt.summary(rows)
    assert s["formula"]["parts"] == 2 and s["formula"]["whole"] == 1 and s["formula"]["absent"] == 1
    assert s["skill"]["parts"] == 1 and s["skill"]["absent"] == 1 and s["skill"]["whole"] == 0


@pytest.mark.parametrize("approved", [True, False])
def test_file_parts_and_unapproved_files_are_not_items(approved):
    doc = {"kind": "formula", "hints": {
        "approved": approved, "purpose": LONG_A, "when_not": "Not for rock.",
        "not_to_be_confused_with": [{"id": "formula:other", "difference": LONG_B}],
        "output_meaning": {"volume": "The bank volume."},
        "links": [{"id": "formula:next", "role": "feeds", "input": "v", "how": "Feeds the haul."}],
        "example": {"inputs": {"l": 2, "w": 3}, "outputs": {"v": 6}}}}
    parts = dict(rt.file_parts(doc))
    assert parts["purpose"] == LONG_A and parts["neighbour formula:other"] == LONG_B
    assert parts["when_not"] == "Not for rock." and parts["output volume"] == "The bank volume."
    assert parts["link feeds formula:next"] == "Feeds the haul."
    assert parts["example given"] == "l = 2, w = 3" and parts["example result"] == "v = 6"
    items = rt.approved_items(files={"formula:x": doc}, packs={}, basis={})
    assert [i["id"] for i in items] == (["formula:x"] if approved else [])


@pytest.mark.parametrize("blank,how", [("  ", LONG_B), (" \t ", LONG_A)])
def test_blank_parts_are_dropped(blank, how):
    doc = {"kind": "rag", "hints": {"approved": True, "purpose": blank, "not_to_be_confused_with": [],
                                    "question_kinds": [{"kind": "k1", "role": "leads", "how": how}]}}
    assert rt.file_parts(doc) == [("question kind k1 (leads)", how)]


def _skill(i, words):
    return {"id": i, "kind": "skill", "name": words, "for": words, "inputs": [], "outputs": [],
            "code": {}, "source": "s"}


@pytest.mark.parametrize("edited", [False, True])
def test_pack_lines_approved_stale_and_unapproved(edited):
    basis = {"skill:a": _skill("skill:a", "first"), "skill:b": _skill("skill:b", "second")}
    line = {"id": "skill:a", "approved": True, "purpose": LONG_A,
            "not_to_be_confused_with": [{"id": "skill:b", "difference": LONG_B}]}
    line["fingerprint"] = kernel_packs.line_fingerprint(basis, "skills", line)
    off = {"id": "skill:b", "approved": False, "purpose": LONG_B, "not_to_be_confused_with": []}
    off["fingerprint"] = kernel_packs.line_fingerprint(basis, "skills", off)
    if edited:
        basis["skill:b"] = _skill("skill:b", "second, changed")
    pack = {"kernel": "kernel:k", "skills": [line, off]}
    items = rt.approved_items(files={}, packs={"kernel:k": pack}, basis=basis)
    assert [(i["id"], i["state"], i["kind"], i["entry"]) for i in items] == [
        ("skills/skill:a", "stale" if edited else "approved", "skill", "skill:a")]
    assert items[0]["parts"] == [("purpose", LONG_A), ("neighbour skill:b", LONG_B)]


@pytest.mark.parametrize("steps", [2, 3])
def test_a_chain_is_its_purpose_and_each_step(steps):
    chain = {"id": "c", "purpose": LONG_A,
             "steps": [{"formula": f"formula:f{n}", "inputs": {"a": n} if n == 0 else
                        {"a": {"from": {"step": n - 1, "output": "out"}}}} for n in range(steps)],
             "example": [{"step": steps - 1, "output": "out", "value": 7}]}
    parts = rt.pack_parts("chains", chain)
    assert parts[0] == ("purpose", LONG_A)
    assert [p[0] for p in parts[1:]] == [f"step {n}" for n in range(steps)] + ["gives"]
    assert parts[-1][1] == f"gives: step {steps - 1} out = 7"
    assert "step 0's out" in parts[2][1]


@pytest.mark.parametrize("text", [LONG_A, LONG_B])
def test_lookup_whole_cut_absent_and_no_entry(monkeypatch, text):
    from app.agents.driver import catalogue

    held = {"formula:whole": {"when_not": "Not to be confused with " + text},
            "formula:cut": {"for": text[:rt.OPENING].rstrip() + "…"},
            "formula:none": {"for": "other words"}}
    monkeypatch.setattr(catalogue, "lookup", lambda ids: {"entries": [held[i] for i in ids]})
    assert rt.in_lookup(text, "formula:whole") == "whole"
    assert rt.in_lookup(text, "formula:cut") == "cut"
    assert rt.in_lookup(text, "formula:none") == "absent"
    assert rt.in_lookup(text, None) == "n/a"


@pytest.mark.parametrize("text", [LONG_A, LONG_B])
def test_forty_characters_mark_a_cut(text):
    # the opening is forty characters (less a trailing space), no fewer
    assert rt.find(text, _turn("x " + text[:40].rstrip() + "…"))[0] == "cut"
    assert rt.find(text, _turn("x " + text[:39].rstrip()[:-1] + "…"))[0] == "absent"


@pytest.mark.parametrize("looked", [["whole", "absent", "whole"], ["cut", "n/a", "whole"]])
def test_summary_counts_whole_on_lookup(looked):
    rows = [{"kind": "rag", "every_turn": "absent", "lookup": seen} for seen in looked]
    assert rt.summary(rows)["rag"]["lookup whole"] == looked.count("whole")
    assert rt.summary(rows)["rag"]["parts"] == 3


# -- a project open and the working sheet's rounds ---------------------------------

def _wire(monkeypatch, profile, notes, memory):
    """The project's own builders give the three per-project blocks; no
    tools are offered, so only the system messages are read."""
    from app.agents.driver import context, tools
    from app.core import shovel_memory

    monkeypatch.setattr(context, "project_profile",
                        lambda pid, uid: profile if pid else "No project is open; answer from general knowledge.")
    monkeypatch.setattr(context, "notes_index", lambda pid: notes if pid else "")
    monkeypatch.setattr(shovel_memory, "current_fingerprint", lambda pid: None)
    monkeypatch.setattr(shovel_memory, "build_context_block",
                        lambda pid, uid, q, current_fingerprint=None, conversation_id=None:
                        memory if pid else None)
    monkeypatch.setattr(tools, "offered", lambda *a, **k: [])


@pytest.mark.parametrize("block,where", [(0, "project profile"), (1, "notes index"), (2, "memory block")])
@pytest.mark.parametrize("text", ["Overhead cable route runs along the north fence line.",
                                  "Basement slab pours wait for the dewatering permit to close."])
def test_a_project_open_turn_names_the_block_and_a_closed_one_misses_it(monkeypatch, text, block, where):
    blocks = ["Project profile\nname: profile filler", "Your notes in this project\n- notes filler",
              "Memory\nmemory filler"]
    blocks[block] += " " + text
    _wire(monkeypatch, *blocks)
    opened = rt.turn_input(None, None, [], project=("p-1", "u-1"))
    assert rt.find(text, opened) == ("whole", f"system: {where}")
    assert rt.find(text, rt.turn_input(None, None, [])) == ("absent", "-")


@pytest.mark.parametrize("memory", [None, ""])
def test_no_memory_block_no_memory_section(monkeypatch, memory):
    _wire(monkeypatch, "Project profile\nname: x", "", memory)
    opened = rt.turn_input(None, None, [], project=("p-2", "u-2"))
    assert not [s for s in opened["spans"] if s[2] == "memory block"]


@pytest.mark.parametrize("question,round_no", [("How deep is the trench run?", 1),
                                               ("What is the pour rate per hour?", 7)])
def test_the_sheet_note_of_a_round_is_read(monkeypatch, question, round_no):
    _wire(monkeypatch, "", "", None)
    turn = rt.turn_input(None, None, [], sheet_round=round_no, question=question)
    assert rt.find(question, turn) == ("whole", f"system: working sheet round {round_no}")
    assert f"This is round {round_no} of" in turn["system"]
    assert rt.find(question, rt.turn_input(None, None, [], question=question)) == ("absent", "-")


@pytest.mark.parametrize("project,rounds,want", [
    (None, [], ["no hat", "a", "b"]),
    (("p", "u"), [2, 5], ["no hat", "a", "b", "project open, no hat", "project open, a",
                          "project open, b", "sheet round 2", "sheet round 5"]),
])
def test_turns_for_names_every_turn(monkeypatch, project, rounds, want):
    seen = []

    def fake(hat, agent, disciplines, proj=None, sheet_round=None, question=rt.QUESTION):
        seen.append((hat, proj, sheet_round))
        return {"hat": hat}

    monkeypatch.setattr(rt, "turn_input", fake)
    assert list(rt.turns_for(None, ["a", "b"], project, rounds)) == want
    assert [s for s in seen if s[2]] == [(None, project, r) for r in rounds]
    assert sum(1 for s in seen if s[1] and not s[2]) == (3 if project else 0)


@pytest.mark.parametrize("text,ceiling,want", [("1,last", 12, [1, 12]), ("3, 3,1", 4, [1, 3]),
                                               ("", 12, []), ("last", 1, [1])])
def test_parse_rounds(text, ceiling, want):
    assert rt.parse_rounds(text, ceiling) == want


@pytest.mark.parametrize("text,ceiling", [("0", 12), ("13", 12), ("2", 1)])
def test_a_round_past_the_ceiling_is_refused(text, ceiling):
    with pytest.raises(ValueError):
        rt.parse_rounds(text, ceiling)


@pytest.mark.parametrize("kernel", ["kernel:k", "kernel:other"])
def test_a_chain_is_looked_up_under_its_kernel(kernel):
    """A chain is no catalogue entry: its lookup column asks for the kernel
    whose pack holds it; a line keeps its own id."""
    basis = {"skill:a": _skill("skill:a", "first")}
    line = {"id": "skill:a", "approved": True, "purpose": LONG_A, "not_to_be_confused_with": []}
    line["fingerprint"] = kernel_packs.line_fingerprint(basis, "skills", line)
    chain = {"id": "chain_x", "approved": True, "fingerprint": "", "purpose": LONG_B,
             "steps": [{"formula": "formula:a", "inputs": {"q": 1}}]}
    pack = {"kernel": kernel, "skills": [line], "chains": [chain]}
    items = rt.approved_items(files={}, packs={kernel: pack}, basis=basis)
    assert {i["id"]: i["entry"] for i in items} == {"skills/skill:a": "skill:a", "chains/chain_x": kernel}


# -- as if a stage were on ----------------------------------------------------------

def _staged_packs():
    def line(i, stage, approved=False):
        out = {"id": i, "approved": approved, "purpose": LONG_A}
        return out if stage is None else {**out, "stage": stage}

    return {kid: {"kernel": kid, "formulas": [line("formula:a", 50), line("formula:b", 100),
                                              line("formula:c", None, True)],
                  "chains": [{"id": "c1", "approved": False}], "rules": [LONG_B]}
            for kid in ("kernel:k", "kernel:other")}


@pytest.mark.parametrize("stage,kernel,on", [(50, None, [True, False, True]), (100, None, [True, True, True]),
                                             (10, None, [False, False, True]),
                                             (100, "kernel:k", [True, True, True])])
def test_switched_turns_on_the_stage_and_less_in_a_copy(stage, kernel, on):
    packs = _staged_packs()
    out = rt.switched(packs, stage, kernel)
    assert [ln["approved"] for ln in out["kernel:k"]["formulas"]] == on
    other = [ln["approved"] for ln in out["kernel:other"]["formulas"]]
    assert other == ([False, False, True] if kernel else on)
    assert out["kernel:k"]["chains"][0]["approved"] is False  # no stage: left as it is
    assert packs == _staged_packs()  # the packs given are not changed


@pytest.mark.parametrize("stage", [50, 100])
def test_as_if_stage_swaps_the_loader_and_puts_it_back(monkeypatch, stage):
    from app.agents.driver import catalogue, context

    monkeypatch.setattr(kernel_packs, "load", lambda root=None: _staged_packs())
    real = kernel_packs.load
    catalogue._CACHE["old"] = context._TEACHING["old"] = "x"
    with pytest.raises(RuntimeError):
        with rt.as_if_stage(stage):
            assert not catalogue._CACHE and not context._TEACHING
            assert kernel_packs.load()["kernel:k"]["formulas"][0]["approved"] is True
            catalogue._CACHE["new"] = context._TEACHING["new"] = "y"
            raise RuntimeError("boom")
    assert kernel_packs.load is real and not catalogue._CACHE and not context._TEACHING


@pytest.mark.parametrize("words", [LONG_A, LONG_B])
def test_line_words_are_every_word_but_the_ids(words):
    line = {"when_not": words, "fed_by": [{"id": "formula:x", "what": "in"}],
            "feeds": [{"id": "formula:y", "what": "out"}], "informs": ["formula:z"],
            "question_kinds": ["q"], "steps": ["s0", "s1"], "refusals": ["r"], "done_when": "d",
            "example": {"given": "g", "result": " "}}
    assert rt.line_words(line) == [
        ("when_not", words), ("fed_by formula:x", "in"), ("feeds formula:y", "out"),
        ("question_kinds 0", "q"), ("steps 0", "s0"), ("steps 1", "s1"), ("refusals 0", "r"),
        ("done_when", "d"), ("example given", "g")]
    assert rt.line_words({}) == []


@pytest.mark.parametrize("every_word", [True, False])
def test_a_line_is_cut_into_every_word_and_every_word_adds_the_staged_parts(every_word):
    pack = {"kernel": "kernel:k", "craft": [{"id": "t", "approved": True, "text": LONG_B}],
            "chains": [], "skills": [{"id": "skill:a", "approved": True, "purpose": LONG_A,
                                      "when_not": LONG_B, "fingerprint": ""}]}
    items = rt.approved_items(files={}, packs={"kernel:k": pack},
                              basis={"skill:a": _skill("skill:a", "first")}, every_word=every_word)
    got = {i["id"]: [p[0] for p in i["parts"]] for i in items}
    assert got == ({"skills/skill:a": ["purpose", "when_not"], "craft/t": ["text"]} if every_word
                   else {"skills/skill:a": ["purpose", "when_not"]})


@pytest.mark.parametrize("kernel,left", [(None, 2), ("kernel:k", 1)])
def test_stage_notes_sizes_and_chains_left_off(kernel, left):
    notes = rt.stage_notes({"a": {"chars": 7}}, {"a": {"chars": 19}}, _staged_packs(), kernel)
    assert "| a | 7 | 19 |" in notes
    assert f"(unapproved, no stage): {left} (" in notes


def _pack_files():
    root = kernel_packs.packs_dir()
    return {n: open(os.path.join(root, n), "rb").read() for n in sorted(os.listdir(root))}


@pytest.mark.parametrize("stage", ["50", "100"])
def test_the_run_writes_no_pack_file_and_leaves_the_plain_run_as_it_was(tmp_path, monkeypatch, stage):
    """Three whole runs of ``main``, kept inside the test time limit: one hat
    is read, and the lookup column (tested on its own above) is not filled."""
    from app.agents.driver import catalogue, context

    one_hat = context.hats()[:1]
    monkeypatch.setattr(context, "hats", lambda: one_hat)
    monkeypatch.setattr(rt, "in_lookup", lambda text, entry_id: "n/a")
    entry = kernel_packs.load()["kernel:commercial"]["formulas"][0]["id"]
    looked = catalogue.lookup([entry])
    before = _pack_files()
    out = {n: str(tmp_path / f"{n}.md") for n in ("plain", "staged", "again")}
    rt.main(["--sheet-rounds", "", "--markdown", out["plain"]])
    rt.main(["--sheet-rounds", "", "--as-if-stage", stage, "--kernel", "commercial", "--markdown", out["staged"]])
    rt.main(["--sheet-rounds", "", "--markdown", out["again"]])
    text = {n: open(p, encoding="utf-8").read() for n, p in out.items()}
    assert _pack_files() == before
    assert catalogue.lookup([entry]) == looked
    assert text["again"] == text["plain"] and "AS IF" not in text["plain"]
    assert f"AS IF stage {stage} were on for kernel:commercial" in text["staged"]
    assert "pack kernel:planning" not in text["staged"]


@pytest.mark.parametrize("argv", [["--kernel", "commercial"], ["--as-if-stage", "50", "--kernel", "nothing"]])
def test_a_kernel_without_a_stage_or_without_a_pack_is_refused(argv):
    with pytest.raises(SystemExit) as stop:
        rt.main(argv)
    assert stop.value.code == 2
