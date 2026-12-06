"""Every turn, hat or no hat, carries every kernel pack's approved, non-stale
lines (id, purpose, each neighbour and the difference) and approved chains,
grouped under the pack's kernel id; choosing a hat adds only its guidance,
and a second hat removes nothing. Every pack here is a copy of a shipped
pack with the approved flag set by the test, so each rule is checked both
ways on two different lines."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from app.agents.driver import context, kernel_packs as kp, llm, loop


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


def _fresh(pack, entries, approved=()):
    """A copy whose every line carries the fingerprint of its words and code
    facts now (nothing stale), approved exactly when ``part/id`` is in
    ``approved``."""
    out = copy.deepcopy(pack)
    kp.stamp(out, entries)
    assert kp.stale(out, entries) == []
    for part, line in kp._lines(out):
        line["approved"] = f"{part}/{line['id']}" in approved
    return out


def _sound_chains(pack, entries):
    return [f"chains/{c['id']}" for c in pack.get("chains") or [] if not kp.example_problems(c, entries)]


def _two_packs(shipped, entries):
    """Two packs, each with a sound chain and a line with a neighbour."""
    found = []
    for kid, pack in sorted(shipped.items()):
        lines = [f"{p}/{x['id']}" for p in kp.LINE_PARTS for x in pack.get(p) or []
                 if x.get("not_to_be_confused_with")]
        chains = _sound_chains(pack, entries)
        if lines and chains:
            found.append((kid, pack, lines[0], chains[0]))
        if len(found) == 2:
            return found
    pytest.skip("no two shipped packs with a sound chain and a line with a neighbour")


def _marker(key):
    return f"- {key.split('/', 1)[1]}:"


@pytest.mark.parametrize("which", [0, 1])
def test_line_text_is_the_pack_words_in_full(shipped, which):
    lines = [x for pack in shipped.values() for p in kp.LINE_PARTS for x in pack.get(p) or []
             if x.get("not_to_be_confused_with")][:2]
    assert len(lines) == 2
    for line in (lines[which],):
        text = kp.line_text(line)
        assert text.startswith(f"- {line['id']}: {line['purpose']}")
        for n in line["not_to_be_confused_with"]:
            assert f"  not to be confused with {n['id']}: {n['difference']}" in text


def test_only_approved_lines_and_chains_are_sent_each_way(shipped, entries):
    (k1, p1, l1, c1), (k2, p2, l2, c2) = _two_packs(shipped, entries)
    for on in ({l1, c2}, {c1, l2}):
        block = kp.teaching_block({k1: _fresh(p1, entries, on), k2: _fresh(p2, entries, on)}, entries)
        for key in (l1, c1, l2, c2):
            assert (_marker(key) in block) is (key in on), key
    every = {l1, c1, l2, c2}
    block = kp.teaching_block({k1: _fresh(p1, entries, every), k2: _fresh(p2, entries, every)}, entries)
    assert all(_marker(k) in block for k in every)
    # Grouped under the kernel id: each pack's lines come after its own heading.
    assert block.index(f"\n{k1}\n") < block.index(_marker(l1))
    assert block.index(f"\n{k2}\n") < block.index(_marker(l2))


@pytest.mark.parametrize("swap", [False, True])
def test_nothing_approved_sends_nothing(shipped, entries, swap):
    first, second = _two_packs(shipped, entries)
    (k1, p1, _, _), (k2, p2, l2, _) = (second, first) if swap else (first, second)
    assert kp.teaching_block({k1: _fresh(p1, entries), k2: _fresh(p2, entries)}, entries) == ""
    assert kp.teaching_block({}, entries) == ""
    # One pack letting nothing through adds no heading.
    block = kp.teaching_block({k1: _fresh(p1, entries), k2: _fresh(p2, entries, {l2})}, entries)
    assert f"\n{k1}\n" not in block and f"\n{k2}\n" in block


@pytest.mark.parametrize("ahead", ["kernel:", "kernel:aaa"])
def test_the_base_pack_comes_first(shipped, entries, ahead):
    """Base first whatever the other packs are called: one test pack's id
    sorts before the base pack's id."""
    base = kp.base_kernel_id()
    assert ahead < base
    (_, p1, l1, _), _ = _two_packs(shipped, entries)
    other = _fresh(p1, entries, {l1})
    block = kp.teaching_block({ahead: other, base: other}, entries)
    assert block.index(f"\n{base}\n") < block.index(f"\n{ahead}\n")


def test_stale_approved_line_is_not_sent(shipped, entries):
    (k1, p1, l1, c1), _ = _two_packs(shipped, entries)
    for target, other in ((l1, c1), (c1, l1)):
        pack = _fresh(p1, entries, {l1, c1})
        part, lid = target.split("/", 1)
        line = next(x for x in pack[part] if x["id"] == lid)
        line["purpose"] += " Reworded without a new stamp."
        block = kp.teaching_block({k1: pack}, entries)
        assert _marker(target) not in block
        assert _marker(other) in block


def _two_hats():
    hats = [h["discipline"] for h in context.hats() if context.hat_guidance(h["discipline"])]
    assert len(hats) >= 2
    return hats[0], hats[1]


def test_every_turn_carries_the_same_teaching_hat_or_no_hat(monkeypatch, shipped, entries):
    (k1, p1, l1, c1), (k2, p2, l2, c2) = _two_packs(shipped, entries)
    every = {l1, c1, l2, c2}
    packs = {k1: _fresh(p1, entries, every), k2: _fresh(p2, entries, every)}
    monkeypatch.setattr(kp, "load", lambda root=None: packs)
    a, b = _two_hats()
    teaching = kp.teaching_block(packs, entries)
    for hat in (None, a, b, [a, b]):
        content = context.system_message(None, None, hat)["content"]
        assert teaching in content
        assert all(_marker(k) in content for k in every)
    # The teaching is in the static lead: before any hat's guidance.
    worn = context.system_message(None, None, [a, b])["content"]
    assert worn.index(teaching) < worn.index(f"You are wearing the {a} hat.")


def test_every_worn_hat_keeps_its_guidance():
    a, b = _two_hats()
    for first, second in ((a, b), (b, a)):
        both = context.system_message(None, None, [first, second])["content"]
        assert f"You are wearing the {first} hat." in both
        assert f"You are wearing the {second} hat." in both
        assert both.index(f"the {first} hat.") < both.index(f"the {second} hat.")
        one = context.system_message(None, None, first)["content"]
        assert f"You are wearing the {second} hat." not in one
    assert "You are wearing the" not in context.system_message(None, None, None)["content"]
    assert "You are wearing the" not in context.system_message(None, None, [])["content"]


@pytest.mark.parametrize("fault", ["broken pack", "unreadable file"])
def test_unloadable_packs_send_no_teaching(monkeypatch, fault):
    def boom(root=None):
        raise kp.KernelPackError(fault)

    monkeypatch.setattr(kp, "load", boom)
    assert context.pack_teaching() == ""
    assert "Approved kernel teaching" not in context.system_message(None, None, _two_hats()[0])["content"]


# -- the loop: a second select_hat removes nothing ----------------------------------

def _call(name, args, cid):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _turn(monkeypatch, chosen):
    """Run one scripted turn that calls select_hat once per name in
    ``chosen``, then answers; the system message the model saw each round."""
    from app.agents.runtime import Agent

    replies = [{"content": "", "tool_calls": [_call("select_hat", {"hat": h}, f"c{i}")]}
               for i, h in enumerate(chosen)] + [{"content": "Done."}]
    seen = []

    async def fake_stream(agent, messages, offered, model="", timeout=120.0):
        seen.append(messages[0]["content"])
        yield "done", {"status": "success", "message": replies.pop(0)}

    monkeypatch.setattr(llm, "stream", fake_stream)
    agent = Agent(name="driver-probe", description="probe", system_prompt="", allowed_blocks=[])

    async def go():
        return [e async for e in loop.stream(agent, user_message="Which hats?", project_id="synthetic-proj")]
    end = asyncio.run(go())[-1]
    return seen, end


@pytest.mark.parametrize("order", [0, 1])
def test_a_second_select_hat_keeps_the_first_hats_guidance(monkeypatch, order):
    a, b = _two_hats()
    for first, second in (((a, b), (b, a))[order],):
        seen, end = _turn(monkeypatch, [first, second])
        assert end["hat"] == second
        assert f"the {first} hat." in seen[1] and f"the {second} hat." not in seen[1]
        assert f"the {first} hat." in seen[2] and f"the {second} hat." in seen[2]
        teaching = context.pack_teaching()
        assert teaching and all(teaching in s for s in seen)
    # Choosing the same hat twice carries its guidance once.
    seen, _ = _turn(monkeypatch, [a, a])
    assert seen[2].count(f"You are wearing the {a} hat.") == 1


# -- a fingerprint is not an approval: the catalogue entry is untouched too ------------

def _two_teaching_lines(shipped, entries):
    """Two pack lines (formula / knowledge / skill) that would change their
    entry if approved: the entry has no ``when_to_use`` of its own yet."""
    found = []
    for kid, pack in sorted(shipped.items()):
        for part in kp.LINE_PARTS:
            for line in pack.get(part) or []:
                entry = entries.get(line["id"])
                if entry is None or entry.get("when_to_use") or not line["purpose"].strip():
                    continue
                found.append((kid, part, line["id"]))
                if len(found) == 2:
                    return found
    pytest.skip("no shipped pack has two teaching lines for an untaught entry")


@pytest.mark.parametrize("which", [0, 1])
def test_unapproved_teaching_line_with_current_fingerprint_is_not_applied(shipped, entries, which):
    from app.agents.driver import catalogue_files

    basis = list(entries.values())
    for kid, part, lid in (_two_teaching_lines(shipped, entries)[which],):
        for approved in (False, True):
            fresh = _fresh(shipped[kid], entries)
            for p in kp.LINE_PARTS:
                for line in fresh.get(p) or []:
                    line["approved"] = approved and p == part and line["id"] == lid
            line = next(x for x in fresh[part] if x["id"] == lid)
            assert line["fingerprint"] == kp.line_fingerprint(entries, part, line)
            got = {e["id"]: e for e in catalogue_files.apply_pack_lines(basis, {kid: fresh})}[lid]
            if approved:
                assert got["when_to_use"] == line["purpose"].strip()
            else:
                assert got["when_to_use"] == entries[lid]["when_to_use"]
                assert got["for"] == entries[lid]["for"]
