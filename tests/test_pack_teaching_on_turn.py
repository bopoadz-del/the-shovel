"""Every turn, hat or no hat, carries every kernel pack's approved, non-stale
lines that the message carries (``kernel_packs.in_the_message``: id, purpose,
each neighbour and the difference) and approved chains, grouped under the
pack's kernel id, in the static lead: after the standing rules and before the
table of contents and the user's point of view. An approved line that opens
on lookup (a formula line) is in no turn and comes whole when its kernel is
opened. Every pack here is a copy of a shipped
pack with the approved flag set by the test, so each rule is checked both
ways on two different lines."""
from __future__ import annotations

import asyncio
import copy
import json

import pytest

from app.agents.driver import context, kernel_packs as kp, llm, loop


@pytest.fixture(autouse=True)
def _no_sheets(monkeypatch):
    """These tests are about approval, staleness and grouping, not about
    where a line reaches: with no teaching sheets every approved line,
    whatever its stage, is every-turn teaching. Where a line reaches by
    stage and subject sheet is tested in tests/test_teaching_sheets.py."""
    from app.agents.driver import sheets
    layout = dict(sheets.load(), sheets=[])
    monkeypatch.setattr(sheets, "load", lambda *a, **k: layout)


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


def _fresh(pack, entries, approved=()):
    """A copy whose every line carries the fingerprint of its words and code
    facts now (nothing stale), approved exactly when ``part/id`` is in
    ``approved``. A craft entry carries no fingerprint and is switched the
    same way, as ``craft/id``."""
    out = copy.deepcopy(pack)
    kp.stamp(out, entries)
    assert kp.stale(out, entries) == []
    for part, line in kp._lines(out):
        line["approved"] = f"{part}/{line['id']}" in approved
    for entry in out.get("craft") or []:
        entry["approved"] = f"craft/{entry['id']}" in approved
    return out


def _sound_chains(pack, entries):
    return [f"chains/{c['id']}" for c in pack.get("chains") or [] if not kp.example_problems(c, entries)]


def _carried_anywhere(part, line):
    """A line every turn's message carries whichever kernel its pack is
    filed under (these tests file a pack's copy under other kernel ids)."""
    return all(kp.in_the_message(kid, part, line) for kid in (kp.base_kernel_id(), "kernel:not-the-base"))


def _two_packs(shipped, entries):
    """Two packs, each with a sound chain and a line with a neighbour that
    the message carries."""
    found = []
    for kid, pack in sorted(shipped.items()):
        lines = [f"{p}/{x['id']}" for p in kp.LINE_PARTS for x in pack.get(p) or []
                 if x.get("not_to_be_confused_with") and _carried_anywhere(p, x)]
        chains = _sound_chains(pack, entries)
        if lines and chains:
            found.append((kid, pack, lines[0], chains[0]))
        if len(found) == 2:
            return found
    pytest.fail("no two shipped packs with a sound chain and a carried line with a neighbour")


def _marker(key):
    return f"- {key.split('/', 1)[1]}:"


def _with_steps(shipped, keys):
    """``keys`` plus the formula line of every step of each chain in it. A
    chain is on only when every step is on (owner's policy 12 Dec 2026, P8):
    a switched-on chain with an off step is held, not taught."""
    out = set(keys)
    for pack in shipped.values():
        for chain in pack.get("chains") or []:
            if f"chains/{chain['id']}" in keys:
                out |= {f"formulas/{step['formula']}" for step in chain["steps"]}
    return out


def _steps_of(shipped, *chain_keys):
    return _with_steps(shipped, set(chain_keys)) - set(chain_keys)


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


@pytest.mark.parametrize("which", [0, 1])
def test_chain_text_names_steps_links_and_figures(shipped, entries, which):
    chains = [c for _k, pack, _l, cid in _two_packs(shipped, entries)
              for c in pack["chains"] if f"chains/{c['id']}" == cid]
    assert len(chains) == 2 and chains[0]["id"] != chains[1]["id"]
    chain = chains[which]
    text = kp.chain_text(chain)
    assert text.startswith(f"- {chain['id']}: {chain['purpose']}")
    linked = 0
    for n, step in enumerate(chain["steps"]):
        assert f"step {n}: {step['formula']}(" in text
        for name, value in step["inputs"].items():
            if isinstance(value, dict):
                linked += 1
                assert f"{name}=step {value['from']['step']}'s {value['from']['output']}" in text
            else:
                assert f"{name}={json.dumps(value, default=str)}" in text
    assert linked
    assert chain["example"]
    for fig in chain["example"]:
        assert f"step {fig['step']} {fig['output']} = {fig['value']}" in text
    bare = dict(chain, example=[])
    assert "gives:" not in kp.chain_text(bare)
    # the verified-by line follows the figures, so the bare chain keeps it last
    verified = f"\n  verified by: {chain['verified_by']}" if chain.get("verified_by") else ""
    assert kp.chain_text(bare) == text.split("\n  gives:")[0] + verified
    words = {"steps": [dict(chain["steps"][0], inputs={"basis": f"as {chain['id']}", "rate": [1, 2]})]}
    assert f'basis="as {chain["id"]}", rate=[1, 2])' in kp.chain_text(dict(bare, **words))


def test_only_approved_lines_and_chains_are_sent_each_way(shipped, entries):
    (k1, p1, l1, c1), (k2, p2, l2, c2) = _two_packs(shipped, entries)
    # the two lines checked are not steps of the chains, whose steps are on
    # whenever the chain is (a chain with an off step is held)
    assert not {l1, l2} & _steps_of(shipped, c1, c2)
    for on in ({l1, c2}, {c1, l2}):
        with_steps = _with_steps(shipped, on)
        block = kp.teaching_block({k1: _fresh(p1, entries, with_steps),
                                   k2: _fresh(p2, entries, with_steps)}, entries)
        for key in (l1, c1, l2, c2):
            assert (_marker(key) in block) is (key in on), key
    every = _with_steps(shipped, {l1, c1, l2, c2})
    packs = {k1: _fresh(p1, entries, every), k2: _fresh(p2, entries, every)}
    block = kp.teaching_block(packs, entries)
    assert all(_marker(k) in block for k in (l1, c1, l2, c2))
    # The chains' steps are approved formula lines: they open on lookup, so
    # no turn carries them, and each comes whole when its kernel is opened.
    steps = _steps_of(shipped, c1, c2)
    assert steps
    opened = "\n".join(t for pack in packs.values() for t in kp.kernel_teaching(pack, entries))
    for key in steps:
        assert f"\n{_marker(key)}" not in block, key
        assert f"{_marker(key)}" in opened, key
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
    assert l1 not in _steps_of(shipped, c1)
    for target, other in ((l1, c1), (c1, l1)):
        pack = _fresh(p1, entries, _with_steps(shipped, {l1, c1}))
        part, lid = target.split("/", 1)
        line = next(x for x in pack[part] if x["id"] == lid)
        line["purpose"] += " Reworded without a new stamp."
        block = kp.teaching_block({k1: pack}, entries)
        assert _marker(target) not in block
        assert _marker(other) in block


def _two_hats():
    hats = [h["discipline"] for h in context.hats() if context.point_of_view(h["discipline"])]
    assert len(hats) >= 2
    return hats[0], hats[1]


def test_every_turn_carries_the_same_teaching_hat_or_no_hat(monkeypatch, shipped, entries):
    (k1, p1, l1, c1), (k2, p2, l2, c2) = _two_packs(shipped, entries)
    every = {l1, c1, l2, c2}
    on = _with_steps(shipped, every)  # a chain is taught only with its steps on
    packs = {k1: _fresh(p1, entries, on), k2: _fresh(p2, entries, on)}
    monkeypatch.setattr(kp, "load", lambda root=None: packs)
    a, b = _two_hats()
    teaching = kp.teaching_block(packs, entries)
    for hat in (None, a, b):
        content = context.system_message(None, None, hat)["content"]
        assert teaching in content
        assert all(_marker(k) in content for k in every)
        # The teaching is in the static lead: after the rules, before the
        # table of contents and before the worn hat's point-of-view line.
        assert content.index("Standing rules") < content.index(teaching) < content.index("Table of contents")
        if hat:
            assert content.index(teaching) < content.index(context.POINT_OF_VIEW_HEAD)


@pytest.mark.parametrize("fault", ["broken pack", "unreadable file"])
def test_unloadable_packs_send_no_teaching(monkeypatch, fault):
    def boom(root=None):
        raise kp.KernelPackError(fault)

    monkeypatch.setattr(kp, "load", boom)
    assert context.pack_teaching() == ""
    assert "Approved kernel teaching" not in context.system_message(None, None, _two_hats()[0])["content"]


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


# -- lookup by kernel id: the same teaching the turn carries, chains included --------

def _chain(pack, key):
    return next(c for c in pack["chains"] if f"chains/{c['id']}" == key)


@pytest.mark.parametrize("which", [0, 1])
def test_lookup_of_a_kernel_id_returns_its_teaching_whole(monkeypatch, shipped, entries, which):
    from app.agents.driver import catalogue

    pair = _two_packs(shipped, entries)
    (k1, p1, l1, c1), (k2, p2, l2, c2) = pair if which == 0 else pair[::-1]
    own = f"kernel:invented-{which}"  # a pack whose kernel is no discipline's
    # A chain is taught only with every step on (P8), so the steps go on too.
    steps = _steps_of(shipped, c1, c2)
    packs = {k1: _fresh(p1, entries, {l1, c1} | steps), k2: _fresh(p2, entries, {c2} | steps),
             own: _fresh(p1, entries, {c1})}
    monkeypatch.setattr(kp, "load", lambda *a, **k: packs)
    catalogue._CACHE.clear()
    try:
        [mine] = catalogue.lookup([own])["entries"]
        assert mine["id"] == own and mine["teaching"] == [kp.chain_text(_chain(p1, c1))]
        block = kp.teaching_block(packs, entries)
        first = catalogue.lookup([k1])
        [entry] = first["entries"]
        assert first["ok"] and entry["id"] == k1 and entry["kind"] == "kernel"
        assert entry["teaching"] == kp.kernel_teaching(packs[k1], entries)
        assert kp.chain_text(_chain(p1, c1)) in entry["teaching"]
        assert any(t.startswith(_marker(l1)) for t in entry["teaching"])
        # word for word as the turn says it; a formula line is in the opened
        # kernel only, whole
        carried = [t for t in entry["teaching"]
                   if not any(t == kp.line_text(x) for x in packs[k1]["formulas"])]
        assert carried and len(carried) < len(entry["teaching"])
        assert all(t in block for t in carried)
        assert all(t not in block for t in entry["teaching"] if t not in carried)
        assert kp.chain_text(_chain(p2, c2)) not in entry["teaching"]
        [second] = catalogue.lookup([k2])["entries"]
        assert second["teaching"] == kp.kernel_teaching(packs[k2], entries)
        assert kp.chain_text(_chain(p2, c2)) in second["teaching"]
        assert not any(t.startswith(_marker(l2)) for t in second["teaching"])  # l2 is not switched on
        # A kernel id is a lookup door, not an index line.
        assert not any(line.startswith(f"{k1} |") for line in catalogue.index_lines())
        # Asked beside an index id, both come back, in the order asked.
        formula = next(e["id"] for e in catalogue.entries() if e["kind"] == "formula")
        assert [e["id"] for e in catalogue.lookup([formula, k2])["entries"]] == [formula, k2]
    finally:
        catalogue._CACHE.clear()


@pytest.mark.parametrize("which", [0, 1])
def test_a_kernel_that_lets_nothing_through_or_does_not_exist_gives_no_teaching(
        monkeypatch, shipped, entries, which):
    from app.agents.driver import catalogue

    pair = _two_packs(shipped, entries)
    (k1, p1, _l1, _c1), (k2, p2, _l2, c2) = pair if which == 0 else pair[::-1]
    packs = {k1: _fresh(p1, entries), k2: _fresh(p2, entries, {c2})}
    monkeypatch.setattr(kp, "load", lambda *a, **k: packs)
    catalogue._CACHE.clear()
    try:
        [silent] = catalogue.lookup([k1])["entries"]
        assert silent["id"] == k1 and "teaching" not in silent
        assert kp.kernel_teaching(packs[k1], entries) == []
        missing = f"{k2}-not-a-kernel"
        result = catalogue.lookup([missing])
        assert not result["ok"] and result["entries"] == [] and result["unknown"] == [missing]
        # Unloadable packs: the kernel ids are still entries, with no teaching.
        def boom(root=None):
            raise kp.KernelPackError("invented fault")
        monkeypatch.setattr(kp, "load", boom)
        catalogue._CACHE.clear()
        held = {e["id"]: e for e in catalogue.kernel_entries()}
        assert all("teaching" not in e for e in held.values())
    finally:
        catalogue._CACHE.clear()


@pytest.mark.parametrize("ids", [[], "   ", [" ", ""], 7, {"ids": ["kernel:x"]}])
def test_a_lookup_naming_no_id_asks_for_ids_and_returns_no_kernel(monkeypatch, shipped, entries, ids):
    """With kernel teaching switched on, a call that names no id is told to
    name ids; no kernel entry rides along. Naming one id is not refused."""
    from app.agents.driver import catalogue

    (k1, p1, l1, c1), _ = _two_packs(shipped, entries)
    monkeypatch.setattr(kp, "load", lambda *a, **k: {k1: _fresh(p1, entries, {l1, c1})})
    catalogue._CACHE.clear()
    try:
        result = catalogue.lookup(ids)
        assert result["ok"] is False and "entries" not in result
        assert result["error"].startswith("Name the entry ids")
        assert catalogue.lookup(f" {k1} ")["entries"][0]["id"] == k1  # a stray space is not a new id
    finally:
        catalogue._CACHE.clear()


@pytest.mark.parametrize("which", [0, -1])
def test_the_lookup_description_names_the_kernel_door_in_one_sentence(which):
    """catalogue.LOOKUP_SCHEMA: the model is told, once, that the id a turn's
    teaching groups a kernel under can be looked up for that kernel's teaching
    whole; no other sentence of the description speaks of kernels."""
    from app.agents.driver import catalogue

    kid = catalogue.kernel_entries()[which]["id"]
    door = kid.split(":", 1)[0] + ":"
    text = catalogue.LOOKUP_SCHEMA["function"]["description"]
    sentences = [s for s in text.split(". ") if door in s or "kernel" in s.lower()]
    assert len(sentences) == 1, sentences
    assert "teaching whole" in sentences[0]
