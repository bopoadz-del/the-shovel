"""A turn carries the base pack's approved chains, hat or no hat, and the
chosen hat's pack adds its own approved chains. Every pack here is built
by the test from a shipped pack's copy, with the approved flag set by the
test, so the rule is checked both ways on two different chains."""
from __future__ import annotations

import copy

import pytest

from app.agents.driver import context, kernel_packs as kp


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


def _with_chains(pack, approved_ids):
    out = copy.deepcopy(pack)
    for chain in out["chains"]:
        chain["approved"] = chain["id"] in approved_ids
    return out


def _two_chains(shipped, entries, skip=()):
    """A pack with two chains whose example figures hold (so only the flag
    decides)."""
    for kid, pack in sorted(shipped.items()):
        if kid in skip:
            continue
        good = [c for c in pack.get("chains") or []
                if not kp.example_problems(c, entries)
                and f"chains/{c['id']}" not in kp.stale(pack, entries)]
        if len(good) >= 2:
            return kid, pack, good[0]["id"], good[1]["id"]
    pytest.skip("no shipped pack has two sound chains")


def test_only_approved_chains_are_sent_each_way(shipped, entries):
    kid, pack, a, b = _two_chains(shipped, entries)
    for on, off in ((a, b), (b, a)):
        block = kp.chains_block(kid, {kid: _with_chains(pack, {on})}, entries)
        assert f"- {on}:" in block
        assert f"- {off}:" not in block
    both = kp.chains_block(kid, {kid: _with_chains(pack, {a, b})}, entries)
    assert f"- {a}:" in both and f"- {b}:" in both


@pytest.mark.parametrize("skip_base", [False, True])
def test_no_approved_chain_sends_nothing(shipped, entries, skip_base):
    skip = (kp.base_kernel_id(),) if skip_base else ()
    kid, pack, _, _ = _two_chains(shipped, entries, skip=skip)
    assert kp.chains_block(kid, {kid: _with_chains(pack, set())}, entries) == ""
    assert kp.chains_block("kernel:no_such_pack", {kid: pack}, entries) == ""
    assert kp.chains_block(kid, {kid: {**_with_chains(pack, set()), "chains": []}}, entries) == ""


def test_stale_approved_chain_is_not_sent(shipped, entries):
    kid, pack, a, b = _two_chains(shipped, entries)
    for target in (a, b):
        changed = _with_chains(pack, {a, b})
        for chain in changed["chains"]:
            if chain["id"] == target:
                chain["purpose"] = chain["purpose"] + " Reworded without a new stamp."
        block = kp.chains_block(kid, {kid: changed}, entries)
        assert f"- {target}:" not in block
        other = b if target == a else a
        assert f"- {other}:" in block


def test_chain_text_names_steps_links_and_figures(shipped, entries):
    kid, pack, a, b = _two_chains(shipped, entries)
    for cid in (a, b):
        chain = next(c for c in pack["chains"] if c["id"] == cid)
        text = kp.chain_text(chain)
        for n, step in enumerate(chain["steps"]):
            assert f"step {n}: {step['formula']}(" in text
            for name, value in step["inputs"].items():
                if isinstance(value, dict):
                    assert f"{name}=step {value['from']['step']}'s {value['from']['output']}" in text
        for fig in chain["example"]:
            assert f"step {fig['step']} {fig['output']} = {fig['value']}" in text


@pytest.mark.parametrize("hat,expected", [
    ("planning", "kernel:planning"),
    ("design", "kernel:design"),
    (" design ", "kernel:design"),
    (None, None),
    ("", None),
    ("   ", None),
    (7, None),
])
def test_hat_kernel_id(hat, expected):
    assert kp.hat_kernel_id(hat) == expected


def test_base_hat_adds_nothing_beyond_base():
    assert kp.hat_kernel_id(kp.base_kernel_id().split(":", 1)[1]) is None


def _set_packs(monkeypatch, packs):
    monkeypatch.setattr(kp, "load", lambda root=None: packs)


def test_turn_carries_base_always_and_hat_pack_when_chosen(monkeypatch, shipped, entries):
    base_id = kp.base_kernel_id()
    kid, pack, a, b = _two_chains(shipped, entries, skip=(base_id,))
    hat = kid.split(":", 1)[1]
    # Base pack approves a (from the chosen pack's chains, re-homed), the hat's pack approves b.
    base_pack = {**_with_chains(pack, {a}), "kernel": base_id}
    hat_pack = _with_chains(pack, {b})
    _set_packs(monkeypatch, {base_id: base_pack, kid: hat_pack})
    no_hat = context.system_message(None, None, None)["content"]
    assert f"- {a}:" in no_hat
    assert f"- {b}:" not in no_hat
    worn = context.system_message(None, None, hat)["content"]
    assert f"- {a}:" in worn and f"- {b}:" in worn
    assert worn.index(f"- {a}:") < worn.index(f"- {b}:")
    # Another hat does not get this pack's chains.
    others = [h["discipline"] for h in context.hats() if h["discipline"] != hat]
    assert others
    other = context.system_message(None, None, others[0])["content"]
    assert f"- {a}:" in other and f"- {b}:" not in other


@pytest.mark.parametrize("hat,fault", [("planning", "broken pack"), ("design", "unreadable file")])
def test_unloadable_packs_send_no_chains(monkeypatch, hat, fault):
    def boom(root=None):
        raise kp.KernelPackError(fault)

    monkeypatch.setattr(kp, "load", boom)
    for kid in (kp.base_kernel_id(), f"kernel:{hat}"):
        assert context.pack_chains(kid) == ""
    assert "Approved worked chains" not in context.system_message(None, None, hat)["content"]


# -- the owed negative: a fingerprint is not an approval ----------------------------

def _fresh(pack, entries):
    """A copy whose every line carries the fingerprint of its words and code
    facts now, so nothing in it is stale and only ``approved`` decides."""
    out = copy.deepcopy(pack)
    kp.stamp(out, entries)
    assert kp.stale(out, entries) == []
    return out


@pytest.mark.parametrize("which", [0, 1])
def test_unapproved_chain_with_current_fingerprint_is_not_sent(shipped, entries, which):
    kid, pack, a, b = _two_chains(shipped, entries)
    for off, on in (((a, b), (b, a))[which],):
        fresh = _fresh(pack, entries)
        for chain in fresh["chains"]:
            chain["approved"] = chain["id"] == on
        held = next(c for c in fresh["chains"] if c["id"] == off)
        assert held["fingerprint"] == kp.line_fingerprint(entries, "chains", held)
        block = kp.chains_block(kid, {kid: fresh}, entries)
        assert f"- {off}:" not in block
        assert f"- {on}:" in block
        assert f"chains/{off}" not in kp.approved_lines(fresh, entries)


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
