"""A hat's approved worked chains reach the model through
``context.system_message``, rendered from the pack data; nothing else of a
pack does. Every test builds its own packs directory from the shipped packs
and changes one thing; two hats (or two inputs) per decision."""
from __future__ import annotations

import copy
import json
import os

import pytest

from app.agents.driver import context, kernel_packs as kp

HEADING = "Worked chains of the"


@pytest.fixture(scope="module")
def entries():
    return kp._entries()


@pytest.fixture(scope="module")
def shipped():
    return kp.load()


def _use(monkeypatch, tmp_path, packs):
    """Make ``packs`` the only packs the model's context can read."""
    with open(os.path.join(kp.packs_dir(), kp.SCHEMA_FILE), encoding="utf-8") as f:
        (tmp_path / kp.SCHEMA_FILE).write_text(f.read(), encoding="utf-8")
    for pack in packs:
        name = pack["kernel"].split(":", 1)[1] + ".json"
        (tmp_path / name).write_text(json.dumps(pack), encoding="utf-8")
    real = kp.load
    monkeypatch.setattr(kp, "load", lambda root=None: real(str(tmp_path)))


def _approve(entries, chain):
    chain["fingerprint"] = kp.line_fingerprint(entries, "chains", chain)
    chain["approved"] = True
    return chain


def _shown(hat):
    return context.system_message(None, None, hat)["content"]


def _with_skill_first(chain, skill):
    """``chain`` with a skill step put in front: every link and example
    figure moves one step on."""
    out = copy.deepcopy(chain)
    for step in out["steps"]:
        for value in step["inputs"].values():
            if isinstance(value, dict):
                value["from"]["step"] += 1
    for figure in out["example"]:
        figure["step"] += 1
    out["steps"].insert(0, {"skill": skill, "gives": f"what {skill} settles before the figures"})
    return out


@pytest.mark.parametrize("hat, index", [("procurement", 0), ("commercial", 1)])
def test_an_approved_chain_is_shown_whole_and_in_order_and_an_unapproved_one_is_not(
        monkeypatch, tmp_path, shipped, entries, hat, index):
    pack = copy.deepcopy(shipped[f"kernel:{hat}"])
    chosen = _approve(entries, pack["chains"][index])
    other = pack["chains"][1 - index]
    _use(monkeypatch, tmp_path, [pack])
    text = _shown(hat)
    rendered = kp.render_chain(chosen)
    assert f"{HEADING} {hat} hat\n{rendered}" in text
    lines = rendered.splitlines()
    assert len(lines) == len(chosen["steps"]) + 2
    for n, step in enumerate(chosen["steps"], 1):
        assert lines[n].startswith(f"{n}. {step['formula']}(")
    assert other["id"] not in text and other["purpose"] not in text


@pytest.mark.parametrize("hat", ["procurement", "commercial"])
def test_the_shipped_packs_show_no_chain(hat):
    assert HEADING not in _shown(hat)


@pytest.mark.parametrize("hat, elsewhere", [("procurement", "commercial"), ("commercial", "planning")])
def test_a_chain_is_shown_only_under_its_own_hat(monkeypatch, tmp_path, shipped, entries, hat, elsewhere):
    pack = copy.deepcopy(shipped[f"kernel:{hat}"])
    chosen = _approve(entries, pack["chains"][0])
    _use(monkeypatch, tmp_path, [pack])
    assert chosen["id"] not in _shown(elsewhere)
    assert HEADING not in _shown(elsewhere)
    assert chosen["id"] in _shown(hat)


@pytest.mark.parametrize("hat, ghost", [("procurement", "formula:no_such_formula"),
                                        ("commercial", "skill:commercial.zz9")])
def test_a_chain_naming_an_id_the_registry_lacks_is_not_shown_and_the_checker_says_so(
        monkeypatch, tmp_path, shipped, entries, hat, ghost):
    pack = copy.deepcopy(shipped[f"kernel:{hat}"])
    chain = pack["chains"][0]
    if ghost.startswith("skill:"):
        chain = pack["chains"][0] = _with_skill_first(chain, ghost)
    else:
        chain["steps"][0]["formula"] = ghost
    chain["approved"] = True
    _use(monkeypatch, tmp_path, [pack])
    assert chain["id"] not in _shown(hat)
    kind = ghost.split(":")[0]
    assert f"chains/{chain['id']}/steps/0: {ghost!r} is not a catalogue {kind}" in kp.problems(pack, entries)


@pytest.mark.parametrize("hat, skill", [("commercial", "skill:commercial.q1"), ("planning", "skill:planning.l1")])
def test_a_skill_step_is_checked_run_and_shown_in_its_place(monkeypatch, tmp_path, shipped, entries, hat, skill):
    pack = copy.deepcopy(shipped[f"kernel:{hat}"])
    chain = pack["chains"][0] = _approve(entries, _with_skill_first(pack["chains"][0], skill))
    assert kp.problems(pack, entries) == [] and kp.example_problems(chain, entries) == []
    assert kp.run_chain(chain, entries)[0] == {}
    _use(monkeypatch, tmp_path, [pack])
    lines = kp.render_chain(chain).splitlines()
    assert lines[1] == f"1. {skill}: what {skill} settles before the figures"
    assert lines[2].startswith(f"2. {chain['steps'][1]['formula']}(")
    assert kp.render_chain(chain) in _shown(hat)


@pytest.mark.parametrize("hat, skill", [("commercial", "skill:commercial.q3"), ("planning", "skill:planning.l2")])
def test_a_figure_from_a_skill_step_is_refused(shipped, entries, hat, skill):
    pack = copy.deepcopy(shipped[f"kernel:{hat}"])
    chain = pack["chains"][0] = _with_skill_first(pack["chains"][0], skill)
    name = next(iter(chain["steps"][1]["inputs"]))
    chain["steps"][1]["inputs"][name] = {"from": {"step": 0, "output": "anything"}}
    chain["example"][0]["step"] = 0
    found = kp.problems(pack, entries)
    assert f"chains/{chain['id']}/steps/1/{name}: fed from step 0, a skill, which gives no figure" in found
    assert f"chains/{chain['id']}/example: names step 0, a skill, which gives no figure" in found
    with pytest.raises(kp.KernelPackError, match="step 0 gave no 'anything'"):
        kp.run_chain(chain, entries)


@pytest.mark.parametrize("hat", ["procurement", "commercial"])
@pytest.mark.parametrize("spoil", ["words", "figure"])
def test_an_approved_chain_that_is_stale_or_wrong_is_not_shown(monkeypatch, tmp_path, shipped, entries, hat, spoil):
    pack = copy.deepcopy(shipped[f"kernel:{hat}"])
    chain = _approve(entries, pack["chains"][0])
    if spoil == "words":
        chain["purpose"] += " Edited after approval."
    else:
        chain["example"][-1]["value"] *= 1.01
        chain["fingerprint"] = kp.line_fingerprint(entries, "chains", chain)
    _use(monkeypatch, tmp_path, [pack])
    assert chain["id"] not in _shown(hat)


@pytest.mark.parametrize("hat", ["procurement", "commercial"])
def test_unreadable_packs_show_no_chain_and_the_turn_goes_on(monkeypatch, tmp_path, caplog, hat):
    real = kp.load
    monkeypatch.setattr(kp, "load", lambda root=None: real(str(tmp_path / "none")))
    with caplog.at_level("WARNING"):
        text = _shown(hat)
    assert HEADING not in text and f"You are wearing the {hat} hat." in text
    assert "no worked chain shown" in caplog.text


@pytest.mark.parametrize("hat, index", [("procurement", 1), ("commercial", 0)])
def test_shown_chains_holds_the_approved_chain_of_the_hat_alone(monkeypatch, tmp_path, shipped, entries, hat, index):
    packs = [copy.deepcopy(shipped[f"kernel:{h}"]) for h in ("procurement", "commercial")]
    mine = next(p for p in packs if p["kernel"] == f"kernel:{hat}")
    chosen = _approve(entries, mine["chains"][index])
    _use(monkeypatch, tmp_path, packs)
    assert [c["id"] for c in kp.shown_chains(hat)] == [chosen["id"]]
    assert kp.shown_chains("no_such_hat") == []
    second = _approve(entries, mine["chains"][1 - index])
    _use(monkeypatch, tmp_path, packs)
    assert [c["id"] for c in kp.shown_chains(hat)] == [c["id"] for c in mine["chains"] if c["approved"]]
    assert len(kp.shown_chains(hat)) == 2
    second["purpose"] += " Edited after approval."
    _use(monkeypatch, tmp_path, packs)
    assert [c["id"] for c in kp.shown_chains(hat)] == [chosen["id"]]
