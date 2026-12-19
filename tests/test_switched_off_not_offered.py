"""Job ON-2: what a kernel pack switches off is not offered to the model, and
what it switches on is. One source (``catalogue.switched_off``) for the
teaching and the offer.

Each test takes the shipped packs, flips the ``approved`` flag of one line
(the flag is not part of a line's fingerprint, so the line stays fresh) and
reads the offer. Two unrelated items, each in both directions.
"""
from __future__ import annotations

import copy

import pytest

from app.agents.driver import catalogue, kernel_packs, routes, tools
from tests.test_driver_mode import _agent


def _with_flag(monkeypatch, line_id: str, value: bool) -> None:
    packs = copy.deepcopy(kernel_packs.load())
    hit = 0
    for pack in packs.values():
        for _part, line in kernel_packs._lines(pack):
            if line["id"] == line_id:
                line["approved"] = value
                hit += 1
    assert hit, f"no pack line {line_id}"
    monkeypatch.setattr(catalogue, "_packs_or_empty", lambda: packs)
    catalogue._CACHE.clear()


def _offered_tool_and_workflow_names() -> tuple:
    out = tools.offered(_agent(), "synthetic-proj", None, [])
    names = {t["function"]["name"] for t in out}
    flows = set()
    for t in out:
        if t["function"]["name"] == routes.RUN_WORKFLOW:
            flows = set(t["function"]["parameters"]["properties"]["workflow"]["enum"])
    return names, flows


def _a_lined(kind: str, offered: set) -> str:
    """The first offered name of ``kind`` that has a pack line (by sorted name)."""
    lined = {line["id"] for pack in kernel_packs.load().values()
             for _p, line in kernel_packs._lines(pack)}
    pick = sorted(n for n in offered if f"{kind}:{n}" in lined)
    if not pick:
        pytest.skip(f"no offered {kind} with a pack line under this profile")
    return pick[0]


def test_switched_off_names_only_lines_that_are_off(monkeypatch):
    catalogue._CACHE.clear()
    off = catalogue.switched_off()
    on = {ref.split("/", 1)[1] for pack in kernel_packs.load().values()
          for ref in kernel_packs.approved_lines(pack, kernel_packs._entries())}
    assert not (off & on)


@pytest.mark.parametrize("kind", ["tool", "workflow"])
def test_a_line_switched_off_is_not_offered_and_on_is(monkeypatch, kind):
    catalogue._CACHE.clear()
    names, flows = _offered_tool_and_workflow_names()
    name = _a_lined(kind, names if kind == "tool" else flows)
    line_id = f"{kind}:{name}"

    _with_flag(monkeypatch, line_id, True)
    names, flows = _offered_tool_and_workflow_names()
    assert name in (names if kind == "tool" else flows)

    _with_flag(monkeypatch, line_id, False)
    names, flows = _offered_tool_and_workflow_names()
    assert name not in (names if kind == "tool" else flows)
    catalogue._CACHE.clear()


@pytest.mark.parametrize("kind", ["tool", "workflow"])
def test_a_stale_line_that_is_approved_is_not_switched_off(monkeypatch, kind):
    """Staleness is a fault the pack check reports, not the owner's switch:
    an approved line whose fingerprint no longer matches stays offered."""
    names, flows = _offered_tool_and_workflow_names()
    name = _a_lined(kind, names if kind == "tool" else flows)
    packs = copy.deepcopy(kernel_packs.load())
    hit = 0
    for pack in packs.values():
        for _part, line in kernel_packs._lines(pack):
            if line["id"] == f"{kind}:{name}":
                line["approved"] = True
                line["fingerprint"] = "sha256:" + "0" * 16
                hit += 1
    assert hit
    monkeypatch.setattr(catalogue, "_packs_or_empty", lambda: packs)
    catalogue._CACHE.clear()
    stale = {ref.split("/", 1)[1] for pack in packs.values()
             for ref in kernel_packs.stale(pack, kernel_packs._entries())}
    assert f"{kind}:{name}" in stale
    assert f"{kind}:{name}" not in catalogue.switched_off()
    names, flows = _offered_tool_and_workflow_names()
    assert name in (names if kind == "tool" else flows)
    catalogue._CACHE.clear()
