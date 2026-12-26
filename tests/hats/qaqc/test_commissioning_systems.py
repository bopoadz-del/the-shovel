"""When the user names commissioning systems, the lane tool returns only those."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.agents.core.tool_registry import ToolCall
from app.agents.hats.qaqc.tools import handle_commissioning_checklist


def _call(monkeypatch, args, message=""):
    """The lane tool over the real container: what it hands back."""
    from app.containers.construction import ConstructionContainer

    monkeypatch.setattr("app.dependencies.get_block_instance", lambda _name: ConstructionContainer())
    return handle_commissioning_checklist(ToolCall(
        agent=SimpleNamespace(allowed_blocks=["construction"]),
        name="commissioning_checklist", args=args, user_message=message,
    ))


def _systems(out):
    return {row["system"] for row in out["result"].get("tests") or []}


@pytest.mark.asyncio
async def test_named_systems_are_the_only_ones_returned(monkeypatch):
    out = await _call(monkeypatch, {"systems": ["electrical", "hvac", "fire", "elevator", "facade"]},
                      "commissioning checklist for the chillers and the fire alarm")
    assert out["ok"] is True
    assert _systems(out) == {"hvac", "fire_protection"}


@pytest.mark.asyncio
async def test_no_system_is_assumed_when_none_is_named(monkeypatch):
    out = await _call(monkeypatch, {}, "generate a commissioning checklist")
    assert out["ok"] is False
    assert "Name the system(s)" in out["result"]["error"] and "hvac" in out["result"]["held_test_types"]


@pytest.mark.asyncio
@pytest.mark.parametrize("systems", (
    ["HVAC", "fire alarm"],
    "HVAC, fire alarm",
    "HVAC and fire alarm",
))
async def test_each_recognised_system_has_standard_tests(monkeypatch, systems):
    out = await _call(monkeypatch, {"systems": systems})
    assert out["ok"] is True
    assert _systems(out) == {"hvac", "fire_protection"}
    assert out["result"]["total_tests"] == 13


@pytest.mark.asyncio
async def test_unrecognised_system_is_named_in_plain_words(monkeypatch):
    out = await _call(monkeypatch, {"systems": ["kitchen extract"]})
    assert out["ok"] is False
    assert "No standard test list held for the named system(s): kitchen extract" in out["result"]["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["No visible leakage in 7 days", "Drop under 10 mm in 24 h"])
async def test_the_projects_own_tests_are_used_as_given(monkeypatch, limit):
    out = await _call(monkeypatch, {"systems": ["reservoir"], "tests": [
        {"system": "reservoir", "test": "Fill test", "acceptance_criteria": limit, "witness": "Engineer"}]})
    assert out["result"]["total_tests"] == 1
    assert out["result"]["tests"][0]["acceptance_criteria"] == limit
