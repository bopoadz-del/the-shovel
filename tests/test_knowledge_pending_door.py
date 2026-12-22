"""The approval door for teaching text: ``docs/knowledge_pending/``.

Text the owner has not read yet sits in ``docs/knowledge_pending/``. It must
not reach the model until the owner moves it into ``docs/knowledge/``. This
test RUNS the readers, it does not read their code:

- a probe file put in the pending folder leaves everything the model is
  handed byte-identical: every turn's assembled input (no hat, each hat, the
  working sheet on its first and last round), the seeder's file list, the
  catalogue, and ``build_catalogue_json.py --check``;
- control: the same probe put in ``docs/knowledge/`` changes the turns, the
  seeder's list and the catalogue, and makes ``--check`` report a
  difference. If the control did not change them, the first half would
  prove nothing.

Two probes are used, each written and removed inside the test. No file name
of the folder's real content appears here.
"""
from __future__ import annotations

import contextlib
import glob as _glob
import hashlib
import json
import os
import uuid

import pytest

# The control writes a probe into the served folder for a few seconds: it must
# never run beside another test that reads that folder.
pytestmark = pytest.mark.serial

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_KNOWLEDGE = os.path.join(_ROOT, "docs", "knowledge")
_PENDING = os.path.join(_ROOT, "docs", "knowledge_pending")

_PROBES = (
    "# Probe note one\n\nA probe paragraph that names no figure.\n\n| a | b |\n|---|---|\n| x | y |\n",
    "# Probe note two\n\nAnother probe, prose only, a different first line.\n",
)


@contextlib.contextmanager
def _probe_in(folder: str, text: str):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"zz_probe_{uuid.uuid4().hex[:8]}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    try:
        yield path
    finally:
        os.remove(path)


def _turns() -> dict:
    """sha256 of every turn's assembled input, built by the product's code."""
    from scripts import reach_table as rt
    from app.agents import driver
    from app.agents.driver import context
    from app.agents.runtime import Agent

    agent = Agent(name="door", description="door", system_prompt="", allowed_blocks=[])
    hats = [h["discipline"] for h in context.hats()]
    rounds = rt.parse_rounds("1,last", driver.safety_max_rounds())
    turns = rt.turns_for(agent, hats, None, rounds)
    return {k: hashlib.sha256(json.dumps(v, sort_keys=True, default=str).encode()).hexdigest()
            for k, v in turns.items()}


def _seeder_files(monkeypatch) -> list:
    """The file list the boot seeder builds, captured as it builds it. The
    seeder then sees an empty list and stops: nothing is ingested."""
    from app.core import knowledge_seed

    seen: list = []
    real_glob = _glob.glob

    def _record(pattern, *a, **kw):
        seen.extend(real_glob(pattern, *a, **kw))
        return []

    monkeypatch.setattr(knowledge_seed, "_gk_project_id", lambda: "door-probe")
    monkeypatch.setattr(knowledge_seed.glob, "glob", _record)
    knowledge_seed.seed_knowledge()
    monkeypatch.undo()
    return sorted(os.path.basename(p) for p in seen)


def _catalogue() -> str:
    from app.agents.driver import catalogue
    return hashlib.sha256(json.dumps(catalogue.entries(), sort_keys=True, default=str).encode()).hexdigest()


def _check_drift() -> list:
    from app.agents.driver import catalogue_files
    return list(catalogue_files.drift())


def _state(monkeypatch) -> dict:
    return {"turns": _turns(), "seeder": _seeder_files(monkeypatch),
            "catalogue": _catalogue(), "check": _check_drift()}


@pytest.fixture(scope="module")
def baseline():
    mp = pytest.MonkeyPatch()
    try:
        return _state(mp)
    finally:
        mp.undo()


@pytest.mark.parametrize("probe", _PROBES)
def test_a_pending_probe_leaves_the_model_input_byte_identical(baseline, monkeypatch, probe):
    with _probe_in(_PENDING, probe):
        now = _state(monkeypatch)
    assert now["turns"] == baseline["turns"]
    assert baseline["seeder"], "the seeder listed no file: the capture is broken"
    assert now["seeder"] == baseline["seeder"]
    assert now["catalogue"] == baseline["catalogue"]
    assert now["check"] == baseline["check"] == []


@pytest.mark.parametrize("probe", _PROBES)
def test_control_the_same_probe_served_changes_the_model_input(baseline, monkeypatch, probe):
    with _probe_in(_KNOWLEDGE, probe) as path:
        now = _state(monkeypatch)
    # every turn the order names: no hat, each hat, the sheet's first and last round
    assert "no hat" in baseline["turns"]
    assert [k for k in baseline["turns"] if k.startswith("sheet round")]
    same = [k for k in baseline["turns"] if now["turns"].get(k) == baseline["turns"][k]]
    assert not same, same
    assert os.path.basename(path) in now["seeder"]
    assert os.path.basename(path) not in baseline["seeder"]
    assert now["catalogue"] != baseline["catalogue"]
    assert now["check"] != []
