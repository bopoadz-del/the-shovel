"""A hat is the focus of the answer, never a limit on what the model uses.

Owner's rule (18 Nov, restated 6 Dec 2026): with a hat on, the model focuses
on the hat's subject and still uses every other kernel's formulas, knowledge
and worked chains. What the model is TOLD must say that:

* the standing rule about hats states it (it used to say "choose the hat
  that fits the question ... before using a hat's tools");
* no hat's guidance tells the model to hand work off to another discipline;
* every hat states its result focus in its own manifest, and the guidance
  block the driver sends carries it with the reminder to use the other
  kernels. The words come from the manifest: no hat is named in code.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents import catalog
from app.agents.driver import context


def _hats():
    return sorted(catalog.list_hats(), key=lambda h: h.discipline.value)


def _hat_names():
    return [h.discipline.value for h in _hats()]


def test_there_are_hats_to_check():
    assert len(_hats()) >= 2


def test_the_standing_rule_says_a_hat_is_focus_not_a_limit():
    rules = context.standing_rules()
    assert "A hat is the focus of your answer, not a limit on what you use." in rules
    assert "use every kernel's formulas, knowledge and worked chains the question needs" in rules
    assert "before using a hat's tools" not in rules


@pytest.mark.parametrize("hat", _hat_names())
def test_no_hat_guidance_tells_the_model_to_hand_off(hat):
    guidance = context.hat_guidance(hat) or ""
    assert guidance, hat
    lowered = guidance.lower()
    assert "hand off" not in lowered and "handed off" not in lowered and "hands off" not in lowered


@pytest.mark.parametrize("hat", _hat_names())
def test_every_hat_states_its_result_focus(hat):
    manifest = next(h for h in _hats() if h.discipline.value == hat)
    assert (manifest.result_focus or "").strip()


@pytest.mark.parametrize("hat", _hat_names())
def test_the_driver_tells_the_worn_hats_focus_and_to_use_the_other_kernels(hat):
    manifest = next(h for h in _hats() if h.discipline.value == hat)
    message = context.system_message(None, None, hat)["content"]
    assert f"With this hat the answer's focus is {manifest.result_focus.strip()}." in message
    assert ("Use every other kernel's formulas, knowledge and worked chains "
            "the question needs to get it right.") in message


@pytest.mark.parametrize("hat", _hat_names())
def test_another_hats_focus_is_not_told_with_this_hat(hat):
    message = context.system_message(None, None, hat)["content"]
    for other in _hats():
        if other.discipline.value != hat:
            assert f"focus is {other.result_focus.strip()}." not in message


def test_with_no_hat_no_focus_is_told():
    assert "With this hat the answer's focus is" not in context.system_message(None, None, None)["content"]


@pytest.mark.parametrize("focus", ["cost and cash", "dates and float"])
def test_the_focus_words_come_from_the_manifest(monkeypatch, focus):
    hat = _hats()[0]
    changed = hat.model_copy(update={"result_focus": focus})
    monkeypatch.setattr(catalog, "list_hats", lambda: [changed])
    assert context.hat_focus(hat.discipline.value).startswith(f"With this hat the answer's focus is {focus}.")


def _copy_of_the_hat_files(tmp_path, change):
    """The shipped manifest folder copied to ``tmp_path``, with ``change``
    applied to the first hat file's document."""
    source = Path(catalog._MANIFEST_DIR)
    changed = None
    for path in sorted(source.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if changed is None and doc.get("kind") == "hat":
            change(doc)
            changed = doc["id"]
        (tmp_path / path.name).write_text(json.dumps(doc), encoding="utf-8")
    assert changed
    return changed


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_hat_file_with_a_blank_result_focus_is_refused(monkeypatch, tmp_path, blank):
    _copy_of_the_hat_files(tmp_path, lambda doc: doc.__setitem__("result_focus", blank))
    monkeypatch.setenv("AGENT_MANIFEST_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="result_focus"):
        catalog._load_all_manifests()


def test_a_hat_file_without_a_result_focus_is_refused(monkeypatch, tmp_path):
    hat = _copy_of_the_hat_files(tmp_path, lambda doc: doc.pop("result_focus"))
    monkeypatch.setenv("AGENT_MANIFEST_DIR", str(tmp_path))
    with pytest.raises(ValueError, match=f"Hat '{hat}' does not state its result_focus"):
        catalog._load_all_manifests()


@pytest.mark.parametrize("focus", ["cost and cash", "dates and float"])
def test_a_hat_file_with_a_result_focus_loads(monkeypatch, tmp_path, focus):
    hat = _copy_of_the_hat_files(tmp_path, lambda doc: doc.__setitem__("result_focus", focus))
    monkeypatch.setenv("AGENT_MANIFEST_DIR", str(tmp_path))
    assert catalog._load_all_manifests()[hat].result_focus == focus


def test_the_base_needs_no_result_focus():
    base = next(m for m in catalog.get_agent_catalog().values() if m.is_base)
    assert base.result_focus is None


def test_the_merged_hat_keeps_its_result_focus():
    hat = _hats()[0]
    assert catalog.resolve_hat_with_base(hat).result_focus == hat.result_focus
