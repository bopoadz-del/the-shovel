"""Opening a workflow in the catalogue also gives the approved chains and notes
whose own text names it: the order of work a builder follows around it."""
import re

import pytest

from app.agents.driver import catalogue

WORKFLOWS = sorted(e["id"] for e in catalogue.entries() if e["id"].startswith("workflow:"))


_TAUGHT: list = []


def _taught():
    """The approved chains and notes, read once: building them runs every chain's example."""
    if not _TAUGHT:
        _TAUGHT.extend(catalogue.taught_item_entries())
    return _TAUGHT


def _naming(name):
    return [e for e in _taught() if re.search(rf"\b{name}\b", e["text"])]


@pytest.mark.parametrize("entry_id", WORKFLOWS)
def test_every_workflow_opens_with_the_approved_text_that_names_it(entry_id):
    opened, = catalogue.lookup([entry_id])["entries"]
    assert opened.get("practice", []) == [
        {"id": e["id"], "text": e["text"]} for e in _naming(entry_id.partition(":")[2])]


def test_some_workflows_have_practice_and_the_check_above_is_not_empty():
    """Whatever kits are loaded: where approved text names a workflow, at least one opens with it."""
    names = [w.partition(":")[2] for w in WORKFLOWS]
    named = [n for n in names if _naming(n)]
    assert named or not any(n in e["text"] for n in names for e in _taught())
    for name in named:
        assert catalogue.lookup([f"workflow:{name}"])["entries"][0]["practice"]


@pytest.mark.parametrize("name, text, given", [
    ("alpha_builder", "Run alpha_builder, then check.", True),
    ("alpha_builder", "Run the alpha_builder_two workflow.", False),
    ("beta_form", "First beta_form.", True), ("beta_form", "First my_beta_form.", False)])
def test_only_a_text_that_names_the_workflow_itself_is_given(monkeypatch, name, text, given):
    monkeypatch.setattr(catalogue, "taught_item_entries", lambda: [{"id": "x.note", "text": text}])
    entry = {"id": f"workflow:{name}", "kind": "workflow"}
    opened = catalogue.with_practice(entry)
    assert opened == ({**entry, "practice": [{"id": "x.note", "text": text}]} if given else entry)
    other = {"id": f"formula:{name}", "kind": "formula"}
    assert catalogue.with_practice(other) is other
