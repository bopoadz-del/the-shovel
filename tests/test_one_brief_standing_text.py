"""The standing text the model receives (one brief, part 4.3).

Read through the same path the driver uses (``context.system_message``),
so a line that never reaches the model fails here. Each test runs on two
inputs (two projects, or a project and none) so a constant cannot pass.
"""
from __future__ import annotations

import pytest

from app.agents.driver import context

_SECTIONS = ("What you have", "Where a figure comes from", "Documents", "Point of view",
             "The answer", "Deliverables", "Your notes")

#: Words the model must never be told: it does not choose a point of view
#: (the user does), and a calculator's input is not only the user's words.
_NEVER = ("select_hat", "choose the hat", "Hats you can wear", "hat that fits",
          "user's own words", "with the user's inputs", "The Fork")


@pytest.mark.parametrize("project", [None, "proj-one-brief-a", "proj-one-brief-b"])
def test_first_line_names_the_product_the_user_sees(project):
    content = context.system_message(project, None, None)["content"]
    assert content.split("\n", 1)[0] == "You are The Shovel, a construction project assistant."


@pytest.mark.parametrize("project", [None, "proj-one-brief-a"])
@pytest.mark.parametrize("phrase", _NEVER)
def test_the_model_is_never_told_to_choose_a_hat_or_use_only_the_users_words(project, phrase):
    content = context.system_message(project, None, None)["content"]
    assert phrase not in content


@pytest.mark.parametrize("project", [None, "proj-one-brief-a"])
def test_sections_arrive_whole_and_in_order(project):
    content = context.system_message(project, None, None)["content"]
    rules_at = content.index("Standing rules\n\n")
    places = [content.index(f"\n{s}\n", rules_at) for s in _SECTIONS]
    assert places == sorted(places)


@pytest.mark.parametrize("sentence", [
    "A calculator's input is one of four things: a figure the user stated; a figure read from a "
    "project document, cited, when the question is about the project; the result of an earlier "
    "step; a total a row tool returned.",
    "It never limits what you use, and you never choose or change it.",
    "Read an index entry in full with catalogue_lookup before you rely on it.",
    "every arithmetic step, even one division, is run.",
    "A calculated figure always comes from the tools at answer time, never from a note.",
])
def test_new_rules_reach_the_model(sentence):
    assert sentence in context.system_message(None, None, None)["content"]
    assert sentence in context.standing_rules()


def test_no_hat_catalogue_line_reaches_the_model():
    """The hat list is gone: no hat's catalogue description is in the lead."""
    content = context.system_message("proj-one-brief-a", None, None)["content"]
    hats = context.hats()
    assert len(hats) >= 2
    for h in hats:
        assert f"- {h['discipline']}: {h['description']}" not in content


@pytest.mark.parametrize("sentence", [
    "Calculate with the platform's formulas only.",
    "with the user's inputs (asking for any it lacks)",
])
def test_replaced_rules_no_longer_reach_the_model(sentence):
    """The old wording each new rule replaces is gone, not sent beside it."""
    assert sentence not in context.system_message(None, None, None)["content"]
    assert sentence not in context.standing_rules()
