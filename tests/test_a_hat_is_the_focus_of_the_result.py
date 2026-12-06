"""What the model is told about hats must not make a hat a limit.

Owner's rule (18 Nov, restated 6 Dec 2026): a hat is focus, never access; the
model keeps every kernel's formulas, knowledge and worked chains in use
whichever hat it wears. Two texts told it the opposite:

* the standing rule said to choose the hat that fits the question "before
  using a hat's tools";
* every hat's guidance told it to hand work off to another discipline.

This removes both. It adds nothing to the hats: what a hat should hold is
being audited.
"""
from __future__ import annotations

import pytest

from app.agents import catalog
from app.agents.driver import context


def _hat_names():
    return sorted(h.discipline.value for h in catalog.list_hats())


def test_there_are_hats_to_check():
    assert len(_hat_names()) >= 2


def test_the_standing_rule_says_a_hat_is_focus_not_a_limit():
    rules = context.standing_rules()
    assert "A hat is the focus of your answer, not a limit on what you use." in rules
    assert "use every kernel's formulas, knowledge and worked chains the question needs" in rules
    assert "before using a hat's tools" not in rules


@pytest.mark.parametrize("hat", [None] + _hat_names())
def test_the_rule_reaches_the_model_under_every_hat(hat):
    message = context.system_message(None, None, hat)["content"]
    assert "A hat is the focus of your answer, not a limit on what you use." in message
    assert "before using a hat's tools" not in message


@pytest.mark.parametrize("hat", _hat_names())
def test_no_hat_guidance_tells_the_model_to_hand_off(hat):
    guidance = context.hat_guidance(hat) or ""
    assert guidance, hat
    lowered = guidance.lower()
    assert "hand off" not in lowered and "handed off" not in lowered and "hands off" not in lowered


@pytest.mark.parametrize("hat", _hat_names())
def test_the_guidance_the_model_reads_under_a_hat_has_no_hand_off(hat):
    message = context.system_message(None, None, hat)["content"]
    worn = message[message.index(f"You are wearing the {hat} hat."):]
    block = worn.split("\n\n")[0].lower()
    assert "hand off" not in block and "handed off" not in block
