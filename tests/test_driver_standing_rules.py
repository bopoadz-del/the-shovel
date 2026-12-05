"""The driver's standing rules carry the three basis rules the owner ruled in.

The driver path shows the model exactly this file
(app/agents/driver/context.py: ``_RULES`` is read by ``standing_rules()``,
which ``system_message`` places under "Standing rules"). Each rule below
was ruled in as one general sentence; the tests read the file through the
same function the driver uses, so a line that never reaches the model
fails here.
"""

from __future__ import annotations


def _rules() -> str:
    from app.agents.driver import context

    return context.standing_rules()


def test_no_working_calendar_means_calendar_days_stated_never_withheld():
    """Entries name "working days" but nothing said what to do when the
    record gives only calendar dates: answers were withheld over a missing
    working calendar. The rule: work on calendar days, say so in one line,
    offer the re-run, never withhold an answerable part."""
    rules = _rules()
    assert "The documents' dates are calendar dates." in rules
    assert "work on calendar days, say in one line that the figures are on calendar days" in rules
    assert "offer to re-run on a working calendar the user gives" in rules
    assert "an answerable part is never withheld because the working calendar is missing" in rules


def test_two_sources_for_one_thing_are_both_stated_with_their_sources():
    """Where two documents (or two places in one) give different values or
    dates for the same thing, the answer gave one silently. The rule:
    state both, each with its source, say they differ; when they agree,
    cite both."""
    rules = _rules()
    assert "state both, each with its source, and say they differ" in rules
    assert "never give one silently" in rules
    assert "When they agree, cite both." in rules


def test_every_item_the_question_asks_for_is_answered_or_named_missing():
    """Answers stopped before an item the question asked for even when its
    facts were read. The rule: before the final answer, every asked item
    has its figure, or one line saying what is missing for it."""
    rules = _rules()
    assert ("Before the final answer, every item the question asks for has its figure, "
            "or one line saying what is missing for it.") in rules
