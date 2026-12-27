"""What the standing rules tell the model for the faults the two real runs of the 20 showed
(27 Dec): a figure used on the wrong basis, a contract term left out because its status is
not recorded, calendar days counted where the project's documents state the working week,
and a thing the user must know before acting left unsaid. General sentences; the owner's
calendar-days rule stays word for word and is the fallback."""
import pytest

from app.agents.driver import context


@pytest.mark.parametrize("words", [
    "A figure is put on the basis the next step works on before it is used there",
    "in the ground or loose in a truck body, net or gross, before or after tax, working days or calendar days",
    "lead with the figure on the basis the question's own step needs",
    "A term the project's contract states (a deduction, a rate, a period, a limit) is applied in the figure",
    "apply it, say in one line that this is taken as running, and show the figure without it beside",
    "the term is never left out for that reason",
    "The days a site can work in a window are counted on the project's working week",
    "when none is saved, the working week its documents state (contract, specification or method statement), cited",
    "What the user must know before acting on the answer is not a caveat and is always said",
    "an input the documents leave open, a notice or time limit the answer starts, with its date, and what a check in the answer did not cover",
])
def test_the_standing_rules_say_what_the_real_runs_showed_missing(words):
    assert words in context.standing_rules()


@pytest.mark.parametrize("first, then", [
    ("The days a site can work in a window are counted on the project's working week",
     "The documents' dates are calendar dates."),
    ("its saved calendar; when none is saved, the working week its documents state",
     "When the record gives no working calendar, work on calendar days"),
])
def test_the_working_week_is_looked_for_before_the_owners_calendar_day_rule(first, then):
    rules = context.standing_rules()
    assert first in rules and then in rules
    assert rules.index(first) < rules.index(then)


@pytest.mark.parametrize("hat", [None, "planning", "commercial"])
def test_every_turn_carries_them_hat_or_no_hat(hat):
    message = context.system_message(None, None, hat)["content"]
    assert "the term is never left out for that reason" in message
    assert "is not a caveat and is always said" in message
