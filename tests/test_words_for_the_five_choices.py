"""What the standing rules tell the model for the five choices the replays show."""
import pytest

from app.agents.driver import context


@pytest.mark.parametrize("words", [
    "is applied only to a quantity of the same kind as the one it was taken over",
    "is held against the finished result and shown beside it; it never replaces an input of the calculation",
    "is shown with the sum of its parts beside the total",
    "Two sources that lead to two results are both worked, both shown, with the difference between them",
    "A check that fails says by how much, and what change makes it pass",
])
def test_the_standing_rules_say_how_a_choice_is_made(words):
    assert words in context.standing_rules()
