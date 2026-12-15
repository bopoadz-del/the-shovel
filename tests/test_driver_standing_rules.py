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


import pytest  # noqa: E402

_RATE_FILES = ("indicative_reference_rates.md", "market_prices_rebar_and_concrete.md", "market_prices_materials_and_labour.md",
               "construction_catalog_rates_2025.md", "construction_benchmark_rates_2025.md")


@pytest.mark.parametrize("words", [
    "A rate, price or norm from the platform's knowledge is general: it belongs to no country and no project.",
    "Use the figure as it is and state it in the currency the user asks for",
    "when the user names none, in the open project's currency, the one its own documents are priced in",
    "Never convert it",
    "where it was published, a citation only",
    "When the user names no currency and no project is open, or its documents show none, give the figure and say it takes the project's currency",
    "Name every rate, price or norm you used from the platform's knowledge, with its source, as a figure the user can change",
    "when the user gives another, use theirs",
    "more than one figure for the same item, list each with its source and let the user choose; never pick one silently",
])
def test_a_rate_is_general_and_stated_in_the_projects_currency(words):
    """Owner, 14 and 15 Dec: every rate on the platform is general knowledge;
    the figure is used as it is and the currency is the project's, with no
    conversion. The model reads it on every turn."""
    assert words in _rules()


@pytest.mark.parametrize("name", _RATE_FILES)
@pytest.mark.parametrize("wall", [
    "as a Saudi or UAE rate", "for other countries", "with its country", "Currency is the source's own",
    "SAR/USD)",
])
def test_no_rate_file_walls_a_figure_off_by_country_or_currency(name, wall):
    from app.agents.driver import context

    text = (context._RULES.parents[1] / "docs" / "knowledge" / name).read_text(encoding="utf-8")
    assert wall not in text
    assert "figure here is general: it is used as it is and stated in the currency the user asks for, or else the project's" in text


@pytest.mark.parametrize("words", [
    "A building code, standard or authority procedure in the platform's knowledge is general knowledge too, cited by its name.",
    "When the one the project falls under is not in the knowledge, answer from the one that is",
    "say in one line which you used and that the project's own is not available",
])
def test_a_code_is_general_and_the_one_used_is_declared(words):
    """Owner, 15 Dec: a code is general and cited; when the project's own is
    not held, the Shovel answers from the one it has and says so."""
    assert words in _rules()


@pytest.mark.parametrize("words", [
    "The platform's knowledge is universal: it belongs to no country, project, currency or code.",
    "With no project open, answer from it and name what you used.",
    "When a project is open, the project governs: its documents, code, specifications, currency and rates come first",
    "whatever they do not give is taken from the platform's knowledge, and the answer says so, naming the entry it came from",
])
def test_the_knowledge_is_universal_and_an_open_project_governs(words):
    """Owner, 15 Dec: the Shovel is a universal construction platform. Its
    knowledge belongs to no country, project, currency or code; a loaded
    project governs, and what it lacks comes from the knowledge, cited."""
    assert words in _rules()
