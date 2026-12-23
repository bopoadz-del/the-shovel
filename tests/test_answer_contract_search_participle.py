"""The words of a search ("retrieved", "fetched") in an answer are the model's
own and stay as written. 23 Dec 2026: the contract used to rewrite them in
place; it changed right answers and a document's own words with them.

Every input here is written for this test; none is product output.
"""

from __future__ import annotations

import pytest

from app.agents import answer_contract



@pytest.mark.parametrize("text", [
    "Neither paving area is in the fetched rows, so no comparison can be made.",
    "No row for handrails appears in the retrieved bill rows for this section.",
    "Cover to footings is 75 mm in the retrieved material.",
    "Doors:\n- retrieved rows list 14 doors on level 1\n- 9 doors on level 2",
])
def test_a_search_word_stays_as_the_model_wrote_it(text):
    assert answer_contract.apply(text).text == text


# ── It stays: the same words that are not the search ───────────────────────

@pytest.mark.parametrize("text", [
    # A verb after "be": something on site was retrieved.
    "The damaged formwork panel was retrieved and stored.\n",
    "Two anchors were fetched back from the yard.\n",
    # A physical object taken from a physical place.
    "Cores retrieved from the slab are tested at 28 days.\n",
    # The document's own words, quoted or cited.
    'The spec says "samples retrieved from site are labelled" for cube tests.\n',
])
def test_the_same_word_that_is_not_the_search_stays(text):
    assert answer_contract.apply(text).text == text


@pytest.mark.parametrize("text, name", [
    ("Cube results are in [retrieved samples register.xlsx] for level 2.\n", "retrieved samples register.xlsx"),
    ("Pile records are in [fetched pile log.pdf] for grid B.\n", "fetched pile log.pdf"),
])
def test_a_cited_document_name_keeps_its_words(text, name):
    # Rule 4 moves the citation out of the text; the name it carries is the
    # document's own and reaches the citation entry unrewritten.
    out = answer_contract.apply(text)
    assert [c["document"] for c in out.citations] == [name]
    assert "[1]" in out.text


@pytest.mark.parametrize("text", [
    "The curing period is 7 days for slabs.\nColumns cure for 10 days.\n",
    "No fire rating is stated for the plant room doors.\n",
])
def test_an_answer_with_no_search_word_is_unchanged(text):
    assert answer_contract.apply(text).text == text


@pytest.mark.parametrize("text", [
    "The search returned three passages from the retrieved documents.",
    "The search came back with excerpts from the retrieved context.",
])
def test_a_machinery_only_answer_is_still_not_emptied(text):
    # Rule 3 drops it; the contract returns the original rather than nothing.
    assert answer_contract.apply(text).text == text


@pytest.mark.parametrize("text", [
    "Which of the retrieved rows is the level 2 slab? Give the row number.",
    "Name the fetched sheet that holds the door schedule.",
])
def test_a_turn_asking_for_inputs_keeps_its_wording(text):
    assert answer_contract.apply(text, asking=True).text == text
