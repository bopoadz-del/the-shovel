"""The teaching is built inside a turn and stored for the turns after it. A
worked example is checked by running it, and a calculator reads the turn's own
words, so the first question after a start decided which worked chains every
later turn was taught. What is taught is the same whatever was asked."""
from __future__ import annotations

import pytest

from app.agents.driver import catalogue_files, context, kernel_packs
from app.lib import construction_formulas as cf

ASKS = ["Which rooms need a ceiling scaffold?",
        "The change is -120 m2 and minus 46 m on the perimeter, what is the total?",
        "Contract sum 1,200,000 less -3 % for 4 months at 2,000 per day"]


@pytest.fixture
def asked():
    tokens = []
    yield lambda words: tokens.append(cf.set_current_ask(words))
    for token in reversed(tokens):
        cf._CURRENT_ASK.reset(token)


@pytest.mark.parametrize("ask", ASKS)
def test_the_first_question_does_not_change_the_stored_teaching(monkeypatch, asked, ask):
    asked("")
    monkeypatch.setattr(context, "_TEACHING", {})
    quiet = context.pack_teaching()
    assert "- ceiling_works_scaffold: " in quiet and "- slab_rebar_to_price: " in quiet
    monkeypatch.setattr(context, "_TEACHING", {})
    asked(ask)
    assert context.pack_teaching() == quiet
    assert cf._CURRENT_ASK.get() == ask   # the turn's own words are back


@pytest.mark.parametrize("ask", ASKS[1:])
def test_a_files_worked_example_is_checked_without_the_question(asked, ask):
    docs = [d for d in catalogue_files.load().values()
            if d["kind"] == "formula" and d["hints"].get("example")]
    asked("")
    quiet = {d["id"]: catalogue_files.example_problems(d) for d in docs}
    assert len(quiet) >= 2
    asked(ask)
    assert {d["id"]: catalogue_files.example_problems(d) for d in docs} == quiet


@pytest.mark.parametrize("ask,area", [(ASKS[1], 120), ("Mesh over -75 m2 of slab", 75)])
def test_a_models_call_still_reads_the_users_words(asked, ask, area):
    """Only the check of a written example is kept apart: the sign the user
    wrote still reaches a calculator the model calls."""
    call = {"area_m2": area, "spacing_mm": 200, "bar_diameter_mm": 12, "both_ways": True}
    asked("")
    assert cf.run_calculation("rebar_by_area", dict(call))["status"] == "success"
    asked(ask)
    refused = cf.run_calculation("rebar_by_area", dict(call))
    assert refused["status"] == "error" and f"-{area}" in refused["error"]
