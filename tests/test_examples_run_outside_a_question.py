"""A shipped example is checked with its own figures, whatever question is
being answered when the check runs. The teaching is built once and kept for
every user, so a check that read the first user's question dropped a lesson
for everyone after."""
from __future__ import annotations

import contextvars

import pytest

import app.agents.driver.catalogue_files  # noqa: F401  dotted token so CI-M selects this file
from app.agents.driver import catalogue, context, kernel_packs
from app.agents.driver import catalogue_files as cf
from app.lib import construction_formulas

QUESTIONS = ["Who signs the pour card?", "A slab is 12 m by 8 m by 0.2 m. How much concrete?"]


def _while_answering(question, call, *args):
    """``call`` as a turn runs it: with the user's words set."""
    def turn():
        construction_formulas.set_current_ask(question)
        return call(*args)

    return contextvars.copy_context().run(turn)


def _chains():
    return [(kid, chain) for kid, pack in sorted(kernel_packs.load().items()) for chain in pack.get("chains") or []]


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_chain_gives_the_same_figures_during_a_question(question):
    entries = kernel_packs._entries()
    chains = [c for _kid, c in _chains() if all(s["formula"] in entries for s in c["steps"])]
    assert len(chains) > 1
    for chain in chains:
        assert _while_answering(question, kernel_packs.run_chain, chain, entries) == \
            kernel_packs.run_chain(chain, entries), chain["id"]
        assert _while_answering(question, kernel_packs.example_problems, chain, entries) == \
            kernel_packs.example_problems(chain, entries), chain["id"]


@pytest.mark.parametrize("question", QUESTIONS)
def test_every_catalogue_example_is_judged_the_same_during_a_question(question):
    docs = [d for d in cf.load().values() if d["kind"] == "formula" and d["hints"].get("example")]
    assert len(docs) > 1
    alone = {d["id"]: cf.example_problems(d) for d in docs}
    during = {d["id"]: _while_answering(question, cf.example_problems, d) for d in docs}
    assert during == alone


@pytest.mark.parametrize("question", QUESTIONS)
def test_the_teaching_kept_from_a_users_question_is_whole(monkeypatch, question):
    monkeypatch.setattr(context, "_TEACHING", {})
    monkeypatch.setattr(catalogue, "_CACHE", {})
    kept = _while_answering(question, context.pack_teaching)
    context._TEACHING.clear()
    catalogue._CACHE.clear()
    assert kept == context.pack_teaching() != ""


@pytest.mark.parametrize("name, inputs, output", [
    ("interior_finishes_takeoff", {"floor_area_m2": 120, "perimeter_m": 46, "room_count": 4,
                                   "floor_to_ceiling_m": 3.0, "doors_per_room": 0,
                                   "shared_wall_fraction": 0.5, "window_deduction_m2": 0}, "ceiling_finish_m2"),
    ("scaffold_load_capacity", {"platform_area_m2": 40, "duty": "light", "safety_factor": 4}, "required_capacity_kn"),
])
def test_an_example_reads_its_own_inputs_and_leaves_the_question_in_place(name, inputs, output):
    def turn():
        construction_formulas.set_current_ask(QUESTIONS[0])
        ran = construction_formulas.run_example(name, dict(inputs))
        return ran, construction_formulas._CURRENT_ASK.get()

    ran, ask = contextvars.copy_context().run(turn)
    assert ran["status"] == "success" and ran["result"][output] > 0
    assert ran == construction_formulas.run_calculation(name, dict(inputs))
    assert ask == QUESTIONS[0]
