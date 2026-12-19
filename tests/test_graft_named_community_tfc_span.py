"""``runtime._graft_named_community_tfc_span``: the longest and shortest Time
for Completion among a named group of milestones, composed from the milestone
rows retrieved for the turn.

19 Dec 2026 (Job 6): the graft had no tests. Two unrelated groups of
milestones, each in its own retrieved rows, give two different composed lines,
each from its own rows and never from the other group's. All names and
figures below are invented.
"""
from __future__ import annotations

import pytest

from app.agents import runtime as rt

_ROWS = (
    "Milestone 1 | 420 days for the Riverside Quarter works.\n"
    "Milestone 2 | 365 days for the Riverside Quarter works.\n"
    "Milestone 3 | 610 days for the Hilltop District works.\n"
    "Milestone 4 | 250 days for the Hilltop District works.\n"
    "Milestone 5 | 400 days for the Hilltop District works.\n"
)


def _ask(group: str) -> list[dict]:
    return [{"role": "user", "content": (
        f"Which milestone has the longest Time for Completion among the {group} "
        "milestones, and by how many days does it exceed the shortest?")}]


def _rag(text: str = _ROWS) -> dict:
    return {"role": "system", "content": text}


@pytest.mark.parametrize("group, longest, shortest, delta, others", [
    ("Riverside Quarter", 420, 365, 55, ("610", "250")),
    ("Hilltop District", 610, 250, 360, ("420", "365")),
])
def test_graft_named_community_tfc_span_composes_each_groups_own_rows(
        group, longest, shortest, delta, others):
    out = rt._graft_named_community_tfc_span("I could not find that.", _rag(), _ask(group))
    assert group in out
    assert f"({longest} days)" in out and f"{shortest} days" in out
    assert f"by {delta} days" in out
    for figure in others:
        assert figure not in out


@pytest.mark.parametrize("answer", [
    "Only the first two milestones were listed in the excerpts.",
    "The milestones 1 to 5 only were reviewed.",
    "",
    "   ",
])
def test_graft_named_community_tfc_span_replaces_an_answer_that_misses_the_span(answer):
    out = rt._graft_named_community_tfc_span(answer, _rag(), _ask("Hilltop District"))
    assert out.startswith("Among the Hilltop District milestones")
    assert "by 360 days" in out


@pytest.mark.parametrize("answer", [
    "Milestone 3 is longest at 610 days, 360 days more than Milestone 4.",
    "610 days (Milestone 3) exceeds 250 days by 360 days.",
])
def test_graft_named_community_tfc_span_keeps_an_answer_that_already_has_it(answer):
    assert rt._graft_named_community_tfc_span(answer, _rag(), _ask("Hilltop District")) == answer


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "What is the contract sum?"}],
    # names the group, but asks no longest / shortest span
    [{"role": "user", "content": "What are the start dates among the Riverside Quarter milestones?"}],
])
def test_graft_named_community_tfc_span_leaves_another_ask_alone(messages):
    answer = "An answer about something else."
    assert rt._graft_named_community_tfc_span(answer, _rag(), messages) == answer


@pytest.mark.parametrize("rows", [
    "",
    "Milestone 1 | 420 days for the Riverside Quarter works.\n",
])
def test_graft_named_community_tfc_span_reads_the_loaded_volume_when_excerpts_miss(
        monkeypatch, rows):
    from app.core.rag import retriever

    seen = {}

    def volume(user, project_id, rag_context="", extra_pids=None):
        seen["project"] = project_id
        return _ROWS

    monkeypatch.setattr(retriever, "community_tfc_span_excerpts_from_loaded_cd_volume", volume)
    out = rt._graft_named_community_tfc_span("I could not find that.", _rag(rows),
                                             _ask("Hilltop District"), project_id="p-one")
    assert "by 360 days" in out
    assert seen["project"] == "p-one"


@pytest.mark.parametrize("found", ["", None])
def test_graft_named_community_tfc_span_passes_the_answer_through_with_no_rows(
        monkeypatch, found):
    from app.core.rag import retriever

    monkeypatch.setattr(retriever, "community_tfc_span_excerpts_from_loaded_cd_volume",
                        lambda *a, **k: found)
    answer = "I could not find the milestone durations."
    assert rt._graft_named_community_tfc_span(answer, _rag(""), _ask("Hilltop District")) == answer


@pytest.mark.parametrize("exc", [RuntimeError("volume read failed"), ValueError("bad page")])
def test_graft_named_community_tfc_span_survives_a_failed_volume_read(monkeypatch, exc):
    from app.core.rag import retriever

    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(retriever, "community_tfc_span_excerpts_from_loaded_cd_volume", boom)
    answer = "I could not find the milestone durations."
    assert rt._graft_named_community_tfc_span(answer, _rag(""), _ask("Riverside Quarter")) == answer


@pytest.mark.parametrize("group, answer, start", [
    # only the longest figure: the difference is missing
    ("Hilltop District", "Milestone 3 is the longest, at 610 days.", "Among the Hilltop District"),
    ("Riverside Quarter", "Milestone 1 is the longest, at 420 days.", "Among the Riverside Quarter"),
    # only the difference: the longest figure is missing
    ("Hilltop District", "The longest exceeds the shortest by 360 days.", "Among the Hilltop District"),
    ("Riverside Quarter", "The longest exceeds the shortest by 55 days.", "Among the Riverside Quarter"),
])
def test_graft_named_community_tfc_span_replaces_an_answer_with_only_one_of_the_two_figures(
        group, answer, start):
    out = rt._graft_named_community_tfc_span(answer, _rag(), _ask(group))
    assert out != answer and out.startswith(start)


@pytest.mark.parametrize("target, exc", [
    ("format_named_community_tfc_span_line", RuntimeError("format failed")),
    ("compose_named_community_tfc_span", ValueError("bad rows")),
])
def test_graft_named_community_tfc_span_passes_the_answer_through_when_composing_fails(
        monkeypatch, target, exc):
    from app.core.rag import retriever

    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(retriever, target, boom)
    answer = "Only the first two milestones were listed in the excerpts."
    assert rt._graft_named_community_tfc_span(answer, _rag(), _ask("Hilltop District")) == answer
