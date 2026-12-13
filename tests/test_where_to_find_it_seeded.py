"""The source map is general teaching: it comes back for a duration ask on any
element, it has a row for every discipline, and it carries no figure and no
word that belongs to one project.

The file is data. Nothing here reads a value out of it into code. Delete the
file and every test here goes red.
"""
from __future__ import annotations

import os
import re

import pytest

from tests.test_cost_buildup_norms_seeded import _knowledge_dir, every_note_ingested  # noqa: F401

_NAME = "where_to_find_it.md"

# General shapes of a document code, a location number and a chainage. They
# are patterns of a KIND of project word, never one project's own name.
_PROJECT_WORDS = (
    re.compile(r"\b[A-Z]{2}-[A-Z]{3}-\d{3}-"),
    re.compile(r"\bDD-\d{4}-\d{3}"),
    re.compile(r"\bsegments?\s+\d+", re.IGNORECASE),
    re.compile(r"\bchainage\s+\d+", re.IGNORECASE),
)


def _text(name: str = _NAME) -> str:
    with open(os.path.join(_knowledge_dir(), name), encoding="utf-8") as fh:
        return fh.read()


@pytest.mark.parametrize("ask", [
    "how long are the culvert shop drawings",
    "how long are the manhole shop drawings",
])
def test_a_duration_ask_retrieves_the_source_map(every_note_ingested, ask):  # noqa: F811
    from app.core.rag.retriever import retrieve_with_filter

    chunks, _noise = retrieve_with_filter(ask, every_note_ingested, k=8)
    got = [c.doc_id for c in chunks]
    assert _NAME in got, f"{ask!r} retrieved {got}"


@pytest.mark.parametrize("kind", [
    "contract data", "design basis", "procurement schedule", "NCR log", "HSE plan",
    "priced bill", "programme", "project profile", "programme's calendar",
])
def test_every_discipline_has_a_row(kind):
    assert kind.lower() in _text().lower(), kind


def test_the_source_map_carries_no_figure():
    # A formula name may hold no digit either; the map names places, not values.
    assert not re.search(r"\d", _text()), re.findall(r".*\d.*", _text())


@pytest.mark.parametrize("name", [_NAME, "cost_buildup_norms.md"])
def test_no_project_words(name):
    text = _text(name)
    for pat in _PROJECT_WORDS:
        assert not pat.search(text), (name, pat.pattern, pat.findall(text))


@pytest.mark.parametrize("place", ["project profile", "contract", "programme's calendar"])
def test_the_working_week_comes_from_the_project_before_the_norms(place):
    """The map has a row for the working week, and the norms' planning section
    defers to the same project sources before its general shifts apply."""
    row = [ln for ln in _text().splitlines() if ln.lower().startswith("| working week")]
    assert len(row) == 1, row
    assert place in row[0].lower(), (place, row[0])
    norms = _text("cost_buildup_norms.md")
    planning = norms[norms.index("## 8. Planning"):]
    flat = " ".join(planning.split()).lower()
    assert "project profile, the contract, or the programme's calendar" in flat
    assert "apply only when none of these gives one" in flat
