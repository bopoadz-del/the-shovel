"""The "Unverified attribution removed" note is shown only when the removed
attribution named a source a reader could look up. Live: the model's own
"Source: the platform's calculator, on your inputs" line, a bare "Sources:"
heading and "this is general knowledge" drew the note. Scripted model."""
from __future__ import annotations

import pytest

from tests.lane5_core_support import answer_text, drive, install_driver_stream

NOTE = "Unverified attribution removed"


@pytest.mark.parametrize("answer", [
    "25% is done.\n\nSource: platform progress formula, run on your figures.",
    "25% is done.\n\n**Sources:**",
    "25% is done.\n\nSource: this is general knowledge, not a project document.",
])
def test_a_removed_line_that_names_no_source_draws_no_note(monkeypatch, answer):
    install_driver_stream(monkeypatch)
    events, _ = drive(monkeypatch, "2,000 m total, 500 m laid: how far along?", [{"content": answer}])
    assert NOTE not in answer_text(events)


def test_a_removed_line_that_names_a_source_still_draws_the_note(monkeypatch):
    install_driver_stream(monkeypatch)
    events, _ = drive(monkeypatch, "What governs the minimum slab thickness?",
                      [{"content": "The minimum thickness follows the code table.\n\n"
                                   "Source: ACI 318-19 Table 7.3.1.1."}])
    assert NOTE in answer_text(events)


@pytest.mark.parametrize("cited", [
    "Culvert General Notes, Sheet 4",        # the read document, by its title
    "Ventilation Schedule, Sheet 2",         # a document nothing read
])
def test_the_note_is_true_of_a_read_document_named_by_title_and_of_one_nothing_read(cited):
    """The line is taken out because its words match no file name the turn
    read, whether or not the document they mean was read: the note says
    that, and never that nothing read it."""
    from app.agents.citation_provenance import UNVERIFIED_NOTE, build_evidence, gate

    read = "demo_drawing_17.pdf"
    rag = {"role": "system", "content": "AUTHORITATIVE REFERENCE CONTEXT\n"
           f"[doc_id=d1 chunk=0 score=0.700 src={read}] CULVERT GENERAL NOTES. Concrete is grade C35/45."}
    out = gate(f"The concrete is C35/45.\n\nSource: {cited}", rag, [])
    names = [str(n).lower() for n in build_evidence(rag, []).source_names()]
    assert names and not any(cited.lower() in n or n in cited.lower() for n in names)
    assert cited not in out and out.endswith(UNVERIFIED_NOTE)
    assert "in words that match no file this turn read" in UNVERIFIED_NOTE
    assert "nothing in this turn" not in UNVERIFIED_NOTE
