"""One bill path (owner 13 Dec): a derived priced bill's text and rows reach
the model only through bill_rows_read / bill_rows_aggregate.

Search, the excerpt marker (first pass and evidence loop), and the document
fetch hand a derived bill as a reference only. The rule is keyed on the
document's metadata ``derivation``, never on words; every test builds its own
documents and a neutral non-bill neighbour that must pass through untouched.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.core import bill_derived, projects

_BILL_LINE = "Item 7 Granular fill 1,460 m3 31.00 45,260.00"
_OTHER_LINE = "Clause 4.2 granular fill shall be compacted in layers"


@pytest.fixture
def one_bill(monkeypatch):
    monkeypatch.setattr(projects, "document_derivations",
                        lambda ids: {i: bill_derived.DERIVATION for i in ids if i == "bill-1"})
    monkeypatch.setattr(projects, "document_kinds", lambda ids: {})


def _chunk(doc_id, text, i=0):
    return SimpleNamespace(doc_id=doc_id, chunk_index=i, score=1.0, text=text,
                           source_name=f"{doc_id}.xlsx")


def test_a_handed_excerpt_of_a_derived_bill_is_a_reference_only(one_bill):
    from app.core.rag.evidence_actions import chunks_to_text

    text = chunks_to_text([_chunk("bill-1", _BILL_LINE), _chunk("spec-1", _OTHER_LINE)])
    assert "1,460" not in text and "45,260.00" not in text
    assert bill_derived.REFERENCE_NOTE in text
    assert "doc_id=bill-1" in text          # which bill holds a match is still said
    assert _OTHER_LINE in text               # a non-bill document is untouched


def test_a_search_on_a_word_printed_in_the_bill_returns_the_reference_only(one_bill):
    from app.agents.base.tools import withhold_derived_bill_rows

    rows = [
        {"document_id": "bill-1", "filename": "b.xlsx", "snippet": _BILL_LINE, "score": 0.9},
        {"document_id": "spec-1", "filename": "s.pdf", "snippet": _OTHER_LINE, "score": 0.8},
        {"document_id": "bill-1", "filename": "b.xlsx", "snippet": _BILL_LINE, "score": 0.7},
    ]
    out = withhold_derived_bill_rows(rows)
    assert out == [
        {"document_id": "bill-1", "filename": "b.xlsx", "note": bill_derived.REFERENCE_NOTE},
        rows[1],
    ]


def test_a_fetch_of_a_derived_bill_hands_no_text(monkeypatch):
    from app.agents import runtime

    docs = [{"id": "bill-1", "original_name": "b.xlsx", "file_path": "",
             "metadata": {"derivation": bill_derived.DERIVATION, "derived_from": "src-1"}}]
    monkeypatch.setattr(projects, "list_documents", lambda pid, **_kw: docs)
    content, doc, err = runtime._fetch_document_content("p-1", "bill-1", "")
    assert err is None and doc["id"] == "bill-1"
    assert content["text"] == bill_derived.REFERENCE_NOTE


def test_is_derived_bill_reads_the_metadata_only():
    assert bill_derived.is_derived_bill({"metadata": {"derivation": bill_derived.DERIVATION}})
    assert bill_derived.is_derived_bill({"metadata": '{"derivation": "%s"}' % bill_derived.DERIVATION})
    assert not bill_derived.is_derived_bill({"metadata": {}, "original_name": "bill.xlsx"})
    assert not bill_derived.is_derived_bill(None)
