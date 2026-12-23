"""The 18 words of the tester's machinery list (TESTER_MACHINERY_WORDS.md) are
ordinary words too: a maturity index, a vector sum, a pipeline, a token
payment. 23 Dec 2026: the exit check leaves them as written; it was taking
them out of right answers. Own inputs, no real document/answer strings.
"""

from __future__ import annotations

import pytest

from app.agents.answer_exit import _machine_wording


@pytest.mark.parametrize(
    ("term", "variant"),
    [
        ("embedding", "embedding"),
        ("embeddings", "EMBEDDINGS"),
        ("vector", "vector"),
        ("vectors", "Vectors"),
        ("indexed", "indexed"),
        ("index", "Index"),
        ("indexes", "indexes"),
        ("top-k", "top-k"),
        ("rag", "RAG"),
        ("llm", "LLM"),
        ("token", "token"),
        ("tokens", "Tokens"),
        ("pipeline", "pipeline"),
        ("reranker", "reranker"),
    ],
)
def test_a_listed_word_is_left_as_written(term, variant):
    assert _machine_wording(f"The {variant} is 5.") == f"The {variant} is 5."


@pytest.mark.parametrize(
    "phrase",
    [
        "context window",
        "semantic search",
    ],
)
def test_a_listed_phrase_is_left_as_written(phrase):
    assert _machine_wording(f"The {phrase} is used here.") == f"The {phrase} is used here."


@pytest.mark.parametrize(
    "line",
    [
        "3 of 5 project documents indexed",
        "12 of 12 documents indexed",
        "This project has no indexed documents yet",
        "the indexed files are listed",
    ],
)
def test_document_status_indexed_is_preserved(line):
    out = _machine_wording(line)
    assert "indexed" in out.lower()


@pytest.mark.parametrize(
    "token_in_filename",
    [
        "WORD-SPEC-TOKEN-FENWICK-20260819-081916",
        "SPEC-VECTOR-9.docx",
    ],
)
def test_term_inside_a_filename_is_preserved(token_in_filename):
    out = _machine_wording(token_in_filename)
    assert token_in_filename.lower() in out.lower()
