"""Bill path, one way only (owner, 13 Dec): the excerpt composers are asleep.

A bill fact reaches the model by one path only: bill_rows_read gives the
rows with their ids, the model names the ids, and bill_rows_aggregate checks
them and returns the sum. Every other path that read a bill figure out of the
retrieved excerpts and handed it over as the answer is asleep:

- the priced-row and Part Summary short-circuits, which answered without
  the model;
- the two bill parts of the forced-retry composer;
- the first-pass skip, which held back the evidence loop when an excerpt
  composer would have answered;
- the four bill entries of the pre-gate answer composers;
- the PRICED BOQ ROW, RATE ONLY and PART SUMMARY TOTAL headers in the
  excerpt system message.

Each test patches the composers so that they WOULD parse a figure. The
answer must still be "nothing composed". This makes the test non-vacuous:
it fails if any of the composers is reached again.
"""

from __future__ import annotations

from app.agents import runtime
from app.core.rag import retriever
from app.core.rag.inject import format_chunks_as_system_message
from app.core.rag.vector_store import Chunk

_FIGURE = "Item: quantity 10, rate 2.00, amount 20.00"
_RAG = {"role": "system", "content": "excerpt text"}
_MSGS = [{"role": "user", "content": "what is the amount of the item"}]

_BILL_COMPOSER_KEYS = {
    "priced_boq_item", "part_summary_total",
    "combined_part_summary_total", "rate_only_item",
}


def _bill_composers_would_answer(monkeypatch) -> None:
    monkeypatch.setattr(retriever, "compose_priced_boq_row", lambda q, e: {"amount": "20.00"})
    monkeypatch.setattr(retriever, "query_asks_for_part_summary_total", lambda q: True)
    monkeypatch.setattr(retriever, "compose_part_summary_total", lambda q, e: {"total": "20.00"})
    monkeypatch.setattr(retriever, "query_asks_combined_part_summary", lambda q: True)
    monkeypatch.setattr(
        retriever, "compose_combined_part_summary_total", lambda q, e: {"total": "40.00"},
    )
    monkeypatch.setattr(runtime, "_compose_priced_boq_instead_of_retry", lambda t, r, m: _FIGURE)
    monkeypatch.setattr(runtime, "_compose_part_summary_instead_of_retry", lambda t, r, m: _FIGURE)


def test_priced_row_short_circuit_is_asleep(monkeypatch):
    _bill_composers_would_answer(monkeypatch)
    assert runtime._should_short_circuit_priced_boq(_RAG, _MSGS, has_predispatch=False) == ""


def test_part_summary_short_circuit_is_asleep(monkeypatch):
    _bill_composers_would_answer(monkeypatch)
    assert runtime._should_short_circuit_part_summary(_RAG, _MSGS, has_predispatch=False) == ""


def test_retry_composer_keeps_only_the_users_own_takeoff(monkeypatch):
    _bill_composers_would_answer(monkeypatch)
    monkeypatch.setattr(runtime, "_compose_user_priced_takeoff_instead_of_retry", lambda t, m: "")
    assert runtime._compose_excerpt_boq_instead_of_retry("", _RAG, _MSGS) == ""
    # The user's own figures (volume x the user's rate) are not a bill read.
    monkeypatch.setattr(
        runtime, "_compose_user_priced_takeoff_instead_of_retry", lambda t, m: "takeoff",
    )
    assert runtime._compose_excerpt_boq_instead_of_retry("", _RAG, _MSGS) == "takeoff"


def test_first_pass_does_not_skip_the_evidence_loop_on_a_bill_figure(monkeypatch):
    _bill_composers_would_answer(monkeypatch)
    assert runtime._first_pass_composes_figure("what is the total", "x") is False


def test_no_pre_gate_composer_grafts_a_bill_figure():
    keys = {name for name, _fn in runtime._PRE_GATE_ANSWER_COMPOSERS}
    assert not keys & _BILL_COMPOSER_KEYS


def test_excerpt_message_has_no_bill_answer_header(monkeypatch):
    monkeypatch.setattr(retriever, "query_asks_for_boq_item_amount", lambda q: True)
    monkeypatch.setattr(retriever, "extract_asked_cesmm_codes", lambda q: ["X1.1"])
    monkeypatch.setattr(retriever, "compose_priced_boq_row", lambda q, e: {"amount": "20.00"})
    monkeypatch.setattr(retriever, "chunk_states_rate_only_item", lambda t, c: True)
    monkeypatch.setattr(retriever, "query_asks_for_part_summary_total", lambda q: True)
    monkeypatch.setattr(retriever, "compose_part_summary_total", lambda q, e: {"total": "20.00"})
    chunks = [
        Chunk(
            chunk_id="c1", project_id="p", doc_id="d1",
            chunk_index=0, text="excerpt text", score=0.9,
        )
    ]
    content = format_chunks_as_system_message(chunks, 4, query="what is the amount")["content"]
    for header in ("PRICED BOQ ROW", "RATE ONLY", "PART SUMMARY TOTAL"):
        assert header not in content, header
