"""A scope gate that elects no contract drops nothing.

Measured on the live corpus (RUN 15 trace): when a question is recognised as
asking for a contract particular, the unnamed-contract election
(:func:`elect_answer_bearing_contract`, used by ``_ContractScope``) needs a
particulars row that ``particulars_chunk_states_a_value`` accepts — a
``key: value`` line. A Contract Data piece whose label and value sit on
adjacent lines with no colon is not recognised, the election elects NOTHING,
and the fence then dropped EVERY piece of the asked contract (13, 31 and 14
pieces in three measured searches). The model was left with the bill and the
programme and reported the contract figure absent, while the same search
worded so the gate did not fire returned the particulars piece at rank 1.

The general rule pinned here: where the election cannot decide, the fence
must not decide for the model. With no election, a piece that states the
asked particular's label stays in the pool and ranking decides — even when
its value line is in a layout the filled-row parser does not read. A piece
that never states the asked label stays dropped, and when the election DOES
elect a contract the fence is unchanged.

Fixture-only contract ids, party and figures; the mechanism under test is
which pieces survive the fence, not any live value.
"""
from __future__ import annotations

import pytest

from app.core.rag.retriever import (
    _ContractScope,
    chunk_answers_asked_particular,
    elect_answer_bearing_contract,
    query_asks_for_contract_particulars,
)

NAME_A = "QX-2024-310_Harbour Point Utilities Package_Vol 1 - Conditions of Contract.pdf"
NAME_B = "QX-2022-118 - Volume 1 - Conditions of Contract.pdf"

# Two particulars layouts the filled-row predicate does not parse: label and
# value on adjacent lines, no colon. Both state a retention figure.
NOCOLON_A = (
    "Particular Conditions Part A - Contract Data\n\n"
    "Percentage of Retention\n7.5% of each Interim Payment Certificate\n\n"
    "Limit of Retention Money\n4% of the Contract Price\n"
)
NOCOLON_A2 = (
    "Contract Data\n\n"
    "Limit of Retention Money\n2.5% of the Accepted Contract Amount\n\n"
    "Percentage of Retention\n5% of each Interim Payment Certificate\n"
)
PROSE_B = (
    "8.8 Delay Damages\nThe Contractor shall pay delay damages at the rate "
    "stated in the Contract Data. Retention shall be dealt with as stated "
    "in the Contract Data.\n"
)
# An index-time prefixed row with a `key: value` line: answer-bearing, so the
# election DOES elect its contract and the fence must still fire.
COLON_ROW_B = (
    "CONTRACT DATA particulars [QX-2022-118 - Volume 1 - Conditions of Contract.pdf].\n"
    "Particular Conditions Part A - Contract Data\n"
    "Percentage of Retention: 5% of each Interim Payment Certificate\n"
    "Limit of Retention Money: 4% of the Contract Price"
)

Q_RETENTION = "What is the retention percentage stated in the Contract Data?"
Q_LIMIT = "What limit of retention money does the Contract Data state?"


@pytest.mark.parametrize(
    "query,chunk",
    [(Q_RETENTION, NOCOLON_A), (Q_LIMIT, NOCOLON_A2)],
)
def test_no_election_keeps_the_piece_that_states_the_asked_label(query, chunk):
    """No answer-bearing row in the pool -> the label-bearing piece stays."""
    assert query_asks_for_contract_particulars(query)
    assert not chunk_answers_asked_particular(query, chunk)
    docs = [(NAME_A, chunk), (NAME_B, PROSE_B)]
    assert elect_answer_bearing_contract(query, docs) is None

    scope = _ContractScope(query, ranked_docs=iter(docs))
    assert scope.winning is None
    assert scope.allow(NAME_A, chunk), (
        "the fence elected no contract yet dropped the piece stating "
        "the asked label in an unparsed layout"
    )
    assert scope.winning is None, "keeping a piece must not elect a winner"


SCANNED_ENGINEER_NOCOLON = (
    "Particular Conditions - Contract Data\n\n"
    "Engineer\nHarbour Point Engineering Consultants\n"
)


@pytest.mark.parametrize(
    "query",
    [
        "Who is the Engineer's Representative under this contract?",
        "Who is the Employer's Representative under this contract?",
    ],
)
def test_no_election_still_drops_a_piece_with_no_claim_to_the_ask(query):
    """The election declining must not surface a neighbouring particular as
    the answer: a piece that names a DIFFERENT role than the one asked, and
    never states the asked one, is still dropped when no contract is
    elected."""
    assert query_asks_for_contract_particulars(query)
    docs = [(NAME_A, SCANNED_ENGINEER_NOCOLON), (NAME_B, PROSE_B)]
    assert elect_answer_bearing_contract(query, docs) is None
    scope = _ContractScope(query, ranked_docs=iter(docs))
    assert not scope.allow(NAME_A, SCANNED_ENGINEER_NOCOLON)


@pytest.mark.parametrize("query", [Q_RETENTION, Q_LIMIT])
def test_an_elected_contract_still_locks_the_pool(query):
    """The negative: when the election CAN decide, the fence still fires."""
    docs = [(NAME_A, NOCOLON_A), (NAME_B, COLON_ROW_B)]
    elected = elect_answer_bearing_contract(query, docs)
    assert elected == "qx-2022-118"

    scope = _ContractScope(query, ranked_docs=iter(docs))
    assert scope.allow(NAME_B, COLON_ROW_B)
    assert not scope.allow(NAME_A, NOCOLON_A), (
        "an elected contract must still drop the other contract's pieces"
    )
    assert not scope.allow(NAME_A, PROSE_B)


# ── the public path: retrieval keeps the piece when nothing is elected ──────


@pytest.fixture()
def retention_corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "fake")
    monkeypatch.delenv("MASTER_CORPUS_SOURCE_PROJECT_ID", raising=False)

    from sqlalchemy import delete as _sa_delete

    from app.core import projects as projects_mod
    from app.core.rag import embeddings as _emb
    from app.core.rag import retriever as ret
    from app.core.rag import vector_store as _vs
    from app.core.users import SYSTEM_USER_ID, ensure_user_exists
    from tests._isolated_store import give_documents_table

    project = "scope_no_election_corpus"
    ensure_user_exists(SYSTEM_USER_ID, role="admin")
    if projects_mod.get_project(project) is None:
        projects_mod.create_project(
            "Scope No-Election Corpus",
            user_id=SYSTEM_USER_ID,
            project_id=project,
            origin="system_seed",
        )

    _emb.reset_embedder_cache()
    _vs.reset_store_cache()
    from app.core.rag.embeddings import Embedder
    from app.core.rag.vector_store import get_store

    embedder = Embedder(model_name="fake")
    store = get_store(dim=embedder.dim)
    give_documents_table(store)
    with store._lock, store._session_factory()() as session:
        session.execute(_sa_delete(store._rag_chunk_cls))
        session.commit()

    names = {}
    for doc_id, name, text in (
        ("qx24_cd", NAME_A, NOCOLON_A),
        ("qx22_gc", NAME_B, PROSE_B),
    ):
        names[doc_id] = name
        store.upsert_chunks(project, doc_id, [text], embedder.encode([text]))

    monkeypatch.setattr(ret, "_doc_name_for_id", lambda did: names.get(did, ""))
    yield ret, names, project
    _emb.reset_embedder_cache()
    _vs.reset_store_cache()


def test_retrieval_keeps_the_no_colon_particulars_piece(retention_corpus):
    """Through retrieve_with_filter: the piece survives with no election."""
    ret, names, project = retention_corpus
    chunks, _ = ret.retrieve_with_filter(Q_RETENTION, project, k=5)
    got = {(names.get(c.doc_id, ""), c.text or "") for c in chunks}
    texts = [text for _name, text in got]
    assert any("Percentage of Retention" in t for t in texts), (
        "the no-colon particulars piece was dropped with no contract elected:\n"
        + "\n".join(f"  {n} :: {t[:70]!r}" for n, t in got)
    )
    assert any(names.get(c.doc_id, "") == NAME_B for c in chunks), (
        "the other contract's piece was dropped with no contract elected"
    )
