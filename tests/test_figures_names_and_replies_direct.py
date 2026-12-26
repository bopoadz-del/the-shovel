"""The small helpers behind given figures, file names and whole replies, called directly."""
import asyncio

import pytest

from app.agents import answer_exit, runtime
from app.agents.driver import render
from app.containers.construction import boq
from app.core import construction_knowledge as ck
from app.core import project_identity as pi


@pytest.mark.parametrize("given, read", [
    ("4", 4), ("8%", 8), ("1,200.0", 1200), ("1,200", None), ("0.5%", 0.5), (7, 7), (2.5, 2.5),
    (True, None), (None, None), ("8,5", 8.5), ("about ten", None), (float("inf"), None),
])
def test_a_stated_number_is_read_and_anything_else_is_not(given, read):
    assert boq._stated_number(given) == read


@pytest.mark.parametrize("given", [{}, {"overhead_percent": 10}])
def test_a_change_with_no_scope_and_no_cost_is_not_priced(given):
    out = asyncio.run(_container().change_order_impact({}, given))
    assert out["status"] == "error" and "cost_impact" not in out


@pytest.mark.parametrize("risks, scores", [
    ([{"description": "a", "likelihood": 4, "impact": 5}, {"description": "b", "risk_score": 9}], [20, 9]),
    ([{"description": "a", "likelihood": 2, "impact": True}, {"description": "b", "score": 3}], [3, None]),
])
def test_only_figures_score_a_risk(risks, scores):
    out = asyncio.run(_container().risk_register_auto_populate({}, {"risks": risks}))
    assert [r["risk_score"] for r in out["risk_register"]] == scores


@pytest.mark.parametrize("given", [{}, {"risks": []}])
def test_no_risks_given_makes_no_register(given):
    out = asyncio.run(_container().risk_register_auto_populate({}, given))
    assert out["status"] == "error" and out["risk_register"] == []


def _container():
    from app.containers.construction import ConstructionContainer

    return ConstructionContainer()


@pytest.mark.parametrize("forbidden, allowed, rule_forbids, rule_allows", [
    ("CLOSED", None, ["CLOSED"], []),
    (None, "OPEN, HELD", [], ["OPEN", "HELD"]),
])
def test_the_words_the_caller_read_are_the_rule(forbidden, allowed, rule_forbids, rule_allows):
    text = "A sheet marked CLOSED goes back. It may be OPEN or HELD."
    rule, why = ck.design_review_rule_given(text, forbidden, allowed)
    assert why == "" and rule["forbidden_statuses"] == rule_forbids and rule["allowed_statuses"] == rule_allows
    assert ck._status_words("OPEN; HELD") == ck._status_words(["OPEN", "HELD"]) == ["OPEN", "HELD"]


@pytest.mark.parametrize("forbidden, reason", [(None, ""), ("SHELVED", "SHELVED")])
def test_no_words_or_words_not_in_the_text_give_no_rule(forbidden, reason):
    rule, why = ck.design_review_rule_given("A sheet marked CLOSED goes back.", forbidden, None)
    assert rule is None and reason in why and bool(why) is bool(reason)


@pytest.mark.parametrize("a, b, same", [(100.0, 100.4, True), (100.0, 101.0, False), (0.0, 0.004, True)])
def test_a_written_figure_is_the_same_within_rounding(a, b, same):
    assert render._near(a, b) is same


@pytest.mark.parametrize("word, held", [("girder", True), ("zanzibar", False)])
def test_a_word_is_looked_up_once_in_the_library_table_the_search_reads(monkeypatch, word, held):
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.core import projects
    from app.core.models import rag_chunk_table_name
    from app.core.rag import retriever

    monkeypatch.setenv("RAG_VECTOR_NAMESPACE", "v2")
    table = rag_chunk_table_name("v2")
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    with engine.begin() as con:
        con.execute(text(f"CREATE TABLE {table} (project_id TEXT, text TEXT)"))
        con.execute(text(f"INSERT INTO {table} VALUES ('lib', 'A Girder spans.'), ('mine', 'Zanzibar yard')"))
    monkeypatch.setattr(projects, "SessionLocal", sessionmaker(bind=engine))
    monkeypatch.setattr(retriever, "_general_knowledge_project_ids", lambda: ["lib"])
    monkeypatch.setattr(pi, "_LIBRARY_SEEN", {})
    assert pi._in_library(word) is held
    # The second look answers from what was seen: the table is gone.
    with engine.begin() as con:
        con.execute(text(f"DROP TABLE {table}"))
    assert pi._in_library(word) is held


@pytest.mark.parametrize("value", [None, 12, ""])
def test_what_is_not_text_passes_the_name_rule_as_it_is(value):
    red = pi.Redactor("p1", ["Lusail"], [{"id": "a1b2c3", "original_name": "Lusail_BOQ.xlsx"}])
    assert red.text(value) == value


@pytest.mark.parametrize("text", ["", "   ", None])
def test_an_empty_reply_is_not_called_talk_about_the_platform(text):
    assert answer_exit.only_internals(text) is False
    assert runtime._exit_leaves_nothing(text) is False


@pytest.mark.parametrize("text", ['loads: {"dead": 40}', "spans: [north, south]"])
def test_a_bracket_the_writer_used_for_a_list_stays(text):
    assert answer_exit._drop_dumps(text) == text


@pytest.mark.parametrize("name", ["qxnet_first_pass", "qxnet_second_pass"])
def test_a_step_name_is_marked_only_when_steps_are_judged(name):
    line = f"{name} came back"
    assert answer_exit._STEP in answer_exit._plain_identifiers(line, frozenset({name}))
    assert answer_exit._STEP not in answer_exit._plain_identifiers(line)
