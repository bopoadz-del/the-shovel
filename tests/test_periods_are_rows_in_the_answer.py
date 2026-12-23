"""An answer about a tool's per-period rows reaches the user as the model
wrote it. 23 Dec 2026: the platform no longer adds a second table of the rows
under an answer for the way it laid them out; how to lay out a series is in
the standing rules the model reads. The driver path with a scripted model."""

import pytest

from app.agents.driver import loop as driver_loop  # noqa: F401 -- the path under test
from app.agents.driver import llm
from tests.test_driver_mode import _agent, _call, _no_retrieval, _run, _scripted
from tests.test_driver_mode import _stream_through_call  # noqa: F401 -- the harness's autouse stream fixture

ROWS = [{"month": 1, "billing": 410500.0, "cumulative": 410500.0},
        {"month": 2, "billing": 395250.0, "cumulative": 805750.0},
        {"month": 3, "billing": 394250.0, "cumulative": 1200000.0}]


def _turn(monkeypatch, answer, rows=ROWS):
    _no_retrieval(monkeypatch)
    seen = []
    replies = [
        {"content": "", "tool_calls": [_call("select_hat", {"hat": "commercial"}, "c1")]},
        {"content": "", "tool_calls": [_call("cash_flow_forecast", {"contract_value": 1200000,
                                                                     "duration_months": len(rows)}, "c2")]},
        {"content": answer},
    ]
    monkeypatch.setattr(llm, "call", _scripted(replies, seen))
    agent = _agent()

    async def fake_tool(call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"status": "success", "s_curve_data": rows,
                                       "summary_metrics": {"peak_month": 1}}}

    monkeypatch.setattr(agent, "_run_tool_call", fake_tool)
    events = _run(agent, user_message="Cash flow for 1,200,000 over the contract", project_id="synthetic-proj")
    return "".join(e["content"] for e in events if e["type"] == "token")


SIDEWAYS = ("| | Month 1 | Month 2 | Month 3 |\n|---|---|---|---|\n"
            "| Billing | 410,500 | 395,250 | 394,250 |\n| Cumulative | 410,500 | 805,750 | 1,200,000 |")
BY_ROW = ("| Month | Billing | Cumulative |\n|---|---|---|\n| 1 | 410,500 | 410,500 |\n"
          "| 2 | 395,250 | 805,750 |\n| 3 | 394,250 | 1,200,000 |")


def _row_lines(text):
    return [line for line in text.splitlines() if line.startswith("| ") and "---" not in line]


@pytest.mark.parametrize("table", [BY_ROW, SIDEWAYS])
def test_the_table_the_model_wrote_is_the_only_one(monkeypatch, table):
    text = _turn(monkeypatch, "Forecast:\n" + table)
    assert table in text and len(_row_lines(text)) == len(_row_lines(table)), text


def test_an_answer_that_does_not_show_the_list_gets_no_table(monkeypatch):
    text = _turn(monkeypatch, "The contract runs three months; the peak is in the first month.")
    assert not _row_lines(text), text


# --- what a reader returned, and a result inside a result, are not rows -----

INDEX = [{"section": 1, "pages": "p.3", "items": 3, "depth": 0},
         {"section": 2, "pages": "p.4", "items": 7, "depth": 1},
         {"section": 3, "pages": "p.9", "items": 12, "depth": 1}]


def _reading_turn(monkeypatch, tool, result, answer):
    _no_retrieval(monkeypatch)
    replies = [{"content": "", "tool_calls": [_call(tool, {}, "c1")]}, {"content": answer}]
    monkeypatch.setattr(llm, "call", _scripted(replies, []))
    agent = _agent()

    async def fake_tool(call, api_key=None, project_id=None, conversation_id=None, **kw):
        return {"ok": True, "result": {"status": "success", **result}}

    monkeypatch.setattr(agent, "_run_tool_call", fake_tool)
    events = _run(agent, user_message="A question the listing helps to answer", project_id="synthetic-proj")
    return "".join(e["content"] for e in events if e["type"] == "token")


@pytest.mark.parametrize("tool", sorted(driver_loop.sources.RETRIEVAL_TOOLS))
def test_what_a_retrieval_or_navigation_tool_returned_is_never_added_as_a_table(monkeypatch, tool):
    """A reader's listing is a document's content for the model to read. An
    answer that happens to write one of its numbers (a 3, a 7) gets no
    table of the listing under it."""
    text = _reading_turn(monkeypatch, tool, {"sections": INDEX}, "The work has 3 parts and takes 7 weeks.")
    assert not _row_lines(text), text


def test_a_turn_whose_tool_returns_one_result_per_document_adds_no_table_of_them(monkeypatch):
    heads = [{"document_id": "d-1", "filename": "bill.xlsx", "status": "success",
              "rows_scanned": 40, "count": 3, "sum": 1200.0}]
    text = _reading_turn(monkeypatch, "cash_flow_forecast", {"bills": heads}, "The three rows total 1,200.")
    assert not _row_lines(text), text
