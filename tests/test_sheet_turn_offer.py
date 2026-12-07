"""A sheet turn's offer and its one refusal: the calculator tool is taken
out of the round's tools and the sheet's two tools are added; a calculator
call is refused toward run_step; every other tool name is not refused.
Every tool list below is invented for the test."""
import pytest

from app.agents.driver import tools


def _t(name):
    return {"type": "function", "function": {"name": name, "parameters": {}}}


def _names(offer):
    return [(t.get("function") or {}).get("name") for t in offer]


@pytest.mark.parametrize("others", [["search_documents"], ["fetch_document", "lookup", "run_workflow"]])
def test_the_calculator_is_taken_out_and_the_sheet_tools_added(others):
    offer = tools.sheet_offer([_t(n) for n in others] + [_t(tools.CALCULATOR)])
    assert _names(offer) == others + [tools.SHEET_UPDATE, tools.RUN_STEP]


@pytest.mark.parametrize("others", [["search_documents"], ["fetch_document", "lookup"]])
def test_a_round_without_the_calculator_keeps_every_tool(others):
    offer = tools.sheet_offer([_t(n) for n in others])
    assert _names(offer) == others + [tools.SHEET_UPDATE, tools.RUN_STEP]


@pytest.mark.parametrize("round_names", [[], [tools.CALCULATOR]])
def test_an_empty_or_calculator_only_round_offers_the_sheet_tools_only(round_names):
    assert _names(tools.sheet_offer([_t(n) for n in round_names])) == [tools.SHEET_UPDATE, tools.RUN_STEP]


def test_a_tool_without_a_function_block_is_kept():
    odd = {"type": "function"}
    assert tools.sheet_offer([odd, _t(tools.CALCULATOR)])[0] is odd


@pytest.mark.parametrize("round_names", [["search_documents", tools.CALCULATOR], [tools.CALCULATOR, "lookup"]])
def test_the_round_list_is_not_changed_in_place(round_names):
    round_tools = [_t(n) for n in round_names]
    tools.sheet_offer(round_tools)
    assert _names(round_tools) == round_names


def test_the_calculator_is_refused_toward_a_plan_step_and_run_step():
    said = tools.sheet_refusal(tools.CALCULATOR)
    assert said.startswith(f"{tools.CALCULATOR} is not offered on a sheet turn and did not run")
    assert "nothing was stored" in said
    assert tools.SHEET_UPDATE in said and tools.RUN_STEP in said and "formula:<calculation name>" in said


@pytest.mark.parametrize("name", [tools.RUN_STEP, tools.SHEET_UPDATE, "search_documents", "", None, 7,
                                  tools.CALCULATOR.upper(), tools.CALCULATOR + "_v2"])
def test_no_other_name_is_refused(name):
    assert tools.sheet_refusal(name) == ""


@pytest.mark.parametrize("round_no,question", [(1, "volume of a 4 m by 2 m pit"), (6, "cost of 30 items")])
def test_the_sheet_note_says_a_formula_runs_only_as_a_plan_step(round_no, question):
    """The sheet's rules, sent every sheet round, say that on the sheet a
    formula is run by a plan step and run_step, not by a calculator call."""
    from app.agents.driver import loop, sheet

    note = loop._sheet_note(sheet.new_sheet(f"t{round_no}", question), round_no, 0.0)
    assert ("On this sheet a formula is run by a plan step and run_step, never by a separate "
            "calculator call.") in note
    assert question in note
