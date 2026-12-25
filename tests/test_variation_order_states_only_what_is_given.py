"""A variation order carries its number, its approvers and its approval days
only when the call gives them; one not given is said to be not given. Every
name and figure here is invented."""
from __future__ import annotations

import asyncio
import json

import pytest

from tests.conftest import is_construction_kit_enabled

pytestmark = pytest.mark.skipif(not is_construction_kit_enabled(), reason="requires the construction kit")

PRICED = {"variation_data": {"description": "duct swap", "lines": [
    {"kind": "OMIT", "description": "duct A", "quantity": 30, "unit": "m", "rate": 700},
    {"kind": "ADD", "description": "duct B", "quantity": 30, "unit": "m", "rate": 950}]}}
BUILT_UP = {"variation_data": {"description": "extra blockwork", "direct_cost": 5000}, "contract_value": 200000}
GIVEN = [
    {"vo_number": "QX/VAR/044", "required_approvers": ["Qx Engineer", "Qx Employer"], "estimated_approval_days": 21},
    {"vo_number": 7, "required_approvers": "Qx Board", "estimated_approval_days": 0},
]
PRINTED = [["Approvers: Qx Engineer, Qx Employer", "Approval days: 21"], ["Approvers: Qx Board", "Approval days: 0"]]
BLANK = {"vo_number": None, "required_approvers": [""], "estimated_approval_days": " "}


def _draft(payload, params=None):
    from app.containers.construction import ConstructionContainer

    out = asyncio.run(ConstructionContainer().variation_order_manager(payload, params or {}))
    assert out["status"] == "success", out
    return out


def _chat(out):
    from app.agents.runtime import _recover_answer_from_tool_messages

    return _recover_answer_from_tool_messages("", [{"role": "tool", "content": json.dumps(out)}])


def _in_detail(payload, extra):
    return {**payload, "variation_data": {**payload["variation_data"], **extra}}


@pytest.mark.parametrize("payload", [
    PRICED, BUILT_UP,
    {**PRICED, "existing_vos": [{"total": 10}, {"total": 20}]},
    _in_detail(PRICED, BLANK), {**BUILT_UP, **BLANK},
])
def test_what_is_not_given_is_said_to_be_not_given(payload):
    out = _draft(payload)
    assert "vo_number" not in out
    assert out["approval_workflow"] == {
        "required_approvers": "not given; the contract sets who approves",
        "estimated_approval_days": "not given; the contract sets the approval time",
    }
    assert "recommended_action" not in out
    for text in (out["document_content"], _chat(out)):
        assert "Variation Order (number not given)" in text
        assert "Approvers: not given; the contract sets who approves" in text
        assert "Approval days: not given; the contract sets the approval time" in text
        assert "None" not in text and "VO-" not in text


@pytest.mark.parametrize("given,printed", zip(GIVEN, PRINTED, strict=True))
@pytest.mark.parametrize("place", ["variation_data", "top level", "params"])
def test_what_is_given_is_carried_and_printed_as_given(given, printed, place):
    if place == "variation_data":
        out = _draft(_in_detail(PRICED, given))
    elif place == "top level":
        out = _draft({**PRICED, **given})
    else:
        out = _draft(PRICED, given)
    assert out["vo_number"] == given["vo_number"]
    assert out["approval_workflow"] == {k: given[k] for k in ("required_approvers", "estimated_approval_days")}
    assert f"**Variation Order {given['vo_number']}**" in _chat(out)
    assert out["document_content"] == (
        f"Variation Order {given['vo_number']}\nType: mixed\nDescription: duct swap\nLines:\n"
        "  OMIT 30 m duct A @ 700 = -21000.0\n  ADD 30 m duct B @ 950 = 28500.0\nNet: 7500.0\nTotal: 7500.0\n"
        + "\n".join(printed))
    assert all(line in _chat(out) for line in printed)


@pytest.mark.parametrize("payload,line", [
    ({"description": "qx manhole", "amount": 45000}, "ADD qx manhole = 45000.0"),
    ({"variation_data": {"lines": [{"kind": "OMIT", "quantity": 4, "unit": "nr", "rate": 250}]}},
     "OMIT 4 nr @ 250 = -1000.0"),
])
def test_a_line_shows_only_what_it_gives(payload, line):
    out = _draft(payload)
    for text in (out["document_content"], _chat(out), out["description"]):
        assert "None" not in text
    assert f"  {line}\n" in out["document_content"]
    assert f"- {line}\n" in _chat(out)


@pytest.mark.parametrize("ask", ["ADD 120 m2 qx tiling @ 85 SAR/m2", "OMIT 40 m2 qx carpet @ 45 SAR/m2"])
def test_a_draft_with_nothing_given_passes_the_chained_workflow(ask):
    from app.containers.construction import ConstructionContainer

    out = asyncio.run(ConstructionContainer().intelligent_workflow(
        {"message": "Draft a variation order: " + ask}, {}))
    assert out["status"] == "success"
    assert out["consolidated_summary"]["total_schedule_impact_days"] == 0


@pytest.mark.parametrize("given,said", [
    (GIVEN[0], ["QX/VAR/044", "Qx Engineer", "21"]),
    ({}, ["(number not given)", "the contract sets who approves", "the contract sets the approval time"]),
])
def test_the_workflow_the_model_runs_hands_it_the_same(given, said):
    from app.agents.driver import routes

    out = asyncio.run(routes.run({"workflow": "variation_order_manager", "deliverable": True,
                                  "params": {"description": "qx item", "amount": 84000, **given}},
                                 "qx", None, None, "stated-only"))
    assert out["ok"] is True
    for words in said:
        assert words in out["answer"]
    assert "vo_number:** None" not in out["answer"]
    assert set(GIVEN[0]) <= set(routes.card_inputs("variation_order_manager"))


# -- a size in the description is not a rate; a line keeps the sign it was given ---------

@pytest.mark.parametrize("words", ["at 2.5 to 3 m deep", "at 4 m depth", "at 3.5-4 m deep", "at 12.75 m", "at 1.5 \u2013 2 m"])
def test_a_size_in_the_description_is_not_a_rate(words):
    from app.containers.construction.boq import _parse_vo_priced_lines

    assert _parse_vo_priced_lines(f"Omit 90 m of pipe {words}") == []
    line, = _parse_vo_priced_lines(f"Omit 90 m of pipe {words} at 410")   # the rate after the size is read
    assert (line["rate"], line["amount"]) == (410.0, -36900.0)


@pytest.mark.parametrize("rate, read", [("85", 85.0), ("1,250.50", 1250.5), ("SAR 85/m", 85.0), ("85 SAR", 85.0)])
def test_a_rate_is_still_read(rate, read):
    from app.containers.construction.boq import _parse_vo_priced_lines

    line, = _parse_vo_priced_lines(f"ADD 40 m drain @ {rate}")
    assert line["rate"] == read and line["amount"] == 40 * read


@pytest.mark.parametrize("off, on, net", [((-30, 700), (30, 948), 7440.0), ((-12, 55.5), (20, 10), -466.0)])
def test_lines_that_name_no_kind_keep_their_own_sign(off, on, net):
    out = _draft({"variation_data": {"description": "Swap one size for another", "lines": [
        {"description": "old", "quantity": off[0], "unit": "m", "rate": off[1]},
        {"description": "new", "quantity": on[0], "unit": "m", "rate": on[1]}]}})
    assert out["pricing"]["total_value"] == net
    assert [line["kind"] for line in out["lines"]] == ["OMIT", "ADD"] and out["vo_type"] == "mixed"


@pytest.mark.parametrize("key, amount", [("line_items", 5000), ("priced_rows", 72.5)])
def test_a_workflow_names_the_params_that_are_not_its_inputs(key, amount):
    from app.agents.driver import routes

    def ran(params):
        return asyncio.run(routes.run({"workflow": "variation_order_manager", "params": params}, "x", None, None, None))

    given = {"description": "Move the gate", "amount": amount}
    out = ran({**given, key: [{"rate": 1}]})
    assert out["ok"] and out["not_its_inputs"] == [key]
    assert "variation_data" in out["inputs"] and "listed in inputs" in out["next"]
    assert set(ran(given)) == {"ok", "workflow", "answer", "exports"}
