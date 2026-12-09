"""A turn offers each staged deliverable once: export descriptors that are
equal (compared whole) collapse to one; descriptors that differ in any field
all stay, in the order they came. Nothing is keyed on a workflow's name.

Functions under test: ``app.agents.driver.loop._add_offers`` and
``app.agents.driver.loop.stream`` (the turn's ``end`` event)."""
from __future__ import annotations

import asyncio
import copy

import pytest

from app.agents.driver import llm, loop, routes
from tests.test_driver_mode import _agent, _call, _no_retrieval, _scripted, _stream_through_call  # noqa: F401


def _offer(endpoint="/v1/projects/p/export/a", **payload):
    return {"label": "Workbook (Excel)", "format": "xlsx", "method": "POST",
            "endpoint": endpoint, "payload": payload or {"target_count": 10}}


A = _offer()
A_AGAIN = copy.deepcopy(A)
B = _offer("/v1/projects/p/export/b")
A_OTHER_PAYLOAD = _offer(target_count=11)


@pytest.mark.parametrize("start,offers,expected", [
    ([], None, []),
    ([], [], []),
    ([], [A], [A]),
    ([], [A, A_AGAIN], [A]),
    ([A], [A_AGAIN], [A]),
    ([A], [B, A_AGAIN, B], [A, B]),
    ([A], [A_OTHER_PAYLOAD], [A, A_OTHER_PAYLOAD]),
    ([B], [A, A_OTHER_PAYLOAD, A], [B, A, A_OTHER_PAYLOAD]),
])
def test_add_offers_keeps_one_of_each_equal_descriptor(start, offers, expected):
    exports = list(start)
    loop._add_offers(exports, offers)
    assert exports == expected


def _turn(monkeypatch, per_call, workflows):
    """A turn in which the model runs ``workflows`` in order; the n-th run
    returns ``per_call[n]`` as its export offers."""
    from app.core import predefined_reasoning, projects
    from app.routers import chat

    _no_retrieval(monkeypatch)
    monkeypatch.setenv("DRIVER_MODE", "1")
    monkeypatch.setattr(routes, "catalogue", lambda: ["first_flow", "second_flow"])
    monkeypatch.setattr(projects, "get_project_accessible", lambda pid, uid: {"id": pid, "name": "P"})
    monkeypatch.setattr(chat, "_resolve_predefined_file_params", lambda action, pid, params, msg: (params, None))
    returns = iter(copy.deepcopy(per_call))

    async def fake_run_workflow(action, ctx, session):
        return {"handled": True, "answer": "done", "exports": next(returns)}

    monkeypatch.setattr(predefined_reasoning, "run_workflow", fake_run_workflow)
    replies = [{"content": "", "tool_calls": [_call("run_workflow", {"workflow": w}, f"w{i}")]}
               for i, w in enumerate(workflows)] + [{"content": "Built."}]
    monkeypatch.setattr(llm, "call", _scripted(replies, []))

    async def go():
        return [e async for e in loop.stream(_agent(), user_message="build it", project_id="proj-1")]
    return [e for e in asyncio.run(go()) if e.get("type") == "end"][-1]["exports"]


@pytest.mark.parametrize("per_call,workflows,expected", [
    # The same workflow run twice, offering the same deliverable: one offer.
    ([[A], [A_AGAIN]], ["first_flow", "first_flow"], [A]),
    # Two different workflows staging an equal descriptor: still one offer.
    ([[A], [A_AGAIN]], ["first_flow", "second_flow"], [A]),
    # Different deliverables all stay, in order.
    ([[A], [B]], ["first_flow", "first_flow"], [A, B]),
    ([[A, A_AGAIN], [A_OTHER_PAYLOAD, B]], ["first_flow", "second_flow"], [A, A_OTHER_PAYLOAD, B]),
    # A run with no offers adds none.
    ([[], [A]], ["first_flow", "second_flow"], [A]),
])
def test_a_turn_offers_each_staged_deliverable_once(monkeypatch, per_call, workflows, expected):
    assert _turn(monkeypatch, per_call, workflows) == expected
