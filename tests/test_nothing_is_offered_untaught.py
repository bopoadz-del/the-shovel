"""Every platform tool and workflow the model is offered has an approved line
in a shipped kernel pack, under any hat and under none. The three doors the
driver itself defines (they are in no package registry) describe themselves
in their own schema.
"""
from __future__ import annotations

import pytest

from app.agents.core import tool_registry
from app.agents.driver import kernel_packs, routes, tools
from tests.conftest import requires_construction_kit
from tests.test_driver_mode import _agent


def _approved_ids() -> set:
    return {line["id"] for pack in kernel_packs.load().values()
            for _, line in kernel_packs._lines(pack) if line["approved"]}


def _untaught(hat, approved) -> list:
    disciplines = [o for o in tool_registry.OWNERS if o != "base"]
    offered = tools.offered(_agent(), "synthetic-proj", hat, disciplines)
    names = [t["function"]["name"] for t in offered]
    listed = {w for t in offered if t["function"]["name"] == routes.RUN_WORKFLOW
              for w in t["function"]["parameters"]["properties"]["workflow"]["enum"]}
    assert listed, "no workflow was offered, so nothing was checked"
    ids = ([f"tool:{n}" for n in names if tool_registry.get(n) is not None]
           + [f"workflow:{w}" for w in sorted(listed)])
    return [i for i in ids if i not in approved]


@requires_construction_kit
@pytest.mark.parametrize("pick", [None, 0, -1])
def test_every_offered_tool_and_workflow_has_an_approved_line(pick):
    hats = [o for o in tool_registry.OWNERS if o != "base"]
    assert _untaught(None if pick is None else hats[pick], _approved_ids()) == []


@requires_construction_kit
@pytest.mark.parametrize("kind", ["tool:", "workflow:"])
def test_the_check_names_what_lost_its_line(kind):
    approved = _approved_ids()
    gone = sorted(i for i in approved if i.startswith(kind) and i not in _untaught(None, approved))
    lost = [i for i in gone if i in _untaught(None, approved - {i})][:2]
    assert len(lost) == 2  # two that are offered, each named once its line is taken away
