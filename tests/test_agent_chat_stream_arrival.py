"""agent_chat_stream at a turn's arrival, before any agent runs.

- With DRIVER_MODE=request, a turn takes driver mode with no request header;
  only an explicit "off" keeps the old loop.
- A name that is no agent is a 404, never a crash further down.

Agent names and user ids are invented for this file.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app.agents import driver
from app.routers.agents import agent_chat_stream


async def _arrive(name: str, user_id: str, headers: dict) -> tuple[int, bool]:
    request = SimpleNamespace(headers=headers, query_params={})
    try:
        await agent_chat_stream(name, request, auth={"user_id": user_id, "role": "user"})
    except HTTPException as exc:
        return exc.status_code, driver.enabled()
    return 200, driver.enabled()


@pytest.mark.parametrize("name, user_id, headers, driven", [
    ("no-such-agent-quarry", "u-arrival-1", {}, True),
    ("no-such-agent-lantern", "u-arrival-2", {"x-fork-driver": "off"}, False),
])
def test_only_an_explicit_off_keeps_the_old_loop_at_arrival(monkeypatch, name, user_id, headers, driven):
    monkeypatch.setenv("DRIVER_MODE", "request")
    status, enabled = asyncio.run(_arrive(name, user_id, headers))
    assert status == 404
    assert enabled is driven
