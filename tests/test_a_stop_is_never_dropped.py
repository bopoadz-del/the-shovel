"""A Stop ends the turn whatever instant it lands in.

``turn_gate.stop`` cancels the turn's task once. Every wait between that task
and the model has to pass the cancel on, also when it lands in the same instant
the wait is over: a wait that answers with its result instead leaves the turn
running after its user was told it had stopped.
"""
from __future__ import annotations

import asyncio

import pytest

from app.agents import runtime
from app.core import turn_gate
from app.routers.chat_watchdog import frame, guarantee_terminal
from tests._fixture_values import STUB_TOKEN_02

#: How many times the event loop turns between the moment the turn's next item
#: is ready and the Stop: the instants before, at and after the wait is over.
TURNS = range(12)


async def _stopped_after(turns: int, stream_of) -> bool:
    """Whether a turn that is stopped ``turns`` steps after its next item was
    ready has ended. ``stream_of(ready)`` is the turn: one item at once, one
    when ``ready`` is set, and then nothing for an hour."""
    ready, first = asyncio.Event(), asyncio.Event()
    stream = turn_gate.hold_until_done(stream_of(ready), lambda: None, key=("t", turns))
    task = turn_gate._BY_KEY[("t", turns)]

    async def read():
        async for _item in stream:
            first.set()

    reader = asyncio.create_task(read())
    await asyncio.wait_for(first.wait(), 5)
    for _ in range(20):  # the turn now waits for its second item
        await asyncio.sleep(0)
    ready.set()
    for _ in range(turns):
        await asyncio.sleep(0)
    assert turn_gate.stop(("t", turns)) is True
    await asyncio.wait({task}, timeout=0.5)
    ended = task.done()
    if not ended:
        task.cancel()
    await asyncio.wait({reader}, timeout=5)
    return ended


@pytest.mark.parametrize("kind", ["token", "tool_result"])
def test_the_watchdog_passes_a_stop_on(kind):
    def turn(ready):
        async def frames():
            yield frame({"type": "start"})
            await ready.wait()
            yield frame({"type": kind, "content": "42 m3"})
            await asyncio.sleep(3600)
        return guarantee_terminal(frames(), timeout_s=60)

    async def go():
        return {n: await _stopped_after(n, turn) for n in TURNS}

    assert asyncio.run(go()) == {n: True for n in TURNS}


@pytest.mark.parametrize("kind", ["token", "tool_result"])
def test_the_agents_stream_passes_a_stop_on(monkeypatch, kind):
    ready_of = {}

    async def impl(self, **_kwargs):
        yield {"type": "start"}
        await ready_of["now"].wait()
        yield {"type": kind, "content": "42 m3"}
        await asyncio.sleep(3600)

    monkeypatch.setenv("DRIVER_MODE", "off")
    monkeypatch.setenv("LLM_PROVIDER", "deepseek")
    monkeypatch.setenv("DEEPSEEK_API_KEY", STUB_TOKEN_02)
    monkeypatch.setattr(runtime.Agent, "_chat_stream_impl", impl)
    agent = runtime.Agent(name="stop-test", description="d", system_prompt="s", allowed_blocks=[], model="m")

    def turn(ready):
        ready_of["now"] = ready
        return agent.chat_stream("How deep is the trench?")

    async def go():
        return {n: await _stopped_after(n, turn) for n in TURNS}

    assert asyncio.run(go()) == {n: True for n in TURNS}


@pytest.mark.parametrize("limit", [0.05, 0.2])
def test_the_clock_still_ends_a_turn_that_says_nothing(limit):
    async def silent():
        yield frame({"type": "start"})
        await asyncio.sleep(3600)

    async def go():
        return [f async for f in guarantee_terminal(silent(), timeout_s=limit)]

    frames = asyncio.run(asyncio.wait_for(go(), 10))
    assert "Response timeout" in frames[-2] and '"end"' in frames[-1]
