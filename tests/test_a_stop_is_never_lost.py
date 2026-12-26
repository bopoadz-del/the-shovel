"""The user's Stop ends the turn whatever arrives in the same instant.

``asyncio.wait_for`` on Python 3.11 forgets a cancel that lands while the thing
it waited for has just come in. The Stop said "stopped" and the turn went on
(seen in ``test_stop_ends_the_turns_work`` when a heartbeat met the Stop).

An event is let in, then the turn is stopped ``ticks`` turns of the event loop
later, for each count from none to well past the event's arrival. With
``wait_for`` put back, at least one of those counts leaves the turn running.
"""
import ast
import asyncio
import pathlib

import pytest

from app.core.bounded_wait import within

APP = pathlib.Path(__file__).resolve().parents[1] / "app"
TICKS = range(12)


async def _runs_on_after_a_stop(turn, let_in, waits, ticks):
    """Whether ``turn`` still runs once it was cancelled ``ticks`` turns of the
    loop after ``let_in``. ``waits`` says the turn has come to its wait."""
    task = asyncio.create_task(turn())
    while not waits() and not task.done():
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.02)
    assert not task.done()
    let_in()
    for _ in range(ticks):
        await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0.05)
    runs_on = not task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return runs_on


def _still_running(make):
    """The counts of ticks at which the Stop was lost."""
    async def each():
        return [n for n in TICKS if await _runs_on_after_a_stop(*make(), n)]
    return asyncio.run(each())


@pytest.mark.parametrize("item, seconds", [("event", 5), ({"type": "heartbeat"}, 60)])
def test_a_bounded_wait_never_loses_a_cancel(item, seconds):
    def make():
        queue = asyncio.Queue()

        async def turn():
            while True:
                await within(queue.get(), seconds)
        return turn, lambda: queue.put_nowait(item), lambda: True
    assert _still_running(make) == []


@pytest.mark.parametrize("value, seconds", [(7, 5), ("text", 0.5)])
def test_a_bounded_wait_gives_the_result_or_says_time_is_up(value, seconds):
    async def later():
        await asyncio.sleep(0)
        return value

    async def never():
        await asyncio.Future()

    assert asyncio.run(within(later(), seconds)) == value
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(within(never(), 0.01))


@pytest.mark.parametrize("frame", ['data: {"type": "heartbeat"}\n\n', 'data: {"type": "token", "content": "a"}\n\n'])
def test_the_watchdog_never_loses_the_stop(frame):
    from app.routers.chat_watchdog import guarantee_terminal

    def make():
        come_in = asyncio.Event()

        async def frames():
            yield 'data: {"type": "start"}\n\n'
            await come_in.wait()
            yield frame
            await asyncio.Future()

        async def turn():
            async for _ in guarantee_terminal(frames(), timeout_s=60):
                pass
        return turn, come_in.set, lambda: True
    assert _still_running(make) == []


@pytest.mark.parametrize("event", [{"type": "heartbeat"}, {"type": "token", "content": "a"}])
def test_the_agents_stream_never_loses_the_stop(monkeypatch, event):
    from app.agents.driver import loop as driver_loop
    from app.agents.runtime import Agent

    monkeypatch.setenv("DRIVER_MODE", "on")
    monkeypatch.setenv("CHAT_STREAM_HEARTBEAT_SECONDS", "60")
    agent = Agent(name="stop-test", description="d", system_prompt="x", allowed_blocks=[])
    waiting = {}

    async def held(*_args, **_kwargs):
        waiting["on"] = asyncio.Event()
        yield {"type": "start"}
        await waiting["on"].wait()
        yield event
        await asyncio.Future()

    monkeypatch.setattr(driver_loop, "stream", held)

    def make():
        waiting.clear()

        async def turn():
            async for _ in agent.chat_stream(user_message="q", conversation_id="ws-p-1", api_key="k"):
                pass
        return turn, lambda: waiting["on"].set(), lambda: "on" in waiting
    assert _still_running(make) == []


@pytest.mark.parametrize("written", ["asyncio.wait_for", "asyncio.tasks.wait_for"])
def test_no_wait_in_the_app_can_lose_a_cancel(written):
    """Every bounded wait of the app goes through ``within``."""
    found = [f"{path.relative_to(APP)}:{node.lineno}" for path in APP.rglob("*.py")
             for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
             if isinstance(node, ast.Attribute) and ast.unparse(node) == written]
    assert found == []
