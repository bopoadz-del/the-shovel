"""The user's Stop: a keyed turn is cancelled on the server, its slot freed.

Certification is run, not read: remove the ``task.cancel()`` in
``turn_gate.stop`` and the stopped-turn test goes red (the turn runs on).
"""
import asyncio

import pytest

from app.core import turn_gate


async def _turn(frames: int, log: dict):
    try:
        for i in range(frames):
            await asyncio.sleep(0.01)
            log["sent"] += 1
            yield i
    finally:
        log["closed"] = True


@pytest.mark.parametrize("read_before_stop", [1, 2, 3])
def test_stop_cancels_the_running_turn_and_frees_its_slot(read_before_stop):
    async def run():
        log = {"sent": 0, "closed": False}
        released = []
        key = ("chat-turn", "user-a", "conv-a")
        gen = turn_gate.hold_until_done(_turn(50, log), lambda: released.append(1), key=key)
        got = [await gen.__anext__() for _ in range(read_before_stop)]
        assert turn_gate.stop(key) is True
        rest = [item async for item in gen]
        await asyncio.sleep(0.05)
        return got, rest, log, released, turn_gate.stop(key)

    got, rest, log, released, stop_again = asyncio.run(asyncio.wait_for(run(), 10))
    assert got == list(range(read_before_stop))
    assert log["closed"] is True
    assert log["sent"] < 50          # the turn did not run to its end
    assert released == [1]           # slot freed once
    assert len(rest) <= 1            # the reader sees the stream end
    assert stop_again is False       # nothing left to stop


@pytest.mark.parametrize("other_key", [
    ("chat-turn", "user-b", "conv-a"),   # another user, same conversation
    ("chat-turn", "user-a", "conv-b"),   # same user, another conversation
    None,                                # a turn with no key
])
def test_stop_touches_only_the_turn_under_its_key(other_key):
    async def run():
        log = {"sent": 0, "closed": False}
        gen = turn_gate.hold_until_done(_turn(3, log), lambda: None, key=other_key)
        first = await gen.__anext__()
        stopped = turn_gate.stop(("chat-turn", "user-a", "conv-a"))
        rest = [item async for item in gen]
        return first, stopped, rest, log

    first, stopped, rest, log = asyncio.run(asyncio.wait_for(run(), 10))
    assert stopped is False
    assert [first, *rest] == [0, 1, 2]
    assert log["sent"] == 3


@pytest.mark.parametrize("user_id,conversation_id,expected", [
    ("u1", "ws-p1-1", ("chat-turn", "u1", "ws-p1-1")),
    (None, "ws-p1-1", None),
    ("u1", None, None),
])
def test_stop_key_needs_user_and_conversation(user_id, conversation_id, expected):
    from app.routers.chat import _stop_key
    assert _stop_key(user_id, conversation_id) == expected
