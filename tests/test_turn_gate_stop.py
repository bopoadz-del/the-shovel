"""The user's Stop: a keyed turn is cancelled on the server, its slot freed.

Certification is run, not read: remove the ``task.cancel()`` in
``turn_gate.stop`` and the stopped-turn test goes red (the turn runs on);
turn the ``raise`` after the stop's log line in ``drive`` into ``pass`` and it
goes red too (the cancel is swallowed and the turn ends as an ordinary one).
"""
import asyncio
import logging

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
def test_stop_cancels_the_running_turn_and_frees_its_slot(read_before_stop, caplog):
    caplog.set_level(logging.INFO)
    async def run():
        log = {"sent": 0, "closed": False}
        released = []
        key = ("chat-turn", "user-a", "conv-a")
        gen = turn_gate.hold_until_done(_turn(50, log), lambda: released.append(1), key=key)
        got = [await gen.__anext__() for _ in range(read_before_stop)]
        task = turn_gate._BY_KEY[key]
        assert turn_gate.stop(key) is True
        rest = [item async for item in gen]
        await asyncio.sleep(0.05)
        return got, rest, log, released, turn_gate.stop(key), task

    got, rest, log, released, stop_again, task = asyncio.run(asyncio.wait_for(run(), 10))
    # The cancel is carried to the end, not swallowed: the turn's task ends
    # CANCELLED, so anything that awaits it sees a stopped turn, not a normal one.
    assert task.cancelled() is True
    assert got == list(range(read_before_stop))
    assert log["closed"] is True
    assert log["sent"] < 50          # the turn did not run to its end
    assert released == [1]           # slot freed once
    assert len(rest) <= 1            # the reader sees the stream end
    assert stop_again is False       # nothing left to stop
    # The stopped turn says so in the log, once, with its conversation.
    assert [m for m in caplog.messages if m.startswith("chat turn stopped")] == [
        "chat turn stopped conversation=conv-a"]


@pytest.mark.parametrize("other_key", [
    ("chat-turn", "user-b", "conv-a"),   # another user, same conversation
    ("chat-turn", "user-a", "conv-b"),   # same user, another conversation
    None,                                # a turn with no key
])
def test_stop_touches_only_the_turn_under_its_key(other_key, caplog):
    caplog.set_level(logging.INFO)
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
    # A turn that runs to its end is not logged as stopped.
    assert [m for m in caplog.messages if m.startswith("chat turn stopped")] == []


@pytest.mark.parametrize("user_id,conversation_id,expected", [
    ("u1", "ws-p1-1", ("chat-turn", "u1", "ws-p1-1")),
    (None, "ws-p1-1", None),
    ("u1", None, None),
])
def test_stop_key_needs_user_and_conversation(user_id, conversation_id, expected):
    from app.routers.chat import _stop_key
    assert _stop_key(user_id, conversation_id) == expected


@pytest.mark.parametrize("frames", [1, 3])
def test_a_turn_that_ends_by_itself_leaves_no_key_behind(frames):
    """``turn_gate._forget``: a finished turn's key is dropped, so the table of
    stoppable turns does not grow with every turn ever run; a newer turn under
    the same key is not dropped when an older one ends."""
    async def run():
        key = ("chat-turn", "user-a", f"conv-{frames}")
        older = turn_gate.hold_until_done(_turn(frames, {"sent": 0, "closed": False}),
                                          lambda: None, key=key)
        first = await older.__anext__()
        newer = turn_gate.hold_until_done(_turn(50, {"sent": 0, "closed": False}),
                                          lambda: None, key=key)
        await newer.__anext__()
        rest = [item async for item in older]
        await asyncio.sleep(0.02)
        newer_kept = key in turn_gate._BY_KEY
        assert turn_gate.stop(key) is True
        _ = [item async for item in newer]
        await asyncio.sleep(0.02)
        return [first, *rest], newer_kept, key in turn_gate._BY_KEY

    items, newer_kept, key_left = asyncio.run(asyncio.wait_for(run(), 10))
    assert items == list(range(frames))
    assert newer_kept is True        # the older turn's end did not drop the newer one
    assert key_left is False         # and once the newer one ended, its key is gone


async def _failing_turn(frames: int):
    for i in range(frames):
        await asyncio.sleep(0.01)
        yield i
    raise RuntimeError(f"turn failed after {frames}")


@pytest.mark.parametrize("frames", [0, 2])
def test_a_turn_that_fails_hands_its_error_to_the_reader(frames, caplog):
    """``drive`` in ``turn_gate.hold_until_done``: a turn that fails while its
    reader is present hands the error to that reader (not only to the log), and
    a failure is not logged as a stop."""
    caplog.set_level(logging.INFO)

    async def run():
        released = []
        gen = turn_gate.hold_until_done(_failing_turn(frames), lambda: released.append(1),
                                        key=("chat-turn", "user-a", f"conv-fail-{frames}"))
        got = []
        with pytest.raises(RuntimeError) as err:
            async for item in gen:
                got.append(item)
        return got, str(err.value), released

    got, message, released = asyncio.run(asyncio.wait_for(run(), 10))
    assert got == list(range(frames))
    assert message == f"turn failed after {frames}"
    assert released == [1]
    assert [m for m in caplog.messages if m.startswith("chat turn stopped")] == []
