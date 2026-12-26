"""The user's Stop: a keyed turn is cancelled on the server, its slot freed.

Certification is run, not read: remove the ``task.cancel()`` in
``turn_gate.stop`` and the stopped-turn test goes red (the turn runs on);
turn the ``raise`` after the stop's log line in ``_drive`` into ``pass`` and it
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


# -- the record at the door, and a Stop that comes early or twice ------------


@pytest.fixture
def _clean_door():
    turn_gate._AT_DOOR.clear()
    yield
    turn_gate._AT_DOOR.clear()


@pytest.mark.parametrize("read_first", [True, False])
def test_a_stop_before_the_turns_first_step_still_frees_its_slot(_clean_door, read_first):
    """Stop lands when the turn's task exists and has not run: nothing inside
    the task runs then, so its slot, its record and its reader are let go by
    the task's end itself."""
    async def run():
        log = {"sent": 0, "closed": False}
        released = []
        key = ("chat-turn", "user-a", f"early-{read_first}")
        leave = turn_gate.arrive(key, "asked early")
        gen = turn_gate.hold_until_done(_turn(9, log), lambda: released.append(1), key=key, leave=leave)
        reader = asyncio.create_task(gen.__anext__()) if read_first else None
        said = turn_gate.stop(key)
        if reader is None:
            reader = asyncio.create_task(gen.__anext__())
        ended = await asyncio.gather(reader, return_exceptions=True)
        return said, ended, released, log["sent"], turn_gate.at_door(key), key in turn_gate._BY_KEY

    said, ended, released, sent, door, kept = asyncio.run(asyncio.wait_for(run(), 10))
    assert said is True
    assert [type(e) for e in ended] == [StopAsyncIteration]
    assert released == [1] and sent == 0
    assert door is None and kept is False


@pytest.mark.parametrize("frames", [2, 4])
def test_a_turn_nobody_reads_still_runs_and_frees_its_slot(_clean_door, frames):
    async def run():
        log = {"sent": 0, "closed": False}
        released = asyncio.Event()
        turn_gate.hold_until_done(_turn(frames, log), released.set, key=("chat-turn", "u", "unread"))
        await asyncio.wait_for(released.wait(), 5)
        return log

    assert asyncio.run(run()) == {"sent": frames, "closed": True}


@pytest.mark.parametrize("stops", [2, 3])
def test_a_second_stop_does_not_cut_short_the_end_of_the_turn(_clean_door, stops):
    """The turn's clean-up awaits (it closes what it started); a Stop pressed
    again meanwhile says so and leaves that work alone."""
    async def run():
        log = []

        async def turn():
            try:
                yield "first"
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(0.05)
                log.append("cleaned up")

        key = ("chat-turn", "user-a", f"twice-{stops}")
        gen = turn_gate.hold_until_done(turn(), lambda: log.append("freed"), key=key)
        await gen.__anext__()
        said = []
        for _ in range(stops):
            said.append(turn_gate.stop(key))
            await asyncio.sleep(0.01)
        assert [item async for item in gen] == []
        return said, log

    said, log = asyncio.run(asyncio.wait_for(run(), 10))
    assert said == [True] * stops
    assert log == ["cleaned up", "freed"]


@pytest.mark.parametrize("question", ["How much concrete?", "Which clause?"])
def test_a_turn_that_waits_for_a_slot_is_marked_and_no_longer_in_flight(_clean_door, question):
    key = turn_gate.turn_key("user-a", question)
    leave = turn_gate.arrive(key, question)
    door = turn_gate.at_door(key)
    assert door.question == turn_gate.in_flight(key) == question
    assert door.stopped is False
    assert turn_gate.stop(turn_gate.turn_key("user-b", question)) is False   # another user's Stop
    assert door.stopped is False
    assert turn_gate.stop(key) is True
    assert door.stopped is True and turn_gate.in_flight(key) is None
    leave()
    assert turn_gate.at_door(key) is None and turn_gate.stop(key) is False


@pytest.mark.parametrize("user_id, conversation_id, expected", [
    ("u1", "ws-1", ("chat-turn", "u1", "ws-1")), ("u2", "ws-9", ("chat-turn", "u2", "ws-9")),
    ("", "ws-1", None), ("u1", None, None)])
def test_turn_key_names_the_user_and_the_conversation(user_id, conversation_id, expected):
    assert turn_gate.turn_key(user_id, conversation_id) == expected
    if expected is None:
        assert turn_gate.at_door(expected) is None


def _write(rows):
    def write(*row):
        rows.append(row)
        return {"id": len(rows)}
    return write


@pytest.mark.parametrize("question, answer", [("How long?", "Nine days."), ("How deep?", "Two metres.")])
def test_the_rows_of_a_turn_are_stored_once_whoever_comes_first(question, answer):
    """The question once though the turn starts again; the answer or the
    stopped answer, never both, in either order."""
    rows = []
    write = _write(rows)
    door = turn_gate.Door(question)
    assert turn_gate.store_stopped(door, write, "stopped") is None      # nothing to put it under
    assert turn_gate.store_question(door, write, question) == {"id": 1}
    assert turn_gate.store_question(door, write, question) is None
    assert turn_gate.store_answer(door, write, answer) == {"id": 2}
    door.stopped = True
    assert turn_gate.store_stopped(door, write, "stopped") is None      # the answer was first
    assert rows == [(question,), (answer,)] and door.asked and door.stored

    late = turn_gate.Door(question)
    turn_gate.store_question(late, write, question)
    late.stopped = True
    assert turn_gate.store_answer(late, write, answer) is None          # the Stop was first
    assert turn_gate.store_stopped(late, write, "stopped") == {"id": 4}
    assert turn_gate.store_stopped(late, write, "stopped") is None      # pressed again
    assert rows[2:] == [(question,), ("stopped",)]

    early = turn_gate.Door(question)
    early.stopped = True
    assert turn_gate.store_question(early, write, question) is None and early.asked is False
    assert len(rows) == 4


@pytest.mark.parametrize("words", ["a", "b"])
def test_a_turn_no_one_can_stop_stores_its_rows_as_before(words):
    rows = []
    assert turn_gate.store_question(None, _write(rows), words) == {"id": 1}
    assert turn_gate.store_answer(None, _write(rows), words, 2) == {"id": 2}
    assert turn_gate.store_stopped(None, _write(rows), words) is None
    assert turn_gate.start_again(None) is None
    assert rows == [(words,), (words, 2)]


@pytest.mark.parametrize("stopped", [False, True])
def test_a_turn_started_again_keeps_its_question_and_not_its_first_words(stopped):
    door = turn_gate.Door("q", asked=True, words=["thrown ", "away"], stored=True, stopped=stopped)
    turn_gate.start_again(door)
    assert door.asked is True
    # What a Stop has stored stays stored: it is not stored a second time.
    assert (door.words, door.stored) == ((["thrown ", "away"], True) if stopped else ([], False))


@pytest.mark.parametrize("first_in", ["answer", "stop"])
def test_a_stop_while_the_answer_is_being_written_waits_for_it(first_in):
    """Two threads at one record: whoever holds it finishes its write, and
    the other sees it."""
    import threading

    rows, inside, go_on = [], threading.Event(), threading.Event()
    door = turn_gate.Door("q", asked=True)

    def slow(words):
        inside.set()
        assert go_on.wait(5)
        rows.append(words)
        return {"id": words}

    def quick(words):
        rows.append(words)
        return {"id": words}

    answer, stopped = turn_gate.store_answer, turn_gate.store_stopped
    first, second = (answer, stopped) if first_in == "answer" else (stopped, answer)
    if first_in == "stop":
        door.stopped = True
    one = threading.Thread(target=first, args=(door, slow, "first"))
    one.start()
    assert inside.wait(5)
    door.stopped = True
    said = []
    two = threading.Thread(target=lambda: said.append(second(door, quick, "second")))
    two.start()
    two.join(0.1)
    assert two.is_alive() and rows == []
    go_on.set()
    one.join(5), two.join(5)
    assert rows == ["first"] and said == [None]


@pytest.mark.parametrize("key, recorded", [(("chat-turn", "u", "over"), True), (None, False)])
def test_when_a_turn_is_over_its_slot_its_record_and_its_reader_are_let_go(_clean_door, key, recorded):
    log = []

    async def run():
        queue = asyncio.Queue()
        leave = turn_gate.arrive(key, "q") if recorded else None
        assert (turn_gate.at_door(key) is not None) is recorded
        turn_gate._turn_over(lambda: log.append("freed"), leave, queue, None)
        return queue.get_nowait()

    assert asyncio.run(run()) is turn_gate._DONE
    assert log == ["freed"] and turn_gate.at_door(key) is None


@pytest.mark.parametrize("user_id, conversation_id, recorded", [("u", "c", 1), ("", "c", 0), ("u", None, 0)])
def test_a_turn_of_nobody_is_not_recorded_at_the_door(_clean_door, user_id, conversation_id, recorded):
    """``arrive`` with no key (a caller or a conversation not known) keeps no
    record that nothing would ever read."""
    leave = turn_gate.arrive(turn_gate.turn_key(user_id, conversation_id), "q")
    assert len(turn_gate._AT_DOOR) == recorded
    leave()
    assert turn_gate._AT_DOOR == {}
