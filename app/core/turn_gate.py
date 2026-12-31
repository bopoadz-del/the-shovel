"""At most N chat turns run at once; the rest wait a bounded time, then get a 503.

The server has one event loop and a fixed retrieval worker pool. Letting every
arriving turn start at once only stretches all of them and starves the loop;
queueing them unboundedly hides overload until clients time out. A turn takes a
slot before its stream starts; with none free it waits up to
``CHAT_TURN_QUEUE_WAIT_SECONDS`` (default 60) and is then refused with a clear
503 and ``Retry-After``, before any stream has begun. The slot is released when
the turn ends, however it ends; a turn whose reader has gone still runs to its
end (``hold_until_done``).

``CHAT_MAX_CONCURRENT_TURNS`` (default 8) slots.
"""
from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from fastapi import HTTPException

BUSY_MESSAGE = "The assistant is busy with other questions. Please try again in a minute."
_SEM: Optional[asyncio.Semaphore] = None
_SEM_LOOP: Optional[asyncio.AbstractEventLoop] = None


def _env_number(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def _semaphore() -> asyncio.Semaphore:
    global _SEM, _SEM_LOOP
    loop = asyncio.get_running_loop()
    if _SEM is None or _SEM_LOOP is not loop:
        _SEM = asyncio.Semaphore(max(1, int(_env_number("CHAT_MAX_CONCURRENT_TURNS", 8))))
        _SEM_LOOP = loop
    return _SEM


async def acquire() -> Callable[[], None]:
    """Take a turn slot or raise HTTP 503. Returns the release function."""
    sem = _semaphore()
    wait = max(0.0, _env_number("CHAT_TURN_QUEUE_WAIT_SECONDS", 60))
    try:
        await asyncio.wait_for(sem.acquire(), timeout=wait)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=503, detail=BUSY_MESSAGE,
                            headers={"Retry-After": "30"}) from None
    released = False

    def release() -> None:
        nonlocal released
        if not released:
            released = True
            sem.release()
    return release


@dataclass(eq=False)
class Door:
    """One turn from the moment it reached the server until it ends: what a
    Stop has to know of it. Two turns are never the same record, whatever
    their question, so a Door is compared by identity."""
    question: str
    #: The question is stored in the conversation.
    asked: bool = False
    #: The words of the answer that were let out: the loop's own list.
    words: List[str] = field(default_factory=list)
    #: The answer is stored.
    stored: bool = False
    #: Stop was pressed, whether the turn ran or still waited for a slot.
    stopped: bool = False
    #: Held while a row of this turn is written, so a Stop and the turn never
    #: write at once: whoever comes second sees what the first one stored.
    writing: Any = field(default_factory=threading.Lock, repr=False)


@dataclass(eq=False)
class Mine:
    """One turn in the hand of who asks it with no page there. A chat can hold
    another turn of the same user beside it: ``stop`` ends this one alone."""
    door: Optional[Door] = None
    task: Optional["asyncio.Task"] = None
    #: Also before the turn reached the server: it does not run then.
    stopped: bool = False

    def stop(self) -> None:
        self.stopped = True
        _end(self.door, self.task)


#: Set by who asks, in the context the turn is opened in.
MINE: "contextvars.ContextVar[Optional[Mine]]" = contextvars.ContextVar("turn_gate_mine", default=None)

_AT_DOOR: Dict[object, Door] = {}


def turn_key(user_id: Optional[str], conversation_id: Optional[str]) -> Optional[tuple]:
    """Whose turn it is and where: a user's turn in a conversation. None when
    either is not known: such a turn is not recorded and cannot be stopped."""
    return ("chat-turn", user_id, conversation_id) if user_id and conversation_id else None


def at_door(key: object) -> Optional[Door]:
    """The record of the turn that reached the server last under ``key``."""
    return _AT_DOOR.get(key) if key is not None else None


def arrive(key: object, question: str) -> Callable[[], None]:
    """Record that a turn for ``key`` has reached the server; return ``leave``.

    Called before the turn waits for a slot or takes any path, so the server
    can say a turn is in flight for a conversation from the moment it was
    asked, whatever is stored for it yet. ``leave`` is called when the turn
    ends, however it ends. A later turn under the same key replaces the
    record, and the earlier turn's ``leave`` then does nothing.
    """
    if key is None:
        return lambda: None
    door = Door(question)
    _AT_DOOR[key] = door
    mine = MINE.get()
    if mine is not None:
        mine.door, door.stopped = door, mine.stopped

    def leave() -> None:
        if _AT_DOOR.get(key) is door:
            del _AT_DOOR[key]
    return leave


def in_flight(key: object) -> Optional[str]:
    """The question of the turn in flight under ``key``; None when none is.
    A stopped turn is not in flight, though it may still wait for the slot it
    will give back."""
    door = at_door(key)
    return door.question if door is not None and not door.stopped else None


def store_question(door: Optional[Door], write: Callable[..., Any], *args: Any) -> Any:
    """Store the turn's question with ``write(*args)``, once: a turn that is
    started again does not ask twice, and a stopped turn asks no more. Blocks:
    call it off the event loop. ``door`` None (a turn no one can stop): only
    the write."""
    if door is None:
        return write(*args)
    with door.writing:
        if door.asked or door.stopped:
            return None
        row = write(*args)
        door.asked = True
        return row


def store_answer(door: Optional[Door], write: Callable[..., Any], *args: Any) -> Any:
    """Store the turn's answer with ``write(*args)``, unless the user stopped
    the turn first: then the Stop stores what was shown. Blocks, and takes
    ``door`` None, as ``store_question``."""
    if door is None:
        return write(*args)
    with door.writing:
        if door.stopped:
            return None
        row = write(*args)
        door.stored = True
        return row


def store_stopped(door: Optional[Door], write: Callable[..., Any], *args: Any) -> Any:
    """Store what a stopped turn leaves behind with ``write(*args)``, once:
    None when there is nothing to put it under (its question was never
    stored) or its answer is stored already. Blocks, as ``store_question``."""
    if door is None:
        return None
    with door.writing:
        if not door.asked or door.stored:
            return None
        row = write(*args)
        door.stored = True
        return row


def start_again(door: Optional[Door]) -> None:
    """The turn's first run was thrown away and another one answers: the words
    and the answer of the first are not this turn's. Its question is still
    asked. Blocks, as ``store_question``."""
    if door is None:
        return
    with door.writing:
        if not door.stopped:  # what a Stop stored stays stored
            door.words = []
            door.stored = False


_RUNNING: "set[asyncio.Task]" = set()
_BY_KEY: "dict[object, asyncio.Task]" = {}
_DONE = object()
logger = logging.getLogger(__name__)


async def _drive(stream: AsyncIterator, queue: "asyncio.Queue", reader: Dict[str, bool], key: object) -> None:
    """Run the turn to its end, handing each item to the reader while there is one."""
    try:
        async for item in stream:
            if reader["present"]:
                queue.put_nowait(item)
    except asyncio.CancelledError:
        # The one end of a turn that is not its own: say so in the log,
        # once, with the conversation it was in.
        logger.info("chat turn stopped conversation=%s",
                    key[-1] if isinstance(key, tuple) and key else None)
        raise
    except Exception as exc:  # noqa: BLE001 -- handed to the reader, or logged
        if reader["present"]:
            queue.put_nowait(exc)
        else:
            logger.warning("turn failed with no reader: %s", exc, exc_info=True)


def _turn_over(release: Callable[[], None], leave: Optional[Callable[[], None]],
               queue: "asyncio.Queue", task: "asyncio.Task") -> None:
    """The turn's task ended: free its slot, take it off the door and tell the
    reader. A callback of the task and not a ``finally`` inside it, which does
    not run when the task is cancelled before its first step."""
    release()
    if leave is not None:
        leave()
    queue.put_nowait(_DONE)


def _forget(key: object, task: "asyncio.Task") -> None:
    """Drop an ended turn from the stoppable ones, unless a newer turn took its key."""
    if _BY_KEY.get(key) is task:
        del _BY_KEY[key]


async def _read(queue: "asyncio.Queue", reader: Dict[str, bool]) -> AsyncIterator:
    """What the turn hands out, until it ends or its reader goes away."""
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        reader["present"] = False


def hold_until_done(stream: AsyncIterator, release: Callable[[], None],
                    key: object = None,
                    leave: Optional[Callable[[], None]] = None) -> AsyncIterator:
    """Yield ``stream``; the turn runs to its end whether or not anyone reads it.

    The stream is driven by its own task, so a reader that goes away (a closed
    tab, a dropped connection, a remounted page) no longer closes the turn's
    generator chain part way: the agent finishes and stores its answer, and the
    page can read it back from the conversation. The slot is held until that
    task ends and released however it ends. A failure while a reader is there
    is raised to it, as before; a failure with no reader is logged where it
    happens. The chain's own watchdog bounds how long the task can run.

    The task is started here, not at the first read: from this call on the
    turn can be stopped, and one whose reader left before reading anything
    still runs, and frees its slot.

    With a ``key`` (who asked, and in which conversation) the running turn can
    be stopped by its user: ``stop(key)`` cancels the task. That is the one
    end of a turn that is not its own end, and it releases the slot at once.

    ``leave`` (from ``arrive``) is called where the slot is released: the
    turn's record at the door lasts exactly as long as the turn.
    """
    queue: asyncio.Queue = asyncio.Queue()
    reader = {"present": True}
    task = asyncio.create_task(_drive(stream, queue, reader, key))
    _RUNNING.add(task)
    task.add_done_callback(_RUNNING.discard)
    task.add_done_callback(functools.partial(_turn_over, release, leave, queue))
    mine = MINE.get()
    if mine is not None:
        mine.task = task
    if key is not None:
        _BY_KEY[key] = task
        task.add_done_callback(functools.partial(_forget, key))
    return _read(queue, reader)


def stop(key: object) -> bool:
    """Stop the turn under ``key``; False if there is none.

    A running turn is cancelled: its generator chain is closed (its
    ``finally`` blocks run), the slot is released, and a reader still attached
    sees the stream end. One that still waits for a slot is marked, and does
    not run when it gets one. Pressed again, it does not cut short the work of
    ending the turn.
    """
    return _end(at_door(key), _BY_KEY.get(key))


def _end(door: Optional[Door], task: "Optional[asyncio.Task]") -> bool:
    if door is not None:
        door.stopped = True
    if task is None or task.done():
        return door is not None
    if not task.cancelling():
        task.cancel()
    return True
