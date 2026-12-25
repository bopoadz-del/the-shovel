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
import logging
import os
from typing import AsyncIterator, Callable, Optional

from fastapi import HTTPException

from app.core.bounded_wait import within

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
        await within(sem.acquire(), wait)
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


_AT_DOOR: "dict[object, tuple[object, str]]" = {}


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
    token = object()
    _AT_DOOR[key] = (token, question)

    def leave() -> None:
        held = _AT_DOOR.get(key)
        if held is not None and held[0] is token:
            del _AT_DOOR[key]
    return leave


def in_flight(key: object) -> Optional[str]:
    """The question of the turn in flight under ``key``; None when none is."""
    held = _AT_DOOR.get(key) if key is not None else None
    return held[1] if held is not None else None


_RUNNING: "set[asyncio.Task]" = set()
_BY_KEY: "dict[object, asyncio.Task]" = {}
_DONE = object()
logger = logging.getLogger(__name__)


async def hold_until_done(stream: AsyncIterator, release: Callable[[], None],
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

    With a ``key`` (who asked, and in which conversation) the running turn can
    be stopped by its user: ``stop(key)`` cancels the task. That is the one
    end of a turn that is not its own end, and it releases the slot at once.

    ``leave`` (from ``arrive``) is called where the slot is released: the
    turn's record at the door lasts exactly as long as the turn.
    """
    queue: asyncio.Queue = asyncio.Queue()
    reader = {"present": True}

    async def drive() -> None:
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
        finally:
            release()
            if leave is not None:
                leave()
            queue.put_nowait(_DONE)

    task = asyncio.create_task(drive())
    _RUNNING.add(task)
    task.add_done_callback(_RUNNING.discard)
    if key is not None:
        _BY_KEY[key] = task

        def _forget(done: asyncio.Task) -> None:
            if _BY_KEY.get(key) is done:
                del _BY_KEY[key]
        task.add_done_callback(_forget)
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


def stop(key: object) -> bool:
    """Cancel the running turn registered under ``key``; False if none runs.

    The turn's generator chain is closed by the cancel (its ``finally`` blocks
    run), the slot is released, and a reader still attached sees the stream end.
    """
    task = _BY_KEY.get(key)
    if task is None or task.done():
        return False
    task.cancel()
    return True
