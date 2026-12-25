"""Wait for something, for so many seconds, without losing a cancel.

``asyncio.wait_for`` on Python 3.11 (the version the platform runs on) returns
its result and forgets the cancel when both arrive in the same turn of the
event loop. A user's Stop that landed as a turn's next event came in was lost
that way: the page was told the turn had stopped and the turn went on.
"""
from __future__ import annotations

import asyncio
from typing import Awaitable, TypeVar

T = TypeVar("T")


async def within(awaitable: Awaitable[T], seconds: float) -> T:
    """What ``awaitable`` gives; ``asyncio.TimeoutError`` after ``seconds``. A
    cancel always ends the wait."""
    async with asyncio.timeout(seconds):
        return await awaitable
