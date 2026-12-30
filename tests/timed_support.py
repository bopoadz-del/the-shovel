"""The Scheduler's runner, driven by a test's own clock."""
from __future__ import annotations

import asyncio
from datetime import datetime

from app.core import timed_runner


async def run_what_is_due(now: datetime) -> None:
    """One look at ``now``, and what it started to its end."""
    await timed_runner.look(lambda: now)
    await asyncio.gather(*timed_runner._runs.values())
