"""The Scheduler's runner, driven by a test's own clock."""
from __future__ import annotations

import asyncio
from datetime import datetime

from app.core import timed_runner


async def run_what_is_due(now: datetime) -> None:
    """One look at ``now``, and what it started to its end.

    Only the runs on this loop are awaited. When a test opens a real server
    (``SCHEDULER_ENABLED`` + ``TestClient``), its lifespan starts the live
    scheduler on the portal's own loop; that scheduler's in-flight runs share
    the one ``timed_runner._runs`` set but belong to a different loop, and
    gathering one here raises "got Future attached to a different loop". This
    driver waits on what its own ``look`` started, not on the live scheduler's
    runs."""
    await timed_runner.look(lambda: now)
    here = asyncio.get_running_loop()
    mine = [task for task in timed_runner._runs if task.get_loop() is here]
    if mine:
        await asyncio.gather(*mine)
