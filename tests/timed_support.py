"""The Scheduler's runner, driven by a test's own clock."""
from __future__ import annotations

import asyncio
from datetime import datetime

from sqlalchemy import delete

from app.core import timed_actions, timed_runner
from app.core.db import SessionLocal
from app.core.models import TimedAction, TimedActionRun


def nothing_is_left() -> None:
    """No item and no run of a test before this one is there. The runner takes
    the oldest run that is due, whoever's it is, and only so many at once: a
    test whose clock is later than theirs would run theirs, and not its own."""
    timed_actions.init_db()
    timed_runner._runs.clear()  # of a loop that has closed: they cannot end here
    with SessionLocal() as session:
        session.execute(delete(TimedActionRun))
        session.execute(delete(TimedAction))
        session.commit()


async def run_what_is_due(now: datetime) -> None:
    """One look at ``now``, and what it started to its end."""
    await timed_runner.look(lambda: now)
    await asyncio.gather(*timed_runner._runs)
