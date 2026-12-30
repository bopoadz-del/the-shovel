"""Runs the questions of app/core/timed_actions.py when they are due.

Started and stopped with the server, only while the Scheduler is switched on.
Every 20 seconds it claims what is due and takes the runs that may start. A
run asks its question through the one door of a turn (``chat.open_turn``) as
its user, in a new chat of that user, with today's access: the same slots,
checks, sources and Stop as on the page. Nobody is there, so the turn is
offered no tool that saves anything outside its own chat.
"""
from __future__ import annotations

import asyncio
import contextvars
import json
import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Set, Tuple

from fastapi import HTTPException

from app.core import features, timed_actions as store, turn_facts
from app.core.offload import off_loop

logger = logging.getLogger(__name__)

LOOK_S = 20.0
BEAT_S = 30.0
AT_ONCE = 2

NO_ACCESS = "You can no longer open this project, or it was removed."
NO_USER = "The account cannot be used."
OVER_CAP = "Today's limit for the use of the assistant was reached."
CUT_SHORT = "The answer was cut short."
NO_ANSWER = "No answer came."
USER_STOPPED = "The answer was stopped."

_task: Optional[asyncio.Task] = None
_runs: Set[asyncio.Task] = set()


class _Lost(Exception):
    """The run is no longer this runner's: write nothing more."""


def _clock() -> datetime:
    return datetime.now(timezone.utc)


async def look(clock=_clock) -> None:
    """One look: claim what is due, then start what may start."""
    await off_loop(store.claim_due, clock())
    while len(_runs) < AT_ONCE:
        run = await off_loop(store.take_run, clock(), uuid.uuid4().hex)
        if run is None:
            return
        # A context of its own and empty: nothing of another run, or of the
        # one who started the server, reaches it.
        task = asyncio.create_task(_carry(run, clock), name=f"timed-run-{run['id']}",
                                   context=contextvars.Context())
        # Each try is held as itself: a run's next try can start before the
        # last one has left.
        _runs.add(task)
        task.add_done_callback(_runs.discard)


async def _carry(run: Dict[str, Any], clock) -> None:
    try:
        await _do(run, clock)
    except _Lost:
        logger.info("timed run %s is no longer this process's", run["id"])
    except Exception:  # noqa: BLE001 -- the run must say that it failed; the loop goes on
        logger.exception("timed run %s failed", run["id"])
        try:
            await _failed(run, "It could not be done because of a fault.", clock)
        except Exception:  # noqa: BLE001 -- it stays silent, and the next look takes it over
            logger.exception("timed run %s could not be closed", run["id"])


async def _failed(run: Dict[str, Any], reason: str, clock, message_id: Optional[str] = None,
                  after: timedelta = store.RETRY_AFTER) -> None:
    again = await off_loop(store.try_again, run, clock(), after)
    if again is False:
        await off_loop(store.finish, run, store.FAILED, reason, message_id, clock())
    elif again and run["conversation_id"]:
        from app.core import agent_memory

        await off_loop(agent_memory.delete_conversation, run["conversation_id"])


async def _from_answer(run: Dict[str, Any], clock, again: bool) -> bool:
    """End the run from the answer stored in its chat; False when it holds
    none. ``again``: a cut-short answer may be tried once more."""
    from app.core import agent_memory

    answer = await off_loop(agent_memory.last_answer, run["conversation_id"]) if run["conversation_id"] else None
    if answer is None:
        return False
    state = store.outcome(answer["turn_end"])
    if state == store.FAILED and again:
        await _failed(run, CUT_SHORT, clock, answer["id"])
    else:
        reason = {store.FAILED: CUT_SHORT, store.STOPPED: USER_STOPPED}.get(state)
        await off_loop(store.finish, run, state, reason, answer["id"], clock())
    return True


async def _do(run: Dict[str, Any], clock) -> None:
    from app.core import agent_memory, projects, turn_gate, usage_tracker, users
    from app.dependencies import act_as

    if run["taken_over"]:
        # Another process had it. What it stored is read first: an answer
        # there ends the run, and nothing is asked or paid twice.
        if await _from_answer(run, clock, again=False):
            return
        await _failed(run, "The server stopped while it ran.", clock, after=timedelta(0))
        return
    item = run["item"]
    user = await off_loop(users.get_user_by_id, run["user_id"])
    if user is None or not user.get("email_verified"):
        await off_loop(store.finish, run, store.FAILED, NO_USER, None, clock(), True)
        return
    auth = act_as(user)
    if not await off_loop(projects.can_access_project, item["project_id"], run["user_id"], True):
        await off_loop(store.finish, run, store.FAILED, NO_ACCESS, None, clock(), True)
        return
    cap = float(os.getenv("USAGE_DAILY_CAP_USD") or "0")
    if await off_loop(usage_tracker.is_over_cap, run["user_id"], cap):
        await off_loop(store.finish, run, store.SKIPPED, OVER_CAP, None, clock())
        return
    chat = agent_memory.new_workspace_chat_id(item["project_id"])
    if not await off_loop(store.in_chat, run, chat):
        raise _Lost
    run["conversation_id"] = chat
    planned = store.in_zone(store.moment(run["due_at"]), item["time_zone"])
    turn_facts.set(turn_facts.Facts(channel=turn_facts.TIMED, zone=item["time_zone"],
                                    planned_at=planned, present=False))
    asking = asyncio.create_task(_ask(auth, item, chat))
    beating = asyncio.create_task(_beat(run, clock))
    try:
        await asyncio.wait({asking, beating}, return_when=asyncio.FIRST_COMPLETED)
        if not asking.done():
            raise _Lost
        try:
            reason, stopped = asking.result()
        except HTTPException as exc:
            if exc.status_code == 503:
                await off_loop(store.wait_for_room, run, clock())
            elif exc.status_code == 409:  # stopped before it began
                await off_loop(store.finish, run, store.STOPPED, USER_STOPPED, None, clock())
            elif exc.status_code in (403, 404):
                await off_loop(store.finish, run, store.FAILED, NO_ACCESS, None, clock(), True)
            else:
                await _failed(run, str(exc.detail), clock)
            return
        if stopped:  # by the user, perhaps before a word was stored: not tried again
            answer = await off_loop(agent_memory.last_answer, chat)
            await off_loop(store.finish, run, store.STOPPED, USER_STOPPED, answer and answer["id"], clock())
        elif not await _from_answer(run, clock, again=True):
            await _failed(run, reason or NO_ANSWER, clock)
    finally:
        beating.cancel()
        if not asking.done():
            # The turn itself ends, not only its reader, and nothing of it is
            # stored: whoever has the run now finds no half answer.
            turn_gate.stop(turn_gate.turn_key(run["user_id"], chat))
            asking.cancel()


async def _ask(auth: Dict[str, Any], item: Dict[str, Any], chat: str) -> Tuple[str, bool]:
    """Put the question and read the turn to its end: the turn's own words for
    an error, else "", and whether the user stopped it."""
    from app.core import turn_gate
    from app.routers.chat import open_turn

    reason = ""
    frames = await open_turn(auth, {
        "message": item["question"], "project_id": item["project_id"], "conversation_id": chat,
        "history": []}, headers={"X-Fork-Driver": "sheet"})
    door = turn_gate.at_door(turn_gate.turn_key(auth["user_id"], chat))
    async for frame in frames:
        if isinstance(frame, str) and frame.startswith("data: "):
            try:
                event = json.loads(frame[6:])
            except ValueError:
                continue  # not an event of the turn: a keep-alive or a closing mark
            if isinstance(event, dict) and event.get("type") == "error":
                reason = str(event.get("message") or event.get("error") or "")
    return reason, door is not None and door.stopped


async def _beat(run: Dict[str, Any], clock) -> None:
    """Returns when the run is no longer this runner's."""
    while True:
        await asyncio.sleep(BEAT_S)
        try:
            if not await off_loop(store.beat, run, clock()):
                return
        except Exception:  # noqa: BLE001 -- one missed beat is not the end of the run
            logger.warning("timed run %s: beat not written", run["id"], exc_info=True)


async def _loop() -> None:
    logger.info("scheduler started")
    while True:
        try:
            await look()
        except Exception:  # noqa: BLE001 -- the loop outlives one bad look
            logger.exception("scheduler: a look failed; the next one tries again")
        await asyncio.sleep(LOOK_S)


def start() -> None:
    global _task
    if features.on(store.FEATURE.name) and (_task is None or _task.done()):
        _task = asyncio.create_task(_loop(), name="timed-runner")


async def stop() -> None:
    """Stop looking, and stop the turns that run: their rows stay, and the
    next process takes them over."""
    global _task
    tasks = [t for t in (_task, *_runs) if t is not None]
    _task = None
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
