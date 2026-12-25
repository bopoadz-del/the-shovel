"""Driver mode (F-DRIVER Phase B), behind ``DRIVER_MODE`` -- off by default.

In driver mode the model drives the turn. It is given the project's profile,
the conversation and the hats' descriptions; it chooses a hat itself
(``select_hat``); it calls tools with ``tool_choice`` auto. No code chooses a
route or forces a tool, and nothing is injected automatically -- knowledge
is reached through tools. Steps and model are configuration.
"""
from __future__ import annotations

import contextvars
import logging
import os
from typing import Any, Mapping, Optional

_TRUTHY = ("1", "true", "yes", "on")
#: The header a request carries to ask for driver mode when DRIVER_MODE=request.
REQUEST_HEADER = "x-fork-driver"
#: The REQUEST_HEADER value that asks for the catalogue path (the working
#: sheet and a trace record) for this one turn, whatever the project's setting.
SHEET = "sheet"
#: The REQUEST_HEADER value that keeps the old loop for this one turn.
OFF = "off"
#: The header that names the question set a sheet turn is recorded under.
QUESTION_SET_HEADER = "x-fork-question-set"
#: What this turn's request asked for; None until a door marks the turn. A turn
#: no door marked is read as a request with no header.
_REQUESTED: "contextvars.ContextVar[Optional[bool]]" = contextvars.ContextVar("driver_requested", default=None)
_SHEET_REQUESTED: "contextvars.ContextVar[Optional[bool]]" = contextvars.ContextVar("driver_sheet_requested", default=None)
_QUESTION_SET: "contextvars.ContextVar[str]" = contextvars.ContextVar("driver_question_set", default="")


def mode() -> str:
    """``off`` (default), ``on`` (every turn) or ``request`` (every turn, with
    the working sheet as the screen asks for it, except one that says
    ``X-Fork-Driver: off`` -- the old loop, kept for comparison runs)."""
    raw = (os.getenv("DRIVER_MODE") or "").strip().lower()
    if raw in _TRUTHY:
        return "on"
    return "request" if raw == "request" else "off"


def mark_request(headers: Mapping[str, Any]) -> None:
    """Call at a turn's arrival. Every turn takes driver mode on the catalogue
    path, with the question set its trace record is filed under, as the screen
    asks for it with ``X-Fork-Driver: sheet``: a request with no header, or
    with a value nobody defined, is read as that. ``on`` asks for driver mode
    without the sheet; only an explicit ``off`` keeps the old loop. Honoured
    only when DRIVER_MODE=request."""
    value = str(headers.get(REQUEST_HEADER) or "").strip().lower()
    honoured = mode() == "request" and value != OFF
    sheet = honoured and value not in _TRUTHY
    _REQUESTED.set(honoured)
    _SHEET_REQUESTED.set(sheet)
    named = str(headers.get(QUESTION_SET_HEADER) or "").strip().lower().replace("-", "_")
    _QUESTION_SET.set(named if sheet else "")


def requested_question_set() -> str:
    """The question set this turn's request named (lower case, ``held-back``
    read as ``held_back``), or ``""``: only a sheet request carries one."""
    return _QUESTION_SET.get()


def _asked(mark: "contextvars.ContextVar[Optional[bool]]") -> bool:
    """The turn's mark, or what a request with no header is read as when no
    door marked the turn."""
    marked = mark.get()
    return mode() == "request" if marked is None else marked


def enabled() -> bool:
    """Driver mode for this turn: on for every turn, asked for by the
    request, or the turn's project is on the catalogue path."""
    m = mode()
    return m == "on" or (m == "request" and _asked(_REQUESTED)) or _ON_SHEET.get() is True


def model() -> str:
    """Model for driver turns; empty means the provider's default."""
    return (os.getenv("DRIVER_MODEL") or "").strip()


#: The project-profile setting that puts a project's turns on the catalogue
#: path: the model leads, with the working sheet, and every turn writes a
#: trace record. Read from the project's own profile; no project is named.
ANSWER_PATH_KEY = "answer_path"
CATALOGUE = "catalogue"


def project_setting(project_id: Any, user_id: Any, key: str) -> str:
    """One setting of the project's own profile (lower case), or ``""`` when
    the project has none, is not found or cannot be read."""
    if not project_id:
        return ""
    try:
        from app.core import projects

        project = projects.get_project_accessible(str(project_id), user_id)
    except Exception:  # noqa: BLE001 -- an unreadable profile keeps the default
        logging.getLogger(__name__).warning("project %s profile could not be read; default path",
                                            project_id, exc_info=True)
        return ""
    profile = (project or {}).get("profile")
    if not isinstance(profile, dict):
        return ""
    return str(profile.get(key) or "").strip().lower()


def answer_path(project_id: Any, user_id: Any = None) -> str:
    """The project's ``answer_path`` setting, or ``""`` (the default path)."""
    return project_setting(project_id, user_id, ANSWER_PATH_KEY)


def catalogue_path(project_id: Any, user_id: Any = None) -> bool:
    """True when the project's profile sets ``answer_path: "catalogue"``."""
    return answer_path(project_id, user_id) == CATALOGUE


#: Whether this turn's project is on the catalogue path: None until a door
#: marks the turn (``mark_project``), then True or False.
_ON_SHEET: "contextvars.ContextVar[Optional[bool]]" = contextvars.ContextVar("driver_on_sheet", default=None)


def mark_project(on: Any) -> bool:
    """Call at a turn's arrival with ``catalogue_path(project_id, user_id)``
    (read in a thread: it reads the database). Set here, in the turn's own
    context -- a mark set inside the thread would not reach the turn. Every
    later check of this turn (``enabled``, ``on_sheet``) reads the mark."""
    _ON_SHEET.set(bool(on))
    return bool(on) or _asked(_SHEET_REQUESTED)


def on_sheet() -> Optional[bool]:
    """The turn's mark: True when its request asked for the sheet; else
    True / False once a door marked it, None when no door marked it."""
    return True if _asked(_SHEET_REQUESTED) else _ON_SHEET.get()


# A turn ends when the model gives its answer: a reply that calls no tool. The
# two ceilings below are for a turn that never would -- a loop -- and are set
# well past what real work takes. The model is not told of them: they say
# nothing about when it is done.

def safety_max_rounds() -> int:
    """Rounds after which a turn is taken to be looping
    (``DRIVER_SAFETY_MAX_ROUNDS``, default 50)."""
    try:
        return max(1, int(os.getenv("DRIVER_SAFETY_MAX_ROUNDS") or "50"))
    except ValueError:
        return 50


def safety_max_seconds() -> float:
    """Seconds after which no further round of a turn starts
    (``DRIVER_SAFETY_MAX_SECONDS``, default 600)."""
    try:
        return max(1.0, float(os.getenv("DRIVER_SAFETY_MAX_SECONDS") or "600"))
    except ValueError:
        return 600.0


#: What a turn may still need once the seconds ceiling is reached: the round
#: that was running then, and the closing reply.
_CLOSING_SECONDS = 240.0


def turn_seconds() -> float:
    """The longest a driver turn can take, its closing reply included. Every
    clock outside the driver runs longer than this, so the safety ceiling is
    what ends a loop and the reply is never lost to an outer timeout."""
    return safety_max_seconds() + _CLOSING_SECONDS


#: What is left of a turn when its answer stops being read: the time to say it
#: was cut short, mark its figures and store it, before the outer clock ends
#: the turn with an error and the words on the screen are lost.
_KEEPING_SECONDS = 60.0


def writing_seconds() -> float:
    """Seconds into a turn after which no more of its answer is read. What was
    written by then is kept and said to be cut short."""
    return turn_seconds() - _KEEPING_SECONDS
