"""Which CDE project a request may reach.

The CDE login is one for the whole server, so the CDE project id decides whose
mail is read and sent. An admin stores that id on the Shovel project. Every
door asks ``bound_cde_project_id`` and none takes the id from a request, a
model or a server setting.
"""

from __future__ import annotations

import contextvars
import functools
import inspect
import re
from typing import Any, Awaitable, Callable, Optional

from app.core import projects as store
from app.core.cde.errors import CdeNotBoundError, CdePayloadError
from app.core.offload import off_loop
from app.core.privileges import caller_role, caller_user

# The construction actions that reach the CDE. In a chat turn they run on the
# turn's own project.
CDE_ACTIONS = frozenset({"cde_post_rfi", "cde_poll_events"})

_ONE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def cde_id(value: Any) -> str:
    """``value`` as one CDE id. An id is one step of a CDE address, so anything
    that could lead to another address (a slash, dots, a query) is refused."""
    text = str(value if value is not None else "").strip()
    if not _ONE_ID.fullmatch(text):
        raise CdePayloadError(
            "A CDE id is letters, digits, dots, dashes and underscores, "
            "and starts with a letter or a digit.")
    return text


# The project of the chat turn whose tool call is running, if it has one.
_TURN_PROJECT: "contextvars.ContextVar[Optional[str]]" = contextvars.ContextVar("cde_turn_project", default=None)


def on_the_turns_project(run: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """Mark ``run``, the one door of a chat turn's tool calls, so that nothing
    under it reaches the CDE of another project, whichever tool, name or
    nested block the model used. A call made inside it that names no project
    stays in the outer one."""
    signature = inspect.signature(run)

    @functools.wraps(run)
    async def within(*args: Any, **kwargs: Any) -> Any:
        project_id = signature.bind(*args, **kwargs).arguments.get("project_id")
        token = _TURN_PROJECT.set(project_id or _TURN_PROJECT.get())
        try:
            return await run(*args, **kwargs)
        finally:
            _TURN_PROJECT.reset(token)

    return within


def _bound_for(project_id: str, user_id: Optional[str], role: Optional[str]) -> Optional[str]:
    if not user_id or not store.may_change_documents(project_id, user_id, role):
        return None
    return store.get_cde_project(store.storage_project_id(project_id))


async def bound_cde_project_id(project_id: Any) -> str:
    """The CDE project an admin connected to ``project_id``.

    ``CdeNotBoundError`` when none is connected, when there is no caller or no
    project, and when the caller may not change the project's documents
    (``may_change_documents``): the mail of a project shared with every account
    is an admin's to read and send, not every account's. In a chat turn, also
    when ``project_id`` is not the turn's own.
    """
    pid = str(project_id or "").strip()
    if _TURN_PROJECT.get() not in (None, pid):
        raise CdeNotBoundError()
    bound = await off_loop(_bound_for, pid, caller_user(), caller_role()) if pid else None
    if not bound:
        raise CdeNotBoundError()
    return bound
