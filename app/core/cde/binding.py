"""Which CDE project a request may reach.

The CDE login is one for the whole server, so the CDE project id decides whose
mail is read and sent. An admin stores that id on the Shovel project. Every
door asks ``bound_cde_project_id`` and none takes the id from a request, a
model or a server setting.
"""

from __future__ import annotations

import re
from typing import Any, Optional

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


def _bound_for(project_id: str, user_id: Optional[str], role: Optional[str]) -> Optional[str]:
    if not user_id or not store.may_change_documents(project_id, user_id, role):
        return None
    return (store.get_project(store.storage_project_id(project_id)) or {}).get("cde_project_id")


async def bound_cde_project_id(project_id: Any) -> str:
    """The CDE project an admin connected to ``project_id``.

    ``CdeNotBoundError`` when none is connected, when there is no caller or no
    project, and when the caller may not change the project's documents
    (``may_change_documents``): the mail of a project shared with every account
    is an admin's to read and send, not every account's.
    """
    pid = str(project_id or "").strip()
    bound = await off_loop(_bound_for, pid, caller_user(), caller_role()) if pid else None
    if not bound:
        raise CdeNotBoundError()
    return bound
