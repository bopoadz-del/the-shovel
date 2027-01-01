"""What the model is given in driver mode: standing rules, the teaching, the
table of contents, the project's profile and -- once a hat is worn -- that
hat's one point-of-view line. The model is not given a list of hats in the
system message, and a hat's guidance text is not sent.

Everything here applies to every project and question alike: the rules
are a short file, the hats come from their manifests and the profile from
the project's own record. Nothing is retrieved or injected for the
question; the model searches with tools when it needs to.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.agents.driver import catalogue, catalogue_files, kernel_packs
from app.core import earlier_chats, turn_facts
from app.core.answer_report_intent import answer_export_capability_note

_RULES = Path(__file__).resolve().parents[3] / "config" / "driver_standing_rules.md"

#: Project fields shown to the model, in this order, when the record has them.
_PROFILE_FIELDS = ("name", "client", "location", "status")


def standing_rules() -> str:
    return _RULES.read_text(encoding="utf-8").strip()


def hats() -> List[Dict[str, str]]:
    """Every hat the catalogue loads: its discipline and description."""
    from app.agents import catalog

    return [{"discipline": h.discipline.value, "name": h.name, "description": h.description}
            for h in sorted(catalog.list_hats(), key=lambda h: h.discipline.value)]


def hat_guidance(discipline: str) -> Optional[str]:
    from app.agents import catalog

    for h in catalog.list_hats():
        if h.discipline.value == discipline:
            return h.system_prompt_guidance
    return None


#: The heading the worn hat's point of view reaches the model under.
POINT_OF_VIEW_HEAD = "Point of view (picked for this conversation)"


def point_of_view(discipline: Optional[str]) -> Optional[str]:
    """The hat's one point-of-view line, read from its manifest; None for no
    pick, a name no hat has, or a hat that declares no line."""
    from app.agents import catalog

    for h in catalog.list_hats():
        if h.discipline.value == discipline:
            return (h.point_of_view or "").strip() or None
    return None


def project_profile(project_id: Optional[str], user_id: Optional[str]) -> str:
    if not project_id:
        return "No project is open; answer from general knowledge."
    from app.core import projects

    try:
        project = projects.get_project_accessible(project_id, user_id)
    except Exception:  # noqa: BLE001 -- a profile lookup never blocks the turn
        project = None
    if not project:
        return f"Project {project_id}: no profile on record."
    lines = [f"{field}: {project[field]}" for field in _PROFILE_FIELDS if project.get(field)]
    profile = project.get("profile")
    if isinstance(profile, dict):
        lines += [f"{k}: {v}" for k, v in profile.items() if v not in (None, "")]
    return "Project profile\n" + "\n".join(lines) if lines else f"Project {project_id}: no profile on record."


def notes_index(project_id: Optional[str]) -> str:
    """The index of the notes this turn's user reads in this project, one
    line each (name | size | date written | whose, the project's or the
    user's own | whether the owner kept it), as the
    catalogue index is given: names only, never a note's content. The model
    decides whether to read one; nothing here picks a note for the question.
    Discarded notes and other users' notes are not listed. Empty when there is no project or no note."""
    if not project_id:
        return ""
    from app.agents.base import memory
    from app.core import llm_memory

    try:
        notes = llm_memory.listing(project_id, owner=memory.note_owner() or llm_memory.PROJECT)
    except Exception:  # noqa: BLE001 -- the index never blocks the turn
        logging.getLogger(__name__).warning("notes index unavailable for this turn", exc_info=True)
        return ""
    lines = [f"- {n['name']} | {n['bytes']} bytes | written {str(n['written_at'])[:10]} | "
             f"{n['whose']} | {llm_memory.verified_words(n['review'])}"
             for n in notes]
    if not lines:
        return ""
    return ("Your notes in this project (name | size | written | whose | verified). Read one in full "
            "with read_memory; write_memory with the same name replaces it, but only an admin's "
            "turn replaces a note marked project.\n" + "\n".join(lines))


def site_log_line(project_id: Optional[str]) -> str:
    """That this project has a site log with entries, how many and when the
    last one was sent: one line, never an entry. The model decides whether to
    read it. Empty while the block is off or nothing was logged."""
    from app.core import projects
    from app.core.whatsapp import site_log

    if not project_id or not site_log.on():
        return ""
    try:
        held = site_log.summary(projects.storage_project_id(project_id))
    except Exception:  # noqa: BLE001 -- the line never blocks the turn
        logging.getLogger(__name__).warning("site log line unavailable for this turn", exc_info=True)
        return ""
    if not held:
        return ""
    return (f"This project has a site log: {held['count']} {'entry' if held['count'] == 1 else 'entries'} sent over "
            f"WhatsApp by people on site, the last one sent {held['last_sent_at']} (UTC). Read them with read_site_log.")


#: The teaching last built, under the key it was built from (``_teaching_key``).
#: One entry: a new key replaces it.
_TEACHING: Dict[Any, str] = {}


def _teaching_key(which: str) -> Any:
    """What a teaching text is built from: the catalogue's state
    (``catalogue._state_key``: the registries, the catalogue files' and the
    kernel packs' identities) and the loader that reads the files or the
    packs. A file or pack added, removed or rewritten, or a different
    loader, is a new key, so a stored text is never served for other
    sources."""
    loader = catalogue_files.load if which == "files" else kernel_packs.load
    return which, loader, catalogue._state_key()


@catalogue.one_thread
def _stored(which: str, build) -> str:
    """The teaching ``build`` gives for the current key, built once per key.
    A build that raises is not stored: the next turn builds again."""
    key = _teaching_key(which)
    if key not in _TEACHING:
        text = build()
        for old in [k for k in _TEACHING if k[0] == which]:
            del _TEACHING[old]
        _TEACHING[key] = text
    return _TEACHING[key]


def pack_teaching() -> str:
    """Every kernel pack's switched-on teaching as a turn carries it
    (``kernel_packs.teaching_block``), or "" when the packs cannot be loaded
    (the fault is logged; the turn then goes without it). Built once per
    state of the packs and the catalogue (``_teaching_key``), not per turn."""
    try:
        return _stored("packs", kernel_packs.teaching_block)
    except kernel_packs.KernelPackError as exc:
        logging.getLogger(__name__).error("kernel pack teaching not sent: %s", exc)
        return ""


def file_teaching() -> str:
    """Every catalogue file's switched-on hints as a turn carries them
    (``catalogue_files.teaching_block``), or "" when the files cannot be
    read (the fault is logged; the turn then goes without them). Built once
    per state of the files and the catalogue (``_teaching_key``), not per
    turn."""
    try:
        return _stored("files", catalogue_files.teaching_block)
    except Exception:  # noqa: BLE001 -- teaching never blocks the turn
        logging.getLogger(__name__).error("catalogue file teaching not sent", exc_info=True)
        return ""


def sheet_teaching(hat: Optional[str]) -> str:
    """The sheet of the picked point of view whole (``kernel_packs.sheet_block``),
    or "" for no pick, a point of view whose kernel is on no sheet, a sheet
    with nothing switched on, or packs or a layout that cannot be read (the
    fault is logged; the turn then goes without it). Built once per sheet
    and state, not per turn."""
    from app.agents.driver import sheets

    try:
        layout = sheets.load()
        sheet = sheets.sheet_for_point_of_view(hat, layout)
        if sheet is None:
            return ""
        return _stored(sheet["id"], lambda: kernel_packs.sheet_block(sheet))
    except (kernel_packs.KernelPackError, sheets.SheetError) as exc:
        logging.getLogger(__name__).error("teaching sheet not sent: %s", exc)
        return ""


def system_message(project_id: Optional[str], user_id: Optional[str], hat: Optional[str]) -> Dict[str, Any]:
    # 6b static-prefix-first (ORDERS_31OCT_1525Z): the STATIC lead -- intro,
    # standing rules, the teaching and the table of contents -- is
    # identical across projects and turns, so it goes first and forms the longest
    # possible shared prefix for the provider's prefix cache. The per-project
    # profile (the only per-project-varying part) goes LAST, so it never shortens
    # that shared prefix. Order within the system message does not change what the
    # model is told, only where the cacheable boundary falls.
    parts = [
        "You are The Shovel, a construction project assistant.",
        "Standing rules\n\n" + standing_rules(),
    ]
    # The teaching switched on for this stage, every kernel, whole, hat or
    # no hat: the catalogue files' hints, then the packs' lines and worked
    # chains. The same on every turn, so it stays in the static lead, right
    # after the rules and before the index.
    for teaching in (file_teaching(), pack_teaching()):
        if teaching:
            parts.append(teaching)
    parts += [
        # The one table of contents: every listed formula, tool, workflow,
        # skill, knowledge file, chain and note, once each, by subject
        # (app.agents.driver.catalogue.master_table_block). Built once per state.
        _stored("table", catalogue.master_table_block),
        # The same download section every loaded agent carries: what the user
        # can take from a finished answer. Static, so it stays in the lead.
        answer_export_capability_note().strip(),
    ]
    # The worn hat as the model hears it: one line, after everything every
    # turn shares and before the project. The hat's guidance text is not sent.
    line = point_of_view(hat) if hat else None
    if line:
        parts.append(f"{POINT_OF_VIEW_HEAD}\n{line}")
    # The picked point of view's teaching sheet, whole: per point of view,
    # so after everything every turn shares (the shared prefix stays whole).
    sheet = sheet_teaching(hat) if hat else ""
    if sheet:
        parts.append(sheet)
    parts.append(project_profile(project_id, user_id))
    # Per project and per write, so it goes after the profile, last.
    index = notes_index(project_id)
    if index:
        parts.append(index)
    line = site_log_line(project_id)
    if line:
        parts.append(line)
    return {"role": "system", "content": "\n\n".join(parts)}


def attached_note(attached: Optional[list]) -> str:
    """The documents the user attached to this message, stated as a fact
    (name + id) so the model can read them. Nothing here says what to do
    with them."""
    lines = []
    for d in attached or []:
        did = str((d or {}).get("id") or "").strip() if isinstance(d, dict) else ""
        if did:
            name = str(d.get("original_name") or d.get("filename") or "").strip()
            lines.append(f"- {name or '(no name)'} (document_id: {did})")
    if not lines:
        return ""
    return "The user attached these documents to this message:\n" + "\n".join(lines)


def messages(user_message: str, history: Optional[list], project_id: Optional[str],
             user_id: Optional[str], hat: Optional[str],
             conversation_id: Optional[str] = None) -> List[Dict[str, Any]]:
    out = [system_message(project_id, user_id, hat)]
    # Shovel project/user memory ledger, same source as core/context.py:
    # relevance-filtered, capped, stale-excluded. After the static
    # lead/profile boundary so it never shortens the shared prefix; context
    # only -- the block itself tells the model memory is not a source of
    # figures. The fingerprint comes from the project record, never the model.
    try:
        from app.core import shovel_memory
        memory_block = shovel_memory.build_context_block(
            project_id, user_id, user_message,
            current_fingerprint=shovel_memory.current_fingerprint(project_id),
            conversation_id=conversation_id,
        )
    except Exception:  # noqa: BLE001 -- memory never blocks the turn
        logging.getLogger(__name__).warning("memory block unavailable for this turn", exc_info=True)
        memory_block = None
    if memory_block:
        out.append({"role": "system", "content": memory_block})
    # The user's own recent chats (titles and dates), then what kind of turn
    # this is: each its own message, after the prefix all users share. Both
    # are "" while their blocks are off, so the messages are then unchanged.
    # A turn nobody is present at (a timed run) carries nothing from earlier
    # ones, so it gets no list; it can still search when the question needs it.
    try:
        recent = (earlier_chats.recent_block(project_id, user_id, conversation_id)
                  if turn_facts.current().present else "")
    except Exception:  # noqa: BLE001 -- the list never blocks the turn
        logging.getLogger(__name__).warning("recent chats unavailable for this turn", exc_info=True)
        recent = ""
    for block in (recent, turn_facts.block()):
        if block:
            out.append({"role": "system", "content": block})
    for turn in history or []:
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and turn.get("content"):
            out.append({"role": turn["role"], "content": str(turn["content"])})
    out.append({"role": "user", "content": user_message})
    return out
