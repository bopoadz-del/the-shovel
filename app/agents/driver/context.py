"""What the model is given in driver mode: standing rules, the hats it can
choose, the project's profile and -- once chosen -- the hat's guidance.

Everything here applies to every project and question alike: the rules
are a short file, the hats come from their manifests and the profile from
the project's own record. Nothing is retrieved or injected for the
question; the model searches with tools when it needs to.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.agents.driver import catalogue, kernel_packs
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


def hat_focus(discipline: str) -> Optional[str]:
    """What an answer under this hat is about, as the hat's manifest states
    it (``result_focus``), told with the reminder that the hat narrows the
    answer's focus and nothing else: every kernel stays in use."""
    from app.agents import catalog

    for h in catalog.list_hats():
        if h.discipline.value == discipline and (h.result_focus or "").strip():
            return (f"With this hat the answer's focus is {h.result_focus.strip()}. Use every other kernel's "
                    "formulas, knowledge and worked chains the question needs to get it right.")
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
    """The index of the model's own notes in this project, one line each
    (name | size | date written | whether the owner kept it), as the
    catalogue index is given: names only, never a note's content. The model
    decides whether to read one; nothing here picks a note for the question.
    Discarded notes are not listed. Empty when there is no project or no note."""
    if not project_id:
        return ""
    from app.core import llm_memory

    try:
        notes = llm_memory.listing(project_id, with_review=True)
    except Exception:  # noqa: BLE001 -- the index never blocks the turn
        logging.getLogger(__name__).warning("notes index unavailable for this turn", exc_info=True)
        return ""
    lines = [f"- {n['name']} | {n['bytes']} bytes | written {str(n['written_at'])[:10]} | "
             f"{llm_memory.verified_words(n['review'])}"
             for n in notes if n.get("review") != llm_memory.DISCARDED]
    if not lines:
        return ""
    return ("Your notes in this project (name | size | written | verified). Read one in full "
            "with read_memory; write_memory with the same name replaces it.\n" + "\n".join(lines))


def pack_chains(kernel_id: str) -> str:
    """One kernel pack's approved chains as a turn carries them, or "" when
    the packs cannot be loaded (the fault is logged; the turn then goes
    without them)."""
    try:
        return kernel_packs.chains_block(kernel_id)
    except kernel_packs.KernelPackError as exc:
        logging.getLogger(__name__).error("kernel pack chains not sent: %s", exc)
        return ""


def system_message(project_id: Optional[str], user_id: Optional[str], hat: Optional[str]) -> Dict[str, Any]:
    hat_lines = "\n".join(f"- {h['discipline']}: {h['description']}" for h in hats())
    # 6b static-prefix-first (ORDERS_31OCT_1525Z): the STATIC lead -- intro,
    # standing rules, the hat catalogue and the chosen hat's guidance -- is
    # identical across projects and turns, so it goes first and forms the longest
    # possible shared prefix for the provider's prefix cache. The per-project
    # profile (the only per-project-varying part) goes LAST, so it never shortens
    # that shared prefix. Order within the system message does not change what the
    # model is told, only where the cacheable boundary falls.
    parts = [
        "You are The Fork, a construction project assistant.",
        "Standing rules\n" + standing_rules(),
        "Hats you can wear (choose with select_hat)\n" + hat_lines,
        # Every registered formula, tool, workflow, skill and knowledge file,
        # one line each in a fixed order (app.agents.driver.catalogue).
        catalogue.index_block(),
        # The same download section every loaded agent carries: what the user
        # can take from a finished answer. Static, so it stays in the lead.
        answer_export_capability_note().strip(),
    ]
    # The base pack's approved chains ride every turn, hat or no hat; the
    # same on every turn, so they stay in the static lead.
    base = pack_chains(kernel_packs.base_kernel_id())
    if base:
        parts.append(base)
    guidance = hat_guidance(hat) if hat else None
    if guidance:
        focus = hat_focus(hat)
        parts.append(f"You are wearing the {hat} hat.\n{guidance}" + (f"\n{focus}" if focus else ""))
    # The chosen hat's pack adds its approved chains once the hat is chosen.
    worn = kernel_packs.hat_kernel_id(hat)
    if worn:
        chains = pack_chains(worn)
        if chains:
            parts.append(chains)
    parts.append(project_profile(project_id, user_id))
    # Per project and per write, so it goes after the profile, last.
    index = notes_index(project_id)
    if index:
        parts.append(index)
    return {"role": "system", "content": "\n\n".join(parts)}


def messages(user_message: str, history: Optional[list], project_id: Optional[str],
             user_id: Optional[str], hat: Optional[str]) -> List[Dict[str, Any]]:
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
        )
    except Exception:  # noqa: BLE001 -- memory never blocks the turn
        logging.getLogger(__name__).warning("memory block unavailable for this turn", exc_info=True)
        memory_block = None
    if memory_block:
        out.append({"role": "system", "content": memory_block})
    for turn in history or []:
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant") and turn.get("content"):
            out.append({"role": turn["role"], "content": str(turn["content"])})
    out.append({"role": "user", "content": user_message})
    return out
