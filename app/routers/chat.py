import asyncio
from app.core.offload import off_loop as _off_loop
import json
import logging
import os
import re
import time
from typing import Any, AsyncIterator, Callable, Dict, List, Mapping, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.routers.identity_exit import redact_frames
from pydantic import BaseModel, Field

from app.agents.core.computed_answer import has_words, turn_complete
from app.blocks import BLOCK_REGISTRY
from app.core.action_router import (
    best_action,
    hint_for_orchestrator_result,
    needs_planning,
)
from app.core import turn_facts
from app.core.dynamic_reasoning import understand_intent
from app.dependencies import require_user
from app.dependencies import block_instances
from app.infra.monitoring import capture_llm_transport_failure, get_request_id
from app.routers.chat_watchdog import close_on_escape, guarantee_terminal
from app.routers.exit_frames import with_answer_exit
from app.routers.hat_frames import with_hat_signals

#: Upper bound on one chat message. Above this the turn is refused with 413
#: before any retrieval, tool or model work starts. Generous enough for a
#: pasted specification section; the point is that there IS a bound, and that
#: exceeding it is the caller's answer rather than a 200 that dies mid-stream.
CHAT_MAX_PROMPT_CHARS = int(os.getenv("CHAT_MAX_PROMPT_CHARS", "32000"))

logger = logging.getLogger(__name__)

router = APIRouter()


def _report_sse_llm_failure(error_message: str, *, path: str) -> None:
    """Surface dead-tunnel LLM failures to Sentry from the SSE wrapper (not runtime internals)."""
    capture_llm_transport_failure(
        str(error_message),
        request_id=get_request_id(),
        path=path,
        provider=os.getenv("LLM_PROVIDER") or "deepseek",
    )


class ChatRequest(BaseModel):
    message: str
    model: str = "deepseek-chat"
    stream: bool = False
    project_id: Optional[str] = None
    conversation_id: Optional[str] = None


def _check_chat_conversation(request: "ChatRequest", auth: dict) -> None:
    """Same access rule as the agent path, before any turn is written."""
    if request.conversation_id:
        from app.routers.agents import _enforce_conversation_access
        _enforce_conversation_access(request.conversation_id, auth)


def _persist_chat_turn(request: "ChatRequest", user_id, answer: str) -> None:
    """Store this turn under ``conversation_id`` so export can read it.
    No id → nothing stored. Never raises (a store hiccup must not drop the answer)."""
    if not request.conversation_id:
        return
    try:
        from app.core import agent_memory
        agent_memory.get_or_create_conversation(
            request.conversation_id, "chat", request.project_id, owner_id=user_id,
        )
        agent_memory.append_message(request.conversation_id, "user", request.message)
        agent_memory.append_message(request.conversation_id, "assistant", answer or "")
    except Exception:  # noqa: BLE001
        logger.exception("chat: could not persist conversation turn")



async def _turn_identity(project_id):
    """The project's identity rule for this turn's whole stream; None for no
    project or the shared library (its documents keep their real titles).
    Read off the event loop."""
    from app.core import projects as projects_store

    if not project_id or project_id == projects_store.MASTER_CORPUS_PROJECT_ID:
        return None
    from app.core import project_identity
    from app.core.offload import off_loop

    return await off_loop(project_identity.for_project, project_id)

async def _classify_intent(prompt: str) -> tuple[Optional[str], float]:
    """Run the smart_orchestrator over the user's message and return the top
    (action, confidence) classification, or (None, 0.0) on any error.

    Used by the chat router to decide whether to take the multi-step
    heavy-reasoning agent path (action is generative + confidence ≥ 0.5)
    or stay on the fast single-shot chat block path.
    """
    if not prompt or not prompt.strip():
        return None, 0.0
    try:
        if "smart_orchestrator" not in block_instances:
            block_instances["smart_orchestrator"] = (
                BLOCK_REGISTRY["smart_orchestrator"]()
            )
        orchestrator = block_instances["smart_orchestrator"]
        result = await orchestrator.process({"user_message": prompt})
        return best_action(result)
    except Exception:
        return None, 0.0


async def _stream_from_heavy_reasoning(
    user_message: str,
    project_id: Optional[str],
    user_id: Optional[str],
    history: List[Dict[str, Any]],
    session_id: str,
):
    """Run the heavy-reasoning runtime agent and yield SSE events.

    This is the multi-step generative path. The agent's tool-call loop emits
    iteration / tool_call / tool_result events via the new on_event callback
    on Agent.chat() so the UI can render a live reasoning trace. The final
    answer is then streamed to the browser in word-sized chunks so the
    existing chat UI continues to update progressively.

    On any agent error: emit one error SSE event and stop — the caller will
    see the error and can decide whether to retry the fast path.

    Tenant isolation (PR #18 security fix — Codex P1 #1).
    ----------------------------------------------------
    The agent's ``search_project_documents`` tool reads by ``project_id``
    only — if we pass an unowned ``project_id`` through, an authenticated
    user can supply any tenant's id and the agent will pull that tenant's
    indexed docs. The fast chat path already gates this via
    ``_with_project_memory`` / ``_with_doc_search``; the heavy path
    bypassed it because it goes through the agent runtime instead.

    Fix: silently drop ``project_id`` when the caller doesn't own the
    project (matches the fast path's "if you don't own it, we just don't
    inject it" behaviour rather than returning 403, so probing for a
    valid id doesn't leak an oracle).

    Cross-user conversation isolation (PR #18 security fix — Codex P1 #2).
    --------------------------------------------------------------------
    ``conversation_id=f"hr-{session_id}"`` was keyed only on
    ``session_id``, which defaults to ``"default"`` on the fast path's
    callers. Two users both on the default session would write to the
    SAME ``hr-default`` row in ``agent_memory`` and see each other's
    prior turns surfacing in replies. Fix: prefix with ``user_id`` so
    the key is per-user; ``anon`` fallback is acceptable because this
    route already requires ``auth: dict = Depends(require_user)``.
    """
    yield f"data: {json.dumps({'type': 'start', 'session_id': session_id, 'mode': 'heavy_reasoning', 'request_id': get_request_id()})}\n\n"

    # Tenant gate: drop project_id when the caller doesn't own it.
    # Looked up once here so the agent's tool calls inherit a None
    # project_id and the search_project_documents tool naturally
    # no-ops (it already early-returns on missing project_id).
    safe_project_id = project_id
    if project_id:
        try:
            from app.core import projects as projects_store
            if projects_store.get_project_accessible(project_id, user_id) is None:
                logger.warning(
                    "heavy-reasoning: user=%s does not own project=%s; "
                    "dropping project_id (matches fast-path tenant guard)",
                    user_id or "<anon>", project_id,
                )
                safe_project_id = None
        except Exception:  # noqa: BLE001
            # Lookup failure → fail closed: drop the project_id rather
            # than risk handing it to the agent on a transient store
            # error. Worst case: the user loses RAG context for one
            # request, which is preferable to a cross-tenant leak.
            logger.exception(
                "heavy-reasoning: project ownership check failed; "
                "dropping project_id (fail-closed)"
            )
            safe_project_id = None

    # Per-user conversation key so two users on the default session don't
    # alias into the same agent_memory row.
    safe_user = user_id or "anon"
    conversation_id = f"hr-{safe_user}-{session_id}" if session_id else None

    # Pipe agent events into an asyncio queue so we can yield SSE chunks as
    # they arrive instead of buffering everything until the agent returns.
    queue: asyncio.Queue = asyncio.Queue()
    SENTINEL = object()

    async def on_event(name: str, payload: Dict[str, Any]) -> None:
        await queue.put((name, payload))

    async def run_agent() -> Dict[str, Any]:
        try:
            from app.agents import get_agent
            agent = get_agent("heavy-reasoning")
            if agent is None:
                return {"status": "error", "error": "heavy-reasoning agent not loaded"}
            result = await agent.chat(
                user_message=user_message,
                history=history,
                project_id=safe_project_id,
                conversation_id=conversation_id,
                on_event=on_event,
            )
            return result
        except Exception as e:
            logger.exception("heavy-reasoning agent crashed")
            return {"status": "error", "error": f"{type(e).__name__}: {e}"}
        finally:
            await queue.put((SENTINEL, None))

    agent_task = asyncio.create_task(run_agent())

    # Drain events as they arrive, emitting SSE for each. The agent's task
    # ends with this stream, however the stream ends (_end_with_turn).
    try:
        while True:
            name, payload = await queue.get()
            if name is SENTINEL:
                break
            # Forward only the events the UI knows how to render.
            if name in ("iteration", "tool_call", "tool_result", "final"):
                yield f"data: {json.dumps({'type': name, **payload})}\n\n"

        result = await agent_task
    finally:
        await _end_with_turn([agent_task])

    if result.get("status") == "error":
        err = result.get("error") or "Heavy reasoning failed"
        _report_sse_llm_failure(str(err), path="/v1/chat/stream")
        yield f"data: {json.dumps({'type': 'error', 'message': err, 'request_id': get_request_id()})}\n\n"
        return

    # Stream the final answer in word chunks so the UI's existing
    # progressive renderer continues to work. The 'final' event has
    # already been emitted by the agent loop above with the same answer,
    # but the UI's main bubble re-uses 'token' events to accumulate text.
    answer = result.get("answer") or ""
    # The end event says what the words say: an answer with no words
    # (nothing, or markdown alone) is replaced by the stand-in line, and
    # the stand-in line is not a completed turn.
    stood_in = not has_words(answer)
    if stood_in:
        answer = "(no answer produced)"
    complete = turn_complete(answer, stood_in)
    for word in answer.split(" "):
        yield f"data: {json.dumps({'type': 'token', 'content': word + ' '})}\n\n"
        await asyncio.sleep(0.01)

    tools_used = sorted({
        (tc.get("name") or "unknown")
        for tc in (result.get("tool_calls") or [])
    })
    # `tools` in CALL ORDER, mirroring the agent stream's end event, so the UI
    # reads one key across every stream path. `tools_used` (sorted, de-duped)
    # stays for any consumer written against the older shape.
    tools_ordered: list[str] = []
    for _tc in (result.get("tool_calls") or []):
        _nm = _tc.get("name") or "unknown"
        if _nm not in tools_ordered:
            tools_ordered.append(_nm)
    end_event = {
        "type": "end",
        "complete": complete,
        "mode": "heavy_reasoning",
        "iterations": result.get("iterations", 0),
        "tools": tools_ordered,
        "tools_used": tools_used,
        "sources": result.get("sources") or [],
        "provenance": result.get("provenance") or [],
        "request_id": get_request_id(),
    }
    yield f"data: {json.dumps(end_event)}\n\n"


# ── Predefined reasoning (Phase 1 pilot) ────────────────────────────────────
# The orchestrator's own PLAN->EXECUTE->DELIVER path for known workflows. Gated
# behind ORCHESTRATOR_PREDEFINED (default off) so the live path is unchanged
# until the pilot proves out; scoped to the schedule workflow only.
def _predefined_enabled() -> bool:
    """The predefined shortcut runs only for a turn that is NOT in driver mode.
    In driver mode the model has every workflow as ``run_workflow`` and
    chooses; a shortcut ahead of it took cash-flow and look-ahead asks before
    the driver ever saw them (lanes 1 and 3)."""
    import os

    from app.agents import driver
    if driver.enabled():
        return False
    return (os.getenv("ORCHESTRATOR_PREDEFINED") or "").lower() in ("1", "true", "yes", "on")


def _warm_predefined_vetoes() -> None:
    """Import the veto modules now, so no chat turn pays for them.

    Called at import time. Best-effort: a failure here costs a slow first
    turn, never a broken router, and the lazy imports inside the predicate
    remain correct either way.
    """
    try:
        import app.core.answer_report_intent  # noqa: F401
        import app.core.contract_lookup_intent  # noqa: F401
        import app.core.conversation_wbs  # noqa: F401
        import app.core.predefined_reasoning  # noqa: F401
    except Exception:  # noqa: BLE001 — a cold import must not break startup
        logger.debug("predefined veto warm-up skipped", exc_info=True)


def _message_vetoes_predefined(prompt: str) -> bool:
    """Message-only reasons this turn must NOT be handed to a predefined workflow.

    These read the message and nothing else: the corpus is one-to-all and
    none of them may branch on which project asked.

    The fourth entry is a live bare-duration ask. "How long will the foundations take?"
    was answered "Schedule built: 204 activities over 688 working days ...
    about 11,832 man-days" -- a whole programme invented for a scope nobody
    named -- six runs out of six. ``lookup_question_hijack`` already refuses
    that shape, but it guards the agents router and the agent-swap decision,
    not this one, so the same class arrived on a third path. The runtime's own
    note on the second occurrence reads: "It never guarded THIS decision,
    which is the one that changes agents -- so the same class kept happening
    one layer down."
    """
    from app.core.answer_report_intent import message_wants_answer_report
    from app.core.contract_lookup_intent import message_is_contract_data_lookup
    from app.core.conversation_wbs import message_wants_wbs_export
    from app.core.predefined_reasoning import is_bare_duration_question
    # These four imports are warmed at startup by _warm_predefined_vetoes():
    # predefined_reasoning pulls in PlanExecutor and the schema layer, and
    # paying that cost HERE means paying it inside the SSE stream on the
    # first chat of a cold worker. tests/test_retrieval_does_not_freeze_the
    # _server.py measures exactly that and caught it at 0.92 s -- the same
    # single-worker event-loop stall class as the three server-killers.
    return bool(
        message_is_contract_data_lookup(prompt)
        or message_wants_answer_report(prompt)
        or message_wants_wbs_export(prompt)
        or is_bare_duration_question(prompt)
    )


_warm_predefined_vetoes()


def _predefined_declines(action: Optional[str], prompt: str) -> bool:
    """True when the chosen predefined ``action`` cannot take this ask as written.

    The action-aware twin of ``_message_vetoes_predefined``: a template
    action (``app.core.action_router``) declines an ask whose own figures it
    cannot read or honour, whichever classifier picked it. Both front doors
    (this router and the agents router) ask it before handing the turn over.
    """
    from app.core.action_router import template_declines_ask
    return template_declines_ask(action, prompt)


def _predefined_workflows() -> set:
    # Bespoke plan-builder workflows PLUS every construction-container action:
    # the reasoner picks any of ~55 container actions and run_workflow dispatches
    # it generically (container.execute) instead of falling to a short chat
    # answer. A non-construction / unknown action still isn't here, so Q&A and
    # chat keep the fast path.
    from app.core.predefined_reasoning import WORKFLOW_REGISTRY, container_action_names
    return set(WORKFLOW_REGISTRY) | container_action_names()


# Predefined actions whose required FILE param can be resolved deterministically
# from the project's uploaded documents by extension — so an NL turn ("build the
# resource histogram") reaches the calculator with the project's own schedule,
# without a per-turn LLM extraction call. Extend as more file-param actions are
# wired (as_built_deviation_report → as_built_file/design_file, etc.).
_ACTION_FILE_PARAMS: Dict[str, List[tuple]] = {
    "resource_histogram": [("schedule_file", (".xer",))],
    "look_ahead": [("schedule_file", (".xer",))],
}



def _resolve_predefined_file_params(
    action: str,
    project_id: Optional[str],
    params: Dict[str, Any],
    user_message: Optional[str] = None,
) -> tuple:
    """Populate an action's file params from the project's uploaded documents.

    Returns ``(params, error_or_None)``. Deterministic (no LLM). Honesty rules:
      * a param the caller already supplied is never overridden;
      * NO matching file → leave the slot unset so the action returns its own
        honest "needs X" error;
      * 2+ matching files → prefer the one the user named; otherwise return
        an honest ask-which message instead of silently picking one.
    """
    specs = _ACTION_FILE_PARAMS.get(action)
    if not specs or not project_id:
        return params, None
    try:
        from app.core import projects as projects_store
        docs = projects_store.list_documents(project_id)
    except Exception:  # noqa: BLE001 — resolution is best-effort
        return params, None

    from app.agents.runtime import _user_names_project_file

    resolved = dict(params)
    low = (user_message or "").lower()
    for slot, exts in specs:
        if resolved.get(slot):
            continue  # caller-supplied value wins
        matches = [
            d for d in docs
            if (d.get("original_name") or "").lower().endswith(exts)
            and d.get("file_path")
        ]
        if not matches:
            continue  # let the action honest-error on the missing input
        if len(matches) > 1:
            named = [
                d for d in matches
                if _user_names_project_file(low, d.get("original_name") or "")
            ]
            if len(named) == 1:
                resolved[slot] = named[0]["file_path"]
                continue
            if len(named) > 1:
                exact = [
                    d for d in named
                    if (d.get("original_name") or "").strip().lower() in low
                ]
                resolved[slot] = (exact[0] if exact else named[0])["file_path"]
                continue
            # Synthetic programme in the message: do not block look_ahead on
            # ask-which — leave schedule_file unset so the action uses the
            # embedded activity list (Agent D exit 78bd9ca).
            if action == "look_ahead" and _message_has_synthetic_look_ahead_programme(user_message):
                continue
            names = ", ".join(sorted((d.get("original_name") or "?") for d in matches))
            return resolved, (
                f"This project has {len(matches)} Primavera schedule files ({names}). "
                f"Tell me which one to use for the {action.replace('_', ' ')} (by name), "
                f"or attach a single schedule."
            )
        resolved[slot] = matches[0]["file_path"]
    return resolved, None


# ── S4: attachment-marker parsing ────────────────────────────────────────────
# The composer inserts `[attached: NAME]` (photos: `[attached: NAME | observations: …]`)
# into the message text. Until S4 this marker was never parsed server-side, so
# "work on the attached file" had nothing to route to (PILOT_READINESS T6b).
# The parser below turns markers into concrete documents, deterministically
# (no LLM), reusing the doc→slot honesty rules from DECISIONS 2026-07-13.
from app.core.rag.retriever import ATTACHED_MARKER_RE as _ATTACHED_MARKER_RE  # noqa: E402


def _parse_attached_markers(message: str) -> List[str]:
    """Extract attached-file names from a chat message, in order, de-duplicated."""
    if not message:
        return []
    seen: set = set()
    names: List[str] = []
    for m in _ATTACHED_MARKER_RE.finditer(message):
        name = m.group(1).strip()
        key = name.lower()
        if name and key not in seen:
            seen.add(key)
            names.append(name)
    return names


def _resolve_attached_documents(
    project_id: Optional[str], names: List[str]
) -> List[Dict[str, Any]]:
    """Resolve marker names to project documents. Deterministic; best-effort.

    Exact (case-insensitive) name match wins; duplicates resolve to the most
    recent upload (a re-upload is what "the attached file" means). Falls back
    to a unique substring match. Unresolvable or ambiguous names are skipped —
    the agent still sees the marker text and honest-errors/asks on its own;
    the router never guesses.
    """
    if not project_id or not names:
        return []
    try:
        from app.core import projects as projects_store
        docs = projects_store.list_documents(project_id) or []
    except Exception:  # noqa: BLE001 — resolution is best-effort
        return []

    resolved: List[Dict[str, Any]] = []
    for name in names:
        needle = name.strip().lower()
        exact = [d for d in docs if (d.get("original_name") or "").strip().lower() == needle]
        if exact:
            resolved.append(exact[-1])
            continue
        partial = [
            d for d in docs if needle in (d.get("original_name") or "").strip().lower()
        ]
        if len(partial) == 1:
            resolved.append(partial[0])
    # De-dup by id, preserve order.
    out: List[Dict[str, Any]] = []
    seen_ids: set = set()
    for d in resolved:
        did = d.get("id")
        if did and did not in seen_ids:
            seen_ids.add(did)
            out.append(d)
    return out


def _session_document_ids(
    project_id: Optional[str], conversation_id: Optional[str], user_id: Optional[str],
) -> List[str]:
    """Ids of the files this user attached or produced in this chat session.

    ``project_id`` is the project the caller may attach to (None otherwise),
    so a session of a project the caller cannot open pins nothing."""
    if not project_id or not conversation_id or not user_id:
        return []
    from app.core import projects as projects_store

    return [d["id"] for d in projects_store.list_session_documents(
        project_id, conversation_id, user_id) if d.get("id")]


def _attach_client_documents(
    attached_docs: List[Dict[str, Any]], document_ids: List[Any]
) -> List[Dict[str, Any]]:
    """The turn's attached documents: the marker-resolved ones, then each
    client-sent id the markers did not cover, looked up by id.

    Call only after :func:`raise_if_inaccessible_document_ids` has passed
    for ``document_ids``; this does no access check of its own."""
    from app.core import projects as projects_store

    out = list(attached_docs)
    have = {d.get("id") for d in out}
    for did in document_ids:
        if not isinstance(did, str) or did in have:
            continue
        doc = projects_store.get_document(did)
        if doc:
            out.append(doc)
            have.add(did)
    return out


async def _stream_from_pinned_agent(
    agent_name: str,
    prompt: str,
    project_id: Optional[str],
    user_id: Optional[str],
    history: List[Any],
    conversation_id: Optional[str],
    attached_documents: Optional[List[Dict[str, Any]]] = None,
    role: Optional[str] = None,
):
    """Run a user-PINNED agent (the / picker) directly. Bypasses the predefined
    shortcut and the smart-orchestrator auto-override — the user's explicit
    choice wins. Same tenant gate + SSE shape as the auto path. Yields SSE
    strings. Never raises (a bad agent name / stream error becomes an event)."""
    rid = get_request_id()
    from app.agents import get_agent
    from app.core import projects as projects_store

    from app.core.privileges import agent_forbidden_detail, caller_may_use_agent
    agent = get_agent(agent_name)
    if agent is not None and not caller_may_use_agent(agent, role):
        yield f"data: {json.dumps({'type': 'error', 'message': agent_forbidden_detail(agent_name), 'request_id': rid})}\n\n"
        return
    if agent is None:
        yield f"data: {json.dumps({'type': 'error', 'message': f'Unknown agent: {agent_name}', 'request_id': rid})}\n\n"
        return

    # Tenant gate — identical to the auto path: drop an unowned project_id,
    # resolve the public master-corpus alias to its source project.
    pin_pid = project_id
    if project_id and project_id != projects_store.MASTER_CORPUS_PROJECT_ID:
        try:
            if projects_store.get_project_accessible(project_id, user_id) is None:
                pin_pid = None
        except Exception:  # noqa: BLE001
            pin_pid = None
    if pin_pid == projects_store.MASTER_CORPUS_PROJECT_ID:
        pin_pid = projects_store.MASTER_CORPUS_SOURCE_PROJECT_ID

    routing = {
        "requested": agent.name, "final": agent.name,
        "action": None, "confidence": 1.0, "reason": "user_pinned",
    }
    yield f"data: {json.dumps({'type': 'route', **routing})}\n\n"
    try:
        async for evt in agent.chat_stream(
            prompt, history=history, project_id=pin_pid,
            conversation_id=conversation_id, user_id=user_id,
            attached_documents=attached_documents,
        ):
            yield f"data: {json.dumps(evt, default=str)}\n\n"
            await asyncio.sleep(0)
    except Exception as e:  # noqa: BLE001
        logger.warning("pinned agent stream failed: %s", e)
        _report_sse_llm_failure(str(e), path="/v1/chat/stream")
        yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"


async def _stream_from_predefined(
    action: str,
    user_message: str,
    project_id: Optional[str],
    user_id: Optional[str],
    session_id: str,
    document_ids: List[str],
    params: Optional[Dict[str, Any]] = None,
    deliverable: Optional[bool] = None,
    emit_start: bool = True,
    conversation_id: Optional[str] = None,
    fallback: Optional[Callable[[], AsyncIterator[str]]] = None,
):
    """Run the orchestrator's predefined reasoning for a known workflow and
    yield SSE events (same shape as the heavy path). Intent-gated: a question
    streams an inline answer; a 'produce' request also carries an export offer
    pointing at the render endpoint. ``emit_start`` is False when the caller
    (the orchestrator front door) already emitted the ``start`` event.

    ``fallback`` is the caller's own agent stream. When the workflow ran and
    built nothing (``built`` False: its renderer has only a "could not build"
    line), the turn is handed to it instead, so every part of the request the
    agent can compute is still computed and shown."""
    rid = get_request_id()
    if emit_start:
        yield f"data: {json.dumps({'type': 'start', 'session_id': session_id, 'mode': 'predefined', 'request_id': rid})}\n\n"

    from app.core.conversation_wbs import fulfill_wbs_export, message_wants_wbs_export

    def _persist_predefined_turn(answer: str) -> None:
        if not conversation_id:
            return
        try:
            from app.core import agent_memory
            agent_memory.get_or_create_conversation(
                conversation_id, "project-assistant", project_id,
                owner_id=user_id,
            )
            agent_memory.append_message(conversation_id, "user", user_message)
            agent_memory.append_message(conversation_id, "assistant", answer)
        except Exception:  # noqa: BLE001 — persist must never break the stream
            logger.exception("predefined: could not persist conversation turn")

    # "Export F1 WBS as xlsx" after a chat-built WBS must bind
    # to that snapshot. Re-running generate_wbs from the export ask used
    # to serve the 204-activity building scaffold.
    if message_wants_wbs_export(user_message):
        answer, exports = fulfill_wbs_export(
            user_message, project_id, conversation_id, "project-assistant",
            owner_id=user_id,
        )
        for word in answer.split(" "):
            yield f"data: {json.dumps({'type': 'token', 'content': word + ' '})}\n\n"
            await asyncio.sleep(0.01)
        yield f"data: {json.dumps({'type': 'end', 'complete': turn_complete(answer), 'mode': 'predefined', 'workflow': 'export_wbs', 'plan_steps': [], 'exports': exports, 'tools': ['export_wbs'], 'request_id': rid})}\n\n"
        return

    # Tenant gate — same as the heavy path: drop project_id when not owned.
    safe_project_id = project_id
    project_name = None
    project_location = None
    if project_id:
        try:
            from app.core import projects as projects_store
            proj = projects_store.get_project_accessible(project_id, user_id)
            if proj is None:
                safe_project_id = None
            else:
                project_name = proj.get("name")
                project_location = proj.get("location")
        except Exception:  # noqa: BLE001
            logger.exception("predefined: ownership check failed; dropping project_id")
            safe_project_id = None

    context = {
        "message": user_message,
        "project_id": safe_project_id,
        "project_name": project_name or "Project",
        "document_ids": document_ids if safe_project_id else [],
        "params": {k: v for k, v in (params or {}).items() if v is not None},
        "conversation_id": conversation_id,
    }
    if deliverable is not None:
        context["deliverable"] = deliverable   # dynamic UNDERSTAND verdict wins

    # Deterministically resolve an action's file params from the project's own
    # uploaded documents (e.g. resource_histogram → the project's .xer). An
    # honest ask-which is streamed as the answer when the project holds >1
    # candidate — never silently pick one.
    resolved_params, param_error = _resolve_predefined_file_params(
        action, safe_project_id, context["params"], user_message)
    if param_error:
        _persist_predefined_turn(param_error)
        for word in param_error.split(" "):
            yield f"data: {json.dumps({'type': 'token', 'content': word + ' '})}\n\n"
            await asyncio.sleep(0.01)
        yield f"data: {json.dumps({'type': 'end', 'complete': turn_complete(param_error), 'mode': 'predefined', 'workflow': action, 'plan_steps': [], 'exports': [], 'tools': [], 'request_id': rid})}\n\n"
        return
    context["params"] = resolved_params

    # Fill scalar params from the project's CONFIRMED metadata (never from the
    # chat message). daily_site_report's weather location comes from here (F4);
    # unset → the action's honest "no location" path, never a scraped/fabricated
    # city. A caller-supplied location always wins.
    if (action == "daily_site_report" and safe_project_id
            and project_location and not context["params"].get("location")):
        context["params"]["location"] = project_location

    try:
        from app.core.predefined_reasoning import run_workflow
        from app.schemas.project_session import ProjectSession
        session = ProjectSession.new(f"wf-{user_id or 'anon'}-{session_id}",
                                     user_id=user_id or "system")
        out = await run_workflow(action, context, session)
    except Exception as e:  # noqa: BLE001
        logger.exception("predefined reasoning crashed")
        _report_sse_llm_failure(str(e), path="/v1/chat/stream")
        yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"
        return

    if not out.get("handled"):
        yield f"data: {json.dumps({'type': 'error', 'message': 'workflow not handled', 'request_id': rid})}\n\n"
        return

    if out.get("built") is False and fallback is not None:
        logger.info("predefined_built_nothing action=%s steps=%s -> agent",
                    action, "; ".join(out.get("unbuilt_reasons") or [])[:400])
        async for chunk in fallback():
            yield chunk
        return

    answer = out.get("answer") or ""
    # Same rule as every stream path: an answer with no words is replaced
    # by the stand-in line, and that line is not a completed turn.
    stood_in = not has_words(answer)
    if stood_in:
        answer = "(no answer produced)"
    _persist_predefined_turn(answer)
    for word in answer.split(" "):
        yield f"data: {json.dumps({'type': 'token', 'content': word + ' '})}\n\n"
        await asyncio.sleep(0.01)

    # The predefined path dispatches a container action directly instead of
    # running the agent tool loop, so nothing here ever populated `tools`. A
    # payment_certificate turn reached the UI with the key absent and rendered
    # as tools=[] -- the same answer/badge disagreement #390 fixed on the agent
    # path, on the one path #390 did not touch. The action IS the tool; name it.
    yield f"data: {json.dumps({'type': 'end', 'complete': turn_complete(answer, stood_in), 'mode': 'predefined', 'workflow': action, 'plan_steps': out.get('plan_steps', []), 'exports': out.get('exports', []), 'tools': [action], 'request_id': rid})}\n\n"


async def _with_domain_hint(prompt: str) -> str:
    """Prepend a smart-orchestrator domain hint when the user's message matches
    a known intent above the confidence threshold.

    The chat block doesn't expose a system-message channel, so the hint piggy-
    backs on the user message as a leading bracketed instruction. The LLM
    treats it as scope-setting context.

    No-ops on any orchestrator error so the chat path stays robust.
    """
    try:
        if "smart_orchestrator" not in block_instances:
            block_instances["smart_orchestrator"] = (
                BLOCK_REGISTRY["smart_orchestrator"]()
            )
        orchestrator = block_instances["smart_orchestrator"]
        result = await orchestrator.process({"user_message": prompt})
        hint = hint_for_orchestrator_result(result)
        if hint:
            return f"[Context for your answer: {hint}]\n\n{prompt}"
    except Exception:
        logger.warning(
            "swallowed %s in _with_domain_hint() — continuing",
            "Exception", exc_info=True,
        )
    return prompt


def _with_project_memory(
    prompt: str, project_id: Optional[str], user_id: Optional[str]
) -> str:
    """Prepend a project's accumulated facts to the prompt (Roadmap V2 · Epic 3/4).

    So a question can be answered from project memory without re-attaching the
    source document. No-op when the chat is not scoped to a project, and — for
    tenant isolation — also a no-op when the caller does not own the project,
    so a caller cannot read another tenant's project memory by guessing an id.
    """
    if not project_id:
        return prompt
    try:
        from app.core import projects as projects_store
        if projects_store.get_project_accessible(project_id, user_id) is None:
            return prompt  # not the caller's project — do not inject its memory
        from app.core.project_memory import build_memory_context
        ctx = build_memory_context(project_id, prompt)
        if ctx:
            return f"{ctx}\n\n---\n\n{prompt}"
    except Exception:
        logger.warning(
            "swallowed %s in _with_project_memory() — continuing",
            "Exception", exc_info=True,
        )
    return prompt


async def _with_doc_search(
    prompt: str, project_id: Optional[str], user_id: Optional[str], top_k: int = 5,
) -> tuple[str, list]:
    """Prepend top-k relevant document snippets from the project's index.

    This is the upload→index→chat connection: when the user has a project
    selected, every uploaded file goes into doc_index (via the project
    documents endpoint, which schedules the indexing). Here we query that
    index with the user's question and prepend the matching snippets so the
    LLM can answer FROM the actual file content — not just from memory of
    the last upload. Retrieval runs through app.core.rag.retriever
    (BM25 + vector RRF over pgvector).

    Same shape as project_reasoner.process() uses for its RELEVANT DOCUMENT
    EXCERPTS section — kept consistent so both paths reason from the same
    grounded data.

    Returns ``(augmented_prompt, raw_snippets)``. The raw snippets are the
    grounding evidence the caller feeds to the cost-grounding gate so a
    cost/rate answer is refused unless its figures trace to a rate-semantic
    retrieved chunk (parity with the agent path). ``raw_snippets`` is ``[]``
    on every no-op / degrade branch.

    No-op when project_id missing, when caller doesn't own the project, or
    when the project has no indexed documents yet.
    """
    if not project_id or not prompt.strip():
        return prompt, []
    try:
        from app.core import projects as projects_store
        if projects_store.get_project_accessible(project_id, user_id) is None:
            return prompt, []  # tenant isolation: don't search another user's docs
        from app.core.doc_index import search_project_documents
        snippets = await search_project_documents(project_id, prompt, top_k=top_k)
        if not snippets:
            return prompt, []
        # Cap each snippet to keep the prompt bounded. The reasoner uses 800.
        MAX_SNIPPET_CHARS = 800
        lines = []
        for i, s in enumerate(snippets, start=1):
            filename = s.get("filename") or s.get("document_id") or f"doc-{i}"
            text = (s.get("snippet") or "").strip()
            if not text:
                continue
            if len(text) > MAX_SNIPPET_CHARS:
                text = text[:MAX_SNIPPET_CHARS].rstrip() + "..."
            lines.append(f"[{i}] {filename}\n{text}")
        if not lines:
            return prompt, []
        excerpts_block = (
            "RELEVANT DOCUMENT EXCERPTS (from this project's indexed files; "
            "use as evidence when answering):\n" + "\n\n".join(lines)
        )
        return f"{excerpts_block}\n\n---\n\n{prompt}", snippets
    except Exception:
        # Degrade silently — chat must never break because indexing has a hiccup.
        return prompt, []


def _sources_from_snippets(snippets: list, answer: str, message: str, project_id) -> list:
    """The JSON chat's sources, built by the same function the stream's
    ``end`` event uses (``_build_sources_from_audit``) from the snippets this
    turn retrieved. Empty when nothing was retrieved; never raises."""
    try:
        from app.agents.runtime import _build_sources_from_audit

        chunks = []
        for s in snippets or []:
            if not isinstance(s, dict) or not s.get("document_id"):
                continue
            chunks.append({
                "doc_id": s.get("document_id"),
                "chunk_index": s.get("chunk_index"),
                "chunk_id": s.get("chunk_id"),
                "page": s.get("page"),
                "score": float(s.get("score") or 0.0),
                "text": s.get("snippet") or "",
                "source_name": s.get("filename") or "",
                "layer": s.get("layer") or "own",
            })
        audit = {"chunks": chunks, "user_message_preview": message, "project_id": project_id}
        return _build_sources_from_audit(audit, answer or "")
    except Exception:  # noqa: BLE001 -- sources never break the answer
        logger.exception("chat: building sources failed")
        return []


async def _end_with_turn(tasks: "list[asyncio.Task]") -> None:
    """End every task a turn started that is still running.

    A turn's work can run in tasks of its own (the speculative answer, the
    routing hops). Those are not part of the turn's generator chain, so a
    cancel of the turn (the user's Stop, a watchdog) closed the chain and left
    them running: the model call went on, tools ran, and the turn ended as an
    ordinary answer after it was stopped. Called where the turn's generator
    ends, however it ends, so the turn's tasks end with it.
    """
    pending = [t for t in tasks if not t.done()]
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)


async def _predispatch_concurrent_stream(**kwargs):
    """The turn's pre-dispatch stream; the tasks it starts end with it
    (``_end_with_turn``)."""
    owned: "list[asyncio.Task]" = []
    try:
        async for evt in _predispatch_concurrent_body(owned=owned, **kwargs):
            yield evt
    finally:
        await _end_with_turn(owned)


async def _predispatch_concurrent_body(
    *, prompt, history, project_id, user_id, conversation_id,
    attached_docs, document_ids, body, session_id, rid, owned,
):
    """6c pre-dispatch concurrency (ORDERS_31OCT_1605Z).

    The two pre-LLM routing hops run CONCURRENTLY with a SPECULATIVE main
    project-assistant stream, all started at once:
      * routing = understand_intent's predefined check + select_agent_for_message
        (run in one task; select is skipped only when a predefined workflow
        already matched);
      * the project-assistant stream (the common pass-through answer) is started
        speculatively and its events BUFFERED -- never shown -- until routing
        resolves.
    Pass-through (no predefined workflow AND select_agent keeps the requested
    agent) flushes the buffered stream and keeps streaming, so the first token
    never waited for routing. A redirect (a predefined workflow, or select_agent
    -> another agent) cancels the speculative stream BEFORE any client token and
    dispatches the routed path; the discarded call's tokens are accepted. The
    speculative and committed calls share the SAME resolved_pid context (the
    1605Z guard: no second context build).
    """
    # get_agent is resolved through app.agents (as the other dispatch paths at
    # lines ~518/~1269 do) so monkeypatches of app.agents.get_agent reach it;
    # select_agent_for_message is the runtime symbol the callers patch.
    from app.agents import get_agent
    from app.agents.runtime import select_agent_for_message
    from app.core import projects as projects_store
    from app.core import turn_gate, turn_timing
    from app.core.rag.inject import retrieve_first_ctx
    # understand_intent is the chat module global (line ~22) so test monkeypatches
    # of chat.understand_intent take effect; do NOT shadow it with a local import.

    door = turn_gate.at_door(_stop_key(user_id, conversation_id))
    agent = get_agent("project-assistant")
    if agent is None:
        yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"
        return

    # Tenant gate, computed ONCE so the speculative and committed calls share
    # the exact same context.
    safe_pid = project_id
    if project_id and project_id != projects_store.MASTER_CORPUS_PROJECT_ID:
        try:
            if projects_store.get_project_accessible(project_id, user_id) is None:
                safe_pid = None
        except Exception:  # noqa: BLE001
            safe_pid = None
    resolved_pid = (projects_store.MASTER_CORPUS_SOURCE_PROJECT_ID
                    if safe_pid == projects_store.MASTER_CORPUS_PROJECT_ID else safe_pid)

    async def _intent_hop():
        if not _predefined_enabled():
            return {"action": None}
        try:
            with turn_timing.stage("route"):
                if _message_vetoes_predefined(prompt):
                    return {"action": None}
                intent = await understand_intent(prompt, has_documents=bool(document_ids))
                return {"action": None} if _predefined_declines(intent.get("action"), prompt) else intent
        except Exception:  # noqa: BLE001
            return {"action": None}

    async def _select_hop():
        try:
            with turn_timing.stage("route"):
                return await select_agent_for_message(prompt, agent)
        except Exception:  # noqa: BLE001 -- fail open to the requested agent
            return agent, {"requested": agent.name, "final": agent.name,
                           "action": None, "confidence": 0.0, "reason": "route_error"}

    async def _route():
        """Both routing hops run CONCURRENTLY (1605Z item 1). When the predefined
        check wins, the select result is simply unused (it ran in parallel)."""
        intent, (final_agent, routing) = await asyncio.gather(_intent_hop(), _select_hop())
        return intent, final_agent, routing

    _SPEC_DONE = object()
    spec_q: "asyncio.Queue" = asyncio.Queue()

    async def _spec():
        try:
            async for evt in agent.chat_stream(
                prompt, history=history, project_id=resolved_pid,
                conversation_id=conversation_id, user_id=user_id,
                attached_documents=attached_docs,
            ):
                await spec_q.put(evt)
        # No explicit CancelledError handler: it is a BaseException (Py3.8+), so
        # the `except Exception` below never catches it -- a cancel (redirect
        # path) propagates and cancels this task on its own, and `finally` still
        # drains the sentinel. (An explicit re-raise here is redundant and, being
        # the only `raise`, is an equivalent CI-M swallow_exception mutant.)
        except Exception as exc:  # noqa: BLE001
            await spec_q.put({"type": "__spec_error__", "message": str(exc)})
        finally:
            await spec_q.put(_SPEC_DONE)

    route_task = asyncio.create_task(_route())
    spec_task = asyncio.create_task(_spec())
    owned.extend((route_task, spec_task))
    try:
        intent, final_agent, routing = await route_task
    except Exception:  # noqa: BLE001 -- routing crashed: commit the speculative call (fail-open)
        intent, final_agent, routing = ({"action": None}, agent,
                                        {"requested": agent.name, "final": agent.name,
                                         "action": None, "confidence": 0.0, "reason": "route_crash"})

    redirect = (intent.get("action") in _predefined_workflows()
                or bool(routing and routing.get("final") != routing.get("requested")))

    if redirect:
        # Cancel the speculative stream BEFORE emitting any client token from it.
        # gather(return_exceptions=True) awaits the cancellation and absorbs the
        # CancelledError without a silent except/pass (S110 ratchet).
        spec_task.cancel()
        await asyncio.gather(spec_task, return_exceptions=True)
        await _off_loop(turn_gate.start_again, door)
        if intent.get("action") in _predefined_workflows():
            merged = dict(intent.get("params") or {})
            for k in ("target_count", "project_type", "start_date", "day_rate"):
                if body.get(k) is not None:
                    merged[k] = body.get(k)
            if not merged.get("duration_overrides"):
                from app.lib.wbs_duration_overrides import collect_overrides
                merged["duration_overrides"] = collect_overrides(prompt, history=history) or None

            async def _assistant_after_unbuilt_workflow():
                # The speculative call was cancelled for the redirect; a
                # workflow that built nothing gives the turn back to it.
                try:
                    async for a_evt in agent.chat_stream(
                        prompt, history=history, project_id=resolved_pid,
                        conversation_id=conversation_id, user_id=user_id,
                        attached_documents=attached_docs,
                    ):
                        if a_evt.get("type") == "token":
                            turn_timing.first_token()
                        yield f"data: {json.dumps(a_evt, default=str)}\n\n"
                        await asyncio.sleep(0)
                except Exception as e:  # noqa: BLE001
                    logger.warning("assistant stream after unbuilt workflow failed: %s", e)
                    _report_sse_llm_failure(str(e), path="/v1/chat/stream")
                    yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"

            async for evt in _stream_from_predefined(
                action=intent["action"], user_message=prompt,
                project_id=project_id, user_id=user_id, session_id=session_id,
                document_ids=document_ids, params=merged,
                deliverable=intent.get("deliverable"), emit_start=False,
                conversation_id=conversation_id,
                fallback=_assistant_after_unbuilt_workflow,
            ):
                yield evt
            return
        # select_agent redirected to another agent (e.g. heavy-reasoning).
        yield f"data: {json.dumps({'type': 'route', **routing})}\n\n"
        try:
            async for evt in final_agent.chat_stream(
                prompt, history=history, project_id=resolved_pid,
                conversation_id=conversation_id, user_id=user_id,
                attached_documents=attached_docs,
            ):
                if evt.get("type") == "token":
                    turn_timing.first_token()
                yield f"data: {json.dumps(evt, default=str)}\n\n"
                await asyncio.sleep(0)
        except Exception as e:  # noqa: BLE001
            logger.warning("orchestrator agent stream failed: %s", e)
            _report_sse_llm_failure(str(e), path="/v1/chat/stream")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"
        return

    # PASS-THROUGH: the speculative stream is already running -- commit it.
    if routing:
        yield f"data: {json.dumps({'type': 'route', **routing})}\n\n"
    # Retrieve-first: the gate yielded no action but the ask still names a
    # subject. The speculative stream already ran WITHOUT the flag, so restart
    # the assistant with it set (the cancelled call's tokens are accepted,
    # exactly as on a redirect). Routed actions and small talk never carry the
    # flag, so they keep the committed speculative stream unchanged.
    if routing.get("retrieve_first"):
        spec_task.cancel()
        await asyncio.gather(spec_task, return_exceptions=True)
        await _off_loop(turn_gate.start_again, door)
        retrieve_first_ctx.set(True)
        try:
            async for evt in agent.chat_stream(
                prompt, history=history, project_id=resolved_pid,
                conversation_id=conversation_id, user_id=user_id,
                attached_documents=attached_docs,
            ):
                if evt.get("type") == "token":
                    turn_timing.first_token()
                yield f"data: {json.dumps(evt, default=str)}\n\n"
                await asyncio.sleep(0)
        except Exception as e:  # noqa: BLE001
            logger.warning("retrieve-first assistant stream failed: %s", e)
            _report_sse_llm_failure(str(e), path="/v1/chat/stream")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"
        return
    while True:
        evt = await spec_q.get()
        if evt is _SPEC_DONE:
            break
        if isinstance(evt, dict) and evt.get("type") == "__spec_error__":
            logger.warning("orchestrator agent stream failed: %s", evt.get("message"))
            _report_sse_llm_failure(str(evt.get("message")), path="/v1/chat/stream")
            yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"
            continue
        if evt.get("type") == "token":
            turn_timing.first_token()
        yield f"data: {json.dumps(evt, default=str)}\n\n"
        await asyncio.sleep(0)


@router.post("/chat")
async def chat(request: ChatRequest, auth: dict = Depends(require_user)):
    """Simple chat endpoint."""
    if "chat" not in BLOCK_REGISTRY:
        raise HTTPException(500, "Chat block not available")
    await _off_loop(_check_chat_conversation, request, auth)

    try:
        if "chat" not in block_instances:
            block_instances["chat"] = BLOCK_REGISTRY["chat"]()

        block = block_instances["chat"]
        with_memory = _with_project_memory(
            request.message, request.project_id, auth["user_id"]
        )
        # The prefix project memory prepended (if any) is grounding evidence too:
        # a rate carried in project memory must be able to ground a cost answer.
        memory_ctx = (
            with_memory[: -len(request.message)]
            if with_memory.endswith(request.message)
            else ""
        )
        # Search the project's document index for snippets relevant to the
        # user's question — uploaded files become reachable here. The raw
        # snippets are kept as grounding evidence for the cost-grounding gate
        # below.
        message, doc_snippets = await _with_doc_search(
            with_memory, request.project_id, auth["user_id"]
        )
        message = await _with_domain_hint(message)
        result = await block.execute(message, {
            "model": request.model,
            "stream": False,
        })

        # Report the ACTUAL provider/model that served the turn, not the
        # request's placeholder default ("deepseek-chat"). The placeholder is
        # remapped onto the active provider's model inside the chat block, so
        # echoing request.model misreported responses as the wrong provider.
        inner = result.get("result", {}) if isinstance(result, dict) else {}
        answer = inner.get("text", "")
        # Cost-grounding gate (§3.2 coverage): refuse an ungrounded cost/rate
        # figure on this path exactly as the agent path does. Non-cost answers
        # pass through untouched; the helper never raises. The retrieved doc
        # snippets are classified per-chunk for rate-semantics; project-memory
        # facts are treated as authoritative project evidence.
        try:
            from app.agents.runtime import (
                gate_cost_answer,
                format_excerpts_as_rag_context,
            )
            answer = gate_cost_answer(
                answer,
                rag_context=format_excerpts_as_rag_context(doc_snippets),
                authoritative_texts=[memory_ctx] if memory_ctx.strip() else None,
                user_message=request.message,
                project_id=request.project_id,
            )
        except Exception:
            logger.exception("chat: cost-grounding gate failed; passing answer through")
        await _off_loop(_persist_chat_turn, request, auth.get("user_id"), answer)
        return {
            "text": answer,
            "model": inner.get("model") or request.model,
            "provider": inner.get("provider"),
            "sources": _sources_from_snippets(
                doc_snippets, answer, request.message, request.project_id,
            ),
        }

    except HTTPException:
        raise
    except Exception:
        # Do not leak internal exception detail to the client.
        raise HTTPException(500, "Chat failed")


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest, auth: dict = Depends(require_user)):
    """Streaming chat endpoint.

    COST-GROUNDING LIMITATION (§3.2): tokens are emitted to the client as the
    LLM produces them, so there is no complete answer to inspect before the
    first cost figure has already left the server — the cost-grounding gate
    (which must see the WHOLE answer to decide) cannot be applied here without
    defeating streaming. The gate IS enforced on the non-streaming ``/chat``
    path above; the agent path solves this by disabling token streaming for
    cost-shaped queries (see runtime ``_is_cost_shaped_query``) rather than
    gating mid-stream. This simple ``/chat/stream`` block has no RAG/project
    grounding wired in, so it is not a grounded cost-answer path; a client that
    needs grounded, gated cost answers must use ``/chat`` (non-streaming) or the
    agent path. Documented rather than gated to preserve streaming behaviour."""
    from app.core import turn_timing
    turn_timing.mark_arrival()
    if "chat" not in BLOCK_REGISTRY:
        raise HTTPException(500, "Chat block not available")
    await _off_loop(_check_chat_conversation, request, auth)

    async def event_stream():
        rid = get_request_id()
        try:
            if "chat" not in block_instances:
                block_instances["chat"] = BLOCK_REGISTRY["chat"]()

            block = block_instances["chat"]
            result = await block.execute(request.message, {
                "model": request.model,
                "stream": True,
            })

            # Get stream generator
            stream_gen = result.get("result", {}).get("stream")
            streamed: list[str] = []
            if stream_gen:
                async for token in stream_gen:
                    # Support both raw strings and JSON-encoded error objects
                    if isinstance(token, str) and token.startswith('{"type": "error"'):
                        try:
                            err_payload = json.loads(token)
                            _report_sse_llm_failure(
                                err_payload.get("message") or token,
                                path="/chat/stream",
                            )
                        except json.JSONDecodeError:
                            _report_sse_llm_failure(token, path="/chat/stream")
                        yield f"data: {token}\n\n"
                        return
                    streamed.append(str(token))
                    yield f"data: {json.dumps({'type': 'token', 'content': token, 'request_id': rid})}\n\n"
            else:
                # Fallback: simulate streaming
                text = result.get("result", {}).get("text", "")
                words = text.split()
                for word in words:
                    yield f"data: {json.dumps({'type': 'token', 'content': word + ' ', 'request_id': rid})}\n\n"
                    streamed.append(word + ' ')
                    await asyncio.sleep(0.05)

            await _off_loop(_persist_chat_turn, request, auth.get("user_id"), "".join(streamed).strip())
            yield f"data: {json.dumps({'type': 'end', 'complete': turn_complete(''.join(streamed)), 'tools': [], 'request_id': rid})}\n\n"

        except Exception as e:
            _report_sse_llm_failure(str(e), path="/chat/stream")
            # Keep the real error in the server report above; never stream raw
            # exception text (it can carry infra detail like the LLM tunnel URL).
            yield f"data: {json.dumps({'type': 'error', 'message': 'The assistant is temporarily unavailable. Please try again.', 'request_id': rid})}\n\n"

    # F-SILENT-1 (B6): the agent's own guard begins inside chat_stream, so a
    # turn that dies in the router's frame -- past `route` -- ends with no
    # answer, no error and HTTP 200. This wraps the whole turn instead.
    # with_hat_signals sits INSIDE the terminal guard, so hat activation is on
    # the stream whichever of the three paths above answered the turn.
    from app.core import turn_gate, turn_progress
    with turn_timing.stage("queue"):
        _release_turn = await turn_gate.acquire()
    _identity = await _turn_identity(request.project_id)
    return StreamingResponse(
        turn_gate.hold_until_done(close_on_escape(turn_progress.opened(redact_frames(
        guarantee_terminal(
            with_hat_signals(with_answer_exit(event_stream(), request.message), request.message),
            request_id=get_request_id(),
        ), _identity)), request_id=get_request_id()), _release_turn),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@router.post("/v1/chat")
async def chat_v1(request: ChatRequest, auth: dict = Depends(require_user)):
    """Simple chat endpoint (v1 API)."""
    return await chat(request, auth)


def _stop_key(user_id: Optional[str], conversation_id: Optional[str]):
    """Who may stop a running turn, and which: its own user, in its conversation."""
    from app.core import turn_gate

    return turn_gate.turn_key(user_id, conversation_id)


#: What a stopped answer says under its words. The page writes the same line
#: when Stop is pressed (``STOPPED_MESSAGE`` in frontend/src/lib/streamOutcome.js),
#: so a reopened conversation reads as it did on the screen.
STOPPED_MESSAGE = "You stopped this answer."


def _stopped_answer(words: List[str]) -> str:
    """A stopped answer as it is stored: the words that were out, then the
    line that says the user stopped it; the line alone when none were."""
    said = "".join(words).rstrip()
    return f"{said}\n\n_{STOPPED_MESSAGE}_" if said else STOPPED_MESSAGE


def _keep_stopped_answer(door: Any, conversation_id: str, words: List[str]) -> Optional[dict]:
    """Store a stopped answer; its row, or None when there is none to store
    (``turn_gate.store_stopped``). The turn has ended whatever the store does,
    so a failure is logged and the Stop still answers."""
    from app.core import agent_memory, turn_gate

    try:
        return turn_gate.store_stopped(door, agent_memory.append_message, conversation_id,
                                       "assistant", _stopped_answer(words), [])
    except Exception:  # noqa: BLE001 -- logged; the turn is stopped all the same
        logger.exception("chat.stop: the stopped answer was not stored conversation=%s", conversation_id)
        return None


def _refuse_if_stopped(door: Any) -> None:
    """A turn stopped before it started does not start (409)."""
    if door is not None and door.stopped:
        raise HTTPException(status_code=409, detail=STOPPED_MESSAGE)


@router.post("/v1/chat/stop")
async def chat_stop_v1(request: Request, auth: dict = Depends(require_user)):
    """The user's Stop (``stop_turn``)."""
    try:
        body = await request.json()
    except ValueError:
        body = {}
    conversation_id = body.get("conversation_id") if isinstance(body, dict) else None
    if not isinstance(conversation_id, str) or not conversation_id:
        raise HTTPException(status_code=422, detail="conversation_id is required")
    return await stop_turn(auth, conversation_id)


async def stop_turn(auth: Dict[str, Any], conversation_id: str) -> Dict[str, Any]:
    """Cancel this user's running turn in ``conversation_id``.

    The one end of a turn that is not run to its end. The turn's slot is freed
    at once. ``stopped`` is false when no turn of this user runs there (it had
    already ended, or never started), so the caller can say which it was. The
    words that were out are stored with a line that says the user stopped the
    answer, and ``message_id`` names that row; it is absent when none was
    stored (no question to put it under, or the answer was stored first).
    """
    from app.core import turn_gate
    from app.routers.agents import _enforce_conversation_access

    await _off_loop(_enforce_conversation_access, conversation_id, auth)
    key = _stop_key(auth.get("user_id"), conversation_id)
    door = turn_gate.at_door(key)  # taken first: a stopped turn leaves the door
    stopped = bool(key) and turn_gate.stop(key)
    logger.info("chat.stop conversation=%s stopped=%s", conversation_id, stopped)
    reply = {"conversation_id": conversation_id, "stopped": stopped}
    if stopped and door is not None:
        row = await _off_loop(_keep_stopped_answer, door, conversation_id, list(door.words))
        if row:
            reply["message_id"] = row["id"]
    return reply


def _stamp_before_auth(request: Request) -> None:
    """Dependency resolved before ``require_user``: when the request reached
    the endpoint, so authentication is timed as its own stage."""
    request.state.received_at = time.monotonic()


def _with_stage_timings(frames):
    """Add this turn's pre-first-token stage timings to its ``start`` and
    ``end`` events, and write them to the server log once at ``end``."""
    from app.core import turn_timing

    async def gen():
        async for raw in frames:
            if isinstance(raw, str) and raw.startswith("data: "):
                try:
                    ev = json.loads(raw[6:])
                except ValueError:
                    ev = None
                if isinstance(ev, dict) and ev.get("type") in ("start", "end"):
                    ev["timings"] = turn_timing.snapshot()
                    if ev["type"] == "end":
                        logger.info("chat.stream stage timings %s", json.dumps(ev["timings"]))
                    raw = f"data: {json.dumps(ev, default=str)}\n\n"
            yield raw
    return gen()


@router.post("/v1/chat/stream")
async def chat_stream_v1(
    request: Request,
    _received: None = Depends(_stamp_before_auth),
    auth: dict = Depends(require_user),
):
    """Streaming chat endpoint (v1 API) with flexible JSON body: ``open_turn``
    for the page."""
    from app.core import turn_timing
    received = getattr(request.state, "received_at", None)
    turn_timing.mark_arrival(at=received)
    if received is not None:
        turn_timing.record("auth", time.monotonic() - received)
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001 -- unreadable: the door refuses it, like any other non-object
        body = None
    # What kind of turn this is, for whoever builds the model's messages: a
    # turn on the page, in the zone the browser named (unknown stays unknown).
    zone = turn_facts.known_zone(body.get("time_zone")) if isinstance(body, dict) else ""
    turn_facts.set(turn_facts.Facts(channel=turn_facts.PAGE, zone=zone))
    return StreamingResponse(
        await open_turn(auth, body, headers=request.headers, received_at=received),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def open_turn(auth: Dict[str, Any], body: Any, *, headers: Mapping[str, str],
                    received_at: Optional[float] = None) -> AsyncIterator[str]:
    """The one door of a turn: check it, take its slot, and return its frames.

    The page's route calls it, and so may code that asks for a user when no
    request is there; that caller runs it in a context of its own, with ``auth``
    from ``dependencies.act_as`` and what kind of turn it is stated in
    ``turn_facts``. Every refusal is raised here, before a frame
    exists. The turn runs from here to its end whether or not its frames are
    read (``turn_gate.hold_until_done``).
    ``received_at`` is when the question reached the server (monotonic), now when
    it is not given; a clock the caller already started there is kept.
    """
    from app.agents import driver
    from app.core import turn_timing
    if received_at is None or turn_timing.arrived_at() != received_at:
        turn_timing.mark_arrival(at=received_at)
    driver.mark_request(headers)
    if "chat" not in BLOCK_REGISTRY:
        raise HTTPException(500, "Chat block not available")

    # Validate BEFORE the stream opens. Once `start` is emitted the status
    # code is committed, and a client fault can only be reported as an error
    # event inside a 200 -- which is how "{}" became "the assistant is
    # temporarily unavailable", a platform fault the platform did not have.
    if not isinstance(body, dict):
        raise HTTPException(422, "Request body must be a JSON object")

    prompt = body.get("prompt", body.get("message", ""))
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(422, "message is required and must be a non-empty string")
    if len(prompt) > CHAT_MAX_PROMPT_CHARS:
        raise HTTPException(
            413, f"message exceeds {CHAT_MAX_PROMPT_CHARS} characters"
        )
    model = body.get("model", body.get("provider", "deepseek-chat"))
    session_id = body.get("session_id", "default")
    history = body.get("history", []) or []
    project_id = body.get("project_id")
    if project_id:
        # A project on the catalogue path (its profile's answer_path) takes
        # the driver for this turn: marked before any shortcut can run.
        from app.core.offload import off_loop as _sheet_off_loop
        driver.mark_project(await _sheet_off_loop(driver.catalogue_path, project_id, auth.get("user_id")))
    # ── / agent-picker: the user can pin a specific agent for this turn. A
    # pinned agent (anything other than unset / "auto") bypasses BOTH the
    # predefined shortcut AND the smart-orchestrator auto-override — the user's
    # explicit choice wins. "auto"/unset = today's automatic routing, unchanged.
    pinned_agent_name = (body.get("agent") or "").strip()

    # ── Intent classification: route generative multi-step intents to the
    # heavy-reasoning agent; everything else stays on the fast chat path.
    # The classifier reads the RAW prompt (no history flatten, no prepends)
    # so the orchestrator's keyword matcher sees the user's actual words.
    #
    # Routing does NOT require a project — "create a 300-activity schedule"
    # needs the agent's tools (construction.generate_wbs, formula_executor_v2)
    # whether or not there's a project_id. Gating on project_id meant the
    # most common generative requests fell through to the fast single-shot
    # path, where the LLM invented manpower histograms and refused to build
    # schedules. File context still reaches the agent via the prompt itself
    # (the frontend prepends sessionFileContexts), and the agent's own RAG
    # tool gracefully no-ops when project_id is None.
    # ── Orchestrator front door ────────────────────────────────────────────
    # ONE entry point: emit `start` immediately (no pre-stream blocking, so the
    # gateway never 502s waiting), then decide INSIDE the stream. A known
    # workflow runs predefined reasoning; everything else dispatches to the
    # project-assistant agent, which itself routes generative turns to
    # heavy-reasoning (select_agent_for_message). The agent path preserves the
    # existing document-Q&A behavior exactly.
    from app.agents import get_agent
    from app.agents.runtime import select_agent_for_message
    from app.core import projects as projects_store
    from app.routers.agents import _enforce_conversation_access

    conversation_id = body.get("conversation_id")
    user_id = auth.get("user_id")

    # Authoritative conversation-access gate (raises 404) BEFORE streaming, so a
    # caller cannot stream into a victim's ws-{pid} conversation.
    if conversation_id is not None:
        (await _off_loop(_enforce_conversation_access, conversation_id, auth))
    # The turn may be started twice below; its question is stored once.
    from app.core import agent_memory, turn_facts
    agent_memory.one_question()
    # The turn's chat session: only its files (and the project's own) are
    # listed or searched while it runs, the attachment lookup below included
    # (projects.document_in_scope). Set in the request's context, which the
    # stream inherits.
    projects_store.bind_session_scope(conversation_id, user_id)
    turn_facts.of_chat(await _off_loop(agent_memory.taught_nothing, conversation_id))

    # ── S4: resolve the composer's `[attached: X]` marker(s) server-side.
    # Gated on project OWNERSHIP first — marker resolution lists the project's
    # documents, so it must never run against a project this caller doesn't
    # own (the master-corpus alias is public-read but takes no attachments).
    owned_pid = None
    if project_id and project_id != projects_store.MASTER_CORPUS_PROJECT_ID:
        try:
            if projects_store.get_project_accessible(project_id, user_id) is not None:
                owned_pid = project_id
        except Exception:  # noqa: BLE001
            owned_pid = None
    attached_docs = _resolve_attached_documents(
        owned_pid, _parse_attached_markers(prompt)
    )
    # Explicit client-sent document_ids win; marker resolution fills the gap
    # for clients (and history replays) that only carry the inline marker.
    document_ids: List[str] = list(body.get("document_ids") or [])
    # W2: the files attached in this session are pinned to its questions by
    # default, so "the attached drawing" still means them three turns later.
    # Only this caller's files of this session: another session of the same
    # project never reads them unless the user pins them there.
    for _sid in _session_document_ids(owned_pid, conversation_id, user_id):
        if _sid not in document_ids:
            document_ids.append(_sid)
    for _d in attached_docs:
        if _d.get("id") and _d["id"] not in document_ids:
            document_ids.append(_d["id"])
    from app.core.privileges import raise_if_inaccessible_document_ids
    raise_if_inaccessible_document_ids(auth, {"document_ids": document_ids})
    # A pinned id is an attachment too: the model is told which document
    # "this document" means even when no marker names it. After the access
    # check, so only ids this caller can read get here.
    attached_docs = _attach_client_documents(attached_docs, document_ids)

    async def event_stream():
        rid = get_request_id()
        yield f"data: {json.dumps({'type': 'start', 'session_id': session_id, 'request_id': rid})}\n\n"

        # 0) Pinned agent (the / picker). A user-chosen agent wins outright:
        #    skip the predefined shortcut and the auto-router entirely and run
        #    exactly the requested agent. "auto"/unset falls through to 1) & 2).
        if pinned_agent_name and pinned_agent_name.lower() != "auto":
            async for evt in _stream_from_pinned_agent(
                agent_name=pinned_agent_name, prompt=prompt, project_id=project_id,
                user_id=user_id, history=history, conversation_id=conversation_id,
                attached_documents=attached_docs, role=auth.get("role"),
            ):
                yield evt
            return

        # 1) Predefined reasoning and 2) project-assistant dispatch now run
        #    through _predispatch_concurrent_stream (6c): the two routing hops and
        #    the speculative project-assistant stream run concurrently, so the
        #    first token no longer waits for routing on the common pass-through
        #    ask. A redirect (predefined workflow / another agent) cancels the
        #    speculative stream before any client token and runs the routed path.
        async for evt in _predispatch_concurrent_stream(
            prompt=prompt, history=history, project_id=project_id, user_id=user_id,
            conversation_id=conversation_id, attached_docs=attached_docs,
            document_ids=document_ids, body=body, session_id=session_id, rid=rid,
        ):
            yield evt
        return

    # Same guard on the v1 path -- B6 was measured here. And the same hat
    # wrapper: the predefined-dispatch zero was measured here too.
    from app.core import turn_gate, turn_progress
    _turn_key = _stop_key(user_id, conversation_id)
    _leave_door = turn_gate.arrive(_turn_key, prompt)
    _door = turn_gate.at_door(_turn_key)
    try:
        with turn_timing.stage("queue"):
            _free_slot = await turn_gate.acquire()
    except BaseException:
        _leave_door()
        raise

    try:
        _identity = await _turn_identity(project_id)
        # Stop may have been pressed while the turn waited for its slot or
        # just now; from ``hold_until_done`` on, it cancels the turn.
        _refuse_if_stopped(_door)
    except BaseException:
        # Nothing owns the turn yet: end it here, or its slot and its record
        # at the door would outlive it.
        _free_slot()
        _leave_door()
        raise
    return turn_gate.hold_until_done(close_on_escape(turn_progress.opened(_with_stage_timings(redact_frames(
        guarantee_terminal(
            with_hat_signals(with_answer_exit(event_stream(), prompt), prompt),
            request_id=get_request_id(),
        ), _identity))), request_id=get_request_id()), _free_slot,
        key=_turn_key, leave=_leave_door)

def _message_has_synthetic_look_ahead_programme(user_message: Optional[str]) -> bool:
    """True when the ask already carries an embedded activity list / durations.

    Live exit: FIXTURE projects with multiple uploaded .xer copies caused
    look_ahead to return ask-which instead of using the synthetic programme
    in the operator message. Prefer the message programme in that case.
    """
    low = (user_message or "").lower()
    if not low:
        return False
    if "synthetic" in low and ("activit" in low or "programme" in low or "program" in low):
        return True
    if "do not" in low and ("upload" in low or "xer" in low or "primavera" in low):
        return True
    # duration-bearing activity list markers
    if "look_ahead" in low or "look-ahead" in low or "lookahead" in low:
        if any(tok in low for tok in (" wd)", " (wd)", "days)", "d)", "duration")) and (
            "a1 " in low or "activit" in low or "mobilisation" in low or "mobilization" in low
        ):
            return True
    return False


