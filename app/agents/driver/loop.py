"""A driver turn: the model calls tools until it answers, within the
configured number of steps. Events have the shapes the chat stream already
uses (status, tool_call, tool_result, token, end)."""
from __future__ import annotations

import copy
import json
import logging
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from app.agents import answer_contract, driver
from app.agents.core import computed_answer
from app.agents.core.computed_answer import has_words, turn_complete
from app.agents.core import tool_registry
from app.agents.core.tool_registry import is_notes
from app.agents.driver import (
    catalogue, context, llm, render, routes, sheet, sources, step_lines, tools, trace_record, trace_store,
)
from app.core import earlier_chats, turn_facts, turn_gate, turn_progress
from app.core.llm_memory import nested_deeper_than
from app.core.offload import off_loop

_LOG = logging.getLogger(__name__)

_HEADING = re.compile(r"^\s*#{1,6}\s+\S")

#: How much of one tool result the model is given.
_TOOL_RESULT_CHARS = 20000


def _shown_to_model(text: str) -> str:
    """A tool result as the model gets it: whole when it fits; otherwise a
    valid envelope that keeps every figure, unit and selection whole, with
    how many rows each row list holds, and a preview of the rest -- never a
    raw slice that no longer parses."""
    if len(text) <= _TOOL_RESULT_CHARS:
        return text
    from app.agents.runtime import _compacted_tool_payload

    note = f"Tool result exceeded {_TOOL_RESULT_CHARS} characters and was cut."
    # The preview is re-escaped inside the envelope and the envelope adds its
    # own fields, so keeping _TOOL_RESULT_CHARS of preview overshoots the cap.
    # The PREVIEW gives way first, measured on the real envelope; the outline
    # (figure, unit, selection, row counts) keeps a fixed budget. max_chars
    # makes the fit a guarantee: an outline over the cap by itself (a
    # statement is never cut) is replaced by a minimal one.
    return _compacted_tool_payload(text, _TOOL_RESULT_CHARS, note=note,
                                   outline_budget=_TOOL_RESULT_CHARS // 4, max_chars=_TOOL_RESULT_CHARS)

_STOP = ("I could not finish this answer within the steps a turn may take. "
         "Please narrow the question or split it into parts.")

#: When the steps run out: one last reply, with no tools, from what the tools
#: already returned -- instead of discarding the work and showing _STOP.
_FINISH = ("No more tool calls are available for this question. Answer the user now from the results "
           "above. Where something could not be worked out, say plainly what is missing and what the "
           "user would need to provide.")

#: The closing reply was a tool call typed out as text (seen live, 24 Dec: the
#: markup was shown as the answer). It is said to the model once.
_FINISH_IN_WORDS = ("Your last reply was a tool call written as text. It was not run, and the user has not "
                    "seen it. No tool can be called any more. Write the answer itself now, in words, from "
                    "the results above, and say plainly what is missing.")


async def _in_time(reply: AsyncIterator[tuple], ends_at: float) -> AsyncIterator[tuple]:
    """The model's reply as it is streamed; past ``ends_at`` it is read no
    further and ends as one cut short, so what was written is kept."""
    written: List[str] = []
    async for kind, value in reply:
        yield kind, value
        if kind == "done":
            return
        written.append(value)
        if time.monotonic() > ends_at:
            if hasattr(reply, "aclose"):  # the connection is closed now, not when it is collected
                await reply.aclose()
            yield "done", {"status": "success", "message": {"content": "".join(written)},
                           "finish_reason": computed_answer.OUT_OF_TIME}
            return


def exit_check(answer: str, msgs: List[Dict[str, Any]], shared: bool = False,
               platform: bool = False, marks: bool = True) -> tuple:
    """The one check before a driver answer leaves: an attribution no
    evidence record backs is removed (citation_provenance.gate), and every
    figure is marked with the step result it traces to, or that none holds
    it (figure_provenance). The mark is for display: no figure is removed,
    changed or held back on it. The evidence is this turn's own messages:
    the user's words and the tool runs. Returns (answer, provenance trail,
    report): the report names the figures with no source and counts the
    passages read, for the end event. ``marks`` False (one piece of a streamed
    answer): what changes no word of it -- the marks and the counts -- is left
    to the end of the turn (``_account``), so no line waits for it; the report
    carries the text they are read from (``marked``)."""
    from app.agents import citation_provenance as cp

    # The text's length after each stage, for the turn's trace: a stage
    # that cuts an answer to a stub is named by the numbers (lengths only).
    stages: List[tuple] = [("model", len(answer.strip()))]
    # No registry identifier leaves: each becomes the name a user reads.
    answer, identifiers = render.readable(answer)
    stages.append(("readable", len(answer.strip())))
    if shared:
        # The model's words also pass the platform's shared exit
        # (answer_exit) here, so the stream shows what the final answer
        # shows: no chunk numbers, ids or markers that point at nothing.
        from app.agents import answer_exit

        answer = answer_exit.check_text(answer)
        stages.append(("answer_exit", len(answer.strip())))
    out = cp.gate(answer, None, msgs, tool_passages=True, annotate=False)
    stages.append((computed_answer.CITATION_STAGE, len(out.strip())))
    # The platform's own words (a calculator's question, a workflow's request,
    # a rendered result) come from the tool's own result: they carry no marks.
    trail: List[Dict[str, Any]] = []
    marked = "" if platform else out
    if marks and not platform:
        _, trail = cp.figure_provenance(out, None, msgs, enforce=True, tool_passages=True)
    out = _tidy(out)
    stages.append(("tidy", len(out.strip())))
    if shared:
        # A library file the turn read is named by its title, never by its
        # stored file name -- after the gate, which matches citations
        # against the stored names the evidence carries.
        for stored, title in sorted(sources.library_names(msgs).items(), key=lambda kv: -len(kv[0])):
            out = out.replace(stored, title)
    report = {
        "identifiers_replaced": identifiers,
        "stages": stages,
        "marked": marked,
    }
    if marks:
        report.update(_counts(out, trail, msgs))
    return out, trail, report


def _with_pages(msgs: List[Dict[str, Any]], pages: List[tuple]) -> List[Dict[str, Any]]:
    """``msgs`` as sent to the model: with each page a tool showed put in after
    the tool replies of its round. With no page shown it is ``msgs`` itself."""
    if not pages:
        return msgs
    out: List[Dict[str, Any]] = []
    last = 0
    for at, shown in pages:
        out += msgs[last:at] + shown
        last = at
    return out + msgs[last:]


def _counts(shown: str, trail: List[Dict[str, Any]], msgs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What the end event and the log count of the words shown. Nothing is
    removed on it."""
    from app.agents import citation_provenance as cp, unheld_numbers

    counts: Dict[str, Any] = {
        "figures_unsourced": [e["figure"] for e in trail if not e.get("source")],
        "passages_read": sum(1 for r in cp.build_evidence(None, msgs, tool_passages=True).records
                             if r.kind == "retrieval"),
    }
    # Record only: the bare numbers of what is shown that no evidence holds
    # (unheld_numbers).
    try:
        counts["bare_numbers_unheld"] = unheld_numbers.unheld(shown, msgs)
    except Exception:  # noqa: BLE001 -- a record must never break an answer
        counts["bare_numbers_unheld"] = None  # not checked, never "none found"
    return counts


def _states_a_figure(marks: Any) -> bool:
    """True when a mark names a document or a step of this turn."""
    return any(e.get("traces_to") or e.get("doc_name") for e in marks)


def _account(marked: List[str], shown: str, msgs: List[Dict[str, Any]],
             work: Optional[Dict[str, Any]] = None) -> tuple:
    """Once, after the last word: the marks of the model's pieces and the
    counts of what was shown, from one reading of the turn's evidence and of
    the working sheet the turn ended with (``work``)."""
    from app.agents import citation_provenance as cp

    trail = cp.figure_marks(marked, msgs, work)
    return trail, _counts(shown, trail, msgs)


def _without_missing_pages(value: Any) -> Any:
    """A tool result as the model reads it, minus pages that are not pages
    (-1 / 0 / None mean "no page"): left in, they came back as "(source: -1)"."""
    if isinstance(value, dict):
        return {k: _without_missing_pages(v) for k, v in value.items()
                if not (k in ("page", "page_number") and (v is None or (isinstance(v, (int, float))
                                                                      and not isinstance(v, bool) and v <= 0)))}
    if isinstance(value, list):
        return [_without_missing_pages(v) for v in value]
    return value


#: Brackets left empty, or holding only separators, once the exit check has
#: removed an unbacked attribution from them.
_EMPTY_BRACKETS = re.compile(r"\s*[(\[]\s*[,;:\-–—]*\s*[)\]]")


def _tidy(text: str) -> str:
    return _EMPTY_BRACKETS.sub("", text)


def _asks_for_input(result: Dict[str, Any]) -> bool:
    """True when a tool's result is a request for an input (a calculator's
    question, a workflow naming what it needs), not a failure."""
    if not isinstance(result, dict):
        return False
    env = result.get("result") if isinstance(result.get("result"), dict) else {}
    return bool(result.get("needs_input") or result.get("missing") or env.get("needs_input")
                or str(env.get("question") or "").strip())


def _calc_verdict(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A calculator run as the trace records it: its status, whether it asked,
    and which inputs it was missing or used a default for (names only)."""
    env = result.get("result") if isinstance(result, dict) else None
    if not isinstance(env, dict):
        return None
    inner = env.get("result") if isinstance(env.get("result"), dict) else {}
    return {"status": env.get("status"), "asked": bool(env.get("needs_input") or env.get("question")),
            "missing": list(env.get("missing") or [])[:8],
            "defaults": sorted(str(k) for k in (inner.get("defaults_used") or env.get("defaults_used") or {}))[:8]}


def _bounded(params: Any, depth: int = 1) -> Dict[str, Any]:
    """Arguments as the trace records them: numbers as passed; a text value
    only as "text" (the trace carries no user words); never the ask itself;
    at most ten per level; a nested mapping only ``depth`` levels down."""
    out: Dict[str, Any] = {}
    for key, value in (params.items() if isinstance(params, dict) else ()):
        if key in ("text", "message", "user_message") or len(out) >= 10:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[str(key)] = value
        elif isinstance(value, str):
            out[str(key)] = "text"
        elif isinstance(value, dict) and depth > 1:
            out[str(key)] = _bounded(value, depth - 1)
    return out


def _given_inputs(args: Dict[str, Any]) -> Dict[str, Any]:
    """The inputs the model passed a calculator, bounded as ``_bounded``."""
    return _bounded(args.get("params"))


def _unmatched_input_facts(args: Dict[str, Any], check) -> List[str]:
    """One fact line per numeric calculator input the turn's record does not
    carry: the number is in no user message, retrieved passage or earlier
    tool result this turn. The lines only report what the record holds;
    nothing is refused, rewritten or decided."""
    params = args.get("params") if isinstance(args.get("params"), dict) else {}
    from app.lib import formula_registry
    spec = render._spec(str(args.get("calculation") or ""))
    declared = formula_registry.parameters(spec) if spec else {}
    facts: List[str] = []
    for key, value in params.items():
        number: Optional[float] = None
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            number = float(value)
        elif isinstance(value, str):
            try:
                number = float(value.strip())
            except ValueError:
                continue
        if number is None or check(number):
            continue
        label = getattr(declared.get(key), "label", "") or str(key).replace("_", " ")
        facts.append(f"The input {label} = {value} is in no user message, retrieved passage "
                     "or earlier tool result this turn.")
    return facts[:10]


def _add_offers(exports: List[Dict[str, Any]], offers: Any) -> None:
    """Add a workflow's export offers to the turn's, each once: an offer equal
    to one already listed (the same descriptor, compared whole) is the same
    deliverable and is not offered twice."""
    for offer in offers or []:
        if offer not in exports:
            exports.append(offer)


def _offered_workflows(offered: List[Dict[str, Any]]) -> int:
    """How many workflows the run_workflow tool offered this step (0: none)."""
    for t in offered:
        fn = t.get("function") or {}
        if fn.get("name") == routes.RUN_WORKFLOW:
            return len(((fn.get("parameters") or {}).get("properties") or {}).get("workflow", {}).get("enum") or [])
    return 0


async def _inputs_stated_in_ask(agent: Any, user_message: str, history: Any,
                                refusal: Dict[str, Any]) -> Dict[str, Any]:
    """The refused workflow's inputs that the user's own words state, as
    params -- read by one tool-free model call, never invented: a key the
    words do not give is left out. Empty when nothing is stated."""
    inputs = refusal.get("inputs") or {}
    if not inputs:
        return {}
    said = [str(user_message or "")]
    for turn in history or []:
        if isinstance(turn, dict) and turn.get("role") == "user" and turn.get("content"):
            said.append(str(turn["content"]))
    listing = "\n".join(f"- {key}: {label}" for key, label in inputs.items())
    prompt = ("A platform workflow could not run: " + str(refusal.get("missing") or "").strip()
              + "\nIts inputs (key: what it is):\n" + listing
              + "\nFrom the user's own words below, give the inputs they state, as one JSON "
              "object keyed exactly as listed. A list input is a JSON list of the items the user "
              "names. Leave out every input the words do not state; never guess, never use outside "
              "knowledge. Reply with the JSON object only ({} when nothing is stated).")
    messages = [{"role": "system", "content": prompt},
                {"role": "user", "content": "\n\n".join(reversed(said))}]
    try:
        import copy

        reader = copy.copy(agent)
        reader.temperature = llm.DECISION_TEMPERATURE  # reading, not writing: unsampled
        reply = await llm.call(reader, messages, [], model=driver.model())
        text = str(((reply or {}).get("message") or {}).get("content") or "").strip()
        start, end = text.find("{"), text.rfind("}")
        found = json.loads(text[start:end + 1]) if start != -1 and end > start else {}
    except Exception:  # noqa: BLE001 -- reading the ask is help; the turn asks instead
        _LOG.warning("driver: inputs from the ask could not be read", exc_info=True)
        return {}
    if not isinstance(found, dict):
        return {}
    return {k: v for k, v in found.items() if k in inputs and v not in (None, "", [], {})}


def _named_calculator_note(user_message: str) -> str:
    """When the ask names one platform calculator by its declared name, say
    so before the model chooses: a figure that calculator computes comes
    from running it, never from the model's own knowledge. The model still
    chooses; this only tells it what the ask named."""
    try:
        from app.lib import formula_registry
        from app.lib.construction_formulas import calculator_name_from_text

        name = calculator_name_from_text(user_message or "")
        spec = formula_registry.get(name) if name else None
    except Exception:  # noqa: BLE001 -- a note is help, never a failure
        _LOG.debug("named-calculator lookup failed", exc_info=True)
        return ""
    if spec is None:
        return ""
    where = "" if spec.owner == "base" else f" It is in the {spec.owner} hat."
    return (f"This ask names the platform calculator {spec.display_name} (construction_calc, "
            f"calculation \"{spec.name}\").{where} A figure, level or result it computes comes from "
            "running it with the user's inputs, not from your own knowledge; if it cannot run, "
            "say what it needs.")


#: What the model is told with its sheet each round. The same words for
#: every turn and project: how the sheet works, never what to answer.
_SHEET_RULES = (
    "Working sheet for this turn (JSON, below). Write the givens (each figure with its unit and "
    "where it came from), a plan of formula steps whose inputs name givens or earlier steps, and "
    "any input still missing, with sheet_update. Run each step with run_step: code runs the formula "
    "and writes the result here. Run a platform formula with run_step. Arithmetic and unit changes no "
    "formula covers go in one run_code run; write the result on the sheet as a given with source "
    "own_working. Ask the user for a missing input "
    "only when no document or tool gives it. A figure given for one thing is a given for that thing "
    "only: when the question needs a rate, a quantity or a price that nobody gave for the very thing "
    "asked about, write it under missing and ask for it; never borrow a figure that was given for "
    "something else. Write what you found onto the sheet as you go.")


#: What an earlier sheet write or step holds for the exit check once a later
#: one holds the sheet: a sheet tool's reply, with nothing of its own to read.
_ON_THE_SHEET = json.dumps({"ok": True, "sheet": {}})


def _sheet_note(work: Dict[str, Any]) -> str:
    """The rules, then the sheet as it stands."""
    return _SHEET_RULES + "\n" + sheet.render(work)


def _build_sha() -> str:
    from app.routers.health import _deployed_build_sha

    return _deployed_build_sha() or ""


#: Arguments nested deeper than this are not run: past it the JSON writer can
#: run out of stack on them inside a turn (the trace, the tool's own result).
_ARGS_MAX_DEPTH = 200
_ARGS_TOO_DEEP = ("The arguments of this call are nested too deeply to read. "
                  "Send them again with less nesting.")


#: What a call is answered with when its arguments stop part way or are no
#: JSON at all: the model writes them again, whole.
_ARGS_CUT_OFF = ("The arguments of this call to {} could not be read: they are not complete JSON. "
                 "The tool was not run. Call it again once with the whole arguments; if they are "
                 "long, send less in one call.")


def _args(tool_call: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """``(arguments, None)``, or ``({}, why)`` for arguments that are not
    whole JSON, or are nested too deeply to be read or written out again:
    that call is answered with ``why`` and its tool is not run."""
    raw = (tool_call.get("function") or {}).get("arguments") or "{}"
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except RecursionError:
        return {}, _ARGS_TOO_DEEP
    except ValueError:
        name = str((tool_call.get("function") or {}).get("name") or "")
        _LOG.warning("driver: tool %r arguments are not JSON; it was not run", name)
        return {}, _ARGS_CUT_OFF.format(name.replace("_", " ") or "a tool")
    if nested_deeper_than(parsed, _ARGS_MAX_DEPTH):
        return {}, _ARGS_TOO_DEEP
    return (parsed if isinstance(parsed, dict) else {}), None



def _sent_on(call: Dict[str, Any], unreadable: Optional[str]) -> Dict[str, Any]:
    """``call`` as every later round carries it: arguments that could not be
    read are never sent again as they came."""
    if unreadable is None:
        return call
    return {**call, "function": {**(call.get("function") or {}), "arguments": "{}"}}


def _given_check(messages: List[Dict[str, Any]]):
    """Was this quantity given at all, and by whom (citation_provenance.given_check)."""
    from app.agents import citation_provenance as cp

    return cp.given_check(messages)


def _with_givens_marked(work: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The sheet with the source of each given checked against the turn so far."""
    from app.agents import citation_provenance as cp

    return sheet.mark_given(work, cp.given_check(messages), cp.origin_check(messages))


async def stream(agent: Any, user_message: str, history: Optional[list] = None,
                 project_id: Optional[str] = None, conversation_id: Optional[str] = None,
                 user_id: Optional[str] = None, api_key: Optional[str] = None,
                 sheet_mode: bool = False, attached_documents: Optional[list] = None,
                 _depth: int = 0, _call_stack: Optional[List[str]] = None, **_ignored: Any) -> AsyncIterator[Dict[str, Any]]:
    """One driver turn. ``sheet_mode`` (the project's ``answer_path`` is
    ``catalogue``): the turn carries a working sheet, handed back to the model
    every round; the tools stay offered every round and no code ends the turn
    with a tool's question -- a needs-input result goes back to the model as
    the tool result; one trace record is written per turn. The turn ends when
    the model answers; the safety ceiling (``driver.safety_max_rounds`` /
    ``safety_max_seconds``) ends only one that never would."""
    t0 = time.monotonic()
    turn_id = uuid.uuid4().hex
    # What a Stop reads of this turn; None for a turn no one can stop.
    door = turn_gate.at_door(turn_gate.turn_key(user_id, conversation_id))
    # 6b: anchor llm_first_token to the generation-turn start (the model-call
    # wait), not to turn_timing's `last` stage marker, which intervening
    # retrieval / pre-dispatch / hat stages reset to ~the first token (the live
    # ~1 ms artifact). Shares the turn's contextvar dict with the request.
    from app.core import turn_timing as _turn_timing
    _turn_timing.mark_llm_dispatch(t0)
    disciplines = [h["discipline"] for h in context.hats()]
    hat: Optional[str] = None
    # The profile lookup reads the database: in a thread, never on the event
    # loop (live: 0.4-1.1 s stalls at 5 driver users).
    msgs: List[Dict[str, Any]] = await off_loop(context.messages, user_message, history,
                                                 project_id, user_id, hat, conversation_id)
    note = await off_loop(_named_calculator_note, user_message)
    if note:
        msgs.insert(len(msgs) - 1, {"role": "system", "content": note})
    attached = context.attached_note(attached_documents)
    if attached:
        msgs.insert(len(msgs) - 1, {"role": "system", "content": attached})
    attached_ids = [str(d.get("id") or "").strip() for d in attached_documents or []
                    if isinstance(d, dict) and str(d.get("id") or "").strip()]
    work: Optional[Dict[str, Any]] = None  # the working sheet (sheet_mode only)
    sheet_msg: Dict[str, Any] = {"role": "system", "content": ""}
    question_set = trace_record.UNSET
    from app.core import agent_memory

    if conversation_id and not sheet_mode:
        # A turn off the sheet is stored as the default path stores it: the
        # session list and a reopened session read these rows, and the UI
        # sends every signed-in turn here.
        await off_loop(agent_memory.get_or_create_conversation, conversation_id,
                       getattr(agent, "name", "") or "driver", project_id, owner_id=user_id)
        await off_loop(turn_gate.store_question, door, agent_memory.append_message,
                       conversation_id, "user", user_message)
    if sheet_mode:
        # Carried only for this user, project and stored conversation, through
        # the conversation's own access check.
        previous = await off_loop(trace_store.carried_sheet, conversation_id, user_id, project_id)
        if conversation_id:
            # Stored as the default path stores it at a turn's start (after the
            # door's access check), so the next turn's carry finds the row.
            # Read above first: a row this turn creates carries nothing now.
            await off_loop(agent_memory.get_or_create_conversation, conversation_id,
                           getattr(agent, "name", "") or "driver", project_id, owner_id=user_id)
            # The question is stored up front, as the default path does, so
            # it is kept even when the turn fails part way.
            await off_loop(turn_gate.store_question, door, agent_memory.append_message,
                           conversation_id, "user", user_message)
        work = sheet.new_sheet(f"{conversation_id or ''}@{int(time.time() * 1000)}", user_message, previous)
        sheet_msg["content"] = _sheet_note(work)
        msgs.insert(len(msgs) - 1, sheet_msg)
        # The request's own question set (a per-turn sheet request) wins;
        # else the project's profile names one.
        chosen_set = (driver.requested_question_set()
                      or await off_loop(driver.project_setting, project_id, user_id, "question_set"))
        if chosen_set in trace_record.QUESTION_SETS:
            question_set = chosen_set
    used: List[str] = []
    ran: List[tuple] = []  # (tool, arguments) of every tool run, for the credit lines
    computed: List[tuple] = []  # (envelope, inputs) of every calculation that succeeded
    model_answered = False
    failed: List[tuple] = []  # (tool, its own error) of every run that failed
    succeeded = False  # any tool run this turn came back ok
    # Calculations whose LAST result asked for an input (name -> its own
    # question). Read only at the end of the turn, by structure.
    asking: Dict[str, str] = {}
    evidence: List[Dict[str, Any]] = []  # tool results, whole, for the exit check
    #: The one tool result that holds the working sheet for the exit check: the
    #: newest write or step. A turn has one sheet, never a copy for every step.
    sheet_held: Dict[str, Any] = {}
    exports: List[Dict[str, Any]] = []
    to_confirm: List[str] = []  # the cards this turn put up for the user's press (app.core.confirm)
    from app.agents import answer_exit

    answer_exit.note_every_call()  # each one below, run or refused
    yield {"type": "start", "mode": "driver", "agent": agent.name}
    yield turn_progress.event("writing")
    answer_done = False
    check: Dict[str, Any] = {"figures_unsourced": [], "passages_read": 0}
    # The platform's own line stood in for an answer that is not there: the
    # step-ceiling stop, or the incomplete line after a withheld reply.
    stood_in = False
    withheld_out = False  # that line was the incomplete line (a reply withheld or wordless)
    cut_off = False  # the provider said the reply did not finish: the cut-short line was added

    from app.agents import citation_provenance as cp

    # What this turn's own pieces lose: a delegated turn starts with a copy of
    # the count of the turn that asked for it, and must not tell it as its own.
    cp._REMOVED_IN_PIECE.set((False, 0))

    #: The pages shown to the model this turn: (where in ``msgs``, the image messages).
    pages_shown: List[tuple] = []

    def _trail() -> List[Dict[str, Any]]:
        whole = iter(evidence)  # same order as the tool messages in msgs
        return [next(whole) if m.get("role") == "tool" else m for m in msgs]

    sent: List[str] = []
    if door is not None:
        door.words = sent  # the list itself: a Stop keeps the words as they stand
    # The opening of the model's current reply, held until it is known to be
    # the answer: SHORT_REPLY_CHARS written, or the reply ended
    # (computed_answer.not_the_answer).
    # Withheld only on that positive evidence -- never on its words, length
    # or punctuation alone (GRADER 1250Z: "Yes", "Grade B" are answers).
    opening: List[str] = []
    written = [0]  # characters of the current reply the model wrote
    streamed = [0]  # characters of the current reply the provider has sent so far
    withheld: Dict[str, Any] = {}  # why, and how many characters (never the text)
    #: Per stage, the characters that went in and came out over the turn.
    stage_chars: Dict[str, int] = {}
    #: The model's pieces as the marks read them, marked once after the last
    #: word. Those of ``opening`` join them when it is shown and are dropped
    #: with it when it is withheld: a figure never shown is never recorded.
    to_mark: List[str] = []
    opening_marks: List[str] = []
    # What the shown pieces stated when they were shown: how many were read,
    # and whether one held a figure the turn had been given by then. A result
    # that arrives later never turns an opening line into the answer.
    shown_read, shown_states = 0, False

    def _drop_opening() -> None:
        """The held opening is not shown: its text and what would be marked
        of it go together."""
        opening.clear()
        opening_marks.clear()

    def _flush() -> Optional[Dict[str, Any]]:
        text = "".join(opening)
        opening.clear()
        to_mark.extend(opening_marks)
        opening_marks.clear()
        if text:  # what is shown is what the turn records as said
            sent.append(text)
        return {"type": "token", "content": text} if text.strip() else None

    def _settle(finish: str) -> Optional[Dict[str, Any]]:
        """The model's reply ended: its held opening is shown, or withheld
        when it is positive evidence of not being the answer."""
        why = computed_answer.not_the_answer(written[0], finish) if opening else ""
        if why:
            withheld.update(reason=why, finish=finish, written=written[0])
            _drop_opening()
            return None
        return _flush()

    def _release(piece: str, model_text: bool = True) -> Optional[Dict[str, Any]]:
        """Exit-check one finished piece of the answer and hand it out.
        ``model_text`` False: the platform's own words (a calculator's
        question, a computed result), whose figures carry no marks."""
        if not piece.strip():  # layout only (a blank line): nothing to check
            if opening:  # it belongs after the held opening, not before it
                opening.append(piece)
                return None
            sent.append(piece)
            return {"type": "token", "content": piece}
        checked, _none, report = exit_check(piece, _trail(), shared=model_text, platform=not model_text,
                                            marks=False)
        # The checks tidy whitespace; the piece's own ending (a line break
        # between list items or paragraphs) belongs to the answer's layout.
        ending = piece[len(piece.rstrip()):]
        if checked.strip():
            checked = checked.rstrip() + ending
        for name, length in report.get("stages") or ():
            stage_chars[name] = stage_chars.get(name, 0) + length
        check["identifiers_replaced"] = check.get("identifiers_replaced", 0) + report["identifiers_replaced"]
        if model_text and (opening or not has_words("".join(sent))):
            written[0] += len(piece.strip())
            opening.append(checked)
            opening_marks.append(report["marked"])
            # The reply is at least as long as what has streamed: a sentence
            # held back for the next one is not held for its length as well.
            if max(written[0], streamed[0]) < computed_answer.SHORT_REPLY_CHARS:
                return None
            return _flush()
        to_mark.append(report["marked"])
        sent.append(checked)
        return {"type": "token", "content": checked} if checked.strip() else None

    # One trace line per turn: what the model was offered and chose, and how
    # each step ended. Tool and workflow names only -- never the user's words.
    trace: List[Dict[str, Any]] = []
    # Per call, in trace order: args, the result as the model was handed it,
    # ms. For the trace record only, never the DRIVER_TURN log line.
    kept: List[Dict[str, Any]] = []
    # The full turn kept beside the masked trace (trace_record.full_turn): the
    # tools offered this turn (each once, first seen), and the model's tool
    # calls with their real arguments, in call order. Record only.
    offered_specs: Dict[str, Dict[str, Any]] = {}
    turn_calls: List[Dict[str, Any]] = []
    # Workflows that refused for a missing input and have not run since.
    # Record only: the refusal went back to the model as the tool result and
    # the model places it; what the model writes is what is shown.
    refused: Dict[str, Dict[str, Any]] = {}
    filled_from_ask: set = set()  # workflows whose inputs were read from the ask once
    # What the model wrote beside its last tool calls and is not on the
    # screen. Shown if the provider then refuses the next round.
    beside_calls: List[str] = []
    step = 0
    ceiling = False  # the safety ceiling ended the turn, not the model
    rounds = driver.safety_max_rounds()
    ends_at = t0 + driver.writing_seconds()
    for step in range(rounds):
        if time.monotonic() - t0 > driver.safety_max_seconds():
            break
        offered = tools.offered(agent, project_id, hat, disciplines)
        if work is not None:
            # The sheet as it stands, handed back every round; its tools are
            # offered every round -- never withdrawn while a step is open.
            sheet_msg["content"] = _sheet_note(work)
            offered = offered + tools.sheet_schemas()
        for spec in offered:
            nm = (spec.get("function") or {}).get("name")
            if nm and nm not in offered_specs:
                offered_specs[nm] = spec
        trace.append({"step": step + 1, "hat": hat, "offered": len(offered),
                      "workflows": _offered_workflows(offered), "calls": []})
        # Streamed: each finished sentence is checked and sent while the model
        # is still writing. One sentence is held back, so a short preamble
        # ("Let me look that up.") is dropped when the reply turns out to be
        # tool calls.
        buffer, held, result, scan = "", None, None, []
        _drop_opening()
        written[0] = streamed[0] = 0
        async for kind, value in _in_time(llm.stream(agent, _with_pages(msgs, pages_shown), offered, model=driver.model()), ends_at):
            if kind == "done":
                result = value
                break
            buffer += value
            streamed[0] += len(value)
            while True:
                # Cut where the answer contract ends a sentence, or at a line
                # break (answer_contract.stream_cut): an open bracket or quote holds it.
                cut = answer_contract.stream_cut(buffer, scan)
                if cut is None:
                    break
                sentence, buffer = buffer[:cut], buffer[cut:]
                if held is not None:
                    event = await off_loop(_release, held)
                    if event:
                        yield event
                held = sentence
        if result is None or result["status"] != "success":
            # Refused after the answer was already written: the user keeps the
            # answer. It was written when
            # what stood beside the last calls (on the screen or held) states a
            # figure this turn's tools or documents returned.
            from app.agents import citation_provenance as cp

            _words, beside, _report = await off_loop(exit_check, "".join(beside_calls), _trail(), shared=True)
            before = await off_loop(cp.figure_marks, to_mark[shown_read:], _trail())
            stated = shown_states or _states_a_figure((*before, *beside))
            if streamed[0] or not stated:
                yield {"type": "error", "message": (result or {}).get("error") or "The language model did not answer."}
                return
            _LOG.warning("driver: refused after the answer was written; the answer stands: %s",
                         (result or {}).get("error"))
            for piece in beside_calls:
                event = await off_loop(_release, piece)
                if event:
                    yield event
            event = _settle(computed_answer.NORMAL_FINISH)
            if event:
                yield event
            answer_done = model_answered = True
            break
        message = result["message"]
        calls = message.get("tool_calls") or []
        finish = str(result.get("finish_reason") or computed_answer.NORMAL_FINISH)
        # The completion as the provider returned it: its length and why it
        # ended (a length and a reason only, never the text).
        trace[-1].update(finish=finish, reply_chars=len(message.get("content") or ""))
        if calls:
            beside_calls = [p for p in (*opening, held, buffer) if p]
            _drop_opening()  # a preamble beside tool calls: not shown
            if len(to_mark) > shown_read:
                from app.agents import citation_provenance as cp

                shown_states = shown_states or _states_a_figure(
                    await off_loop(cp.figure_marks, to_mark[shown_read:], _trail()))
                shown_read = len(to_mark)
        if not calls:
            # A reply with no words (empty, or markdown alone) is not shown;
            # the turn is then answered from its tool results below.
            for piece in ([held, buffer] if has_words((held or "") + buffer) else []):
                if piece:
                    event = await off_loop(_release, piece)
                    if event:
                        yield event
            event = _settle(finish)
            if event:
                yield event
            if computed_answer.cut_short(finish) and not withheld.get("reason"):
                # The provider's own reason says the reply did not finish (a
                # length limit, a filter). What streamed stays; one plain line
                # says it was cut short, and the end event is not complete --
                # a cut-off reply never leaves as the final answer. A short
                # one was withheld above and the incomplete line stands in.
                lab = computed_answer.labels_for(computed_answer.question_language(user_message))
                event = await off_loop(_release, lab["cut_short"] + "\n", model_text=False)
                if event:
                    yield event
                cut_off = True
            answer_done = model_answered = True
            break
        read = [_args(call) for call in calls]
        msgs.append({"role": "assistant", "content": message.get("content") or "",
                     "tool_calls": [_sent_on(call, unreadable) for call, (_a, unreadable) in zip(calls, read)],
                     "reasoning_content": message.get("reasoning_content") or ""})
        wrote_sheet = False
        round_pages: List[Dict[str, Any]] = []  # pages this round's tools show the model
        for nth, (call, (args, unreadable)) in enumerate(zip(calls, read), 1):
            name = (call.get("function") or {}).get("name") or ""
            started, sent_args = time.monotonic(), _bounded(args, 2)
            # The model's own call, with its real arguments, for the full turn
            # (trace_record.full_turn) -- the masked form keeps sent_args.
            turn_calls.append({"tool": name, "args": copy.deepcopy(args)})
            input_facts: List[str] = []
            # The row this call is on the page, told again with its result.
            row = {"call": f"{step + 1}.{nth}", "round": step + 1}
            setting_out = "" if unreadable else await off_loop(step_lines.what, name, args, work)
            yield turn_progress.tool_call({"type": "tool_call", "tool": name, "name": name,
                                            "args_preview": json.dumps(args)[:200],
                                            **row, "what": setting_out})
            not_offered = tool_registry.driver_refusal(name)
            unsupported = (tools.unsupported_calculation(args.get("calculation"))
                           if name == "construction_calc" else None)
            if name == "construction_calc" and isinstance(args.get("calculation"), str) \
                    and args["calculation"].strip():
                # Plan-time formula gate telemetry (planner slot): one event
                # per evaluated name, allow or refuse. Sinks never raise.
                from app.core import jsonl_events
                jsonl_events.emit_gate_event(
                    gate_id="plan_time_formula", role="planner",
                    decision="refuse" if unsupported else "allow",
                    reason_code=tools.refusal_code(unsupported),
                    model_version=driver.model() or None, turn_id=turn_id)
                if tools.refusal_code(unsupported) == tools.UNKNOWN_FORMULA:
                    jsonl_events.record_unsupported_formula(
                        question=user_message, project_id=project_id, user_id=user_id,
                        missing_id=args["calculation"].strip(),
                        model_version=driver.model() or None)
            if unreadable:
                result_of_call: Dict[str, Any] = {"ok": False, "error": unreadable}
            elif unsupported:
                # The registry holds no formula by this name, so nothing runs;
                # the model is told what it can call instead. The reason is
                # nested under "result", as in the calculator's own error
                # envelope, for every reader of a failed run.
                result_of_call = unsupported
            elif name == tools.SELECT_HAT:
                chosen = str(args.get("hat") or "")
                if chosen in disciplines:
                    hat = chosen
                    msgs[0] = await off_loop(context.system_message, project_id, user_id, hat)
                    result_of_call = {"ok": True, "hat": hat}
                else:
                    result_of_call = {"ok": False,
                                      "error": f"No hat named {chosen!r}; choose one of {sorted(disciplines)}."}
            elif work is not None and name == tools.SHEET_UPDATE:
                work, problems = sheet.apply_update(work, args)
                # A given is checked when it is written: against the user's
                # messages, the passages and the calculator results so far.
                work = await off_loop(_with_givens_marked, work, _trail())
                wrote_sheet = wrote_sheet or not problems
                result_of_call = {"ok": not problems, "problems": problems}
                if problems:
                    result_of_call["error"] = "; ".join(problems)
            elif work is not None and name == tools.RUN_STEP:
                used.append(name)
                step_id = str(args.get("step") or "")
                # Checked again before a step runs: a passage fetched after
                # the given was written counts too.
                work = await off_loop(_with_givens_marked, work, _trail())
                work = await off_loop(sheet.run_step, work, step_id, call.get("id") or "")
                wrote_sheet = True
                entry = next((s for s in work["steps"] if s.get("id") == step_id), {})
                result_of_call = {"ok": entry.get("status") == "done", "step": entry}
                if entry.get("status") == "waiting_input":
                    result_of_call["needs_input"] = True
                elif entry.get("use"):  # no calculator by that name: what can be called instead
                    called = sheet.entry_name(entry.get("entry"))
                    result_of_call["result"] = tools.refused_calculator(called) or tools.no_such_calculator(called)
                elif entry.get("status") != "done":
                    result_of_call["error"] = entry.get("error") or "the step did not run"
            elif name == catalogue.LOOKUP:
                # The full entries for the ids the model names from the index.
                # A later part of a long kernel or sheet is asked by from_part; a first
                # ask passes only the ids, as before.
                paged = {"from_part": args["from_part"]} if args.get("from_part") is not None else {}
                result_of_call = await off_loop(catalogue.lookup, args.get("ids"), **paged)
            elif name == routes.RUN_WORKFLOW:
                used.append(f"{name}:{args.get('workflow')}")
                result_of_call = await routes.run(args, user_message, project_id, user_id, conversation_id,
                                                  document_ids=attached_ids)
                workflow = str(args.get("workflow") or "")
                if result_of_call.get("missing") and workflow not in filled_from_ask:
                    # The workflow refused for a missing input. Before any
                    # question, its inputs that the user's own words already
                    # state are read out and it runs once more with them.
                    filled_from_ask.add(workflow)
                    stated = await _inputs_stated_in_ask(agent, user_message, history, result_of_call)
                    if stated:
                        args = {**args, "params": {**(args.get("params") or {}), **stated}}
                        result_of_call = await routes.run(args, user_message, project_id, user_id,
                                                          conversation_id, document_ids=attached_ids)
                _add_offers(exports, result_of_call.get("exports"))
                if result_of_call.get("ok"):
                    refused.pop(workflow, None)
                    ran.append((name, args))
                elif result_of_call.get("missing"):
                    refused[workflow] = result_of_call
            elif not_offered:
                # Not offered on this path (the tool's own declaration): a
                # call the model makes anyway is refused in words it can act
                # on, and nothing runs.
                result_of_call = {"ok": False, "error": not_offered}
            else:
                used.append(name)
                result_of_call = await agent._run_tool_call(call, api_key, project_id, conversation_id,
                                                            _depth=_depth, _call_stack=_call_stack,
                                                            user_message=user_message, history=history)
                if result_of_call.get("confirm"):
                    to_confirm.append(str(result_of_call["confirm"]))
                if result_of_call.get("ok", True):
                    # A failed run is credited with nothing; a rule that was
                    # read but refused to compute is not a calculation either.
                    refused_eval = (name == sources.KNOWLEDGE_LOOKUP
                                    and sources.evaluation_refused(result_of_call))
                    ran.append((name, {k: v for k, v in args.items() if k != "values"} if refused_eval else args))
                if name == "construction_calc":
                    # Each numeric input the record does not carry is reported
                    # to the model as a fact; nothing is refused or rewritten.
                    input_facts = await off_loop(lambda: _unmatched_input_facts(args, _given_check(_trail())))
            # A page a tool shows the model as an image is taken off its reply
            # here, before anything of the reply is written down: the tool's
            # text holds the document and the page, never the picture.
            from app.agents.base import page_view
            from app.core import bill_page_read

            page_shown = result_of_call.pop(page_view.SHOWN, None)
            if isinstance(page_shown, dict) and page_shown.get("png"):
                round_pages += bill_page_read.page_read_messages(
                    page_view.caption(result_of_call.get("result") or {}), page_shown["png"])
            ok = bool(result_of_call.get("ok", True))
            # The platform's shared exit check replaces a tool's internal error
            # text copied into the answer, for the errors this turn recorded.
            from app.agents import answer_exit
            answer_exit.note_tool_result(name, result_of_call)
            call_record = {
                "tool": name, "workflow": args.get("workflow") if name == routes.RUN_WORKFLOW else None,
                "calculation": args.get("calculation") if name == "construction_calc" else None,
                "ok": ok, "missing": bool(result_of_call.get("missing") or result_of_call.get("needs_input")),
                # A calculator's own verdict: success, or needs_input and which inputs.
                "result": _calc_verdict(result_of_call) if name == "construction_calc" else None,
                "given": _given_inputs(args) if name == "construction_calc" else None,
                **({"step": str(args.get("step") or "")} if name == tools.RUN_STEP else {}),
            }
            # What the tool itself states for the trace record (e.g. a memory
            # note's operation, name, size and turn), as given. A tool that
            # states nothing leaves the record's shape as it was.
            if isinstance(result_of_call.get("trace"), dict):
                call_record["trace"] = result_of_call["trace"]
            trace[-1]["calls"].append(call_record)
            kept.append({"args": sent_args, "ms": round((time.monotonic() - started) * 1000)})
            if name == catalogue.LOOKUP:
                # The entry ids the model was given, on the lookup's own call
                # only, with counts of the ids it was not given: read from the
                # lookup's result, with no second pass over the catalogue.
                call_record.update(catalogue.read_ids(result_of_call))
            # A refused call that never ran is neither a run that worked nor
            # one that failed: the model read the refusal and goes on.
            if name not in (tools.SELECT_HAT, catalogue.LOOKUP) and not not_offered:
                if ok:
                    # The model's own notes back no figure: a note that was
                    # read or written does not stand in for a tool that ran.
                    if not is_notes(name):
                        succeeded = True
                elif not _asks_for_input(result_of_call):
                    # A tool asking for an input has not failed: its question is
                    # the answer. A real failure is told in its own words; one
                    # with no words of its own adds no line.
                    from app.lib.source_labels import tool_label

                    shown_name = (str(args.get("workflow") or "").replace("_", " ").capitalize()
                                  if name == routes.RUN_WORKFLOW else tool_label(name))
                    error = str(result_of_call.get("error") or result_of_call.get("missing") or "").strip()
                    if error:
                        failed.append((shown_name, error))
            yield {"type": "tool_result", "tool": name, "name": name, "ok": ok, **row,
                   "needs": _asks_for_input(result_of_call),
                   "found": await off_loop(step_lines.found, name, result_of_call)}
            full = json.dumps(result_of_call, default=str)
            if work is not None and name in (tools.SHEET_UPDATE, tools.RUN_STEP):
                # The model is given the sheet before every reply; the check
                # reads it here, once, with every step on it.
                sheet_held.update(content=_ON_THE_SHEET)
                full = json.dumps({**result_of_call, "sheet": work}, default=str)
            tool_msg = {"role": "tool", "name": name, "tool_call_id": call.get("id") or name}
            # The model gets at most _TOOL_RESULT_CHARS of a result; the exit
            # check reads it whole -- cut, the JSON no longer parses and every
            # figure it backs looks unsourced (live: 23 figures).
            # A calculation reaches the model as prose in the registry's own
            # words (render.render_calculation), never as raw keys it could
            # copy into the answer; the exit check still reads the full result.
            envelope = result_of_call.get("result") if isinstance(result_of_call, dict) else None
            facts = "\n".join(["", *input_facts]) if input_facts else ""
            if isinstance(envelope, dict) and envelope.get("calculation"):
                inputs = args.get("params") if isinstance(args.get("params"), dict) else args
                shown = render.render_calculation(envelope, inputs, on_sheet=work is not None,
                                                  limit=_TOOL_RESULT_CHARS - len(facts))
                if envelope.get("status") == "success":
                    computed.append((envelope, inputs))
                calc = str(envelope["calculation"])
                asking.pop(calc, None)
                if envelope.get("status") != "success" and _asks_for_input(result_of_call):
                    asking[calc] = str(envelope.get("question") or "").strip()
            else:
                shown = _shown_to_model(json.dumps(_without_missing_pages(result_of_call), default=str))
            shown += facts
            msgs.append({**tool_msg, "content": shown})
            kept[-1]["result"] = shown[:_TOOL_RESULT_CHARS]
            evidence.append({**tool_msg, "content": full})
            if work is not None and name in (tools.SHEET_UPDATE, tools.RUN_STEP):
                sheet_held = evidence[-1]
            answer_exit.note_tool_message(call, evidence[-1])
        if round_pages:
            # Shown after the round's tool replies, for the rounds left in this
            # turn: sent with the messages, never added to them, so no record
            # of the turn and no stored conversation holds a picture.
            pages_shown.append((len(msgs), round_pages))
        if work is not None:
            trace[-1]["sheet"] = json.loads(sheet.render(work))
        if wrote_sheet:
            yield {"type": "sheet", "round": step + 1, "sheet": await off_loop(sheet.for_panel, work)}
        # No code ends a turn with a calculator's question, on the sheet or
        # off it: the needs-input result went back to the model as the tool
        # result (render.render_calculation) and the round continues. The
        # model places it -- supplies the input from a given, an earlier step
        # or a document and calls again, or asks the user for it.
    if not answer_done:
        # The safety ceiling: answer from the evidence already gathered, no tools.
        ceiling = True
        if work is not None:  # the sheet as the last round left it
            sheet_msg["content"] = _sheet_note(work)
        from app.agents.runtime import _looks_like_tool_markup_leak

        finished = False
        for ask in (_FINISH, _FINISH_IN_WORDS):
            msgs.append({"role": "system", "content": ask})
            buffer, scan = "", []
            _drop_opening()
            written[0] = streamed[0] = 0
            finish = computed_answer.NORMAL_FINISH
            typed_call = False  # the reply turned into a tool call written as text
            shown_before = len(sent)
            async for kind, value in _in_time(llm.stream(agent, _with_pages(msgs, pages_shown), [], model=driver.model()), ends_at):
                if kind == "done":
                    finished = bool(value and value.get("status") == "success")
                    finish = str((value or {}).get("finish_reason") or finish)
                    break
                if typed_call:  # nothing after the markup is the answer
                    continue
                buffer += value
                streamed[0] += len(value)
                while not typed_call:
                    cut = answer_contract.stream_cut(buffer, scan)
                    if cut is None:
                        break
                    sentence, buffer = buffer[:cut], buffer[cut:]
                    typed_call = _looks_like_tool_markup_leak(sentence)
                    event = None if typed_call else await off_loop(_release, sentence)
                    if event:
                        finished = True
                        yield event
            typed_call = typed_call or _looks_like_tool_markup_leak(buffer)
            if typed_call:
                # What stands before the call and is still held is its preamble.
                _drop_opening()
            elif buffer:
                event = await off_loop(_release, buffer)
                if event:
                    finished = True
                    yield event
            event = _settle(finish)
            if event:
                finished = True
                yield event
            trace.append({"step": "finish", "finish": finish, "withheld": withheld.get("reason"),
                          **({"typed_call": True} if typed_call else {})})
            if not typed_call or has_words("".join(sent[shown_before:])):
                break
            finished = False
        model_answered = finished
        if not finished or not "".join(sent).strip():
            event = await off_loop(_release, _STOP, model_text=False)
            if event:
                stood_in = True
                yield event
        elif computed_answer.cut_short(finish) and not withheld.get("reason"):
            # The closing reply itself was cut off: same rule as the normal
            # answer path -- what streamed stays, one plain line says it was
            # cut short, and the end event is not complete.
            lab = computed_answer.labels_for(computed_answer.question_language(user_message))
            event = await off_loop(_release, lab["cut_short"] + "\n", model_text=False)
            if event:
                yield event
            cut_off = True
    if model_answered and asking and has_words("".join(sent)):
        # A calculation whose last result still needs an input at the end of
        # the turn: its own question reaches the user whole (asked_for), as a
        # platform block after the model's reply, always. A later accepted
        # call for that calculation cleared it from `asking`.
        language = computed_answer.question_language(user_message)
        for question in dict.fromkeys(asking.values()):
            line = computed_answer.asked_for(question, language)
            if line:
                event = await off_loop(_release, "\n\n" + line + "\n", model_text=False)
                if event:
                    yield event
    if model_answered and failed and not succeeded:
        # The failure itself, in the tool's own words, when the answer does
        # not already say it: the user learns what could not be done and why.
        written = "".join(sent)
        for shown_name, error in dict.fromkeys(failed):
            if error.lower() in written.lower():
                continue
            from app.agents import answer_exit

            # The tool's own words, unless they carry internal tokens: the
            # shared exit check gives those as one plain sentence.
            line = answer_exit.check_text(f"{shown_name} could not complete: {error}")
            if not line.strip() or line.strip().lower() in written.lower():
                continue
            sent.append(("\n\n" if written.strip() else "") + line + "\n")
            yield {"type": "token", "content": sent[-1]}
            written = "".join(sent)
    #: The defaults a result block of this answer states: said once.
    said_defaults: List[tuple] = []
    if model_answered:
        # A result the platform computed reaches the user even when the
        # model's words stop short of it: under a heading left empty, or
        # when it wrote nothing, the result is added in the renderer's
        # words. An answer that is written chose what to show and which
        # calculation to leave behind: nothing is added under it.
        wrote = has_words("".join(sent))
        for envelope, inputs in computed:
            written = "".join(sent)
            if render.carried(envelope, inputs, written):
                continue
            last = written.rstrip("\n").rsplit("\n", 1)[-1]
            if wrote and not _HEADING.match(last):
                continue
            block = "\n".join(render.result_lines(envelope, inputs, _TOOL_RESULT_CHARS))
            if not block:
                continue
            # The words are the platform's, and the reader is told so.
            lab = computed_answer.labels_for(computed_answer.question_language(user_message))
            block = lab["by_platform"] + "\n" + block
            said_defaults.extend(render.defaults_taken(envelope))
            if _HEADING.match(last):
                piece = ("" if written.endswith("\n") else "\n") + block + "\n"
            else:
                piece = "\n\n" + block + "\n"
            event = await off_loop(_release, piece, model_text=False)
            if event:
                yield event
    #: Pieces of ``sent`` that are the platform's assumption lines: shown to
    #: the user, and not read as the answer's own words by the check after
    #: them (which documents the answer used).
    assumed_pieces: set = set()

    if model_answered and evidence and not has_words("".join(sent)):
        # The model's reply carried no words and nothing above stood in for
        # it: the same recovery every other path uses answers from this
        # turn's tool results (a computed figure, or what was asked and why
        # there is none) -- never a blank answer. It reads the turn's own
        # messages, so each tool result keeps the call (and the arguments)
        # that asked for it.
        from app.agents.runtime import _recover_answer_from_tool_messages

        recovered = await off_loop(_recover_answer_from_tool_messages, "", _trail())
        if has_words(recovered):
            # In the language of the text it stands over: an error is English
            # whatever the question's language is.
            lab = computed_answer.labels_for(computed_answer.question_language(recovered))
            event = await off_loop(_release, lab["from_tools"] + "\n\n" + recovered.rstrip() + "\n",
                                   model_text=False)
            if event:
                yield event
    if model_answered and not has_words("".join(sent)):
        # Nothing above stood in for a reply that was withheld or carried no
        # words: say the reply was incomplete and why, in the question's language --
        # never "not found", which only a search that found nothing may say.
        line = computed_answer.incomplete_line(computed_answer.question_language(user_message),
                                               str(withheld.get("finish") or finish))
        event = await off_loop(_release, line + "\n", model_text=False)
        if event:
            stood_in = withheld_out = True
            yield event
    if model_answered and work is not None:
        # Every sheet step that took a formula's default says so, naming its
        # figure and every figure carried from it. The line is added because
        # the step took the default (a fact on the sheet), whatever the
        # answer's words are: nothing is read from them to decide it. It is
        # the last thing added to the answer, after every check above that
        # reads what the answer carried, so none of them reads a line as the
        # answer.
        for line in sheet.assumed_lines(work, said_defaults):
            written = "".join(sent)
            piece = ("\n" if written.endswith("\n") else "\n\n") + line + "\n"
            before = len(sent)
            event = await off_loop(_release, piece, model_text=False)
            assumed_pieces.update(range(before, len(sent)))
            if event:
                yield event
    # Once, at the end: the calculator credit the answer does not carry, and
    # the note if any piece lost an unbacked attribution.
    notes = cp.closing_notes("".join(sent), _trail(), tool_passages=True,
                             removed=cp._REMOVED_IN_PIECE.get(), said=said_defaults + sheet.defaults_stated(work))
    credit = sources.tool_credit_lines(ran, "".join(sent) + notes)
    if credit and credit not in "".join(sent):
        notes = "\n\n" + credit + notes
    if notes.strip():
        if door is not None:
            door.words = [*sent, notes]
        yield {"type": "token", "content": notes}
    # Which source each figure came from, and the counts for the record: once,
    # when every word is on the screen, never between two lines of the answer.
    provenance, counts = await off_loop(_account, to_mark, "".join(sent), _trail(), work)
    if counts["bare_numbers_unheld"] is None:  # the count failed: not checked, never "none found"
        del counts["bare_numbers_unheld"]
        counts["bare_numbers_not_checked"] = 1
    check.update(counts)
    record_id = None
    # What the end event, the trace record and the log say about the ending
    # agrees with the words the user got: a turn whose only words are the
    # platform's line that the reply is not there did not complete.
    complete = turn_complete("".join(sent), stood_in) and not cut_off
    if sheet_mode:
        ended = "ceiling" if ceiling else "withheld" if (withheld_out or cut_off) else (
            "answer" if model_answered else "asked_input")
        if work is not None and ended == "answer" and sheet.unasked(work):
            # The model ended the turn with inputs still missing on its sheet.
            # Every sheet write closes an input whose step has its result
            # (sheet.close_answered), so these wait on steps that never ran:
            # its answer is where it asked for them. Mark them asked, so the
            # next turn does not ask again.
            work = sheet.mark_asked(work)
            ended = "asked_input"
        record = trace_record.build(
            turn=(work or {}).get("turn", ""), question=user_message,
            rounds=trace_record.with_calls(trace, kept),
            final_answer="".join(sent), figures=provenance, ended=ended,
            question_set=question_set, seconds=time.monotonic() - t0,
            provider=str(getattr(agent, "provider", "") or ""), model=driver.model(),
            temperature=llm.DECISION_TEMPERATURE, seed=llm.DECISION_SEED,
            build_sha=_build_sha(), project_setting=driver.CATALOGUE,
            index_offered=catalogue.offered_ids(msgs[0].get("content")),
            entries_looked_up=trace_record.looked_up(trace), sheet=work,
            system=str(msgs[0].get("content") or ""),
            tools_offered=list(offered_specs.values()), messages=msgs[1:],
            target_calls=turn_calls,
            # What a private tool was asked and returned, and the list of the
            # user's recent chats, are not kept in any form of the record.
            private_tools=[c["tool"] for c in turn_calls if tool_registry.is_private(c["tool"])],
            private_messages=[m["content"] for m in msgs[1:] if m.get("role") == "system"
                              and earlier_chats.is_recent_block(m.get("content"))],
            channel=turn_facts.current().channel if not turn_facts.may_teach()
            else await off_loop(agent_memory.taught_nothing, conversation_id))
        # The system message is kept once, under its hash; the record carries
        # only the reference (record["full"]["system"]).
        await off_loop(trace_store.put_system, record["full"]["system"],
                       str(msgs[0].get("content") or ""))
        record_id = await off_loop(trace_store.save, record, conversation_id,
                                   user_id=user_id, project_id=project_id)
    _LOG.info("DRIVER_TURN %s", json.dumps({
        "conversation": str(conversation_id or ""),  # an id, never the user's words
        "steps": trace, "ended": ("withheld" if (withheld_out or cut_off) else "answer" if model_answered
                                  else "question" if answer_done else "step_limit"),
        "complete": complete,
        "cut_short": cut_off,
        "figures_unsourced": check["figures_unsourced"], "identifiers_replaced": check.get("identifiers_replaced", 0),
        # Lengths only: the answer's characters after each stage, what was
        # shown, and why a reply was withheld with its lengths (never text).
        "stage_chars": stage_chars, "shown_chars": len("".join(sent)),
        "withheld": withheld, "trace_record": record_id,
        # Record only: the answer's bare numbers no evidence of the turn
        # holds, and the pieces whose count failed (not checked).
        "bare_numbers_unheld": {"count": len(check.get("bare_numbers_unheld", [])),
                                "numbers": check.get("bare_numbers_unheld", []),
                                "pieces_not_checked": check.get("bare_numbers_not_checked", 0)},
        # Record only: the workflows still refusing for a missing input at
        # exit (names, never the user's words).
        "refused_open": sorted(refused),
        "elapsed_s": round(time.monotonic() - t0, 2)}, default=str))
    if conversation_id:
        # The words the user got, stored under the session: a reopened
        # session shows this turn, and the session list has its name.
        # Stored with where each figure came from, the record the end event
        # carries: a reopened chat shows "Why this answer" as the live one did.
        # Through the door: a Stop that came first has stored what was shown.
        await off_loop(turn_gate.store_answer, door, agent_memory.append_message, conversation_id, "assistant",
                       "".join(sent) + (notes if notes.strip() else ""), provenance,
                       {"complete": bool(complete), "ended": ended if sheet_mode else None})
    yield {"type": "end", "complete": complete, "mode": "driver", "hat": hat, "tools": used, "exports": exports,
           "provenance": provenance, "exit_check": check,
           # Which documents the answer used: read without the assumption
           # lines, whose words are the platform's and quote no document.
           "sources": sources.panel(_trail(), provenance,
                                    "".join(p for i, p in enumerate(sent) if i not in assumed_pieces),
                                    calculated=any(n == "construction_calc" for n, _ in ran)),
           "steps": step + 1, "elapsed_s": round(time.monotonic() - t0, 2),
           **({"trace_record": record_id, "sheet": sheet.for_panel(work), "ended": ended} if sheet_mode else {}),
           **({"confirm": to_confirm} if to_confirm else {})}
