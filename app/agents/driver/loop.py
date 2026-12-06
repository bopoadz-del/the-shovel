"""A driver turn: the model calls tools until it answers, within the
configured number of steps. Events have the shapes the chat stream already
uses (status, tool_call, tool_result, token, end)."""
from __future__ import annotations
import json
import logging
import math
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple
from app.agents import answer_contract, driver
from app.agents.core import computed_answer
from app.agents.core.computed_answer import has_words, turn_complete
from app.agents.core import tool_registry
from app.agents.core.tool_registry import is_notes
from app.agents.driver import catalogue, context, llm, render, routes, sheet, sources, tools, trace_record, trace_store
from app.core import llm_memory, turn_progress
from app.core.llm_memory import nested_deeper_than
from app.core.offload import off_loop
_LOG = logging.getLogger(__name__)
_HEADING = re.compile('^\\s*#{1,6}\\s+\\S')
_TOOL_RESULT_CHARS = 20000

def _shown_to_model(text: str) -> str:
    """A tool result as the model gets it: whole when it fits; otherwise a
    valid envelope that keeps every figure, unit and selection whole, with
    how many rows each row list holds, and a preview of the rest -- never a
    raw slice that no longer parses."""
    if len(text) <= _TOOL_RESULT_CHARS:
        return text
    from app.agents.runtime import _compacted_tool_payload
    note = f'Tool result exceeded {_TOOL_RESULT_CHARS} characters and was cut.'
    return _compacted_tool_payload(text, _TOOL_RESULT_CHARS, note=note, outline_budget=_TOOL_RESULT_CHARS // 4, max_chars=_TOOL_RESULT_CHARS)
_STOP = 'I could not finish this answer within the steps a turn may take. Please narrow the question or split it into parts.'
_FINISH = 'No more tool calls are available for this question. Answer the user now from the results above. Where something could not be worked out, say plainly what is missing and what the user would need to provide.'

def exit_check(answer: str, msgs: List[Dict[str, Any]], shared: bool=False, platform: bool=False, turn_id: Optional[str]=None, model_version: Optional[str]=None) -> tuple:
    """The one check before a driver answer leaves: an attribution no
    evidence record backs is removed (citation_provenance.gate), and every
    figure is credited to the user's words, a tool run or a retrieved
    passage -- one that matches none is removed (figure_provenance). The
    evidence is this turn's own messages: the user's words and the tool
    runs. Returns (answer, provenance trail, report): the report names the
    figures removed and counts the passages read, for the end event."""
    from app.agents import citation_provenance as cp
    stages: List[tuple] = [('model', len(answer.strip()))]
    assertions_removed: List[str] = []
    if not platform:
        from app.agents.driver import assertion_gate
        answer, assertions_removed = assertion_gate.enforce(answer, msgs, turn_id=turn_id, model_version=model_version)
        stages.append(('assertion_gate', len(answer.strip())))
    answer, identifiers = render.readable(answer)
    stages.append(('readable', len(answer.strip())))
    if shared:
        from app.agents import answer_exit
        answer = answer_exit.check_text(answer)
        stages.append(('answer_exit', len(answer.strip())))
    checked = cp.gate(answer, None, msgs, tool_passages=True, annotate=False)
    stages.append((computed_answer.CITATION_STAGE, len(checked.strip())))
    _, every = cp.figure_provenance(checked, None, msgs, enforce=False, tool_passages=True)
    if not platform:
        out, trail = cp.figure_provenance(checked, None, msgs, enforce=True, tool_passages=True)
    else:
        out, trail = (checked, [])
        every = []
    stages.append(('figure_provenance', len(out.strip())))
    out = _tidy(out)
    stages.append(('tidy', len(out.strip())))
    if shared:
        for stored, title in sorted(sources.library_names(msgs).items(), key=lambda kv: -len(kv[0])):
            out = out.replace(stored, title)
    report = {'identifiers_replaced': identifiers, 'assertions_removed': assertions_removed, 'figures_removed': [e['figure'] for e in every if not e.get('source')], 'stages': stages, 'passages_read': sum((1 for r in cp.build_evidence(None, msgs, tool_passages=True).records if r.kind == 'retrieval'))}
    from app.agents import unheld_numbers
    try:
        report['bare_numbers_unheld'] = unheld_numbers.unheld(out, msgs)
    except Exception:
        report['bare_numbers_unheld'] = None
    return (out, trail, report)

def _without_missing_pages(value: Any) -> Any:
    """A tool result as the model reads it, minus pages that are not pages
    (-1 / 0 / None mean "no page"): left in, they came back as "(source: -1)"."""
    if isinstance(value, dict):
        return {k: _without_missing_pages(v) for k, v in value.items() if not (k in ('page', 'page_number') and (v is None or (isinstance(v, (int, float)) and (not isinstance(v, bool)) and (v <= 0))))}
    if isinstance(value, list):
        return [_without_missing_pages(v) for v in value]
    return value
_EMPTY_BRACKETS = re.compile('\\s*[(\\[]\\s*[,;:\\-–—]*\\s*[)\\]]')

def _tidy(text: str) -> str:
    return _EMPTY_BRACKETS.sub('', text)

def _asks_for_input(result: Dict[str, Any]) -> bool:
    """True when a tool's result is a request for an input (a calculator's
    question, a workflow naming what it needs), not a failure."""
    if not isinstance(result, dict):
        return False
    env = result.get('result') if isinstance(result.get('result'), dict) else {}
    return bool(result.get('needs_input') or result.get('missing') or env.get('needs_input') or str(env.get('question') or '').strip())

def _calc_verdict(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A calculator run as the trace records it: its status, whether it asked,
    and which inputs it was missing or used a default for (names only)."""
    env = result.get('result') if isinstance(result, dict) else None
    if not isinstance(env, dict):
        return None
    inner = env.get('result') if isinstance(env.get('result'), dict) else {}
    return {'status': env.get('status'), 'asked': bool(env.get('needs_input') or env.get('question')), 'missing': list(env.get('missing') or [])[:8], 'defaults': sorted((str(k) for k in inner.get('defaults_used') or env.get('defaults_used') or {}))[:8]}

def _given_inputs(args: Dict[str, Any]) -> Dict[str, Any]:
    """The inputs the model passed a calculator, as the trace records them:
    numbers as passed; a text value only as "text" (the trace carries no user
    words); never the ask itself; at most ten."""
    params = args.get('params') if isinstance(args.get('params'), dict) else {}
    out: Dict[str, Any] = {}
    for key, value in params.items():
        if key in ('text', 'message', 'user_message') or len(out) >= 10:
            continue
        if isinstance(value, (int, float)) and (not isinstance(value, bool)):
            out[str(key)] = value
        elif isinstance(value, str):
            out[str(key)] = 'text'
    return out

def _unmatched_input_facts(args: Dict[str, Any], check) -> List[str]:
    """One fact line per numeric calculator input the turn's record does not
    carry: the number is in no user message, retrieved passage or earlier
    tool result this turn. The lines only report what the record holds;
    nothing is refused, rewritten or decided."""
    params = args.get('params') if isinstance(args.get('params'), dict) else {}
    from app.lib import formula_registry
    spec = render._spec(str(args.get('calculation') or ''))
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
        label = getattr(declared.get(key), 'label', '') or str(key).replace('_', ' ')
        facts.append(f'The input {label} = {value} is in no user message, retrieved passage or earlier tool result this turn.')
    return facts[:10]

def _offered_workflows(offered: List[Dict[str, Any]]) -> int:
    """How many workflows the run_workflow tool offered this step (0: none)."""
    for t in offered:
        fn = t.get('function') or {}
        if fn.get('name') == routes.RUN_WORKFLOW:
            return len(((fn.get('parameters') or {}).get('properties') or {}).get('workflow', {}).get('enum') or [])
    return 0

async def _inputs_stated_in_ask(agent: Any, user_message: str, history: Any, refusal: Dict[str, Any]) -> Dict[str, Any]:
    """The refused workflow's inputs that the user's own words state, as
    params -- read by one tool-free model call, never invented: a key the
    words do not give is left out. Empty when nothing is stated."""
    inputs = refusal.get('inputs') or {}
    if not inputs:
        return {}
    said = [str(user_message or '')]
    for turn in history or []:
        if isinstance(turn, dict) and turn.get('role') == 'user' and turn.get('content'):
            said.append(str(turn['content']))
    listing = '\n'.join((f'- {key}: {label}' for key, label in inputs.items()))
    prompt = 'A platform workflow could not run: ' + str(refusal.get('missing') or '').strip() + '\nIts inputs (key: what it is):\n' + listing + "\nFrom the user's own words below, give the inputs they state, as one JSON object keyed exactly as listed. A list input is a JSON list of the items the user names. Leave out every input the words do not state; never guess, never use outside knowledge. Reply with the JSON object only ({} when nothing is stated)."
    messages = [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': '\n\n'.join(reversed(said))}]
    try:
        import copy
        reader = copy.copy(agent)
        reader.temperature = llm.DECISION_TEMPERATURE
        reply = await llm.call(reader, messages, [], model=driver.model())
        text = str(((reply or {}).get('message') or {}).get('content') or '').strip()
        start, end = (text.find('{'), text.rfind('}'))
        found = json.loads(text[start:end + 1]) if start != -1 and end > start else {}
    except Exception:
        _LOG.warning('driver: inputs from the ask could not be read', exc_info=True)
        return {}
    if not isinstance(found, dict):
        return {}
    return {k: v for k, v in found.items() if k in inputs and v not in (None, '', [], {})}
_SHEET_RULES = 'Working sheet for this turn (JSON, below). Write the givens (each figure with its unit and where it came from), a plan of formula steps whose inputs name givens or earlier steps, and any input still missing, with sheet_update. Run each step with run_step: code runs the formula and writes the result here. Every arithmetic step, even one division, is a step (formula:arithmetic_step); never work a figure in your own text. Ask the user for a missing input only when no document or tool gives it. A figure given for one thing is a given for that thing only: when the question needs a rate, a quantity or a price that nobody gave for the very thing asked about, write it under missing and ask for it; never borrow a figure that was given for something else.'

def _budget_sentence(round_no: int, elapsed: float, rounds: int, seconds: float, tail: str) -> str:
    """One line stating what is left of the turn's budget: the round of the
    round ceiling, and, when a seconds ceiling exists, the seconds left as of
    ``elapsed`` (rounded down, so never more than is left). It is stated,
    never enforced here: the model plans its own rounds; the ceilings stay
    where they are."""
    if math.isinf(seconds):
        return f'This is round {round_no} of {rounds} for this turn; no tool round starts after round {rounds}, so {tail}'
    left = max(0, math.floor(seconds - elapsed))
    return f'This is round {round_no} of {rounds} for this turn, with {left} of {math.floor(seconds)} seconds left; no tool round starts after round {rounds} or once the seconds have run out, whichever comes first, so {tail}'

def _sheet_note(work: Dict[str, Any], round_no: int, elapsed: float) -> str:
    """The rules and what is left of the turn's budget (one line), then the
    sheet. The budget is both ceilings the loop enforces, read from the same
    settings the loop reads (``driver.sheet_max_rounds`` and
    ``driver.sheet_max_seconds``)."""
    budget = _budget_sentence(round_no, elapsed, driver.sheet_max_rounds(), driver.sheet_max_seconds(), 'write what you found onto the sheet as you go.')
    return _SHEET_RULES + ' ' + budget + '\n' + sheet.render(work)

def _round_note(round_no: int, elapsed: float) -> str:
    """Off the sheet the model is told the same budget sentence a sheet turn
    gets, read from the same setting the loop reads (``driver.max_steps()``).
    No seconds ceiling off the sheet, so none is named."""
    return _budget_sentence(round_no, elapsed, driver.max_steps(), math.inf, 'plan the rest of the turn inside the rounds left.')

def _build_sha() -> str:
    from app.routers.health import _deployed_build_sha
    return _deployed_build_sha() or ''
_ARGS_MAX_DEPTH = 200
_ARGS_TOO_DEEP = 'The arguments of this call are nested too deeply to read. Send them again with less nesting.'

def _args(tool_call: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
    """``(arguments, None)``, or ``({}, why)`` for arguments nested too deeply
    to be read or written out again: that call is answered with ``why`` and
    its tool is not run."""
    raw = (tool_call.get('function') or {}).get('arguments') or '{}'
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except RecursionError:
        return ({}, _ARGS_TOO_DEEP)
    except ValueError:
        _LOG.warning('driver: tool %r arguments are not JSON; calling it with none', (tool_call.get('function') or {}).get('name'))
        parsed = {}
    if nested_deeper_than(parsed, _ARGS_MAX_DEPTH):
        return ({}, _ARGS_TOO_DEEP)
    return (parsed if isinstance(parsed, dict) else {}, None)

def _given_check(messages: List[Dict[str, Any]]):
    """The check the sheet marks a given with (citation_provenance.given_check)."""
    from app.agents import citation_provenance as cp
    return cp.given_check(messages)

async def stream(agent: Any, user_message: str, history: Optional[list]=None, project_id: Optional[str]=None, conversation_id: Optional[str]=None, user_id: Optional[str]=None, api_key: Optional[str]=None, sheet_mode: bool=False, **_ignored: Any) -> AsyncIterator[Dict[str, Any]]:
    """One driver turn. ``sheet_mode`` (the project's ``answer_path`` is
    ``catalogue``): the turn carries a working sheet, handed back to the model
    every round; the tools stay offered every round and no code ends the turn
    with a tool's question -- a needs-input result goes back to the model as
    the tool result -- short of the round / seconds ceiling; one trace record
    is written per turn."""
    t0 = time.monotonic()
    turn_id = uuid.uuid4().hex
    from app.core import turn_timing as _turn_timing
    _turn_timing.mark_llm_dispatch(t0)
    disciplines = [h['discipline'] for h in context.hats()]
    hat: Optional[str] = None
    msgs: List[Dict[str, Any]] = await off_loop(context.messages, user_message, history, project_id, user_id, hat)
    work: Optional[Dict[str, Any]] = None
    sheet_msg: Dict[str, Any] = {'role': 'system', 'content': ''}
    round_msg: Optional[Dict[str, Any]] = None
    question_set = trace_record.UNSET
    round_msg = {'role': 'system', 'content': _round_note(1, time.monotonic() - t0)}
    msgs.insert(len(msgs) - 1, round_msg)
    used: List[str] = []
    ran: List[tuple] = []
    computed: List[tuple] = []
    tabled: List[list] = []
    model_answered = False
    failed: List[tuple] = []
    succeeded = False
    asking: Dict[str, str] = {}
    user_numbers = llm_memory.figure_values(user_message or '')
    told_numbers: set = set()
    evidence: List[Dict[str, Any]] = []
    exports: List[Dict[str, Any]] = []
    yield {'type': 'start', 'mode': 'driver', 'agent': agent.name}
    yield turn_progress.event('writing')
    answer_done = False
    provenance: List[Dict[str, Any]] = []
    check: Dict[str, Any] = {'figures_removed': [], 'passages_read': 0}
    stood_in = False
    withheld_out = False
    cut_off = False

    def _trail() -> List[Dict[str, Any]]:
        whole = iter(evidence)
        return [next(whole) if m.get('role') == 'tool' else m for m in msgs]
    sent: List[str] = []
    opening: List[str] = []
    written = [0, 0]
    streamed = [0]
    withheld: Dict[str, Any] = {}
    stage_chars: Dict[str, int] = {}
    opening_counts: List[Optional[List[str]]] = []

    def _count(found: Optional[List[str]]) -> None:
        if found is None:
            check['bare_numbers_not_checked'] = check.get('bare_numbers_not_checked', 0) + 1
        else:
            check.setdefault('bare_numbers_unheld', []).extend(found)

    def _drop_opening() -> None:
        """The held opening is not shown: its text and its bare-number
        counts go together, so a number never shown is never recorded."""
        opening.clear()
        opening_counts.clear()

    def _flush() -> Optional[Dict[str, Any]]:
        text = ''.join(opening)
        opening.clear()
        for found in opening_counts:
            _count(found)
        opening_counts.clear()
        if text:
            sent.append(text)
        return {'type': 'token', 'content': text} if text.strip() else None

    def _settle(finish: str) -> Optional[Dict[str, Any]]:
        """The model's reply ended: its held opening is shown, or withheld
        when it is positive evidence of not being the answer."""
        why = computed_answer.not_the_answer(written[0], written[1], finish) if opening else ''
        if why:
            withheld.update(reason=why, finish=finish, written=written[0], kept=written[1])
            _drop_opening()
            return None
        return _flush()

    def _release(piece: str, model_text: bool=True) -> Optional[Dict[str, Any]]:
        """Exit-check one finished piece of the answer and hand it out.
        ``model_text`` False: the platform's own words (a calculator's
        question, a computed result), which no failed run makes unbacked."""
        if not piece.strip():
            if opening:
                opening.append(piece)
                return None
            sent.append(piece)
            return {'type': 'token', 'content': piece}
        if model_text and (failed or asking) and (not succeeded) and llm_memory.figure_values(piece) - user_numbers - told_numbers:
            if opening or not has_words(''.join(sent)):
                written[0] += len(piece.strip())
            return None
        checked, trail, report = exit_check(piece, _trail(), shared=model_text, platform=not model_text, turn_id=turn_id, model_version=driver.model() or None)
        ending = piece[len(piece.rstrip()):]
        if checked.strip():
            checked = checked.rstrip() + ending
        for name, length in report.get('stages') or ():
            stage_chars[name] = stage_chars.get(name, 0) + length
        provenance.extend(trail)
        check['figures_removed'].extend(report['figures_removed'])
        check['identifiers_replaced'] = check.get('identifiers_replaced', 0) + report['identifiers_replaced']
        check['passages_read'] = report['passages_read']
        if model_text and (opening or not has_words(''.join(sent))):
            written[0] += len(piece.strip())
            written[1] += computed_answer.kept_after_stages(report.get('stages') or ())
            opening.append(checked)
            opening_counts.append(report.get('bare_numbers_unheld'))
            if max(written[0], streamed[0]) < computed_answer.SHORT_REPLY_CHARS or computed_answer.not_the_answer(written[0], written[1], computed_answer.NORMAL_FINISH):
                return None
            return _flush()
        _count(report.get('bare_numbers_unheld'))
        sent.append(checked)
        return {'type': 'token', 'content': checked} if checked.strip() else None
    trace: List[Dict[str, Any]] = []
    refused: Dict[str, Dict[str, Any]] = {}
    filled_from_ask: set = set()
    reminded = False
    catalogue_consulted = False
    catalogue_nudged = False
    step = 0
    ceiling = False
    rounds = driver.sheet_max_rounds() if sheet_mode else driver.max_steps()
    for step in range(rounds):
        if sheet_mode and time.monotonic() - t0 > driver.sheet_max_seconds():
            ceiling = True
            break
        offered = tools.offered(agent, project_id, hat, disciplines)
        if work is not None:
            sheet_msg['content'] = _sheet_note(work, step + 1, time.monotonic() - t0)
            offered = offered + tools.sheet_schemas()
        elif round_msg is not None:
            round_msg['content'] = _round_note(step + 1, time.monotonic() - t0)
        trace.append({'step': step + 1, 'hat': hat, 'offered': len(offered), 'workflows': _offered_workflows(offered), 'calls': []})
        buffer, held, result, scan = ('', None, None, [])
        _drop_opening()
        written[:], streamed[0] = ([0, 0], 0)
        hold_reply = bool(refused)
        from app.agents.missing_input import declines_for_lack
        pending: Optional[List[str]] = []
        async for kind, value in llm.stream(agent, msgs, offered, model=driver.model()):
            if kind == 'done':
                result = value
                break
            buffer += value
            streamed[0] += len(value)
            while not hold_reply:
                cut = answer_contract.stream_cut(buffer, scan)
                if cut is None:
                    break
                sentence, buffer = (buffer[:cut], buffer[cut:])
                if pending is not None:
                    if declines_for_lack(sentence):
                        pending.append(sentence)
                        continue
                    for earlier in pending:
                        if held is not None:
                            event = await off_loop(_release, held)
                            if event:
                                yield event
                        held = earlier
                    pending = None
                if held is not None:
                    event = await off_loop(_release, held)
                    if event:
                        yield event
                held = sentence
        if result is None or result['status'] != 'success':
            yield {'type': 'error', 'message': (result or {}).get('error') or 'The language model did not answer.'}
            return
        message = result['message']
        calls = message.get('tool_calls') or []
        finish = str(result.get('finish_reason') or computed_answer.NORMAL_FINISH)
        trace[-1].update(finish=finish, reply_chars=len(message.get('content') or ''))
        if calls or refused:
            _drop_opening()
        if not calls and refused and (not reminded):
            reminded = True
            msgs.append({'role': 'system', 'content': routes.call_again_note(refused)})
            continue
        if not calls and refused:
            for request in dict.fromkeys((routes.input_request(w, r) for w, r in refused.items())):
                event = await off_loop(_release, request + '\n', model_text=False)
                if event:
                    yield event
            answer_done = True
            break
        if not calls and (not catalogue_nudged) and (not catalogue_consulted) and (step + 1 < rounds) and any(((t.get('function') or {}).get('name') == catalogue.LOOKUP for t in offered)):
            if declines_for_lack(str(message.get('content') or '')):
                catalogue_nudged = True
                _LOG.info('consult-before-refusal: declining reply with catalogue unconsulted; nudging')
                msgs.append({'role': 'assistant', 'content': str(message.get('content') or '')})
                msgs.append({'role': 'system', 'content': catalogue.CONSULT_NUDGE})
                continue
        if not calls:
            pieces = list(pending or ())
            pieces += [held, buffer] if has_words((held or '') + buffer) else []
            for piece in pieces:
                if piece:
                    event = await off_loop(_release, piece)
                    if event:
                        yield event
            event = _settle(finish)
            if event:
                yield event
            if computed_answer.cut_short(finish) and (not withheld.get('reason')):
                lab = computed_answer.labels_for(computed_answer.question_language(user_message))
                event = await off_loop(_release, lab['cut_short'] + '\n', model_text=False)
                if event:
                    yield event
                cut_off = True
            answer_done = model_answered = True
            break
        msgs.append({'role': 'assistant', 'content': message.get('content') or '', 'tool_calls': calls})
        for call in calls:
            name = (call.get('function') or {}).get('name') or ''
            args, unreadable = _args(call)
            input_facts: List[str] = []
            yield turn_progress.tool_call({'type': 'tool_call', 'tool': name, 'name': name, 'args_preview': json.dumps(args)[:200]})
            not_offered = tool_registry.driver_refusal(name)
            unsupported = tools.unsupported_calculation(args.get('calculation')) if name == 'construction_calc' else None
            if name == 'construction_calc' and isinstance(args.get('calculation'), str) and args['calculation'].strip():
                from app.core import jsonl_events
                jsonl_events.emit_gate_event(gate_id='plan_time_formula', role='planner', decision='refuse' if unsupported else 'allow', reason_code='unknown_formula' if unsupported else 'registered', model_version=driver.model() or None, turn_id=turn_id)
                if unsupported:
                    jsonl_events.record_unsupported_formula(question=user_message, project_id=project_id, user_id=user_id, missing_id=args['calculation'].strip(), model_version=driver.model() or None)
            if unreadable:
                result_of_call: Dict[str, Any] = {'ok': False, 'error': unreadable}
            elif unsupported:
                result_of_call = {'ok': False, 'result': {'status': 'error', 'unsupported': True, 'error': unsupported}}
            elif name == tools.SELECT_HAT:
                chosen = str(args.get('hat') or '')
                if chosen in disciplines:
                    hat = chosen
                    msgs[0] = await off_loop(context.system_message, project_id, user_id, hat)
                    result_of_call = {'ok': True, 'hat': hat}
                else:
                    result_of_call = {'ok': False, 'error': f'No hat named {chosen!r}; choose one of {sorted(disciplines)}.'}
            elif work is not None and name == tools.SHEET_UPDATE:
                work, problems = sheet.apply_update(work, args)
                work = sheet.mark_given(work, _given_check(_trail()))
                result_of_call = {'ok': not problems, 'problems': problems, 'sheet': work}
                if problems:
                    result_of_call['error'] = '; '.join(problems)
            elif work is not None and name == tools.RUN_STEP:
                used.append(name)
                step_id = str(args.get('step') or '')
                work = sheet.mark_given(work, _given_check(_trail()))
                work = await off_loop(sheet.run_step, work, step_id, call.get('id') or '')
                entry = next((s for s in work['steps'] if s.get('id') == step_id), {})
                result_of_call = {'ok': entry.get('status') == 'done', 'step': entry, 'sheet': work}
                if entry.get('status') == 'waiting_input':
                    result_of_call['needs_input'] = True
                elif entry.get('status') != 'done':
                    result_of_call['error'] = entry.get('error') or 'the step did not run'
            elif name == catalogue.LOOKUP:
                result_of_call = await off_loop(catalogue.lookup, args.get('ids'))
                catalogue_consulted = True
            elif name == routes.RUN_WORKFLOW:
                used.append(f"{name}:{args.get('workflow')}")
                result_of_call = await routes.run(args, user_message, project_id, user_id, conversation_id)
                workflow = str(args.get('workflow') or '')
                if result_of_call.get('missing') and workflow not in filled_from_ask:
                    filled_from_ask.add(workflow)
                    stated = await _inputs_stated_in_ask(agent, user_message, history, result_of_call)
                    if stated:
                        args = {**args, 'params': {**(args.get('params') or {}), **stated}}
                        result_of_call = await routes.run(args, user_message, project_id, user_id, conversation_id)
                exports.extend(result_of_call.get('exports') or [])
                if result_of_call.get('ok'):
                    refused.pop(workflow, None)
                elif result_of_call.get('missing'):
                    refused[workflow] = result_of_call
            elif not_offered:
                result_of_call = {'ok': False, 'error': not_offered}
            else:
                used.append(name)
                result_of_call = await agent._run_tool_call(call, api_key, project_id, conversation_id, user_message=user_message, history=history)
                if result_of_call.get('ok', True):
                    ran.append((name, args))
                if name == 'construction_calc':
                    input_facts = _unmatched_input_facts(args, _given_check(_trail()))
            ok = bool(result_of_call.get('ok', True))
            from app.agents import answer_exit
            answer_exit.note_tool_result(name, result_of_call)
            call_record = {'tool': name, 'workflow': args.get('workflow') if name == routes.RUN_WORKFLOW else None, 'calculation': args.get('calculation') if name == 'construction_calc' else None, 'ok': ok, 'missing': bool(result_of_call.get('missing') or result_of_call.get('needs_input')), 'result': _calc_verdict(result_of_call) if name == 'construction_calc' else None, 'given': _given_inputs(args) if name == 'construction_calc' else None, **({'step': str(args.get('step') or '')} if name == tools.RUN_STEP else {})}
            if isinstance(result_of_call.get('trace'), dict):
                call_record['trace'] = result_of_call['trace']
            trace[-1]['calls'].append(call_record)
            if name == catalogue.LOOKUP:
                call_record.update(catalogue.read_ids(result_of_call))
            if name not in (tools.SELECT_HAT, catalogue.LOOKUP) and (not not_offered):
                if ok:
                    if not is_notes(name):
                        succeeded = True
                elif not _asks_for_input(result_of_call):
                    from app.lib.source_labels import tool_label
                    shown_name = str(args.get('workflow') or '').replace('_', ' ').capitalize() if name == routes.RUN_WORKFLOW else tool_label(name)
                    error = str(result_of_call.get('error') or result_of_call.get('missing') or '').strip()
                    if error:
                        failed.append((shown_name, error))
            yield {'type': 'tool_result', 'tool': name, 'name': name, 'ok': ok}
            told = result_of_call.get('result') if ok and is_notes(name) else None
            if isinstance(told, dict) and told.get('told_by_user') is True:
                told_numbers |= llm_memory.note_figures(told.get('data'))
            full = json.dumps(result_of_call, default=str)
            tool_msg = {'role': 'tool', 'name': name, 'tool_call_id': call.get('id') or name}
            envelope = result_of_call.get('result') if isinstance(result_of_call, dict) else None
            if isinstance(envelope, dict) and envelope.get('calculation'):
                inputs = args.get('params') if isinstance(args.get('params'), dict) else args
                shown = render.render_calculation(envelope, inputs, on_sheet=work is not None)
                if envelope.get('status') == 'success':
                    computed.append((envelope, inputs))
                calc = str(envelope['calculation'])
                asking.pop(calc, None)
                if envelope.get('status') != 'success' and _asks_for_input(result_of_call):
                    asking[calc] = str(envelope.get('question') or '').strip()
            else:
                shown = _shown_to_model(json.dumps(_without_missing_pages(result_of_call), default=str))
                if isinstance(envelope, dict) and envelope.get('status') == 'success' and (not is_notes(name)):
                    tabled.extend(render.record_lists(envelope))
            if input_facts:
                shown = shown + '\n' + '\n'.join(input_facts)
            msgs.append({**tool_msg, 'content': shown})
            evidence.append({**tool_msg, 'content': full})
            answer_exit.note_tool_message(call, evidence[-1])
        if work is not None:
            trace[-1]['sheet'] = json.loads(sheet.render(work))
    if not answer_done and refused and (work is None):
        for request in dict.fromkeys((routes.input_request(w, r) for w, r in refused.items())):
            event = await off_loop(_release, request + '\n', model_text=False)
            if event:
                yield event
        answer_done = True
    if not answer_done:
        ceiling = True
        msgs.append({'role': 'system', 'content': _FINISH})
        finished = False
        buffer, scan = ('', [])
        _drop_opening()
        written[:], streamed[0] = ([0, 0], 0)
        finish = computed_answer.NORMAL_FINISH
        async for kind, value in llm.stream(agent, msgs, [], model=driver.model()):
            if kind == 'done':
                finished = bool(value and value.get('status') == 'success')
                finish = str((value or {}).get('finish_reason') or finish)
                break
            buffer += value
            streamed[0] += len(value)
            while True:
                cut = answer_contract.stream_cut(buffer, scan)
                if cut is None:
                    break
                sentence, buffer = (buffer[:cut], buffer[cut:])
                event = await off_loop(_release, sentence)
                if event:
                    finished = True
                    yield event
        if buffer:
            event = await off_loop(_release, buffer)
            if event:
                finished = True
                yield event
        event = _settle(finish)
        if event:
            finished = True
            yield event
        trace.append({'step': 'finish', 'finish': finish, 'withheld': withheld.get('reason')})
        model_answered = finished
        if not finished or not ''.join(sent).strip():
            event = await off_loop(_release, _STOP, model_text=False)
            if event:
                stood_in = True
                yield event
        elif computed_answer.cut_short(finish) and (not withheld.get('reason')):
            lab = computed_answer.labels_for(computed_answer.question_language(user_message))
            event = await off_loop(_release, lab['cut_short'] + '\n', model_text=False)
            if event:
                yield event
            cut_off = True
    if model_answered and asking and has_words(''.join(sent)):
        language = computed_answer.question_language(user_message)
        for question in dict.fromkeys(asking.values()):
            line = computed_answer.asked_for(question, language)
            if line:
                event = await off_loop(_release, '\n\n' + line + '\n', model_text=False)
                if event:
                    yield event
    if model_answered and failed and (not succeeded):
        written = ''.join(sent)
        for shown_name, error in dict.fromkeys(failed):
            if error.lower() in written.lower():
                continue
            from app.agents import answer_exit
            line = answer_exit.check_text(f'{shown_name} could not complete: {error}')
            if not line.strip() or line.strip().lower() in written.lower():
                continue
            sent.append(('\n\n' if written.strip() else '') + line + '\n')
            yield {'type': 'token', 'content': sent[-1]}
            written = ''.join(sent)
    if model_answered:
        for envelope, inputs in computed:
            written = ''.join(sent)
            if render.carried(envelope, inputs, written):
                continue
            block = '\n'.join(render.result_lines(envelope, inputs))
            if not block:
                continue
            last = written.rstrip('\n').rsplit('\n', 1)[-1]
            if _HEADING.match(last):
                piece = ('' if written.endswith('\n') else '\n') + block + '\n'
            else:
                piece = '\n\n' + block + '\n'
            event = await off_loop(_release, piece, model_text=False)
            if event:
                yield event
    assumed_pieces: set = set()
    if model_answered:
        for rows in tabled:
            written = ''.join(sent)
            if not render.rows_presented(rows, written) or render.rows_carried(rows, written):
                continue
            block = '\n'.join(render.record_table(rows))
            if block:
                event = _release('\n\n' + block + '\n', model_text=False)
                if event:
                    yield event
    if model_answered and evidence and (not has_words(''.join(sent))):
        from app.agents.runtime import _recover_answer_from_tool_messages
        recovered = await off_loop(_recover_answer_from_tool_messages, '', _trail())
        if has_words(recovered):
            event = await off_loop(_release, recovered.rstrip() + '\n', model_text=False)
            if event:
                yield event
    if model_answered and (not has_words(''.join(sent))):
        lab = computed_answer.labels_for(computed_answer.question_language(user_message))
        event = await off_loop(_release, lab['incomplete'] + '\n', model_text=False)
        if event:
            stood_in = withheld_out = True
            yield event
    if model_answered and work is not None:
        for line in sheet.assumed_lines(work):
            written = ''.join(sent)
            piece = ('\n' if written.endswith('\n') else '\n\n') + line + '\n'
            before = len(sent)
            event = await off_loop(_release, piece, model_text=False)
            assumed_pieces.update(range(before, len(sent)))
            if event:
                yield event
    from app.agents import citation_provenance as cp
    notes = cp.closing_notes(''.join(sent), _trail(), tool_passages=True, removed=cp._REMOVED_IN_PIECE.get())
    credit = sources.tool_credit_lines(ran)
    if credit and credit not in ''.join(sent):
        notes = '\n\n' + credit + notes
    if notes.strip():
        yield {'type': 'token', 'content': notes}
    record_id = None
    complete = turn_complete(''.join(sent), stood_in) and (not cut_off)
    if sheet_mode:
        ended = 'ceiling' if ceiling else 'withheld' if withheld_out or cut_off else 'answer' if model_answered else 'asked_input'
        if work is not None and ended == 'answer' and sheet.unasked(work):
            work = sheet.mark_asked(work)
            ended = 'asked_input'
        record = trace_record.build(turn=(work or {}).get('turn', ''), question=user_message, rounds=trace, final_answer=''.join(sent), figures=provenance, ended=ended, question_set=question_set, seconds=time.monotonic() - t0, provider=str(getattr(agent, 'provider', '') or ''), model=driver.model(), temperature=llm.DECISION_TEMPERATURE, seed=llm.DECISION_SEED, build_sha=_build_sha(), project_setting=driver.CATALOGUE, sheet=work)
        record_id = await off_loop(trace_store.save, record, conversation_id, user_id=user_id, project_id=project_id)
    _LOG.info('DRIVER_TURN %s', json.dumps({'conversation': str(conversation_id or ''), 'steps': trace, 'ended': 'withheld' if withheld_out or cut_off else 'answer' if model_answered else 'question' if answer_done else 'step_limit', 'complete': complete, 'cut_short': cut_off, 'figures_removed': check['figures_removed'], 'identifiers_replaced': check.get('identifiers_replaced', 0), 'stage_chars': stage_chars, 'shown_chars': len(''.join(sent)), 'withheld': withheld, 'trace_record': record_id, 'bare_numbers_unheld': {'count': len(check.get('bare_numbers_unheld', [])), 'numbers': check.get('bare_numbers_unheld', []), 'pieces_not_checked': check.get('bare_numbers_not_checked', 0)}, 'elapsed_s': round(time.monotonic() - t0, 2)}, default=str))
    yield {'type': 'end', 'complete': complete, 'mode': 'driver', 'hat': hat, 'tools': used, 'exports': exports, 'provenance': provenance, 'exit_check': check, 'sources': sources.panel(_trail(), provenance, ''.join((p for i, p in enumerate(sent) if i not in assumed_pieces)), calculated=any((n == 'construction_calc' for n, _ in ran))), 'steps': step + 1, 'elapsed_s': round(time.monotonic() - t0, 2), **({'trace_record': record_id, 'sheet': work, 'ended': ended} if sheet_mode else {})}
