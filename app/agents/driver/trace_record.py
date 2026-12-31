"""The trace record: one per answer, written by code (schema ``trace/1``).

It serves three uses with one shape: the tester's scoring of the six
behaviours, the saved example once a path is verified, and a
provider-neutral training row. Plain JSON; every tool call holds
``tool``, ``ok``, ``args`` (as the model sent them: numbers as passed, a
text value only as "text", at most ten per level, two levels), ``result``
(the text the model was handed, cut at the tool-result limit) and ``ms``
(see ``with_calls``). ``index_offered`` is the index ids the model's input
carried; ``entries_looked_up`` the ids a lookup returned to it. Nothing in
it is specific to one model provider; the provider and model are settings.

Beside that masked ``rounds`` form, kept for scoring, sits ``full``: what the
model was actually given and said, so a verified record can become a training
row. It holds the exact system message (referenced by its hash, ``system``,
and kept once in the store so it is not repeated on every record), the tools
offered, and every message of the turn in order -- the model's tool calls
with their real arguments, each tool result as it was handed back, and the
final answer as the closing message (see ``full_turn``). Unlike the masked
form it carries the user's own words and their documents' text, so it stays
behind the same project access as the turn, and it is turned into a training
row (``training_row``) only under the four gates below.

Four fields decide whether a record can ever become a training row, and
none of them is set by the model that produced the answer:

* ``verified`` -- ``{"by": "tester:<run>" | "user:<id>", "at": ...}``,
  stamped only through ``stamp_verified``;
* ``path_right`` -- set with the verification; a right figure reached by a
  wrong path is not a training row;
* ``figures_from_tools`` -- computed here from the answer's figure
  provenance: every figure is credited to a tool result, a read row or
  passage, or the user's own words;
* ``question_set`` -- ``teaching`` / ``frozen`` / ``held_back``, from the
  project's profile, or ``unset`` when it names none; a held-back or unset
  question is never exportable.
"""
from __future__ import annotations

import copy
import hashlib
from typing import Any, Dict, Iterable, List, Optional

SCHEMA = "trace/1"
QUESTION_SETS = ("teaching", "frozen", "held_back")
#: The set of a turn whose project names none: recorded, never exportable.
UNSET = "unset"
#: ``withheld``: the model's reply was withheld or carried no words, and the
#: platform's line that the reply was incomplete stood in for it.
ENDINGS = ("answer", "asked_input", "ceiling", "withheld")
#: Who may stamp a path verified: a tester run or a user. Never the model.
VERIFIERS = ("tester", "user")

#: A provenance source that is not a source.
_UNSOURCED = (None, "", "unresolved")


def system_digest(text: str) -> str:
    """The hash a record references its system message by. The message itself
    is kept once under this hash (``trace_store.put_system``) and put back only
    when the record is exported, so it is not repeated on every record."""
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()


def full_turn(*, system: str, tools: List[Dict[str, Any]],
              messages: List[Dict[str, Any]], target_calls: List[Dict[str, Any]],
              final_answer: str) -> Dict[str, Any]:
    """The full turn kept beside the masked ``rounds``: the system message
    (referenced by its hash, not written out here), the tools offered, and
    every message of the turn in order. Each assistant message that called
    tools takes its calls from ``target_calls`` in call order -- the model's
    real arguments, not the masked form -- and each tool result is the text
    the model was handed; the final answer is added as the closing message.

    This copies the turn's own words (the user's question, their documents'
    text in a tool result): it is as readable as the turn itself and no more.
    It is exported only under the gates ``exportable`` checks."""
    digest = system_digest(system)
    out: List[Dict[str, Any]] = [{"role": "system", "ref": digest}]
    calls = iter(copy.deepcopy(list(target_calls or [])))
    for msg in messages or []:
        role = str(msg.get("role") or "")
        if role == "assistant" and msg.get("tool_calls"):
            taken = [next(calls, {"tool": "", "args": {}})
                     for _ in range(len(msg.get("tool_calls") or []))]
            out.append({"role": "assistant", "content": str(msg.get("content") or ""),
                        "tool_calls": taken})
        elif role == "tool":
            out.append({"role": "tool", "name": str(msg.get("name") or ""),
                        "content": str(msg.get("content") or "")})
        else:
            out.append({"role": role, "content": str(msg.get("content") or "")})
    out.append({"role": "assistant", "content": str(final_answer)})
    return {"system": digest, "tools": copy.deepcopy(list(tools or [])), "messages": out}


def figures_from_tools(provenance: Iterable[Dict[str, Any]]) -> bool:
    """True when every figure of the answer has a source (a calculator
    result, a read row or passage, or the user's own words). An answer with
    no figure is true: it carries no figure that could have been invented."""
    return all(isinstance(entry, dict) and entry.get("source") not in _UNSOURCED
               for entry in provenance)


def with_calls(rounds: List[Dict[str, Any]], kept: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A copy of ``rounds`` with each call's ``kept`` fields (args, result,
    ms) added, in order: the n-th call of the turn takes the n-th entry. A
    round with no calls (the finish round) takes none."""
    out, rest = copy.deepcopy(list(rounds or [])), iter(copy.deepcopy(list(kept or [])))
    for rnd in out:
        for call in rnd.get("calls") or []:
            call.update(next(rest, {}))
    return out


def without_private(rounds: List[Dict[str, Any]], target_calls: List[Dict[str, Any]],
                    messages: List[Dict[str, Any]], private_tools: Iterable[str],
                    private_messages: Iterable[str]) -> tuple:
    """Copies of the turn's ``rounds``, ``target_calls`` and ``messages`` with
    nothing of a private tool's in them but that it ran: its arguments are
    emptied and its result is replaced by its length, in the masked rounds, in
    the model's own calls and in the messages. A message whose text is one of
    ``private_messages`` (what the platform told the model about the user's
    own things) is left out. What the answer itself says is not touched."""
    private, hidden = set(private_tools), set(private_messages)
    rounds = copy.deepcopy(list(rounds or []))
    for rnd in rounds:
        for call in rnd.get("calls") or []:
            if call.get("tool") in private:
                call.update(args={}, result="", result_chars=len(str(call.get("result") or "")), private=True)
    calls = [{"tool": c.get("tool"), "args": {}, "private": True} if c.get("tool") in private
             else copy.deepcopy(c) for c in target_calls or []]
    kept = []
    for msg in messages or []:
        if str(msg.get("role") or "") == "tool" and msg.get("name") in private:
            kept.append({**msg, "content": ""})
        elif str(msg.get("content") or "") not in hidden:
            kept.append(msg)
    return rounds, calls, kept


def looked_up(rounds: List[Dict[str, Any]]) -> List[str]:
    """The entry ids lookups returned to the model, once each, in order."""
    return list(dict.fromkeys(str(i) for rnd in rounds or [] for call in rnd.get("calls") or []
                              for i in call.get("ids") or []))


def build(*, turn: str, question: str, rounds: List[Dict[str, Any]], final_answer: str,
          figures: List[Dict[str, Any]], ended: str, question_set: str,
          seconds: float, provider: str, model: str, temperature: Optional[float] = None,
          seed: Optional[int] = None, build_sha: str = "", project_setting: str = "",
          index_offered: Optional[List[str]] = None,
          entries_looked_up: Optional[List[str]] = None,
          examples_offered: Optional[List[Dict[str, Any]]] = None,
          sheet: Optional[Dict[str, Any]] = None,
          system: str = "", tools_offered: Optional[List[Dict[str, Any]]] = None,
          messages: Optional[List[Dict[str, Any]]] = None,
          target_calls: Optional[List[Dict[str, Any]]] = None,
          private_tools: Iterable[str] = (),
          private_messages: Iterable[str] = (), channel: str = "") -> Dict[str, Any]:
    """The record of one answered turn. Raises ``ValueError`` on an unknown
    ending or question set -- a record whose set is unknown could leak a
    held-back question. ``system``, ``tools_offered``, ``messages`` and
    ``target_calls`` are the full turn kept beside the masked ``rounds``
    (see ``full_turn``). ``private_tools`` are the tools of the turn whose
    arguments and results are the user's own, and ``private_messages`` the
    texts the platform told the model about the user's own things: neither is
    kept (``without_private``), and the record is marked ``private``, so it
    never becomes a training row. ``channel`` is given when the turn, or
    an earlier one of its chat, came over one nothing may be learned from."""
    private_tools, private_messages = sorted(set(private_tools)), [m for m in private_messages if m]
    is_private = bool(private_messages) or any(
        call.get("tool") in private_tools for call in target_calls or [])
    if is_private:
        rounds, target_calls, messages = without_private(
            rounds, target_calls or [], messages or [], private_tools, private_messages)
    if ended not in ENDINGS:
        raise ValueError(f"ended must be one of {ENDINGS}, not {ended!r}")
    if question_set not in QUESTION_SETS + (UNSET,):
        raise ValueError(f"question_set must be one of {QUESTION_SETS + (UNSET,)}, not {question_set!r}")
    rounds = copy.deepcopy(list(rounds or []))
    return {
        "schema": SCHEMA, "turn": str(turn), "project_setting": str(project_setting),
        "build_sha": str(build_sha), "provider": str(provider), "model": str(model),
        "temperature": temperature, "seed": seed, "question": str(question),
        "question_set": question_set,
        "index_offered": list(index_offered or []),
        "entries_looked_up": list(entries_looked_up or []),
        "examples_offered": copy.deepcopy(list(examples_offered or [])),
        "rounds": rounds, "sheet": copy.deepcopy(sheet) if sheet else None,
        "final_answer": str(final_answer), "figures": copy.deepcopy(list(figures or [])),
        "figures_from_tools": figures_from_tools(figures or []),
        "rounds_used": len(rounds), "seconds": round(float(seconds), 3), "ended": ended,
        "verified": None, "path_right": None,
        # The turn used the user's own things (an earlier chat): what they
        # held is not in this record, and the record is never a training row.
        **({"private": True} if is_private else {}),
        **({"channel": channel} if channel else {}),
        "full": full_turn(system=system, tools=tools_offered or [], messages=messages or [],
                          target_calls=target_calls or [], final_answer=final_answer),
    }


def stamp_verified(record: Dict[str, Any], by: str, at: str, path_right: bool) -> Dict[str, Any]:
    """A copy of ``record`` stamped verified by ``by`` (``tester:<run>`` or
    ``user:<id>``). Raises ``ValueError`` for any other verifier -- the model
    that wrote the answer cannot verify it."""
    kind, _, ident = str(by or "").partition(":")
    if kind not in VERIFIERS or not ident.strip():
        raise ValueError(f"a path is verified by one of {VERIFIERS} as '<kind>:<id>', not {by!r}")
    if not isinstance(path_right, bool):
        raise ValueError("path_right must be true or false")
    out = copy.deepcopy(record)
    out["verified"] = {"by": f"{kind}:{ident.strip()}", "at": str(at)}
    out["path_right"] = path_right
    return out


def gate_failures(record: Dict[str, Any]) -> List[str]:
    """The gates this record fails before it could become a training row,
    named in the order checked; empty means every gate is met. The names are
    the record's own gate fields. The model sets none of them."""
    fails: List[str] = []
    verified = record.get("verified")
    if not (isinstance(verified, dict)
            and str(verified.get("by") or "").partition(":")[0] in VERIFIERS):
        fails.append("verified")
    if record.get("path_right") is not True:
        fails.append("path_right")
    if record.get("figures_from_tools") is not True:
        fails.append("figures_from_tools")
    if record.get("question_set") not in ("teaching", "frozen"):
        fails.append("question_set")
    if record.get("private"):
        fails.append("private")
    if record.get("channel"):
        fails.append("channel")
    return fails


def exportable(record: Dict[str, Any]) -> bool:
    """A record may become a training row only when it is verified by a
    tester or a user, its path was right, every figure came from a tool or a
    read source, and its question is not held back: every gate of
    ``gate_failures`` met."""
    return not gate_failures(record)


def training_row(record: Dict[str, Any], system_message: str = "") -> Dict[str, Any]:
    """The provider-neutral training row of a record: the messages (the system
    message put back from ``system_message``, which must hash to the record's
    reference), the tools offered, and the target calls -- the model's tool
    calls with their real arguments, in order. Raises ``ValueError`` naming
    every gate the record fails, or when ``system_message`` does not match the
    record's system hash: a record that is not exportable, or whose system
    message cannot be put back, is never a row."""
    fails = gate_failures(record)
    if fails:
        raise ValueError("not a training row: gate(s) not met: " + ", ".join(fails))
    full = record.get("full") if isinstance(record.get("full"), dict) else {}
    ref = next((m.get("ref") for m in (full.get("messages") or [])
                if m.get("role") == "system" and "ref" in m), None)
    if ref is not None and system_digest(system_message) != ref:
        raise ValueError("not a training row: system message does not match its hash")
    messages: List[Dict[str, Any]] = []
    target: List[Dict[str, Any]] = []
    for msg in full.get("messages") or []:
        if msg.get("role") == "system" and "ref" in msg:
            messages.append({"role": "system", "content": str(system_message)})
            continue
        item = copy.deepcopy(msg)
        if item.get("role") == "assistant" and item.get("tool_calls"):
            target.extend(copy.deepcopy(item["tool_calls"]))
        messages.append(item)
    return {"schema": "training_row/1", "from_turn": record.get("turn"),
            "verified": copy.deepcopy(record.get("verified")),
            "messages": messages, "tools": copy.deepcopy(list(full.get("tools") or [])),
            "target_calls": target}


def example_from(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The saved example of a verified record: the question shape and the
    order of the entries used, never a figure. None unless the record is
    verified with a right path and its question is from the teaching set."""
    if not (exportable(record) and record.get("question_set") == "teaching"):
        return None
    steps: List[str] = []
    for rnd in record.get("rounds") or []:
        for call in rnd.get("calls") or []:
            entry = call.get("entry") or call.get("tool")
            if entry:
                steps.append(str(entry))
    return {"schema": "example/1", "from_turn": record.get("turn"),
            "verified": copy.deepcopy(record.get("verified")),
            "entries_in_order": steps, "ended": record.get("ended")}
