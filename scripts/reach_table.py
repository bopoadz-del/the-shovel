"""Reach table: every approved teaching item and where it sits in the model's input.

An item is approved data written for the model: a catalogue file's hints
(``catalogue/<formulas|kernels|knowledge|rag>/*.json``, ``hints.approved``)
or a kernel pack line (``catalogue_packs/*.json``: a formula, knowledge,
skill or chain line with ``approved``). Each item is cut into its parts (its
purpose, each neighbour's difference, its when-not words, each question
kind's words, each output meaning, each link's words, its worked example; a
chain's purpose and each step), and each part is looked for in what the
driver hands the model, built by the product's own code with no model call:

* ``system``: every system message a turn starts with
  (``context.messages``) with no hat and with every hat worn, no project
  open; with ``--project`` the same turns with that project open (its
  profile, notes index and memory block, read only); and the working
  sheet's note as the loop hands it back on each ``--sheet-rounds`` round;
* ``tools``: the tool schemas offered (``tools.offered``), same turns;
* ``lookup``: what ``catalogue_lookup`` returns when the model names the
  item's id; for a chain, the id of the kernel whose pack holds it.

A part is ``whole`` where its text (whitespace collapsed) is found entire,
``cut`` where only its opening words are, and absent otherwise. The section
of the system message it sits in is named from the blocks the message is
built from. An approved pack line the product does not send because it is
stale (its fingerprint no longer matches) is listed as ``stale``; the table
reports what reaches, it does not judge.

Run: ``python scripts/reach_table.py [--json OUT] [--markdown OUT]``
(``CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`` for the
production block profile; ``RAG_EMBEDDING_MODEL=fake`` needs no download).

``--as-if-stage N [--kernel <id>]`` reads the packs with every line whose
``stage`` is N or less switched on, in memory only (``as_if_stage``): no pack
file is written and no line is approved. Every pack line, shipped or as if,
is cut into all its words (also when_not, fed_by, feeds, question kinds, steps, done_when,
refusals, example), so a word the product does not send shows as absent.
With ``--kernel`` only that pack is switched and listed. The input size of
each turn (system messages and tool schemas, in characters) is printed as
shipped and as if. A line with no ``stage`` (a chain) is not switched.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: The opening of a part, in characters, that marks it as ``cut`` when the
#: whole text is not found.
OPENING = 40

#: The kind each catalogue file directory and each pack part teaches.
FILE_KIND = {"formula": "formula", "kernel": "kernel", "knowledge": "knowledge", "rag": "rag"}
PACK_KIND = {"formulas": "formula", "knowledge": "knowledge", "skills": "skill", "chains": "kernel"}

#: Pack parts that may hold teaching; a part that is also one of the
#: product's line parts (``kernel_packs.LINE_PARTS``) is read as a line part,
#: the others only as if a stage were on.
STAGED_ONLY = {"rag": "rag", "craft": "craft"}


def norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


# -- the items ----------------------------------------------------------------------

def file_parts(doc: Dict[str, Any]) -> List[Tuple[str, str]]:
    """A catalogue file's approved hints as (label, text) parts."""
    from app.agents.driver import catalogue_files

    hints = doc["hints"]
    parts = [("purpose", hints.get("purpose") or "")]
    for n in hints.get("not_to_be_confused_with") or []:
        parts.append((f"neighbour {n['id']}", n["difference"]))
    if hints.get("when_not"):
        parts.append(("when_not", hints["when_not"]))
    for q in hints.get("question_kinds") or []:
        parts.append((f"question kind {q.get('kind', '?')} ({q['role']})", q["how"]))
    for name, words in (hints.get("output_meaning") or {}).items():
        parts.append((f"output {name}", words))
    for link in hints.get("links") or []:
        parts.append((f"link {link['role']} {link['id']}", link.get("how") or ""))
    for shown in catalogue_files.example_shown(doc):
        for key in ("given", "result", "chain"):
            if shown.get(key):
                parts.append((f"example {key}", shown[key]))
    return [(label, text) for label, text in parts if norm(text)]


def pack_parts(part: str, line: Dict[str, Any]) -> List[Tuple[str, str]]:
    """A pack line as (label, text) parts; a chain as its purpose and steps."""
    from app.agents.driver import kernel_packs

    if part == "chains":
        rows = kernel_packs.chain_text(line).split("\n")
        return [("purpose", line["purpose"])] + [(r.strip().split(":")[0], r.strip()) for r in rows[1:]]
    parts = [("purpose", line.get("purpose") or "")]
    for n in line.get("not_to_be_confused_with") or []:
        parts.append((f"neighbour {n['id']}", n["difference"]))
    return [(label, text) for label, text in parts if norm(text)]


def line_words(line: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The words of a line beyond its purpose and neighbours, as parts.
    ``informs`` names ids only and has no words."""
    parts = [("text", line.get("text") or ""), ("when_not", line.get("when_not") or "")]
    for side in ("fed_by", "feeds"):
        parts += [(f"{side} {link['id']}", link["what"]) for link in line.get(side) or []]
    for name in ("question_kinds", "steps", "refusals"):
        parts += [(f"{name} {n}", words) for n, words in enumerate(line.get(name) or [])]
    parts.append(("done_when", line.get("done_when") or ""))
    parts += [(f"example {key}", words) for key, words in (line.get("example") or {}).items()
              if key in ("given", "result")]
    return [(label, text) for label, text in parts if norm(text)]


def switched(packs: Dict[str, Dict[str, Any]], stage: int,
             kernel: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """A copy of ``packs`` with every line of ``stage`` or less approved (of
    ``kernel``'s pack only, when named). The packs given are not changed. A
    line with no stage is left as it is."""
    out = copy.deepcopy(packs)
    for kernel_id, pack in out.items():
        if kernel and kernel_id != kernel:
            continue
        for value in pack.values():
            for line in value if isinstance(value, list) else []:
                if isinstance(line, dict) and "approved" in line and line.get("stage", stage + 1) <= stage:
                    line["approved"] = True
    return out


@contextlib.contextmanager
def as_if_stage(stage: int, kernel: Optional[str] = None):
    """While open, the product's own pack loader gives ``switched`` packs.
    The stored catalogue entries and teaching text are dropped on the way in
    and out, so neither state is served for the other. No file is written."""
    from app.agents.driver import catalogue, context, kernel_packs

    real = kernel_packs.load

    def load(root=None):
        return switched(real(root), stage, kernel)

    kernel_packs.load = load
    catalogue._CACHE.clear()
    context._TEACHING.clear()
    try:
        yield
    finally:
        kernel_packs.load = real
        catalogue._CACHE.clear()
        context._TEACHING.clear()


def approved_items(files: Optional[Dict[str, Dict[str, Any]]] = None,
                   packs: Optional[Dict[str, Dict[str, Any]]] = None,
                   basis: Optional[Dict[str, Dict[str, Any]]] = None,
                   every_word: bool = False) -> List[Dict[str, Any]]:
    """Every approved item, with its kind, source, id, state and parts. A
    pack line is checked for staleness against ``basis`` (the hinted
    entries by id, what a pack is stamped against). A line is cut into all
    its words (``pack_parts`` and ``line_words``): the product sends them
    all (``kernel_packs.line_text``). With ``every_word`` the
    ``STAGED_ONLY`` parts are listed too."""
    from app.agents.driver import catalogue, catalogue_files, kernel_packs

    files = catalogue_files.load() if files is None else files
    packs = kernel_packs.load() if packs is None else packs
    items: List[Dict[str, Any]] = []
    for entry_id in sorted(files):
        doc = files[entry_id]
        if not doc["hints"].get("approved"):
            continue
        items.append({"kind": FILE_KIND.get(doc["kind"], doc["kind"]), "source": "catalogue file",
                      "id": entry_id, "state": "approved", "entry": entry_id, "parts": file_parts(doc)})
    if basis is None:
        basis = {e["id"]: e for e in catalogue.hinted_entries()}
    for kernel_id in sorted(packs):
        pack = packs[kernel_id]
        let = set(kernel_packs.approved_lines(pack, basis))
        staged = tuple(p for p in STAGED_ONLY if p not in kernel_packs.LINE_PARTS) if every_word else ()
        for part in kernel_packs.LINE_PARTS + ("chains",) + staged:
            for line in pack.get(part) or []:
                if not line.get("approved"):
                    continue
                key = f"{part}/{line['id']}"
                parts = pack_parts(part, line)
                if part != "chains":
                    parts += line_words(line)
                items.append({"kind": PACK_KIND.get(part) or STAGED_ONLY[part], "source": f"pack {kernel_id}",
                              "id": key, "state": "approved" if part in staged or key in let else "stale",
                              "entry": kernel_id if part == "chains" or part in staged else line["id"],
                              "parts": parts})
    return items


# -- the model's input --------------------------------------------------------------

def _leaves(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _leaves(v)
    elif isinstance(value, list):
        for v in value:
            yield from _leaves(v)


def sections(text: str, blocks: List[Tuple[str, str]]) -> List[Tuple[int, int, str]]:
    """(start, end, name) of each named block found in ``text``."""
    out = []
    for name, block in blocks:
        block = norm(block)
        at = text.find(block) if block else -1
        if at >= 0:
            out.append((at, at + len(block), name))
    return out


def section_at(spans: List[Tuple[int, int, str]], at: int) -> str:
    inside = [s for s in spans if s[0] <= at < s[1]]
    return min(inside, key=lambda s: s[1] - s[0])[2] if inside else "system message"


#: The question a turn is built with. The memory block is chosen for the
#: question, so a run can name its own (``--question``); the table measures
#: where approved text sits, never what a question retrieves.
QUESTION = "What does this project need next?"


def turn_input(hat: Optional[str], agent: Any, disciplines: List[str],
               project: Optional[Tuple[str, Optional[str]]] = None,
               sheet_round: Optional[int] = None, question: str = QUESTION) -> Dict[str, Any]:
    """What one turn with ``hat`` hands the model before its first tool call:
    every system message ``context.messages`` builds (with ``project``, a
    (project id, user id) pair, open: its profile, its notes index and the
    memory block), and with ``sheet_round`` the working sheet's note as the
    loop hands it back on that round (``loop._sheet_note``, a fresh sheet)."""
    from app.agents.driver import catalogue, context, kernel_packs, tools

    project_id, user_id = project or (None, None)
    msgs = context.messages(question, None, project_id, user_id, hat)
    systems = [m["content"] for m in msgs if m.get("role") == "system"]
    blocks = [("standing rules", context.standing_rules()), ("table of contents", catalogue.master_table_block())]
    blocks += [("teaching, catalogue files", context.file_teaching()),
               ("teaching, kernel packs", context.pack_teaching())]
    for d in disciplines:
        blocks.append((f"hat guidance {d}", context.hat_guidance(d) or ""))
    if project_id:
        blocks.append(("project profile", context.project_profile(project_id, user_id)))
        blocks.append(("notes index", context.notes_index(project_id)))
        blocks += [("memory block", extra) for extra in systems[1:]]
    if sheet_round:
        from app.agents.driver import loop, sheet

        note = loop._sheet_note(sheet.new_sheet("reach-table", question), sheet_round, 0.0)
        systems.append(note)
        blocks.append((f"working sheet round {sheet_round}", note))
    system = norm(" \n ".join(systems))
    offered = tools.offered(agent, None, hat, disciplines)
    leaves = [(t.get("function") or {}).get("name", "?") for t in offered]
    tool_text = [(name, norm(" \n ".join(_leaves(t)))) for name, t in zip(leaves, offered)]
    size = sum(len(s) for s in systems) + len(json.dumps(offered, default=str))
    return {"system": system, "spans": sections(system, blocks), "tools": tool_text, "chars": size}


def parse_rounds(text: str, ceiling: int) -> List[int]:
    """Rounds named in ``text`` (comma separated; ``last`` is ``ceiling``),
    each once, in order. A round past the ceiling is never handed back by
    the loop, so naming one is an error."""
    rounds = sorted({ceiling if r.strip() == "last" else int(r) for r in text.split(",") if r.strip()})
    wrong = [r for r in rounds if not 1 <= r <= ceiling]
    if wrong:
        raise ValueError(f"rounds {wrong} are outside 1..{ceiling}")
    return rounds


def turns_for(agent: Any, disciplines: List[str], project: Optional[Tuple[str, Optional[str]]],
              rounds: List[int], question: str = QUESTION) -> Dict[str, Dict[str, Any]]:
    """Every turn the table reads, by name: no hat and each hat with no
    project open; the same with ``project`` open when one is given; and the
    working sheet on each of ``rounds`` (project open when one is given)."""
    hats: List[Optional[str]] = [None] + list(disciplines)
    turns: Dict[str, Dict[str, Any]] = {}
    for h in hats:
        turns[h or "no hat"] = turn_input(h, agent, disciplines, question=question)
    if project:
        for h in hats:
            turns[f"project open, {h or 'no hat'}"] = turn_input(h, agent, disciplines, project,
                                                                 question=question)
    for r in rounds:
        turns[f"sheet round {r}"] = turn_input(None, agent, disciplines, project, r, question)
    return turns


def find(text: str, turn: Dict[str, Any]) -> Tuple[str, str]:
    """(status, where) of one part's text in one turn's input."""
    want = norm(text)
    opening = want[:OPENING].rstrip()  # a cut line ends without the space it was cut at
    at = turn["system"].find(want)
    if at >= 0:
        return "whole", "system: " + section_at(turn["spans"], at)
    for name, body in turn["tools"]:
        if want in body:
            return "whole", f"tool {name}"
    at = turn["system"].find(opening)
    if at >= 0:
        return "cut", "system: " + section_at(turn["spans"], at)
    for name, body in turn["tools"]:
        if opening in body:
            return "cut", f"tool {name}"
    return "absent", "-"


def in_lookup(text: str, entry_id: Optional[str]) -> str:
    if not entry_id:
        return "n/a"
    from app.agents.driver import catalogue

    result = catalogue.lookup([entry_id])
    got = list(result.get("entries") or [])
    # A kernel's or sheet's teaching comes in whole parts: follow next.
    while result.get("next"):
        result = catalogue.lookup(result["next"]["ids"], from_part=result["next"]["from_part"])
        got += result.get("entries") or []
    body = norm(" \n ".join(_leaves(got)))
    want = norm(text)
    if want in body:
        return "whole"
    return "cut" if want[:OPENING].rstrip() in body else "absent"


def table(items: List[Dict[str, Any]], turns: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per part: where it reaches on each turn, and on lookup."""
    rows = []
    for item in items:
        for label, text in item["parts"]:
            found = {name: find(text, turn) for name, turn in turns.items()}
            statuses = {s for s, _ in found.values()}
            whole_on = [n for n, (s, _) in found.items() if s == "whole"]
            where = sorted({w for s, w in found.values() if s != "absent"})
            rows.append({
                "kind": item["kind"], "source": item["source"], "id": item["id"], "state": item["state"],
                "part": label, "chars": len(norm(text)),
                "every_turn": ("whole" if statuses == {"whole"} else
                               "cut" if "absent" not in statuses and statuses <= {"whole", "cut"} else
                               "absent" if statuses == {"absent"} else "some turns"),
                "whole_on": whole_on if len(whole_on) < len(turns) else ["every turn"],
                "where": where,
                "lookup": in_lookup(text, item["entry"]),
            })
    return rows


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for r in rows:
        k = out.setdefault(r["kind"], {"parts": 0, "whole": 0, "cut": 0, "absent": 0, "some turns": 0,
                                       "lookup whole": 0})
        k["parts"] += 1
        k[r["every_turn"]] += 1
        k["lookup whole"] += r["lookup"] == "whole"
    return out


def markdown(rows: List[Dict[str, Any]], items: List[Dict[str, Any]], head: str) -> str:
    out = [f"# Reach table ({head})", "",
           f"Approved items: {len(items)} ({sum(i['state'] == 'stale' for i in items)} stale); parts: {len(rows)}.",
           "", "| kind | parts | whole every turn | cut | absent | some turns only | whole on lookup |",
           "|---|---|---|---|---|---|---|"]
    for kind, s in sorted(summary(rows).items()):
        out.append(f"| {kind} | {s['parts']} | {s['whole']} | {s['cut']} | {s['absent']} | "
                   f"{s['some turns']} | {s['lookup whole']} |")
    out += ["", "| kind | source | item | state | part | chars | every turn | whole on | where | lookup |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in (
            r["kind"], r["source"], r["id"], r["state"], r["part"], r["chars"], r["every_turn"],
            ", ".join(r["whole_on"]) or "-", "; ".join(r["where"]) or "-", r["lookup"])) + " |")
    return "\n".join(out) + "\n"


def stage_notes(before: Dict[str, Dict[str, Any]], after: Dict[str, Dict[str, Any]],
                packs: Dict[str, Dict[str, Any]], kernel: Optional[str] = None) -> str:
    """The input size of each turn as shipped and as if, and the chains left
    off because they are unapproved and carry no stage."""
    out = ["", "## Input size per turn (characters: system messages and tool schemas)", "",
           "| turn | as shipped | as if |", "|---|---|---|"]
    out += [f"| {name} | {before[name]['chars']} | {turn['chars']} |" for name, turn in after.items()]
    left = [f"{kid} {c['id']}" for kid, pack in sorted(packs.items()) if not kernel or kid == kernel
            for c in pack.get("chains") or [] if not c.get("approved")]
    out += ["", f"Chains not switched on (unapproved, no stage): {len(left)}"
            + (f" ({'; '.join(left)})" if left else "") + "."]
    return "\n".join(out) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="write the rows as JSON here")
    ap.add_argument("--markdown", help="write the table as markdown here (default: stdout)")
    ap.add_argument("--project", help="also read every turn with this project open (read only)")
    ap.add_argument("--user", help="the user the project is opened as")
    ap.add_argument("--question", default=QUESTION, help="the question each turn is built with")
    ap.add_argument("--sheet-rounds", default="1,last",
                    help="working-sheet rounds to read, comma separated; 'last' is the round ceiling; "
                         "'' reads none")
    ap.add_argument("--as-if-stage", type=int, choices=(10, 50, 100),
                    help="read the packs with every line of this stage or less switched on, in memory")
    ap.add_argument("--kernel", help="with --as-if-stage: switch and list this pack only")
    args = ap.parse_args(argv)
    if args.kernel and args.as_if_stage is None:
        ap.error("--kernel needs --as-if-stage")
    from app.agents import driver
    from app.agents.driver import context, kernel_packs
    from app.agents.runtime import Agent

    agent = Agent(name="reach-table", description="reach table", system_prompt="", allowed_blocks=[])
    disciplines = [h["discipline"] for h in context.hats()]
    rounds = parse_rounds(args.sheet_rounds, driver.sheet_max_rounds())
    project = (args.project, args.user) if args.project else None
    stage, kernel = args.as_if_stage, args.kernel
    if kernel and ":" not in kernel:
        kernel = f"kernel:{kernel}"
    if kernel and kernel not in kernel_packs.load():
        ap.error(f"no pack of {kernel}")
    turns = turns_for(agent, disciplines, project, rounds, args.question)
    notes = ""
    with as_if_stage(stage, kernel) if stage is not None else contextlib.nullcontext():
        if stage is not None:
            shipped, turns = turns, turns_for(agent, disciplines, project, rounds, args.question)
        items = approved_items(every_word=stage is not None)
        if kernel:
            items = [i for i in items if i["source"] == f"pack {kernel}"]
        rows = table(items, turns)
        if stage is not None:
            notes = stage_notes(shipped, turns, kernel_packs.load(), kernel)
    head = os.environ.get("GITHUB_SHA") or os.popen("git rev-parse --short HEAD").read().strip() or "?"
    opened = "a project open" if project else "no project open (project-open turns not checked)"
    if stage is not None:
        opened += f"; AS IF stage {stage} were on for {kernel or 'every pack'}, in memory, nothing approved"
    text = markdown(rows, items, f"head {head}; turns: {', '.join(turns)}; {opened}") + notes
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"head": head, "turns": list(turns), "rows": rows}, f, indent=1)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
