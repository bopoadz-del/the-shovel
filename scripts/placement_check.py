"""Placement check: the countable placement lines on the model's assembled input.

For each turn (no hat, and each hat worn; no project open) the input is
built by the product's own code with no model call -- the system message
(``context.system_message``) and the tool schemas offered (``tools.offered``)
-- and four things are counted:

* ``shares``: each named block's characters as a share of the whole input
  (system message plus the tool schemas as JSON). What no named block covers
  is listed as ``system message, unnamed``.
* ``positions``: for each approved item's part found whole in the input, the
  block it sits in and where inside that block it starts: ``first tenth``,
  ``last tenth`` or ``middle``.
* ``cut lines``: lines of the system message that end in the cut mark the
  product writes when it shortens a line (``…``, or ``...``), per block.
* ``lead``: the longest opening the system messages of all turns share,
  byte for byte, and the block each turn first differs in; and whether the
  tool schemas are identical across turns.

No threshold is applied: the table reports, the reader rules.

Run: ``python scripts/placement_check.py [--json OUT] [--markdown OUT]``
(``CEREBRUM_VIRGIN=false CEREBRUM_DOMAIN_KITS=construction`` for the
production block profile; ``RAG_EMBEDDING_MODEL=fake`` needs no download).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import reach_table  # noqa: E402

#: The marks a shortened line ends with.
CUT_MARKS = ("…", "...")
UNNAMED = "system message, unnamed"
TOOLS = "tool schemas"


def spans(text: str, blocks: List[Tuple[str, str]]) -> List[Tuple[int, int, str]]:
    """(start, end, name) of each named block found verbatim in ``text``."""
    out = []
    for name, block in blocks:
        block = (block or "").strip()
        at = text.find(block) if block else -1
        if at >= 0:
            out.append((at, at + len(block), name))
    return sorted(out)


def shares(system: str, tool_text: str, named: List[Tuple[int, int, str]]) -> List[Dict[str, Any]]:
    """Characters and share of the whole input per named block, the unnamed
    rest of the system message, and the tool schemas."""
    total = len(system) + len(tool_text)
    covered = [False] * len(system)
    rows = []
    for start, end, name in named:
        for i in range(start, end):
            covered[i] = True
        rows.append((name, end - start))
    rows.append((UNNAMED, covered.count(False)))
    rows.append((TOOLS, len(tool_text)))
    return [{"block": name, "chars": n, "share": round(n / total, 4) if total else 0.0}
            for name, n in rows]


def position(at: int, start: int, end: int) -> str:
    """Where offset ``at`` starts inside the block ``[start, end)``."""
    size = end - start
    if size <= 0 or not start <= at < end:
        raise ValueError(f"offset {at} is not inside [{start}, {end})")
    rel = (at - start) / size
    if rel < 0.1:
        return "first tenth"
    if rel >= 0.9:
        return "last tenth"
    return "middle"


def place(part: str, system: str, named: List[Tuple[int, int, str]],
          tools: List[Tuple[str, str]]) -> Tuple[str, str]:
    """(block, position) of one part's whole text; ("-", "absent") if not whole."""
    want = reach_table.norm(part)
    if not want:
        return "-", "absent"
    flat, offsets = _flatten(system)
    at = flat.find(want)
    if at >= 0:
        raw = offsets[at]
        inside = [s for s in named if s[0] <= raw < s[1]]
        if inside:
            start, end, name = min(inside, key=lambda s: s[1] - s[0])
            return name, position(raw, start, end)
        return UNNAMED, position(raw, 0, len(system))
    for name, body in tools:
        at = body.find(want)
        if at >= 0:
            return f"tool {name}", position(at, 0, len(body))
    return "-", "absent"


def _flatten(text: str) -> Tuple[str, List[int]]:
    """``text`` with each whitespace run made one space and the ends
    stripped, and for each kept character its offset in ``text``."""
    out: List[str] = []
    offsets: List[int] = []
    gap = False
    for i, ch in enumerate(text):
        if ch.isspace():
            gap = bool(out)
            continue
        if gap:
            out.append(" ")
            offsets.append(i)
            gap = False
        out.append(ch)
        offsets.append(i)
    return "".join(out), offsets


def cut_lines(system: str, named: List[Tuple[int, int, str]]) -> Dict[str, int]:
    """Lines that end in a cut mark, counted per block (``total`` too)."""
    counts: Dict[str, int] = {"total": 0}
    at = 0
    for line in system.split("\n"):
        if line.rstrip().endswith(CUT_MARKS):
            inside = [s for s in named if s[0] <= at < s[1]]
            name = min(inside, key=lambda s: s[1] - s[0])[2] if inside else UNNAMED
            counts[name] = counts.get(name, 0) + 1
            counts["total"] += 1
        at += len(line) + 1
    return counts


def lead(turns: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The opening every turn's system message shares byte for byte, the
    block each turn first differs in, and whether the tool schemas match."""
    texts = [t["system"] for t in turns.values()]
    common = os.path.commonprefix(texts) if texts else ""
    n = len(common)
    differs = {}
    for name, turn in turns.items():
        if n >= len(turn["system"]):
            differs[name] = "(no difference)" if all(len(t) == n for t in texts) else "(ends inside the lead)"
            continue
        inside = [s for s in turn["named"] if s[0] <= n < s[1]]
        differs[name] = min(inside, key=lambda s: s[1] - s[0])[2] if inside else UNNAMED
    tool_texts = {t["tool_text"] for t in turns.values()}
    return {"shared_chars": n, "first_differs_in": differs,
            "tools_identical": len(tool_texts) <= 1}


def turn_input(hat: Optional[str], agent: Any, disciplines: List[str]) -> Dict[str, Any]:
    """What one turn with ``hat`` (no project open) hands the model, raw."""
    from app.agents.driver import catalogue, context, kernel_packs, tools

    system = context.system_message(None, None, hat)["content"]
    blocks = [("standing rules", context.standing_rules()), ("catalogue index", catalogue.index_block()),
              ("export note", context.answer_export_capability_note())]
    try:
        for kid in kernel_packs.load():
            blocks.append((f"chains {kid}", context.pack_chains(kid)))
    except kernel_packs.KernelPackError:
        pass
    for d in disciplines:
        blocks.append((f"hat guidance {d}", context.hat_guidance(d) or ""))
    offered = tools.offered(agent, None, hat, disciplines)
    names = [(t.get("function") or {}).get("name", "?") for t in offered]
    per_tool = [(name, reach_table.norm(" \n ".join(reach_table._leaves(t)))) for name, t in zip(names, offered)]
    return {"system": system, "named": spans(system, blocks), "tools": per_tool,
            "tool_text": json.dumps(offered, ensure_ascii=False, sort_keys=True, default=str)}


def report(turns: Dict[str, Dict[str, Any]], items: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"turns": {}, "positions": [], "lead": lead(turns)}
    for name, turn in turns.items():
        out["turns"][name] = {"shares": shares(turn["system"], turn["tool_text"], turn["named"]),
                              "cut_lines": cut_lines(turn["system"], turn["named"])}
    for item in items:
        for label, text in item["parts"]:
            row = {"item": item["id"], "part": label}
            for name, turn in turns.items():
                row[name] = "{} / {}".format(*place(text, turn["system"], turn["named"], turn["tools"]))
            out["positions"].append(row)
    return out


def markdown(rep: Dict[str, Any], head: str) -> str:
    lines = [f"# Placement check ({head})", ""]
    for name, t in rep["turns"].items():
        lines += [f"## {name}", "", "| block | chars | share |", "|---|---|---|"]
        lines += [f"| {r['block']} | {r['chars']} | {r['share']:.2%} |" for r in t["shares"]]
        lines += ["", "cut lines: " + ", ".join(f"{k} {v}" for k, v in t["cut_lines"].items()), ""]
    ld = rep["lead"]
    lines += ["## lead", "", f"shared opening: {ld['shared_chars']} chars; tool schemas identical "
              f"across turns: {'yes' if ld['tools_identical'] else 'no'}", "",
              "| turn | first differs in |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in ld["first_differs_in"].items()]
    turn_names = list(rep["turns"])
    lines += ["", "## positions (block / where in it)", "",
              "| item | part | " + " | ".join(turn_names) + " |",
              "|---|---|" + "---|" * len(turn_names)]
    for r in rep["positions"]:
        lines.append(f"| {r['item']} | {r['part']} | " + " | ".join(r[t] for t in turn_names) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", help="write the report as JSON here")
    ap.add_argument("--markdown", help="write the table as markdown here (default: stdout)")
    args = ap.parse_args(argv)
    from app.agents.driver import context
    from app.agents.runtime import Agent

    agent = Agent(name="placement-check", description="placement check", system_prompt="", allowed_blocks=[])
    disciplines = [h["discipline"] for h in context.hats()]
    turns = {"no hat": turn_input(None, agent, disciplines)}
    for d in disciplines:
        turns[d] = turn_input(d, agent, disciplines)
    rep = report(turns, reach_table.approved_items())
    head = os.environ.get("GITHUB_SHA") or os.popen("git rev-parse --short HEAD").read().strip() or "?"
    text = markdown(rep, f"head {head}; turns: {', '.join(turns)}; no project open, "
                         "project-open turns not checked")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, ensure_ascii=False)
    if args.markdown:
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
