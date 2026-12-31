"""A stored answer as phone messages.

Nothing is dropped or reworded: a table row becomes "column: value; column:
value", and marks a phone does not show are taken off. An answer longer than ``MOST``
messages goes as its opening and the whole of it in a file.
"""
from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

MOST = 4
SIZE = 3500

_CELLS = re.compile(r"(?<!\\)\|")
_RULE = re.compile(r"^\s*:?-+:?\s*$")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$")
#: What ends a table on the page besides an empty line: another block begins.
_BLOCK = re.compile(r"^\s{0,3}(?:#{1,6}\s|>|[-*+]\s|\d{1,9}[.)]\s|```|~~~)")
#: Where a piece may end, the best first. A space between two digits is inside
#: a figure, and is taken only where nothing else is left.
_ENDS = (re.compile(r"\n\n"), re.compile(r"\n"), re.compile(r"[.!?؟] "), re.compile(r"(?<!\d) | (?!\d)"), re.compile(r" "))
#: Only at the edge of a word: "__" inside a file's name and "**" of a power are not marks.
_BOLD = re.compile(r"(?<![\w*])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![\w*])|(?<![\w])__(?=[^\s_])(.+?)(?<=[^\s_])__(?![\w])")
_QUOTE = re.compile(r"^\s*>(?:\s*>)*\s?")
#: The mark of a list's point. What belongs to the point stands below its words.
_POINT = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+")
_FENCE = re.compile(r"^\s*(```+|~~~+)")
#: ``[words](address)`` and an image's: a phone shows no link under words.
_LINK = re.compile(r"!?\[([^\[\]]+)\]\(\s*<?((?:[^\s()<>]|\([^\s()<>]*\))+)>?(?:\s+(?:\"([^\"]*)\"|'([^']*)'))?\s*\)")
#: What stands as it is, whatever marks are in it: code, and an address.
_CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)|[\ue000\ue001]")
_ADDRESS = re.compile(r"https?://[^\s<>*\ue000]+")
_KEPT = re.compile("\ue000(\\d+)\ue001")


def _cells(line: str) -> List[str]:
    line = line.strip().removeprefix("|")
    if line.endswith("|") and not line.endswith("\\|"):
        line = line[:-1]
    return [c.strip().replace("\\|", "|") for c in _CELLS.split(line)]


def _is_table(line: str, below: Optional[str]) -> bool:
    """The first line of a table as the page takes it: the line of rules with
    as many cells stands below it. The bars at the edges may be missing."""
    return below is not None and "|" in below and all(_RULE.match(c) for c in _cells(below)) \
        and len(_cells(line)) == len(_cells(below)) and not _BLOCK.match(line)


def _plain(line: str, mark: str = "*") -> str:
    """One line as a phone shows it: its bold in ``mark``, and the address of a
    link, with its name where it has one, after its words. What stands in code, and an address, is as it was."""
    kept: List[str] = []

    def keep(words: str) -> str:
        kept.append(words)
        return f"\ue000{len(kept) - 1}\ue001"

    def link(m: "re.Match[str]") -> str:
        words, address, name = m.group(1), m.group(2), m.group(3) or m.group(4)
        if name:
            return f"{words} ({name}: {keep(address)})"
        return words if back(words) == back(address) else f"{words} ({keep(address)})"

    def back(words: str) -> str:
        return _KEPT.sub(lambda m: back(kept[int(m.group(1))]), words)

    line = _LINK.sub(link, _CODE.sub(lambda m: keep(m.group(0)), line))
    line = _ADDRESS.sub(lambda m: keep(m.group(0)), line)
    return back(_BOLD.sub(lambda m: f"{mark}{m.group(1) or m.group(2)}{mark}", line))


def _named(head: str, cell: str) -> str:
    """A cell under its column's name, with a mark between: a name that ends
    in a digit and a figure after it would read as one figure."""
    return f"{head}{'' if head.endswith(':') else ':'} {cell}" if head else cell


def _table(rows: List[List[str]]) -> List[str]:
    """Each row on its own, every cell under the name of its column. The names
    that no row needed stand before them: nothing of a table is left out."""
    heads, body = rows[0], rows[1:]
    told = {i for row in body for i, cell in enumerate(row) if cell}
    out = ["; ".join(_named(heads[i] if i < len(heads) else "", cell) for i, cell in enumerate(row) if cell) for row in body]
    return [line for line in [" | ".join(h for i, h in enumerate(heads) if h and i not in told), *out] if line]


def _written(table: List[List[str]], point: str) -> List[str]:
    """A table's lines, the first after the mark of the point it stands in."""
    return [f"{' ' * len(point) if n else point}{_plain(row)}" for n, row in enumerate(_table(table))]


def as_text(markdown: str) -> str:
    out: List[str] = []
    table: List[List[str]] = []
    fence, point, lines, at = "", "", (markdown or "").splitlines(), 0
    while at < len(lines):
        line, below = lines[at], lines[at + 1] if at + 1 < len(lines) else None
        at += 1
        mark = _FENCE.match(line)
        if fence:
            out.append(line)
            if mark and mark.group(1).startswith(fence):
                fence = ""
            continue
        if table and line.strip() and not _BLOCK.match(line):
            table.append(_cells(line))
            continue
        out += _written(table, point) if table else []
        table = []
        if _QUOTE.match(line):  # read as what it would be with no mark before it
            said = [_QUOTE.sub("", line)]
            while at < len(lines) and _QUOTE.match(lines[at]):
                said.append(_QUOTE.sub("", lines[at]))
                at += 1
            out += [f"> {told}" for told in as_text("\n".join(said)).split("\n")]
            continue
        found = _POINT.match(line)
        point = found.group(0) if found and below is not None and below.startswith(" " * found.end()) else ""
        if _is_table(line[len(point):], below):
            table = [_cells(line[len(point):])]
            at += 1  # the line of rules says nothing
            continue
        if mark:
            fence = mark.group(1)
            out.append(line)
            continue
        heading = _HEADING.match(line)
        out.append(f"*{_plain(heading.group(1), '')}*" if heading and heading.group(1) else _plain(line))
    out += _written(table, point) if table else []
    return "\n".join(out).strip()


def cut(text: str, size: int = SIZE) -> List[str]:
    """``text`` in pieces of at most ``size``, cut where a line ends, else
    where a word does: never inside a figure."""
    out: List[str] = []
    rest = text.strip()
    while len(rest) > size:
        # Looked for one place further: whether an end is one is told by what follows it.
        at = next((ends[-1] for mark in _ENDS
                   if (ends := [m.end() for m in mark.finditer(rest, size // 3, size + 1) if m.end() <= size])), size)
        out.append(rest[:at].rstrip())
        rest = rest[at:].lstrip()
    return [*out, rest] if rest else out


def numbered(pieces: Sequence[str]) -> List[str]:
    return [f"({n}/{len(pieces)}) {p}" for n, p in enumerate(pieces, 1)] if len(pieces) > 1 else list(pieces)


def answer(markdown: str) -> Tuple[List[str], bool]:
    """The messages of an answer, and whether the whole of it goes in a file
    because these hold only its opening."""
    pieces = cut(as_text(markdown))
    if len(pieces) <= MOST:
        return numbered(pieces), False
    return [f"{pieces[0]}\n\nThis is the opening. The whole answer is in the file below."], True


def foot(sources: Sequence[str], project: str, url: str, size: int = SIZE) -> List[str]:
    """What ends an answer: the documents and pages, the project, and the chat.
    One message, or more of at most ``size`` where the documents are many."""
    lines = ["*Sources*", *(f"• {s}" for s in sources), ""] if sources else []
    return cut("\n".join([*lines, f"Project: {project}", *([url] if url else [])]), size)


def card(card: dict, size: int = SIZE) -> List[str]:
    """A card, whole: its title, rows and note, in pieces of at most ``size``."""
    rows = [f"*{head}:* {value}" for head, value in card.get("rows") or []]
    return cut("\n".join(filter(None, [f"*{card.get('title') or ''}*", *rows, card.get("note")])), size)


def hidden(address: Optional[str]) -> str:
    """An e-mail address as it is shown on a phone that is not yet proved."""
    name, _, host = (address or "").partition("@")
    return f"{name[:1]}***@{host}"
