"""A stored answer as phone messages.

Nothing is dropped or reworded: a table row becomes "column: value; column:
value", and marks a phone does not show are taken off. An answer longer than ``MOST``
messages goes as its opening and the whole of it in a file.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from markdown_it import MarkdownIt

logger = logging.getLogger(__name__)

MOST = 4
SIZE = 3500

_CELLS = re.compile(r"(?<!\\)\|")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$")
#: Where a piece may end, the best first. A space between two digits is inside
#: a figure, and is taken only where nothing else is left.
_ENDS = (re.compile(r"\n\n"), re.compile(r"\n"), re.compile(r"[.!?؟] "), re.compile(r"(?<!\d) | (?!\d)"), re.compile(r" "))
#: Only at the edge of a word: "__" inside a file's name and "**" of a power are not marks.
_BOLD = re.compile(r"(?<![\w*])\*\*(?=\S)(.+?)(?<=\S)\*\*(?![\w*])|(?<![\w])__(?=[^\s_])(.+?)(?<=[^\s_])__(?![\w])")
_QUOTE = re.compile(r"^\s*>(?:\s*>)*\s?")
#: The mark of a list's point. What belongs to the point stands below its words.
_POINT = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+")
#: ``[words](address)`` and an image's: a phone shows no link under words.
_LINK = re.compile(r"!?\[([^\[\]]+)\]\(\s*<?((?:[^\s()<>]|\([^\s()<>]*\))+)>?(?:\s+(?:\"([^\"]*)\"|'([^']*)'))?\s*\)")
#: What stands as it is, whatever marks are in it: code, and an address.
_CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)|[\ue000\ue001]")
_ADDRESS = re.compile(r"https?://[^\s<>*\ue000]+")
_KEPT = re.compile("\ue000(\\d+)\ue001")
#: How the page reads an answer: which of its lines are code, and which a table.
_PAGE = MarkdownIt("commonmark").enable("table")


def _cells(line: str) -> List[str]:
    # A bar that closes the line leaves an empty cell after it, and an empty cell is never written.
    return [c.strip().replace("\\|", "|") for c in _CELLS.split(line.strip().removeprefix("|"))]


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


def _read(lines: Sequence[str]) -> Tuple[Set[int], Dict[int, int]]:
    """What the page makes of the answer: the lines it shows as code, and for
    each table its first line and the line after its last. Decided by the
    page's own rules and not by the look of one line. What stands in a quote
    is left out: it is read when the quote is, without its marks."""
    code: Set[int] = set()
    tables: Dict[int, int] = {}
    quoted = 0
    try:
        # The line's end after the last line: without it the reader fails on an answer that ends in a quote's mark.
        tokens = _PAGE.parse("\n".join(lines) + "\n")
    except Exception as exc:  # noqa: BLE001 -- a fault in the reader never loses an answer; its words are not logged
        logger.warning("an answer's blocks could not be read (%s); its tables go as they were typed", type(exc).__name__)
        return code, tables
    for token in tokens:
        if token.type in ("blockquote_open", "blockquote_close"):
            quoted += 1 if token.type == "blockquote_open" else -1
        elif not quoted and token.map and token.type in ("fence", "code_block"):
            code.update(range(*token.map))
        elif not quoted and token.map and token.type == "table_open":
            tables[token.map[0]] = token.map[1]
    # A line that opens a list point belongs to the list: a table begins on it only when the line of
    # rules stands under the point's words.
    return code, {first: end for first, end in tables.items()
                  if lines[first + 1].startswith(" " * len(_before(lines[first])))}


def _before(line: str) -> str:
    """What a table's first line stands after: the marks of the list points it
    opens, or nothing."""
    at = 0
    while found := _POINT.match(line[at:]):
        at += found.end()
    return line[:at]


def as_text(markdown: str) -> str:
    out: List[str] = []
    lines, at = (markdown or "").splitlines(), 0
    code, tables = _read(lines)
    while at < len(lines):
        line = lines[at]
        if at in code:
            out.append(line)
            at += 1
            continue
        if at in tables:
            point, rows = _before(line), lines[at:tables[at]]
            # The second line is the line of rules, which says nothing.
            out += _written([_cells(row[len(point):] if n == 0 else row) for n, row in enumerate(rows) if n != 1], point)
            at = tables[at]
            continue
        at += 1
        if _QUOTE.match(line):  # read as what it would be with no mark before it
            said = [_QUOTE.sub("", line)]
            while at < len(lines) and at not in code and at not in tables and _QUOTE.match(lines[at]):
                said.append(_QUOTE.sub("", lines[at]))
                at += 1
            out += [f"> {told}" for told in as_text("\n".join(said)).split("\n")]
            continue
        heading = _HEADING.match(line)
        out.append(f"*{_plain(heading.group(1), '')}*" if heading and heading.group(1) else _plain(line))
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
