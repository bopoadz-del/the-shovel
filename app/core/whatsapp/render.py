"""A stored answer as phone messages.

Nothing is dropped or reworded: a table row becomes "column: value; column:
value", and marks a phone does not show are taken off. An answer longer than ``MOST``
messages goes as its opening and the whole of it in a file.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

from markdown_it import MarkdownIt
from markdown_it.rules_block import StateBlock, blockquote, fence, heading, hr, html_block, list_block
from markdown_it.rules_block.html_block import HTML_SEQUENCES

from app.lib.markdown_docx import cells_of

from app.lib.markdown_docx import CLOSES, OPENS

logger = logging.getLogger(__name__)

MOST = 4
SIZE = 3500

#: The line of rules under a table's head: for each column a run of "-", with ":" at its ends or not.
_RULES = re.compile(r"(?:\|[ \t]*)?:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*(?:\|[ \t]*)?")
#: What the page reads a line as before it reads it as a table's.
_SOONER = (fence, blockquote, hr, list_block, html_block, heading)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)(?:\s+#+)?\s*$")
#: Where a piece may end, the best first: where a part, a line, a sentence or a
#: phrase ends. A point after letters and before a figure ends no sentence ("No. 5").
_ENDS = (re.compile(r"\n\n"), re.compile(r"\n"), re.compile(r"(?:[!?؟]|(?<=[\d)\]*])\.|\.(?! ?\W?\d)) "), re.compile(r"[,;،؛] "))
#: A number, with the marks that group its digits or begin its decimals.
_NUMBER = re.compile(r"\d+(?:[.,٫٬]\d+)*")
_WORD = re.compile(r"\S+")
#: The rest reads the kinds of the characters (``_kinds``), not the characters.
_POWER = re.compile(r"(?<![Aad])A?a+d(?!d)")  # "m2": its digit is part of the word
_OWN = re.compile(r"(?:AA+|A?a+p|\$|m)[bo]* ?[bo]*$")  # what goes with the figure after it: a code, an abbreviation, money, a sign
_NEXT = re.compile(r"(?<=[smbo])(?:AA+|A*\$m?|A?a+p|m)b?$|(?<=[Aa])m$|(?<=a)(?:AA+|Aa+p)b?$|(?<=[sm])b$")  # the same, after the sign that divides
_WRITTEN_ON = re.compile(r"(?<=[smb])A?a+$")  # a word that the next figure is written onto: "+Rs" in "Rs735+Rs736"
_LEADS = re.compile(r"[bmo$]*(?:AA+|A*\$)?[bmo$]*|s")
#: Only where figures stand so close that they read as one longer than a piece:
#: a space or a comma that does not group three digits, then any, then the size.
_INSIDE = (re.compile(r" (?!\d{3}(?!\d))"), re.compile(r",(?!\d{3}(?!\d))"), re.compile(r" "), re.compile(r","))
_AHEAD = 64
#: Only where words begin and end: "__" inside a file's name, "**" of a power and a sign between two figures are not marks.
_BOLD = re.compile(rf"{OPENS}\*\*(?=\S)(.+?)(?<=\S)\*\*(?!\*){CLOSES}|(?<![\w])__(?=[^\s_])(.+?)(?<=[^\s_])__(?![\w])")
_LINES = re.compile(r"\r\n|\r|\n")
_QUOTE = re.compile(r"^\s*>(?:\s*>)*\s?")
#: ``[words](address)`` and an image's: a phone shows no link under words.
_LINK = re.compile(r"!?\[([^\[\]]+)\]\(\s*<?((?:[^\s()<>]|\([^\s()<>]*\))+)>?(?:\s+(?:\"([^\"]*)\"|'([^']*)'))?\s*\)")
#: What stands as it is, whatever marks are in it: code, and an address.
_CODE = re.compile(r"(`+)(?!`).+?(?<!`)\1(?!`)|[\ue000\ue001]")
_ADDRESS = re.compile(r"https?://[^\s<>*\ue000]+")
_KEPT = re.compile("\ue000(\\d+)\ue001")


def _line(state: StateBlock, at: int) -> str:
    """A line without the marks of what it stands in."""
    return state.src[state.bMarks[at] + state.tShift[at]:state.eMarks[at]]


def _sooner(state: StateBlock, at: int, end: int, breaks: bool) -> bool:
    """Whether the page reads this line as something else before it reads it
    as a table's: a quote, a list's point, a heading, a rule across, code, a
    tag. ``breaks``: the line would have to break into a paragraph, or into a
    table's head, and a point numbered other than 1, a point that says
    nothing and a tag alone on its line may not."""
    was = state.parentType
    # Said each time: the library leaves "paragraph" standing after it looked for a heading's underline.
    state.parentType = "paragraph" if breaks else "table"
    try:
        if any(rule(state, at, end, True) for rule in _SOONER):
            return True
        return not breaks and bool(HTML_SEQUENCES[-1][0].search(_line(state, at)))
    finally:
        state.parentType = was


def _in_paragraph(state: StateBlock) -> bool:
    """Whether the line now looked at would continue a paragraph. The library
    leaves "paragraph" standing after it looked for a heading's underline, so
    it also says so when it only looks for a list's next point."""
    return state.parentType == "paragraph" and not (state.tokens and state.tokens[-1].type == "list_item_close")


def _after_code(state: StateBlock) -> bool:
    """Whether the line now read follows code that is set in from the margin.
    The page still has that code open, as it has a paragraph, so what may not
    break into a paragraph may not begin here."""
    return bool(state.tokens) and state.tokens[-1].type == "code_block"


def _page_table(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """A table as the page finds one, by the rules of the page's own reader
    and not this library's: a line of cells, under it a line of rules for as
    many columns, and every line after that until an empty one, one that
    leaves what the table stands in, or one the page reads as something else.
    The head needs no bar, and a bar after two backslashes divides. The head
    of a table in a list's point may stand left of the point; the rules may
    not. A line that follows a table and only leaves what that table stood
    in is no head."""
    _stops(state, start, end)
    under = start + 1
    if under >= end or state.sCount[start] - state.blkIndent >= 4 or not 0 <= state.sCount[under] - state.blkIndent < 4:
        return False
    rules = _line(state, under)
    if not _RULES.fullmatch(rules) or not ("|" in rules or ":" in rules):
        return False
    if len(cells_of(_line(state, start))) != len(re.findall(r"-+", rules)):
        return False
    last, depth, tokens = state.env.get(_AFTER, (None, 0, 0))
    if last == start and state.level < depth and not any(token.nesting == 1 for token in state.tokens[tokens:]):
        return False
    # Whether it breaks into a paragraph is known when the paragraph is read, and holds when the table then is,
    # also for a table in a quote or a point that opened on that line.
    breaks = start in (state.env.get(_HEAD), state.env.get(_BROKEN)) or (silent and _in_paragraph(state)) or _after_code(state)
    if _sooner(state, start, end, breaks) or _sooner(state, under, end, True):
        return False
    if silent:
        if breaks:
            state.env[_HEAD] = start
        # A head that stands further left is read with what the rules under it stand in.
        state.sCount[start] = max(state.sCount[start], state.blkIndent)
        return True
    at = under + 1
    while at < end and not state.isEmpty(at) and 0 <= state.sCount[at] - state.blkIndent < 4 and not _sooner(state, at, end, False):
        at += 1
    token = state.push("table_open", "table", 1)
    token.map = [start, at]
    # For each row but the line of rules, where its own words begin in its line.
    token.meta = {"rows": [(n, state.bMarks[n] + state.tShift[n] - state.src.rfind("\n", 0, state.bMarks[n] + state.tShift[n]) - 1)
                           for n in range(start, at) if n != under]}
    state.push("table_close", "table", -1)
    state.env[_AFTER] = (at, state.level, len(state.tokens))
    state.line = at
    return True


def _stops(state: StateBlock, start: int, end: int) -> None:
    """How far each line's own words stand from the line's beginning, which is
    what a tab is measured from. The library counts it from the innermost
    quote only, so a tab in a quote in a quote stops in the wrong place: it
    is counted again for the lines of such a quote, once, when its first line is read."""
    inner = state.env.get(_QUOTES, 0) > 1 and bool(state.tokens) and state.tokens[-1].type == "blockquote_open"
    for n in range(start, end if inner else start):
        state.bsCount[n] = len(state.src[state.src.rfind("\n", 0, state.bMarks[n]) + 1:state.bMarks[n]].expandtabs(4))


def _quote(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """A quote as the library reads one, but that it ends before a line set in
    by four or more: the mark of a quote does not stand that far in.
    Remembered: the line on which a quote breaks into a paragraph, or into
    code that is set in, which the page still has open."""
    # Only where the line stays in what the paragraph stands in: one that leaves it ends the paragraph first.
    if (not silent and _after_code(state)) or (
            silent and _in_paragraph(state) and state.sCount[start] >= state.blkIndent and blockquote(state, start, end, True)):
        state.env[_BROKEN] = start
    end = end if silent else next(
        (n for n in range(start + 1, end) if state.sCount[n] - state.blkIndent >= 4 and not state.isEmpty(n)), end)
    state.env[_QUOTES] = state.env.get(_QUOTES, 0) + (not silent)
    try:
        return blockquote(state, start, end, silent)
    finally:
        state.env[_QUOTES] -= not silent


def _list(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """A list as the library reads one. On the page what opens on a line that
    breaks into a paragraph, or into code that is set in, breaks into it too:
    a point is none there when it is numbered other than 1 or says nothing,
    also a point inside a quote or a point that opens on that line."""
    if (not silent and _after_code(state)) or (
            silent and _in_paragraph(state) and state.sCount[start] >= state.blkIndent and list_block(state, start, end, True)):
        state.env[_BROKEN] = start
    if not silent and state.env.get(_BROKEN) == start:
        was, state.parentType = state.parentType, "paragraph"
        try:
            if not list_block(state, start, end, True):
                return False
        finally:
            state.parentType = was
    return list_block(state, start, end, silent)


_AFTER, _BROKEN, _HEAD, _QUOTES = "after a table", "something broke in", "a head broke in", "quotes"
#: How the page reads an answer: which of its lines are code, and which a table.
_PAGE = MarkdownIt("commonmark")
_PAGE.block.ruler.before("code", "page_table", _page_table, {"alt": ["paragraph", "reference"]})
_PAGE.block.ruler.at("blockquote", _quote, {"alt": ["paragraph", "reference", "blockquote", "list"]})
_PAGE.block.ruler.at("list", _list, {"alt": ["paragraph", "reference", "blockquote"]})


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
    """A table's lines, the first after the marks of what it opens in, the
    others under it: a quote's mark is repeated, a point's is not."""
    under = "".join(mark if mark == ">" else " " for mark in point)
    return [f"{under if n else point}{_plain(row)}" for n, row in enumerate(_table(table))]


def _read(lines: Sequence[str]) -> Tuple[Dict[int, int], Dict[int, Tuple[int, str, List[List[str]]]]]:
    """What the page makes of the answer, read once and by the page's rules,
    not by the look of a line: the lines it shows as code, each with the
    number of quotes it stands in, and for each table, wherever it stands,
    its first line: the line after its last, the marks before its first row,
    and the cells of its rows."""
    code: Dict[int, int] = {}
    tables: Dict[int, Tuple[int, str, List[List[str]]]] = {}
    quotes = 0
    try:
        # The line's end after the last line: without it the reader fails on an answer that ends in a quote's mark.
        tokens = _PAGE.parse("\n".join(lines) + "\n")
    except Exception as exc:  # noqa: BLE001 -- a fault in the reader never loses an answer; its words are not logged
        logger.warning("an answer's blocks could not be read (%s); its tables go as they were typed", type(exc).__name__)
        return code, tables
    for token in tokens:
        if token.type in ("blockquote_open", "blockquote_close"):
            quotes += token.nesting
        elif token.map and token.type in ("fence", "code_block"):
            code.update(dict.fromkeys(range(*token.map), quotes))
        elif token.type == "table_open":
            rows = token.meta["rows"]
            tables[token.map[0]] = (token.map[1], lines[rows[0][0]][:rows[0][1]], [cells_of(lines[n][at:]) for n, at in rows])
    return code, tables


def as_text(markdown: str) -> str:
    # Divided where the page ends a line and nowhere else: not at a form feed or a line separator inside a cell.
    lines = _LINES.split(markdown or "")
    code, tables = _read(lines)
    return "\n".join(_said(list(lines), 0, len(lines), lines, code, tables)).strip()


def _said(texts: List[str], at: int, end: int, lines: Sequence[str], code: Dict[int, int],
          tables: Dict[int, Tuple[int, str, List[List[str]]]]) -> List[str]:
    """The lines from ``at`` to ``end`` as a phone shows them. ``texts`` are
    the answer's lines (``lines``) without the quotes' marks taken off so far:
    what stands in a quote is read as it would be with no mark before it.
    Where the code and the tables are is known from the one reading of the
    whole answer, and is not looked for again in a line."""
    out: List[str] = []

    def here(n: int) -> bool:
        """Whether the code or the table at this line is read now, and not inside a quote whose mark opens the line."""
        if n in tables:
            return not all(_QUOTE.match(text) for text in texts[n:tables[n][0]])
        return n in code and (lines[n][:len(lines[n]) - len(texts[n])].count(">") >= code[n] or not _QUOTE.match(texts[n]))

    while at < end:
        line = texts[at]
        if at in tables and here(at):
            last, before, rows = tables[at]
            point = before[len(lines[at]) - len(line):]
            out += _written(rows, point if point.strip() else "")
            at = last
            continue
        if here(at):
            out.append(line)
            at += 1
            continue
        at += 1
        if _QUOTE.match(line):
            first = at - 1
            texts[first] = _QUOTE.sub("", line)
            while at < end and _QUOTE.match(texts[at]) and not here(at):
                texts[at] = _QUOTE.sub("", texts[at])
                at += 1
            out += [f"> {told}" for told in "\n".join(_said(texts, first, at, lines, code, tables)).strip().split("\n")]
            continue
        heading = _HEADING.match(line)
        out.append(f"*{_plain(heading.group(1), '')}*" if heading and heading.group(1) else _plain(line))
    return out


def _kinds(text: str) -> str:
    """The kind of each character, as Unicode gives it: d a digit, A a capital,
    a another letter, $ a currency, m a sign of mathematics or a dash, o what
    opens, b the mark of bold, p a point, s another sign."""
    def kind(at: int, c: str) -> str:
        if c.isspace() or c.isdecimal():
            return " " if c.isspace() else "d"
        if c == "x" and not text[at + 1:at + 2].islower() and (text[at + 1:at + 2].strip() or not text[at - 1:at].isalpha()):
            return "s"  # between two figures it is a sign
        if c.isalpha():
            return "A" if c.isupper() else "a"
        what = unicodedata.category(c)
        return {"*": "b", ".": "p"}.get(c) or {"Sc": "$", "Sm": "m", "Pd": "m", "Ps": "o", "Pi": "o"}.get(what) \
            or ("a" if what[0] in "MN" else "s")

    found = "".join(kind(at, c) for at, c in enumerate(text))
    return _POWER.sub(lambda m: m.group(0)[:-1] + "a", found)


def _beside(held: str) -> int:
    """Where two figures divide that have ``held`` between them and no space:
    after the sign, else after the unit of the first."""
    follows = _NEXT.search(held) or _WRITTEN_ON.search(held)
    if follows:
        return follows.start()
    if re.search("[Aa]", held):
        return 0 if re.fullmatch("AA+[bo]*", held) else len(held)
    sign = re.search(r"(?:s|b+|m)", held)
    return sign.end() if sign else 0


def _quantities(text: str) -> Tuple[List[int], List[int], List[int], List[int]]:
    """Where a piece may end by its words and figures: between two words,
    before the next quantity, at a sign between two figures with no space, and
    where only letters stand between them. Never between a number and the word
    beside it: of two figures with one word between them it is the first's,
    unless that one has its own before it ("5 mm 6 mm", "SAR 5 SAR 6")."""
    kinds = _kinds(text)
    figures = [m for m in _NUMBER.finditer("".join("a" if k == "a" else c for c, k in zip(text, kinds)))]
    words: List[int] = []
    before: List[int] = []
    signs: List[int] = []
    letters: List[int] = []
    edges = [(0, figures[0].start())] if figures else []
    edges += [(a.end(), b.start()) for a, b in zip(figures, figures[1:])] + [(figures[-1].end() if figures else 0, len(text))]
    own = False  # whether the figure before has what goes before it
    for n, (start, end) in enumerate(edges):
        held = kinds[start:end]
        first, final = bool(figures) and n == 0, n == len(edges) - 1
        found = [m.span() for m in _WORD.finditer(held)]
        if " " not in held:
            at = _beside(held)
            if not first and not final:
                (signs if re.search("[smb$]", held) or not held.islower() else letters).append(start + at)
            own = bool(_OWN.search(held[0 if first else at:]))
            continue
        spaces = [m.end() for m in re.finditer(" +", held)]
        left, right = held[:held.index(" ")], held[held.rindex(" ") + 1:]
        inner = [held[a:b] for a, b in found if a >= spaces[0] and b < spaces[-1]]
        if first or final or len(inner) > 1:
            for at in spaces[0 if first or not figures else 1:len(spaces) if final else -1]:
                a, b = held[:at].split()[-1:], held[at:].split()[:1]
                (words if re.search("[Aa]", "".join(a)) and re.search("[Aa]", "".join(b)) else before).append(start + at)
        else:
            whole = inner[0] if inner else left
            base = spaces[0] if inner else 0
            follows = _NEXT.search(whole)
            if follows:
                before.append(start + base + follows.start())
            elif inner and own and _OWN.search(whole) and not re.search(r"[A$]", right):
                before.append(start + spaces[0])
            elif not _LEADS.fullmatch(right):
                before.append(start + spaces[-1] + _beside(right))
            elif held != " " or not (re.fullmatch(r"\d{1,3}", figures[n - 1].group(0)) and re.match(r"\d{3}(?!\d)", text[end:])):
                before.append(start + spaces[-1])
        cut_at = max((at for at in before if at > start), default=start) - start
        own = bool(_OWN.search(held[cut_at:].rstrip()))
    return words, before, signs, letters


def _end(rest: str, size: int) -> int:
    """Where the piece that begins ``rest`` ends: at the best end there is in
    its last two thirds, never between a figure and what belongs to it."""
    def last(ends: Sequence[int]) -> int:
        return max((at for at in ends if size // 3 <= at <= size), default=0)

    def after(marks: Sequence["re.Pattern[str]"]) -> int:
        return next((at for mark in marks if (at := last([m.end() for m in mark.finditer(rest, 0, size + _AHEAD)]))), 0)

    return after(_ENDS) or next(filter(None, map(last, _quantities(rest[:size + _AHEAD]))), 0) or after(_INSIDE)


def cut(text: str, size: int = SIZE) -> List[str]:
    """``text`` in pieces of at most ``size``, cut where a line ends, else
    where a word does: never inside a figure, but one longer than a piece."""
    out: List[str] = []
    rest = text.strip()
    while len(rest) > size:
        at = _end(rest, size) or size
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
