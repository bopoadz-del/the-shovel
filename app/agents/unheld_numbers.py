"""Record only: the bare numbers of an answer that the turn's evidence does
not hold.

A bare number is one the figure check reads with no currency before it and
no unit after it (``citation_provenance._PROV_FIGURE_RE``) -- "278,900", a
row "10", the 2023 of a document code. The figure check skips such numbers.
This module counts them; it removes nothing and changes no answer. The exit
check writes what it finds to the turn's trace (the driver's DRIVER_TURN line
and end event; the other answer path's audit record), so the share of numbers no
evidence holds is measured on live turns before any rule acts on it.

What holds a number: the turn's whole evidence pool, read by
``citation_provenance.build_evidence`` -- the user's words, the retrieved
passages and the names of their documents, every tool result whole
(calculator results and their working, the sheet). A number is held when a
record's text holds the same value (``llm_memory.figure_values``: "1,850" and
"1850" are one figure). The arguments the model passed to a tool are its
own words, not evidence, and are not read.

The answer is read as markdown (markdown-it, CommonMark plus tables): an
ordered-list item's index is the answer's own structure, not text content,
so it is never counted. Link targets are not text either.

A citation's locator is not content either. A page or chunk the answer cites
("p. 4", "chunk=7", read by the exit check's own page and chunk tokens) is
held when an evidence record carries that page or chunk index, or when that page was shown to the model
as an image this turn (``sources.pages_shown``), and is recorded unheld as
written ("p. 9") when neither is so. A bracketed index marker
("[1]", "[2, 3]") points at a passage; it is the answer's structure, like a
list index, and is never counted.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

from markdown_it import MarkdownIt

#: A number written with an exponent ("4e2", "1.2E-3"): its own notation,
#: read whole, so "4e2" is 400 and never its mantissa 4, and the digits of
#: its exponent ("1.2E-3") are not a number of their own. A full stop after
#: it ends the sentence ("is 4e2."); only a full stop and a digit continue it.
_EXPONENT_END = r"(?!\w)(?!\.\d)"
_EXPONENT = re.compile(r"[eE][+-]?\d+" + _EXPONENT_END)
_EXPONENT_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?[eE][+-]?\d+" + _EXPONENT_END)

#: Token types whose ``content`` is text the reader sees.
_TEXT_TOKENS = ("text", "code_inline")
#: Block tokens that carry their text in ``content`` with no inline children.
_BLOCK_TEXT_TOKENS = ("fence", "code_block")

_PARSER: Optional[MarkdownIt] = None


def _parser() -> MarkdownIt:
    global _PARSER
    if _PARSER is None:
        _PARSER = MarkdownIt("commonmark").enable("table")
    return _PARSER


def answer_text(answer: str) -> List[str]:
    """The text runs of ``answer`` as the reader sees them: markdown syntax
    (list markers, emphasis marks, link targets) is not text."""
    runs: List[str] = []
    for token in _parser().parse(answer or ""):
        if token.type in _BLOCK_TEXT_TOKENS:
            runs.append(token.content)
        for child in token.children or ():
            if child.type in _TEXT_TOKENS:
                runs.append(child.content)
    return runs


def _locator_spans(run: str) -> List[tuple]:
    """``(start, end, kind, numbers)`` of each citation locator in ``run``:
    kind "page" or "chunk" (the exit check's own tokens), or "index" for a
    bracketed index marker."""
    from app.agents.answer_exit import _CHUNK_TOKEN_RE, _NUMS, _PAGE_TOKEN_RE, _numbers

    spans: List[tuple] = []
    for kind, pattern in (("page", _PAGE_TOKEN_RE), ("chunk", _CHUNK_TOKEN_RE),
                          ("index", re.compile(rf"\[\s*(?P<nums>{_NUMS})\s*\]"))):
        for m in pattern.finditer(run):
            spans.append((m.start(), m.end(), kind, _numbers(m.group("nums"))))
    return spans


def locators(answer: str) -> List[tuple]:
    """``(kind, written, numbers)`` of each page or chunk locator ``answer``
    cites, in order; index markers are left out (structure, not a claim)."""
    out: List[tuple] = []
    for run in answer_text(answer):
        for start, end, kind, nums in sorted(_locator_spans(run)):
            if kind != "index":
                out.append((kind, run[start:end].strip(), nums))
    return out


def bare_numbers(answer: str) -> List[str]:
    """Each bare number of ``answer``'s text, as written, in order; a number
    written with an exponent is read whole ("4e2"). A number inside a
    citation locator is not one (see ``locators``)."""
    from app.agents.citation_provenance import _PROV_FIGURE_RE

    out: List[str] = []
    for run in answer_text(answer):
        spans = _locator_spans(run)
        read_to = 0  # the end of the last exponent read: its digits are read
        for m in _PROV_FIGURE_RE.finditer(run):
            if m.start("num") < read_to:
                continue
            if m.group("pre") or m.group("post"):
                continue
            if any(start <= m.start("num") < end for start, end, _k, _n in spans):
                continue
            num = m.group("num").rstrip(",")  # "0," ends a clause, not a figure
            exponent = _EXPONENT.match(run, m.end("num"))
            if exponent and num == m.group("num"):
                read_to = exponent.end()
                num += exponent.group(0)
            out.append(num)
    return out


def _values(token: str) -> set:
    """The value of one bare number as written: "1,850" is 1850, "4e2" 400."""
    from app.core.llm_memory import figure_values

    if _EXPONENT_NUMBER.fullmatch(token):
        return {float(token.replace(",", ""))}
    return figure_values(token)


def _records(messages: Iterable[Dict[str, Any]],
             rag_sys_msg: Optional[Dict[str, Any]] = None) -> list:
    """The turn's evidence records. ``rag_sys_msg``: the passages injected
    for the turn on the path that injects them."""
    from app.agents.citation_provenance import build_evidence

    return build_evidence(rag_sys_msg, list(messages or []), tool_passages=True).records


def _values_of(records: Iterable[Any]) -> set:
    """Every figure the records hold, by value."""
    from app.core.llm_memory import figure_values

    held: set = set()
    for rec in records:
        for text in (rec.text or "", rec.source_name or ""):
            held |= figure_values(text)
            held |= {float(t.replace(",", "")) for t in _EXPONENT_NUMBER.findall(text)}
    return held


def unheld(answer: str, messages: Iterable[Dict[str, Any]],
           rag_sys_msg: Optional[Dict[str, Any]] = None) -> List[str]:
    """The bare numbers of ``answer`` whose value no evidence record holds,
    as written, in order; then each page or chunk locator no evidence record
    carries, as written. The exit check records a failure here as not
    checked, never as nothing found."""
    numbers = bare_numbers(answer)
    cited = locators(answer)
    if not numbers and not cited:
        return []
    messages = list(messages or [])
    records = _records(messages, rag_sys_msg)
    held = _values_of(records)
    out = [n for n in numbers if not (_values(n) & held)]
    from app.agents.driver.sources import pages_shown

    shown = {p["page"] for p in pages_shown([m for m in messages or [] if isinstance(m, dict)])}
    places = {"page": {r.page for r in records if r.page is not None} | shown,
              "chunk": {r.chunk_index for r in records if r.chunk_index is not None}}
    out += [written for kind, written, nums in cited if not set(nums) <= places[kind]]
    return out
