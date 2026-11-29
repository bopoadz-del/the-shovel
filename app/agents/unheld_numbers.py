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
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

from markdown_it import MarkdownIt

#: A number written with an exponent ("4e2", "1.2E-3"): its own notation,
#: read whole, so "4e2" is 400 and never its mantissa 4.
_EXPONENT = re.compile(r"[eE][+-]?\d+(?![\w.])")
_EXPONENT_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?[eE][+-]?\d+(?![\w.])")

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


def bare_numbers(answer: str) -> List[str]:
    """Each bare number of ``answer``'s text, as written, in order; a number
    written with an exponent is read whole ("4e2")."""
    from app.agents.citation_provenance import _PROV_FIGURE_RE

    out: List[str] = []
    for run in answer_text(answer):
        for m in _PROV_FIGURE_RE.finditer(run):
            if m.group("pre") or m.group("post"):
                continue
            num = m.group("num").rstrip(",")  # "0," ends a clause, not a figure
            exponent = _EXPONENT.match(run, m.end("num"))
            out.append(num + exponent.group(0) if exponent and num == m.group("num") else num)
    return out


def _values(token: str) -> set:
    """The value of one bare number as written: "1,850" is 1850, "4e2" 400."""
    from app.core.llm_memory import figure_values

    if _EXPONENT_NUMBER.fullmatch(token):
        return {float(token.replace(",", ""))}
    return figure_values(token)


def evidence_values(messages: Iterable[Dict[str, Any]],
                    rag_sys_msg: Optional[Dict[str, Any]] = None) -> set:
    """Every figure the turn's evidence holds, by value. ``rag_sys_msg``: the
    passages injected for the turn on the path that injects them."""
    from app.agents.citation_provenance import build_evidence
    from app.core.llm_memory import figure_values

    held: set = set()
    for rec in build_evidence(rag_sys_msg, list(messages or []), tool_passages=True).records:
        for text in (rec.text or "", rec.source_name or ""):
            held |= figure_values(text)
            held |= {float(t.replace(",", "")) for t in _EXPONENT_NUMBER.findall(text)}
    return held


def unheld(answer: str, messages: Iterable[Dict[str, Any]],
           rag_sys_msg: Optional[Dict[str, Any]] = None) -> List[str]:
    """The bare numbers of ``answer`` whose value no evidence record holds,
    as written, in order. The exit check records a failure here as not
    checked, never as nothing found."""
    numbers = bare_numbers(answer)
    if not numbers:
        return []
    held = evidence_values(messages, rag_sys_msg)
    return [n for n in numbers if not (_values(n) & held)]
