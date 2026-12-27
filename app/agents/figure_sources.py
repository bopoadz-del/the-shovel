"""Where a figure comes from: the claim already made about it, checked by code.

The working sheet holds the claim. The model writes, on each given, what it was
read from; code writes each step. An answer's figure is therefore looked up on
the sheet first, and its source is the source of that given or step. Code
checks the claim against what the turn really holds. It never searches every
passage for the digits and credits the first one that has them.

One rule for every place that shows a source, in this order (``mark``):

1. the sheet: an exact number in the same kind of unit, before an exact number
   whose unit cannot be compared, before a rounded one;
2. the user's own words, number and unit together;
3. what a calculator, a workflow or a tool returned, number and unit together;
4. a passage the answer or a given names, number and unit together;
5. a document named on the figure's own line that holds the number bare (a
   table cell whose unit is in the heading);
6. the user's number or a tool's, written bare, at two or more digits;
7. what the model worked out itself, or a figure that rests on its assumption;
8. a page the model was shown as an image this turn, when the figure's own
   sentence, or the bracket that closes it, names that document and that
   page: read from the page, never checked against it (``shown_pages``);
9. nothing. The line says that no source was found.

``Holder`` is one thing that can own a figure; ``holders`` lists them for a
turn; ``origin_of`` settles a given; ``mark`` settles a figure of the answer.
"""
from __future__ import annotations

import functools
import json
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NamedTuple

from app.agents import citation_provenance as cp
from app.agents import provenance_trail as pt
from app.core.currencies import MONEY_CODE_BEFORE_NUMBER

Quantity = tuple[float, str]

_MONEY = re.compile(MONEY_CODE_BEFORE_NUMBER)

#: A number rounded to one digit, or written bare with one, fits almost
#: anything (1.4 reads "1 m", 6.1 reads "6 days"): it names no source.
MIN_DIGITS = 2

#: How well a held quantity is the figure written (``_fit``).
SAME_UNIT, SAME_HEAD, BARE, NUMBER_ONLY = 4, 3, 2, 1

#: The marks sheet.mark_given writes, by who holds the given.
CHECKED = {"user": "user", "note": "user", "passage": "passage", "entry": "tool",
           "run": "calculator", "tool": "tool", "step": "calculator",
           "own": pt.SOURCE_OWN, "page_image": pt.SOURCE_PAGE_IMAGE}


class Figure(NamedTuple):
    """A figure as written: each size it can be read at (a multiplier after the
    number gives a second one) with its decimals and unit."""

    forms: tuple[tuple[float, int, str], ...]
    word: str  # the word after the number when it is no unit the converter knows
    digits: int
    negative: bool = False


@dataclass
class Holder:
    """One thing of the turn that can own a figure."""

    kind: str  # a key of CHECKED
    entry: dict[str, Any]  # what the panel shows when it is the source
    names: tuple[str, ...] = ()  # what the platform itself calls it
    text: str = ""
    returned: tuple[Quantity, ...] | None = None  # a tool's own quantities; None: read from text
    record: Any = None

    @cached_property
    def loose(self) -> list[Quantity]:
        """Every number it holds with the unit written after it, "" for none."""
        if self.returned is not None:
            return list(self.returned)
        held = [(n, u) for n, u in cp._given_quantities(self.text) if u is not None]
        if self.kind == "note":
            # A note keeps a bare number; the answer may write it in the unit
            # a thousand times larger or smaller (2.5, written 2500 mm).
            held += [(n * by, u) for n, u in held if not u for by in (1000, 0.001)]
        return held

    @cached_property
    def written(self) -> list[Quantity]:
        """The numbers it holds with a unit, a currency or a multiplier."""
        if self.returned is not None:
            return list(self.returned)
        stated = [(-size if figure.negative else size, unit) for m, value in cp._figure_mentions(self.text)
                  for figure in [figure_at(self.text, m, value)] for size, _decimals, unit in figure.forms]
        return stated + [(n, u) for n, u in self.loose if cp._unit_kind(u)]

    @property
    def identity(self) -> str:
        return str(self.entry.get("doc_id") or self.entry.get("doc_name") or id(self))

    def states(self, figure: Figure, signed: bool = False) -> bool:
        """It holds this quantity: the number with its unit. ``signed``: with
        the figure's own sign, which a tool's figure must always have. In an
        answer's line a hyphen before a number is as often a dash as a minus,
        so against a text the size alone is compared unless it is asked for."""
        return any(_fit(figure, n, u) >= SAME_HEAD for n, u in self.written
                   if (n < 0) == figure.negative or not (signed or self.returned is not None))

    def holds(self, figure: Figure, signed: bool = False) -> bool:
        """It holds this number, with this unit or with none written."""
        return (any(_fit(figure, n, u) for n, u in self.loose
                    if (n < 0) == figure.negative or not (signed or self.returned is not None))
                or self.states(figure, signed))


# -- a figure and a held quantity ------------------------------------------

def _known(unit: str) -> bool:
    return cp._unit_kind(unit) is not None


def _label(unit: str) -> bool:
    """A unit that names no unit: a word the converter does not know, or the
    bare name of a kind of quantity ("count"), which a calculation puts on a
    result whatever was counted."""
    kind = cp._unit_kind(unit)
    return kind is None or kind[0] == unit.strip().lower()


def _heads(unit: str) -> list[str]:
    """What a unit counts, before any "per": "SAR" of SAR/m and of SAR a day,
    "1" of 1/month. A product a step left as it was worked counts each of its
    factors: crane-h and day of crane-h*day/h."""
    from app.agents.base.formulas.construction_formulas_planning import parse_unit

    text = unit.strip()
    if text and "/" not in text:
        parsed = parse_unit(text)
        text = parsed.written if parsed is not None and "/" in parsed.written else text
    return [head for head in (factor.split("/")[0].strip() for factor in text.split("*")) if head]


def _unqualified(unit: str) -> str:
    """The unit under a word that says which kind: "day" of working day,
    "hour" of man-hour; "" when it carries none."""
    words = re.split(r"[\s-]+", unit)
    return words[-1] if len(words) > 1 else ""


def _same_count(mine: str, theirs: str) -> tuple[str, str] | None:
    """The two units as they compare: both of one kind, or one of them the
    other with a word before it that says which ("12 working days", held as 12
    d). Two such words, working and calendar, are two different things."""
    my_base, their_base = _unqualified(mine), _unqualified(theirs)
    pairs = [(mine, theirs)] + [(my_base, theirs)] * (not their_base) + [(mine, their_base)] * (not my_base)
    for one, other in pairs:
        here, there = cp._unit_kind(one), cp._unit_kind(other)
        if here is not None and there is not None and here[0] == there[0]:
            return one, other
    return None


def figure_at(text: str, m: re.Match, value: float) -> Figure:
    """The figure mention ``m`` of ``text``."""
    # A table bar or an emphasis mark straight after the unit is not part of it.
    clean = re.sub(r'["*|)\]]', " ", text)
    post = (m.group("post") or "").strip()
    unit = cp._mention_unit(clean, m) or (post if _known(post) else "")
    token = m.group("num")
    decimals = cp._written_decimals(token)
    forms = [(value, decimals, unit)]
    first, _space, rest = unit.partition(" ")
    if rest and _known(first):
        # "628.4 m in the second week": metres, though "m in" reads as minutes.
        forms.append((value, decimals, first))
    scale = cp._scale_written(text, m)
    if scale is not None:
        factor, _word, end = scale
        at_scale = (m.group("pre") or "").strip() or cp._unit_written_after(clean[end:end + 48])
        forms.append((value * factor, decimals - round(math.log10(factor)), at_scale))
    return Figure(tuple(forms), "" if unit else post, _digits(token), cp._written_negative(text, m))


def _digits(token: str) -> int:
    return len(re.sub(r"\D", "", token).lstrip("0"))


def _figure_given(value: float, unit: str) -> Figure:
    """A given of the sheet, read as a figure."""
    token = f"{abs(value):.10f}".rstrip("0").rstrip(".")
    unit = "" if unit.strip() == "-" else unit.strip()
    known = _known(unit)
    return Figure(((abs(value), cp._written_decimals(token), unit if known else ""),),
                  "" if known else unit, _digits(token), value < 0)


def _fit(figure: Figure, number: float, unit: str, exact: bool = False, labelled: bool = False) -> int:
    """How well the held quantity is the figure (0: it is not). The sign is
    left to the caller. ``labelled``: the unit was put there by a calculation
    or a given, not read off a text. One that names no unit rules nothing out
    (``_label``), and one that is "per" another time than the one written
    still holds what it counts (m3/d, written m3 per week)."""
    unit = "" if unit.strip() == "-" else unit.strip()
    return max(_fit_at(size, 9 if exact else decimals, written, figure.word, abs(number), unit, labelled)
               for size, decimals, written in figure.forms)


def _fit_at(size: float, decimals: int, written: str, word: str, number: float, unit: str,
            labelled: bool) -> int:
    def same(mine: str, theirs: str) -> bool:
        return cp.held_by_a_tool(size, mine, decimals, [(number, theirs)])

    here, there = cp._unit_kind(written), cp._unit_kind(unit)
    if here is not None and there is not None and here[0] == there[0]:
        if same(written, unit):
            return SAME_UNIT
        if not (labelled and any("/" in u or " " in u.strip() for u in (written, unit))):
            return 0
    if not unit:
        # Held with no unit. "0.67% a month" is still a share of one.
        return BARE if any(same(head, "") for head in _heads(written) or [""]) else 0
    if not written and not word:
        return NUMBER_ONLY if same("", "") else 0
    if word and word.lower() == unit.lower():
        return SAME_UNIT if same("", "") else 0
    mine, theirs = _heads(written or word), _heads(unit)
    if theirs == ["1"]:
        # A share per period, held as a pure number per period.
        share = cp._unit_kind("%")
        return SAME_HEAD if any(
            kind is not None and share is not None and kind[0] == share[0]
            and cp._same_figure(number / kind[1], size, decimals) for kind in map(cp._unit_kind, mine)) else 0
    alike = [pair for one in mine for other in theirs if (pair := _same_count(one, other))]
    if alike:
        return SAME_HEAD if any(same(one, other) for one, other in alike) else 0
    if labelled and any(map(_MONEY.fullmatch, mine)) and any(map(_known, theirs)):
        return 0  # money is no count of things
    if all(map(_label, theirs)) if labelled else not any(map(_known, (*theirs, *mine))):
        return NUMBER_ONLY if same("", "") else 0
    return 0  # the two name different quantities


# -- who can own a figure ---------------------------------------------------

def _name_spans(low: str, holder: Holder) -> list[tuple[int, int]]:
    """Where ``low``, a text in lower case, names the holder by what the
    platform itself calls it."""
    return [m.span() for name in holder.names
            for m in re.finditer(rf"(?<![\w.]){re.escape(name)}(?!\w)", low)]


def _named(text: str, holder: Holder) -> bool:
    """``text`` names the holder by what the platform itself calls it."""
    if _name_spans((text or "").lower(), holder):
        return True
    return holder.record is not None and cp._answer_cites_record(text, holder.record)


def _document_names(doc_id: Any, name: Any, layer: Any = None) -> tuple[str, ...]:
    from app.agents.driver.sources import LIBRARY_LAYERS, library_title

    names = cp._source_name_forms(str(name or ""))
    if str(layer or "") in LIBRARY_LAYERS:
        names.append(library_title(str(name or "")).lower())
    short = re.sub(r"[^0-9A-Za-z]", "", str(doc_id or ""))[:6].lower()  # as display_title prints it
    if len(short) == 6 and re.search(r"\d", short):
        names += [short, str(doc_id).lower()]
    return tuple(dict.fromkeys(n for n in names if n))


def _entries(value: Any, depth: int = 0) -> list[dict[str, Any]]:
    """Every encoded entry inside a tool result: a mapping with its own id and
    title. Read to a bounded depth, as ``sources`` reads cited entries."""
    if depth > 6:
        return []
    if isinstance(value, list):
        return [e for item in value for e in _entries(item, depth + 1)]
    if not isinstance(value, dict):
        return []
    own = value.get("id") or value.get("rule_id")
    if isinstance(own, str) and own and (value.get("title") or value.get("name") or value.get("rule_id")):
        return [value]
    return [e for item in value.values() for e in _entries(item, depth + 1)]


def _entry_holder(entry: dict[str, Any]) -> Holder:
    own = str(entry.get("id") or entry.get("rule_id"))
    title = str(entry.get("title") or entry.get("name") or own)
    held: list[tuple[float, str | None]] = []
    cp._json_quantities(entry, held)
    names = [own.lower(), own.split(":", 1)[-1].lower()]
    if " " in title.strip():
        names.append(title.strip().lower())
    return Holder("entry", {"source": pt.SOURCE_GENERAL, "doc_id": own, "doc_name": title},
                  tuple(dict.fromkeys(names)), returned=tuple((n, u) for n, u in held if u is not None))


def _run_names(name: str) -> tuple[str, ...]:
    low = name.lower()
    return tuple(dict.fromkeys((low, low.replace("_", " "))))


def _not_given(held: Iterable[tuple[float, str | None]], inputs: str) -> tuple[Quantity, ...]:
    """What a tool returned, less every number its call was given: a tool is
    never the source of what it was handed."""
    given: list[tuple[float, str | None]] = []
    cp._json_quantities(cp._parse_dict(inputs or "") or (inputs or ""), given)
    was_asked = cp._one_of(abs(n) for n, _u in given)
    return tuple((n, u) for n, u in held if u is not None and not was_asked(abs(n)))


def _calculator_quantities(calculation: str, result: dict[str, Any], inputs: str) -> tuple[Quantity, ...]:
    """A calculator's own outputs, each in the unit the result gives for it, and
    the other numbers of its result that the call was not given."""
    from app.agents.driver.sheet import result_unit
    from app.lib import formula_registry

    spec = formula_registry.get(calculation)
    declared = {k: str(v) for k, v in (spec.outputs if spec is not None else {}).items()}
    outputs: list[Quantity] = []
    rest: dict[str, Any] = {}
    for key, value in result.items():
        number = cp._finite(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
        if key in declared and number is not None:
            outputs.append((number, result_unit(result, key, declared[key])))
        elif key != "notes":
            rest[key] = value
    held: list[tuple[float, str | None]] = []
    cp._json_quantities(rest, held)
    is_own_number = cp._one_of(cp._result_numbers(rest))
    return tuple(outputs) + tuple((n, u) for n, u in _not_given(held, inputs) if is_own_number(n))


def _own_holders(own: Any) -> list[Holder]:
    """What the model worked out itself, and what of it rests on an assumption
    (``citation_provenance._own_marks``): two holders, the weakest there are."""
    from app.agents.driver.sheet import ASSUMPTION

    worked, assumed, _steps = own
    return [Holder("own", {"source": source, "tool_result": True}, returned=tuple((n, u or "") for n, u in figures))
            for source, figures in ((pt.SOURCE_OWN, worked), (ASSUMPTION, assumed)) if figures]


def said_before(ev: Any) -> list[Holder]:
    """What the turn read of the user's earlier chats (``Evidence.said``):
    what the user said first, then what an answer said. Never a source and
    never in ``holders``: a figure found only here is dated, and nothing else
    of the turn can rest on it."""
    from app.core import earlier_chats

    found = [Holder("said", {"said_in": {"chat": item["chat"], "on": item["on"]}, "by_user": item["by_user"]},
                    text=item["text"])
             for rec in getattr(ev, "said", None) or [] for item in earlier_chats.said(cp._parse_dict(rec.text))]
    return sorted(found, key=lambda h: not h.entry["by_user"])


def said_of(figure: Figure, said: Iterable[Holder]) -> dict[str, Any]:
    """The marks of a figure no source of this turn holds: where it was said
    before, and ``source`` the user when those were the user's own words. An
    earlier answer gives no source. Empty when it was not said before."""
    pool = list(said)
    found = next((h for h in pool if h.states(figure)), None) or next(
        (h for h in pool if figure.digits >= MIN_DIGITS and h.holds(figure)), None)
    if found is None:
        return {}
    marks: dict[str, Any] = {"said_in": dict(found.entry["said_in"])}
    if found.entry["by_user"]:
        marks["source"] = pt.SOURCE_USER
    return marks


def holders(ev: Any, own: Any = None) -> list[Holder]:
    """Everything of the turn that can own a figure: its texts, its calculator
    runs, what its other tools returned, then the model's own working (``own``,
    read from the turn when it is not handed in)."""
    from app.agents.core import tool_registry
    from app.agents.runtime import _unwrap_rag_folded_operator_text
    from app.core import llm_memory

    texts: list[Holder] = []
    runs: list[Holder] = []
    for rec in ev.records:
        if not rec.text:
            continue
        if rec.kind == "user":
            texts.append(Holder("user", {"source": pt.SOURCE_USER}, text=_unwrap_rag_folded_operator_text(rec.text)))
        elif rec.kind == "user_note":
            # A told note's figures are read as every told check reads them: its
            # values, never the names it keeps them under.
            told = "\n".join(llm_memory.as_written(v) for _name, v in llm_memory.note_entries(json.loads(rec.text)))
            texts.append(Holder("note", {"source": pt.SOURCE_USER_NOTE, "doc_name": pt.USER_NOTE_LABEL},
                                text=told, record=rec))
        elif rec.kind == "retrieval":
            texts.append(Holder("passage", cp._entry_for_record(rec),
                                _document_names(rec.doc_id, rec.source_name, rec.layer), text=rec.text, record=rec))
        elif rec.kind == "tool_run":
            payload = cp._parse_dict(rec.text)
            kind = getattr(tool_registry.result_spec(str(rec.tool or "")), "kind", "")
            if kind == "notes" or (isinstance(payload, dict) and isinstance(payload.get("sheet"), dict)):
                continue
            texts.extend(_entry_holder(entry) for entry in _entries(payload))
            if isinstance(payload, dict):
                runs.extend(_run_holders(rec, payload))
    mine = _own_holders(own or cp._own_marks(cp._own_runs(ev), None))
    said = said_before(ev)
    calculated = [
        Holder("run", cp._credit_entry(credit, texts + mine, said), _run_names(credit.calculation),
               returned=_calculator_quantities(credit.calculation, credit.result, credit.raw_inputs))
        for credit in cp._calculator_credits(ev)]
    return texts + calculated + runs + _tool_holders(ev) + mine


def _run_holders(rec: Any, payload: dict[str, Any]) -> list[Holder]:
    """A workflow's own figures, and what a tool's declared statement or a
    calculator's refusal states."""
    found: list[Holder] = []
    if payload.get("ok") and payload.get("workflow") and isinstance(payload.get("answer"), str):
        name = str(payload["workflow"])
        found.append(Holder("run", {"source": pt.SOURCE_CALCULATOR, "formula": name, "inputs": {}}, _run_names(name),
                            returned=_not_given(cp._given_quantities(payload["answer"]), rec.inputs)))
    for numbers, entry in (*cp._statement_credits(rec.tool, payload, pt.SOURCE_CALCULATOR),
                           *cp._refusal_credits(payload, pt.SOURCE_CALCULATOR, rec.inputs)):
        found.append(Holder("run", entry, _run_names(str(entry.get("formula") or "")),
                            returned=tuple((n, "") for n in numbers)))
    return found


def _tool_holders(ev: Any) -> list[Holder]:
    """Every other tool result, under the tool's name; one that reads a named
    document is that document's."""
    from app.agents.core import tool_registry

    found: list[Holder] = []
    for rec, payload, held in cp.tool_results(ev):
        result = payload.get("result") if isinstance(payload, dict) else None
        spec = tool_registry.result_spec(str(rec.tool or ""))
        kind = getattr(spec, "kind", "")
        doc = result.get("document_id") if isinstance(result, dict) else None
        returned = tuple((n, u) for n, u in held if u is not None)
        if kind == "search" and doc:
            name, layer = result.get("filename"), result.get("layer")
            found.append(Holder("passage", {
                "source": pt.SOURCE_GENERAL if layer == "general_knowledge" else pt.SOURCE_PROJECT,
                "doc_id": str(doc), "doc_name": str(name or "") or None, "page": None, "chunk_index": None},
                _document_names(doc, name, layer), returned=returned))
        elif kind != "search":
            name = str(getattr(spec, "display_name", "") or rec.tool or "")
            found.append(Holder("tool", {"source": pt.SOURCE_CALCULATOR, "formula": name, "inputs": {},
                                         "tool_result": True}, _run_names(name), returned=returned))
    return found


# -- a given of the sheet ---------------------------------------------------

_STEP_NAMED = re.compile(r"\bs\d+\b")
_WORDS = re.compile(r"[a-z]+|\d+")
#: The mark the platform asks for beside a figure read from a document.
_SOURCE_MARK = re.compile(r"\[source:\s*([^\]]+)\]", re.IGNORECASE)
#: Fewer shared words than this are a page number or a word every title has.
MIN_WORDS = 3


def _first(pool: Iterable[Holder], figure: Figure, signed: bool = True) -> Holder | None:
    """The first holder that states the quantity, else the first that holds
    the number bare. A given with its sign turned is nobody's (``signed``)."""
    ranked = list(pool)
    return (next((h for h in ranked if h.states(figure, signed)), None)
            or next((h for h in ranked if h.holds(figure, signed)), None))


def origin_of(given: dict[str, Any], sheet: dict[str, Any], held_by: list[Holder]) -> dict[str, Any] | None:
    """Where the given comes from: the source the model wrote on it, checked.

    * the user: theirs, and ``in_words`` when their messages do not hold it in
      those digits ("half a metre");
    * a step: that step, when its result is the given;
    * its own working or an assumption, the weakest there are: whoever else
      states the quantity, else that (``_weakest``);
    * a named document, entry or run that holds the number: that one;
    * no name the turn knows: the one document, of those that hold the number,
      whose own name shares the most words with the source written, else the
      only document that holds it;
    * else ``{"source": None, "stated": <the words written>}``.

    ``by_words``: no document was named, so the answer's own line may name it
    better (``_cited_on``)."""
    from app.agents.driver import sheet as working_sheet

    value = working_sheet._figure(given)
    if value is None:
        return None
    figure = _figure_given(value, str(given.get("unit") or ""))
    claim = str(given.get("source") or "").strip()
    low = claim.lower()
    users = [h for h in held_by if h.kind in ("user", "note")]
    worked = _first([h for h in held_by if h.kind == "own"], figure)
    if low in (pt.SOURCE_OWN, pt.OWN_LABEL, working_sheet.ASSUMPTION):
        return _weakest(low, figure, held_by, worked)
    if not low or re.match(r"user\b", low):
        theirs = _first(users, figure)
        if theirs is not None:
            return {"kind": theirs.kind, **theirs.entry}
        if low and worked is None and _first(users, figure, signed=False) is None:
            return {"kind": "user", "source": pt.SOURCE_USER, "in_words": True}
        if low and worked is None:
            return {"source": None, "stated": claim}
        if low:
            return {"kind": worked.kind, **worked.entry}
    for step, result, units in cp._step_results([sheet]):
        if step in _STEP_NAMED.findall(low) and any(_fit(figure, result, u) for u in units):
            return {"kind": "step", "source": pt.SOURCE_CALCULATOR, "step": step}
    named = [h for h in held_by if h.kind not in ("user", "note") and _named(low, h)]
    own = _first(named, figure)
    if own is not None:
        return {"kind": own.kind, **own.entry}
    if not any(h.kind == "passage" for h in named):
        documents = [h for h in held_by if h.kind in ("passage", "entry")]
        holding = [h for h in documents if h.holds(figure, signed=True)]
        words = Counter(_WORDS.findall(low))
        meant = max((_shared(words, h) for h in documents), default=0)
        if meant >= MIN_WORDS and meant > max((_shared(words, h) for h in holding), default=0):
            return {"source": None, "stated": claim}  # it names one that does not hold the figure
        own = _best_document(low, holding, figure)
        if own is not None:
            return {"kind": own.kind, **own.entry, "by_words": True}
        if worked is not None:
            return {"kind": worked.kind, **worked.entry, "by_words": True}
        return {"source": None, "stated": claim, "by_words": True} if claim else None
    return {"source": None, "stated": claim}


def _weakest(claim: str, figure: Figure, held_by: list[Holder], worked: Holder | None) -> dict[str, Any]:
    """The source of a given written as the model's own working or as its
    assumption: the user, a run, a tool or the single document that states the
    same quantity makes it theirs. A bare number in a passage does not: it may
    be a clause number."""
    from app.agents.driver.sheet import ASSUMPTION

    theirs = (_first([h for h in held_by if h.kind in ("user", "note")], figure)
              or _first([h for h in held_by if h.kind in ("run", "tool", "entry")], figure)
              or _best_document("", [h for h in held_by if h.kind == "passage" and h.states(figure, True)], figure))
    if theirs is not None:
        return {"kind": theirs.kind, **theirs.entry}
    if claim == ASSUMPTION:
        return {"kind": "assumption", "source": ASSUMPTION}
    return {"source": None, "stated": claim} if worked is None else {"kind": worked.kind, **worked.entry}


def _best_document(claim: str, holding: list[Holder], figure: Figure, signed: bool = True) -> Holder | None:
    """Of the documents that hold the number, the single one the words written
    point at; else the only one there is."""
    by_document: dict[str, list[Holder]] = {}
    for holder in holding:
        by_document.setdefault(holder.identity, []).append(holder)
    words = Counter(_WORDS.findall(claim))
    shared = {key: _shared(words, group[0]) for key, group in by_document.items()}
    top = max(shared.values(), default=0)
    best = [key for key, n in shared.items() if n == top]
    if len(best) != 1 or (top == 0 and figure.digits < MIN_DIGITS):
        return None
    return _first(by_document[best[0]], figure, signed)


def source_of_input(value: Any, unit: str, texts: list[Holder]) -> str:
    """Where a direct calculator's input was read, as its row says it: the
    user's words, or the one document that holds it, or the model's own working
    or assumption; "" when none does."""
    from app.lib.formula_registry import figure_value, value_and_unit

    number = figure_value(value)
    read = value_and_unit(str(value)) if number is None else (number, "")
    if read is None:
        return ""
    figure = _figure_given(float(read[0]), read[1] or unit)
    if _first([h for h in texts if h.kind == "user"], figure) is not None:
        return "user_text"
    own = _best_document("", [h for h in texts if h.kind == "passage" and h.holds(figure, signed=True)], figure)
    if own is None:
        worked = _first([h for h in texts if h.kind == "own"], figure)
        return "" if worked is None else str(worked.entry["source"])
    name = f"document:{own.entry.get('doc_id') or own.entry.get('doc_name') or 'chunk'}"
    index = own.entry.get("chunk_index")
    return name if index is None else f"{name}#{index}"


def said_of_input(value: Any, unit: str, said: Iterable[Holder]) -> dict[str, Any]:
    """``said_of`` for a direct calculator's input, read as ``source_of_input``
    reads it."""
    from app.lib.formula_registry import figure_value, value_and_unit

    number = figure_value(value)
    read = value_and_unit(str(value)) if number is None else (number, "")
    if read is None:
        return {}
    return said_of(_figure_given(float(read[0]), read[1] or unit), said)


def _shared(words: Counter[str], holder: Holder) -> int:
    """How many words the document's name has in common with ``words``, a word
    written twice counting twice: "(4 of 4)" is part 4, "(3 of 4)" is not."""
    name = re.sub(r"\.[a-z0-9]{1,5}$", "", str(holder.entry.get("doc_name") or "").lower())
    return sum((words & Counter(_WORDS.findall(name))).values())


# -- a figure of the answer ---------------------------------------------------

class Row(NamedTuple):
    """A given or a step result of the sheet, with its source."""

    id: str
    value: float
    units: tuple[str, ...]
    source: dict[str, Any]


class Turn(NamedTuple):
    """What a turn holds for its answer's figures; read once for all of them."""

    held_by: list[Holder]
    rows: list[Row]
    claims: str  # the sources written on the givens
    handed: bool  # the passages were put in front of the model, not searched by it
    said: list[Holder] = []  # what was read of the user's earlier chats (``said_before``)
    pages: list[Holder] = []  # the pages shown to the model as images (``shown_pages``)


def rows_of(sheet: dict[str, Any] | None, held_by: list[Holder], rested: Callable[[str], str]) -> list[Row]:
    """The sheet's figures. A step's result has the weakest source of what it
    rests on (``rested``): the calculator when all of it was given, the model's
    own working or its assumption when that is under it; a step with a number
    nobody gave is traced and not credited."""
    from app.agents.driver import sheet as working_sheet

    if not sheet:
        return []
    rows: list[Row] = []
    for given in sheet.get("givens") or []:
        value = working_sheet._figure(given) if isinstance(given, dict) else None
        if value is not None:
            settled = given.get("origin")
            if not (isinstance(settled, dict) and settled.get("source")):
                settled = origin_of(given, sheet, held_by) or {"source": None}
            rows.append(Row(str(given.get("id") or ""), value, (str(given.get("unit") or ""),), settled))
    entries = {row["step"]: row for row in working_sheet.code_results(sheet)}
    for step, value, units in cp._step_results([sheet]):
        source: dict[str, Any] = {"source": None, "traces_to": step}
        if rests := rested(step):
            source = {"source": rests, "formula": entries[step]["entry"], "inputs": {},
                      "step": step, "unit": units[0]}
        rows.append(Row(step, value, tuple(units), source))
    return rows


def _on_sheet(figure: Figure, rows: list[Row]) -> list[Row]:
    """The rows that hold the figure best."""
    for exact in (True, False):
        if not exact and figure.digits < MIN_DIGITS:
            break
        fits = [(max(_fit(figure, row.value, unit, exact, True) for unit in row.units), row) for row in rows]
        top = max((fit for fit, _row in fits), default=0)
        if top >= SAME_HEAD or (top and figure.digits >= MIN_DIGITS):
            return [row for fit, row in fits if fit == top]
    return []


def _off_sheet(figure: Figure, line: str, text: str, turn: Turn, used: list[Holder]) -> Holder | None:
    """The holder of a figure that is on no row of the sheet."""
    def kinds(*names: str) -> list[Holder]:
        return [h for h in turn.held_by if h.kind in names]

    users, returned = kinds("user", "note"), kinds("run", "tool")
    nearest = sorted(used, key=lambda h: (not _named(line, h), not _named(text, h)))
    long_enough = figure.digits >= MIN_DIGITS
    passages = kinds("passage", "entry")
    for pool, test in (
        ([h for h in passages if _named(line, h)], Holder.states),
        # A document put in front of the model beside the question comes before
        # a question that repeats its words: never "you gave this figure".
        (nearest if turn.handed else [], Holder.states),
        (users, Holder.states),
        (returned, Holder.states),
        (nearest, Holder.states),
        ([h for h in passages if _named(line, h)], Holder.holds),
        ((users + returned) if long_enough else [], Holder.holds),
    ):
        found = next((h for h in pool if test(h, figure)), None)
        if found is not None:
            return found
    own = kinds("own")
    return (_cited_short(line, passages, figure) or next((h for h in own if h.states(figure)), None)
            or next((h for h in own if long_enough and h.holds(figure)), None))


def _cited_short(line: str, passages: list[Holder], figure: Figure) -> Holder | None:
    """The document a source mark of the line points at by a shortened title
    ("Part C Dredging Method (3 of 4)"): of those that hold the figure, the single
    one whose own name shares the most words with the mark."""
    holding = [h for h in passages if h.holds(figure)]
    for claim in _SOURCE_MARK.findall(line):
        words = Counter(_WORDS.findall(claim.lower()))
        named = [h for h in holding if _shared(words, h) >= MIN_WORDS]
        if (own := _best_document(claim.lower(), named, figure, signed=False)) is not None:
            return own
    return None


def _sentence(holder: Holder | None, figure: Figure) -> str | None:
    """The one sentence of the passage that states the figure; None when none
    or several do, for then it is not known which one was meant."""
    if holder is None or not holder.text or holder.kind != "passage":
        return None
    parts = [Holder("passage", {}, text=part.strip())
             for part in re.split(r"(?<=[.!?])\s+|\n+", holder.text) if part.strip()]
    stated = [p for p in parts if p.states(figure)] or [p for p in parts if p.holds(figure)]
    return stated[0].text if len(stated) == 1 else None


def shown_pages(messages: list[dict[str, Any]] | None) -> list[Holder]:
    """The pages a tool showed the model this turn as images, each a holder of
    kind ``page_image`` named as its document is named. It holds no number:
    code never read the page. A figure is tied to it only by the answer's own
    citation (``_cited_page``)."""
    from app.agents.driver.sources import pages_shown

    return [Holder("page_image", {"source": pt.SOURCE_PAGE_IMAGE,
                                  "doc_id": str(p["document_id"]) if p.get("document_id") else None,
                                  "doc_name": p["filename"], "page": p["page"], "traces_to": p["call_id"]},
                   _document_names(p.get("document_id"), p["filename"]), returned=())
            for p in pages_shown([m for m in messages or [] if isinstance(m, dict)])]


#: Brackets a citation is written in.
_OPENS, _CLOSES = "([", ")]"
#: What ends a sentence when a space or the end follows it.
_SENTENCE_ENDS = ".!?\u061f"
#: What may stand between a document's name and its page ("plan.pdf, p. 3",
#: "**plan.pdf** (page 3)"), and between a page and its document ("page 3 of
#: the plan.pdf"), on one line.
_NAME_THEN_PAGE = re.compile(r"[ \t,:\u2013\u2014*`(\[-]*")
_PAGE_THEN_NAME = re.compile(r"[ \t]+(?:of|in)[ \t]+(?:the[ \t]+)?[*`]*")
#: What may follow the last page of a list of pages.
_PAGE_ENDS = re.compile(r"[ \t]*(?:$|[)\]\n]|[.,;:!?](?!\d))|[ \t]+(?:of|in|and|to|on)\b", re.IGNORECASE)


def _bracket_pairs(text: str) -> dict[int, int]:
    """Each bracket of ``text`` that is closed on its own line, by where it
    opens. A bracket never closed, or a close with no opening ("1)", a list
    marker), is no bracket."""
    pairs: dict[int, int] = {}
    stack: list[int] = []
    for i, c in enumerate(text):
        if c == "\n":
            stack = []
        elif c in _OPENS:
            stack.append(i)
        elif c in _CLOSES and stack and _OPENS.index(text[stack[-1]]) == _CLOSES.index(c):
            pairs[stack.pop()] = i
    return pairs


def _ends_sentence(text: str, i: int) -> bool:
    """``text[i]`` ends a sentence: a full stop, ! or ? (or the Arabic ?)
    with a space or the end after it."""
    return text[i] in _SENTENCE_ENDS and not text[i + 1:i + 2].strip()


def _closing_bracket(text: str, at: int, pairs: dict[int, int]) -> int | None:
    """Where the bracket that closes a sentence ending just before ``at``
    closes, or None when no bracket follows it on the line."""
    k = at
    while k < len(text) and text[k] in " \t":
        k += 1
    return pairs.get(k)


def _page_tokens(text: str) -> list[tuple[int, int, set[int]]]:
    """Each page locator of ``text`` (the exit check's own page token) with
    the pages it names. A last number joined on is a page only when the end,
    a bracket's close, a stop, a new line or a word that joins it to a page or
    to its document follows it ("pages 7, 4 of plan.pdf", "(p. 2, 3)"); else
    it is a count or a figure ("page 7, 4 piles", "page 2 - 3 m", "p. 2, 3m",
    "p. 2, 3.5 m")."""
    from app.agents.answer_exit import _PAGE_TOKEN_RE, _numbers

    found = []
    for m in _PAGE_TOKEN_RE.finditer(text):
        written, stop = m.group("nums"), m.end()
        last = re.search(r"\s*(?:,|and|&|[-\u2013\u2014]|to)\s*\d+$", written)
        if last and not _PAGE_ENDS.match(text, stop):
            written, stop = written[:last.start()], m.end() - len(last.group(0))
        found.append((m.start(), stop, set(_numbers(written))))
    return found


class _Read(NamedTuple):
    """What the page check reads of a text once, for every figure of it."""

    low: str                                # lower case letter for letter: a place in it is the same place
    pairs: dict[int, int]                   # ``_bracket_pairs``
    tokens: list[tuple[int, int, set[int]]]  # ``_page_tokens``
    shut: bytes                             # 1 where a bracket or a page locator holds a sentence open


@functools.lru_cache(maxsize=8)
def _read(text: str) -> _Read:
    """``text`` as the page check reads it, read once for all its figures and
    for every piece of an answer marked against it."""
    pairs = _bracket_pairs(text)
    tokens = _page_tokens(text)
    shut = bytearray(len(text))
    for opens, closes in pairs.items():
        shut[opens:closes + 1] = b"\x01" * (closes + 1 - opens)
    for at, to, _pages in tokens:
        shut[at:to] = b"\x01" * (to - at)
    low = "".join(c.lower() if len(c.lower()) == 1 else c for c in text)
    return _Read(low, pairs, tokens, bytes(shut))


def _figure_sentence(text: str, start: int, end: int) -> tuple[int, int, int]:
    """``(left, stop, right)`` of the sentence of ``text`` that holds
    ``text[start:end]``: the sentence is ``[left, stop)`` and the bracket that
    closes it ``[stop, right)``. A sentence ends where no bracket and no page
    locator ("p. 3") holds it open (``_ends_sentence``), or at the end of a
    line; a bracket right after the end of a sentence closes that sentence
    and is no part of the next."""
    read = _read(text)
    left = 0
    for i in range(start - 1, -1, -1):
        if text[i] == "\n":
            left = i + 1
            break
        if not read.shut[i] and _ends_sentence(text, i):
            closes = _closing_bracket(text, i + 1, read.pairs)
            left = closes + 1 if closes is not None and closes < start else i + 1
            break
    stop = len(text)
    for j in range(end, len(text)):
        if text[j] == "\n":
            stop = j
            break
        if not read.shut[j] and _ends_sentence(text, j):
            stop = j + 1
            break
    closes = _closing_bracket(text, stop, read.pairs)
    return left, stop, closes + 1 if closes is not None else stop


def _clause(text: str, left: int, stop: int, at: int) -> tuple[int, int]:
    """The part of the sentence ``text[left:stop]`` that holds ``at``, between
    the semicolons outside a bracket."""
    shut = _read(text).shut
    cuts = [i for i in range(left, stop) if text[i] == ";" and not shut[i]]
    return (max([c + 1 for c in cuts if c < at], default=left),
            min([c for c in cuts if c >= at], default=stop))


def _cites(read: _Read, token: tuple[int, int, set[int]], holder: Holder, within: tuple[int, int]) -> bool:
    """The page locator ``token`` cites the shown page ``holder``: its number
    is the page's, and the page's document is named right beside it, inside
    ``within`` ("plan.pdf, p. 3", "page 3 of plan.pdf"). A page written "of"
    or "in" a document is that document's only; a name joined on to another
    word ("site-plan.pdf") is that other name."""
    at, to, pages = token
    if holder.entry["page"] not in pages:
        return False
    low, (w0, w1) = read.low, within
    of_one = bool(_PAGE_THEN_NAME.match(low, to))
    return any(low[w0 + a - 1:w0 + a] != "-"
               and (_NAME_THEN_PAGE.fullmatch(low[w0 + b:at]) and not of_one if w0 + b <= at
                    else to <= w0 + a and _PAGE_THEN_NAME.fullmatch(low[to:w0 + a]))
               for a, b in _name_spans(low[w0:w1], holder))


def _cited_page(whole: str, start: int, end: int, pages: list[Holder]) -> Holder | None:
    """The page shown this turn that the figure ``whole[start:end]`` is cited to.

    A citation is a page locator with the shown page's document named right
    beside it, inside the figure's sentence or the bracket that closes it
    (``_cites``). A figure is read within its clause (``_clause``), and a
    figure written inside a bracket within that bracket only. The first
    bracket written after a figure, before the next figure, is that figure's
    citation: its locators are the figure's own, and only they, whatever it
    cites. With no bracket of its own, the last figure's own are those written
    after it; a locator unbracketed between two figures could be either's and
    is neither's. A figure with no bracket and no locator of its own takes
    those written before every figure of where it is read, when no locator
    stands between, and, outside a bracket, those of the bracket that closes
    the sentence."""
    read = _read(whole)
    left, stop, right = _figure_sentence(whole, start, end)
    first, last = _clause(whole, left, stop, start)
    held_in = max(((o, c) for o, c in read.pairs.items() if o < start < c), default=None)
    if held_in is not None:
        first, last = max(first, held_in[0] + 1), min(last, held_in[1])
    figures = sorted({first + m.start() for m, _value in cp._figure_mentions(whole[first:last])} | {start})
    later = [f for f in figures if f > start]
    in_clause = [t for t in read.tokens if first <= t[0] < last]
    upto = later[0] if later else last
    after = [t for t in in_clause if start < t[0] < upto]
    bracket = min((o for o in read.pairs if start < o < upto), default=None)
    if bracket is not None:
        own = [t for t in after if bracket < t[0] < read.pairs[bracket]]
    else:
        own = [] if later else after
    if not own and bracket is None:
        if not [t for t in in_clause if figures[0] < t[0] < start]:
            own += [t for t in in_clause if t[0] < figures[0]]
        if held_in is None:
            own += [t for t in read.tokens if stop <= t[0] < right]
    for token in own:
        for holder in pages:
            if _cites(read, token, holder, (left, right)):
                return holder
    return None


def used_by(whole: str, turn: Turn) -> list[Holder]:
    """The passages and entries the answer used: those it names, those a given
    names, and those that were put in front of the model."""
    return [h for h in turn.held_by if h.kind in ("passage", "entry")
            and (turn.handed or _named(whole, h) or _named(turn.claims, h))]


def mark(text: str, turn: Turn, used: list[Holder], quote: bool = True,
         whole: str | None = None, at: int = 0) -> list[dict[str, Any]]:
    """Every figure of ``text`` with its source and the words shown beside it.
    ``whole``: the answer ``text`` is a piece of, starting at ``at``; a page
    shown as an image is tied to a figure by the citations of the whole
    answer, where a bracket written after a piece's full stop still is."""
    out: list[dict[str, Any]] = []
    for m, value in cp._figure_mentions(text):
        figure = figure_at(text, m, value)
        end = text.find("\n", m.end())
        line = text[text.rfind("\n", 0, m.start()) + 1:end if end >= 0 else len(text)]
        entry: dict[str, Any] = {"figure": m.group(0).strip(), "source": None}
        rows = _on_sheet(figure, turn.rows)
        holder = None if rows else _off_sheet(figure, line, text, turn, used)
        if rows:
            entry.update(_from_rows(figure, rows, line, turn))
            if entry.pop("by_words", False):
                entry = _cited_on(line, entry, figure, used)
            holder = _holder_of(entry, turn)
        elif holder is not None:
            entry.update(holder.entry)
            if holder.kind == "note":
                entry["sentence"] = cp._told_words(value, [json.loads(holder.record.text)])
        sentence = _sentence(holder, figure) if quote else None
        if sentence:
            entry["sentence"] = sentence
        if turn.pages and not entry.get("source") and not entry.get("traces_to"):
            # Only when nothing of the turn holds it (a given of the sheet that
            # nobody gave holds nothing): a page shown as an image that the
            # figure is cited to. A given whose working names another source
            # keeps saying so.
            page = _cited_page(text if whole is None else whole, at + m.start(), at + m.end(), turn.pages)
            if page is not None and entry.get("stated") and not _named(str(entry["stated"]), page):
                page = None
            if page is not None:
                given = {"given": entry["given"]} if entry.get("given") else {}
                entry = {"figure": entry["figure"], **page.entry, **given}
        if not entry.get("source") and not entry.get("traces_to"):
            # Last, after every source of this turn was tried: an earlier chat
            # dates the figure and is no source of it.
            entry.update(said_of(figure, turn.said))
        out.append(_worded(entry))
    return out


def _cited_on(line: str, entry: dict[str, Any], figure: Figure, used: list[Holder]) -> dict[str, Any]:
    """``entry``, a given whose document was found by the words of its source
    and not by a name, with the document the answer's own line names beside
    the figure, when that one holds it."""
    named = [h for h in used if h.kind == "passage" and _named(line, h)]
    if entry.get("doc_id") and any(h.entry.get("doc_id") == entry["doc_id"] for h in named):
        return entry
    cited = _first(named, figure, signed=False)
    if cited is None:
        return entry
    return {**{k: v for k, v in entry.items() if k != "stated"}, **cited.entry}


def _holder_of(entry: dict[str, Any], turn: Turn) -> Holder | None:
    """The passage a settled given came from, when the turn still holds it."""
    if not entry.get("doc_id"):
        return None
    where = ("doc_id", "page", "chunk_index")
    return next((h for h in turn.held_by if h.kind == "passage"
                 and all(h.entry.get(k) == entry.get(k) for k in where)), None)


def _from_rows(figure: Figure, rows: list[Row], line: str, turn: Turn) -> dict[str, Any]:
    """The source of the row that holds the figure. When several hold it
    equally, the one the figure's own line names, else the first with a
    source; the others are said in ``also``."""
    from decimal import Decimal

    from app.lib.formula_registry import written_in_full

    def key(row: Row) -> tuple[bool, bool, bool]:
        holder = _holder_of(row.source, turn)
        return ((row.value < 0) != figure.negative, not (holder and _named(line, holder)), not row.source.get("source"))

    first, *others = sorted(rows, key=key)
    entry = {k: v for k, v in first.source.items() if k != "kind"}
    if first.id not in (first.source.get("step"), first.source.get("traces_to")):
        entry["given"] = first.id
    if (first.value < 0) != figure.negative:
        # The sheet holds it with the other sign: traced, never credited.
        entry = {"source": None, "traces_to": first.id, "held": f"{Decimal(written_in_full(first.value)):,f} {first.units[0]}".strip()}

    def who(source: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(source.get(k) for k in ("source", "step", "doc_id", "doc_name", "formula"))

    seen, also = {who(first.source)}, []
    for row in others:
        if row.source.get("source") and who(row.source) not in seen:
            seen.add(who(row.source))
            also.append({"id": row.id, **{k: row.source[k] for k in ("source", "step", "doc_id", "doc_name", "page")
                                          if row.source.get(k) is not None}})
    if also:
        entry["also"] = also
    return entry


def _worded(entry: dict[str, Any]) -> dict[str, Any]:
    """``entry`` with what it traces to and the words shown beside the figure."""
    from app.agents.driver.sheet import ASSUMPTION

    traces_to = entry.get("traces_to") or entry.get("step")
    if not traces_to and entry.get("source") == pt.SOURCE_CALCULATOR:
        traces_to = entry.get("formula") or "a tool result"
    if not traces_to and entry.get("source") in (pt.SOURCE_OWN, ASSUMPTION):
        traces_to = entry.get("formula") or (pt.OWN_LABEL if entry["source"] == pt.SOURCE_OWN else ASSUMPTION)
    held, stated, in_words = entry.pop("held", ""), entry.pop("stated", ""), entry.pop("in_words", False)
    if entry.get("source") == pt.SOURCE_PAGE_IMAGE:
        flag = pt.FLAG_PAGE_IMAGE
    elif held:
        flag = pt.FLAG_OTHER_SIGN.format(traces_to, held)
    elif traces_to:
        flag = pt.FLAG_TRACES.format(traces_to)
    elif stated:
        flag = pt.FLAG_NOT_THERE.format(stated)
    elif in_words:
        flag = pt.FLAG_IN_WORDS
    else:
        flag = "" if entry.get("source") else pt.FLAG_NONE
    return {**entry, "traces_to": traces_to or None, "flag": flag}
