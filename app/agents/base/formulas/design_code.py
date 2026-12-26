"""The design code as a declared input: what a calculator holds, how that is
declared to the model, and the one reader of the value a call gives.

The reader matches the value against what the calculator holds and nothing
else. It never looks at the user's message: which code applies is the model's
judgment, passed in the calculator's ``code`` input.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from app.lib.formula_registry import Param

US = "aci"

EUROCODE = "eurocode"

METRIC_TECHNICAL = "metric_technical"

#: The parts of the Eurocode: Eurocode n is EN 199n.
EUROCODE_PARTS = {
    0: "basis of design", 1: "actions", 2: "concrete", 3: "steel", 4: "composite steel and concrete",
    5: "timber", 6: "masonry", 7: "geotechnical", 8: "earthquake", 9: "aluminium",
}

# The names of ACI's code, and of the family of US codes the calculators hold.
_ACI_NAMES = ("aci", "american concrete institute", "building code requirements for structural concrete",
              "us", "usa", "american")
_US_NAMES = _ACI_NAMES + (
    "aisc", "american institute of steel construction", "lrfd", "load and resistance factor design",
    "aws", "american welding society", "asce", "sei", "ansi", "american society of civil engineers",
    "tms", "msjc", "masonry society", "ibc", "international building code")
_METRIC_NAMES = ("metric technical", "metric", "kg cm 2", "kgf cm 2", "kg per cm 2", "kgf per cm 2", "mks")


@dataclass(frozen=True)
class HeldCodes:
    """What one calculator is worked to: a US code, the Eurocode parts (none,
    when it holds no Eurocode form), and for a concrete strength figure the
    metric-technical form, which is the one a call with no code gets unless
    ``metric_default`` is False (then the US code is, and the metric form
    only when it is asked for)."""
    us_code: str
    parts: Tuple[int, ...] = ()
    metric_technical: bool = False
    metric_default: bool = True

    @property
    def default(self) -> str:
        return METRIC_TECHNICAL if self.metric_technical and self.metric_default else US

    @property
    def choices(self) -> Tuple[Tuple[str, str], ...]:
        """Each value the input takes, with what it means."""
        rows = [(METRIC_TECHNICAL, "the metric-technical form (f'c in kg/cm2)")] if self.metric_technical else []
        rows.append((US, f"the US code ({self.us_code})"))
        if self.parts:
            rows.append((EUROCODE, " or ".join(f"Eurocode {p} (EC{p}, EN 199{p})" for p in self.parts)))
        return tuple(rows)

    @property
    def param(self) -> Param:
        return Param("-", label="design code", choices=self.choices)


class _Word(NamedTuple):
    text: str
    start: int
    end: int


# Words that say what a code name is, or point into it, and name no code.
_KIND_WORDS = frozenset({
    "code", "codes", "standard", "standards", "norm", "norms", "building", "design", "structural", "structure",
    "structures", "concrete", "steel", "masonry", "reinforced", "general", "rules", "strength", "requirements",
    "edition", "version", "latest", "current", "si", "metric", "unit", "units", "form"})
# After one of these a number is a place in the code, or its part or year.
_PLACE_WORDS = frozenset({"part", "no", "nr", "number", "section", "clause", "chapter", "table", "equation", "eq", "year"})
# After one of these a number no longer belongs to the name before it.
_JOINING_WORDS = frozenset({"and", "or", "to", "with", "for", "of", "the", "a", "an", "as", "per", "by", "in", "using",
                            "under", "following", "accordance", "according"})
_ANNEX_WORDS = frozenset({"annex", "annexe", "annexes", "na", "nad"})
_NEGATIONS = frozenset({"not", "no", "non"})


def _code_words(text: str) -> List[_Word]:
    """The words and numbers of a code name, however they are joined:
    "EN1992-1-1" and "en.1992.1.1" are one name, and so are "U.S." and "US"."""
    out: List[_Word] = []
    letters_run = False
    for m in re.finditer(r"(?i:euro[\W_]*codes?)(?![^\W\d_])|[^\W\d_]+|\d+|&", text):
        word = re.sub(r"[\W_]+", "", m.group(0).casefold()) or "and"
        single = len(word) == 1 and word.isalpha()
        if single and letters_run:
            out[-1] = _Word(out[-1].text + word, out[-1].start, m.end())
        else:
            out.append(_Word(word, m.start(), m.end()))
        letters_run = single
    return out


def _phrase_at(words: List[_Word], i: int, names: Tuple[str, ...]) -> int:
    """How many words the longest of ``names`` that starts at ``i`` takes, 0 for none."""
    rest = [w.text for w in words[i:]]
    return max((len(n.split()) for n in names if rest[:len(n.split())] == n.split()), default=0)


def _eurocode_at(words: List[_Word], i: int) -> Tuple[int, Optional[int]]:
    """``(words taken, part)`` of the Eurocode's name at ``i``: 0 when it is
    not one there, and part None when the name states no part."""
    word = words[i].text
    j = i + 1
    while j < len(words) and words[j].text in ("part", "no", "nr", "number"):
        j += 1
    number = words[j].text if j < len(words) and words[j].text.isdigit() else ""
    if re.fullmatch(r"199\d", number) and (word in ("ec", "eurocode", "eurocodes") or (word.endswith("en") and len(word) <= 5)):
        return j + 1 - i, int(number[-1])
    if word in ("ec", "ecs", "eurocode", "eurocodes"):
        if not number:
            return 1, None
        if len(number) == 1:
            return j + 1 - i, int(number)
    return 0, None


def _annex_span(words: List[_Word], i: int) -> range:
    """The words of a national annex named at ``i``: "German National Annex", "UK NA", "National Annex for Italy",
    "National Annex United Kingdom", with the number and year straight after it ("NA:2013-04")."""
    start, end = i, i + 1
    if start and words[start - 1].text == "national":
        start -= 1
    if start and words[start - 1].text.isalpha():
        start -= 1
    if end + 1 < len(words) and words[end].text in ("for", "of", "to"):
        return range(start, end + 2)
    while end < len(words) and words[end].text.isdigit():
        end += 1
    while end < len(words) and words[end].text.isalpha() and words[end].text not in _JOINING_WORDS | _NEGATIONS:
        end += 1
    return range(start, end)


class _Named(NamedTuple):
    us: bool
    eurocode: Optional[frozenset]  # the parts stated; None when it is not named
    others: List[str]              # what is written there that is none of the held names


def _what_is_named(text: str, held: HeldCodes) -> _Named:
    """What a code value names, read word by word against the held names."""
    us_names = _ACI_NAMES if held.metric_technical else _US_NAMES
    # The US standard by its number alone ("318-19").
    us_number = re.findall(r"\d{3,}", held.us_code)[:1]
    words = _code_words(text)
    left: set = set()        # the words that belong to no held name
    us, euro, parts = False, False, set()
    inside = False           # a number here still belongs to the name before it
    i = 0
    while i < len(words):
        word = words[i].text
        taken, part = _eurocode_at(words, i)
        if taken:
            euro = True
            if part is not None:
                parts.add(part)
            # The word straight before it is whose edition it is ("DIN EN 1992", "UK EC2").
            before = i - 1
            while before in left and words[before].text.isalpha() and words[before].text not in _NEGATIONS and \
                    not re.search(r"[^\s._-]", text[words[before].end:words[before + 1].start]):
                left.discard(before)
                before -= 1
                if not (before >= 0 and words[before].text in ("standard", "standards")):
                    break
                before -= 1
            i, inside = i + taken, True
            continue
        taken = _phrase_at(words, i, us_names) or int(i == 0 and [word] == us_number)
        if taken:
            us, inside, i = True, True, i + taken
            continue
        if word in _PLACE_WORDS or (inside and len(word) == 1 and word.isalpha()):
            inside = True  # "ANSI A58.1", "ACI 318M"
        elif word in _JOINING_WORDS:
            inside = False
        elif word.isdigit() or len(word) == 1 or word in ("sp", "ac"):
            if not inside and not (re.fullmatch(r"(?:19|20)\d\d", word) and i - 1 not in left):
                left.add(i)
        elif word not in _KIND_WORDS:
            left.add(i)
            inside = False
        i += 1
    if euro:
        for i, word in enumerate(words):
            if word.text in _ANNEX_WORDS:
                left -= set(_annex_span(words, i))
    elif not us and left and all(words[i].text == "en" or i + 1 in left and words[i + 1].text == "en" for i in left):
        # "EN" is every European standard's prefix and a word of other
        # languages: it is the Eurocode only when it is the whole name.
        euro, left = True, set()
    others, run = [], []
    for i in [*sorted(left), None]:
        if run and (i is None or i != run[-1] + 1):
            first = run[0] - (run[0] > 0 and words[run[0]].text.isdigit() and words[run[0] - 1].text == "as")
            others.append(text[words[first].start:words[run[-1]].end])
            run = []
        run.append(i)
    return _Named(us, frozenset(parts) if euro else None, others)


def _spoken(text: str) -> List[str]:
    return [w.text for w in _code_words(text.replace("_", " ")) if w.text not in _JOINING_WORDS]


def read_design_code(code: Any, held: HeldCodes) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """``(value, refusal)`` for the design code a call gives a calculator.

    No code is the calculator's declared default. A name of a code it holds is
    that code, however it is spelled, numbered or dated. Anything else, two
    codes at once, or a held one beside something not held, is refused by its
    own name with what is held; it is never worked to a code not named.
    """
    text = unicodedata.normalize("NFKC", str("" if code is None else code)).strip()
    if text in ("", "-"):
        return held.default, None
    choices = dict(held.choices)
    # A declared value written in full, as the input's own line gives it.
    for value, meaning in choices.items():
        if _spoken(text) in (_spoken(meaning), _spoken(f"{value} {meaning}")):
            return value, None
    if _spoken(text) == ["default"]:
        return held.default, None
    if held.metric_technical:
        plain = [w.text for w in _code_words(text.replace("_", " ")) if w.text not in ("form", "unit", "units", "in", "the")]
        if " ".join(plain) in _METRIC_NAMES:
            return METRIC_TECHNICAL, None
    named = _what_is_named(text, held)
    others = " and ".join(named.others)
    if others and (named.us or named.eurocode is not None):
        why = f"names {'the Eurocode' if named.eurocode is not None else 'the US code'} and also {others}, " \
              "which is not read as part of it and is not a code this formula is worked to. Give one code and nothing else."
    elif named.eurocode is not None and named.us:
        why = "names both the US code and the Eurocode. Name one."
    elif named.eurocode is not None and not held.parts:
        why = "is the Eurocode, which this formula is not worked to."
    elif named.eurocode and not named.eurocode & set(held.parts):
        parts = " and ".join(f"Eurocode {p} ({EUROCODE_PARTS[p]})" for p in sorted(named.eurocode))
        why = f"is {parts}, which this formula is not worked to."
    elif named.eurocode is not None:
        return EUROCODE, None
    elif named.us:
        return US, None
    else:
        why = "is not a code this formula knows, so nothing is worked to another code in its place."
    takes = ", or ".join(f"{meaning}: code {value}" for value, meaning in choices.items())
    return None, {"error": f"design code {str(code)!r} {why} It takes {takes}."}
