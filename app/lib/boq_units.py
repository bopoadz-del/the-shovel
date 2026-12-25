"""Units of measurement in a bill: one table of spellings, and the unit a kind
of work is usually measured in.

The second is grounded in the standard methods of measurement -- CESMM4
(civil/infrastructure) and POMI (buildings); the shipped units-of-measurement
reference lives in docs/knowledge/. It serves one note only: a stated unit that
contradicts the work type (an 'excavation' item read as 'm') is kept and
flagged for review. A blank unit stays not stated: it is never filled from the
wording, and no figure changes by it.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

# Ordered rules: (unit, [regex keywords]). FIRST match wins, so more-specific /
# overriding operations precede the bulk material they act on: formwork before
# concrete, pipe fittings before pipe, mesh before reinforcement.
_RULES = [
    # 1. area operations that override the material they act on
    ("m2", [r"formwork", r"form work", r"shutter", r"falsework"]),
    # 2. fabric/mesh reinforcement is area, not weight
    ("m2", [r"fabric reinforc", r"mesh reinforc", r"reinforc\w* mesh", r"welded fabric", r"\bbrc\b"]),
    # 3. pipe ancillaries (bedding/surround/protection) are volume -- BEFORE 'pipe'->m
    ("m3", [r"\bbedding", r"\bsurround", r"haunch", r"granular fill", r"pipe protection"]),
    # 4. enumerated fittings / structures -- before 'pipe' -> m
    ("nr", [r"manhole", r"inspection chamber", r"\bchamber\b", r"catch ?pit", r"\bgully",
            r"headwall", r"\bvalve", r"hydrant", r"\bfitting", r"\bbend\b", r"\bjunction",
            r"\btee\b", r"coupling", r"penstock", r"sluice", r"washout", r"air ?valve"]),
    # 5. linear items
    ("m", [r"\bpipe", r"pipe ?work", r"gravity sewer", r"\bsewer", r"\bfoul", r"waste ?water",
           r"rising main", r"\bculvert", r"\bduct\b", r"ducting", r"\bcable", r"\bconduit",
           r"trunking", r"containment", r"\bkerb", r"\bedging", r"\bchannel", r"\bcoping",
           r"skirting", r"handrail", r"balustrade", r"\bdpc\b", r"damp proof course",
           r"string course", r"expansion joint"]),
    # 6. area finishes / coverings
    ("m2", [r"\bplaster", r"render", r"\bskim", r"\bpaint", r"decorat", r"\btiling", r"\btile\b",
            r"floor(ing| finish| screed)", r"\bscreed", r"\bceiling", r"gypsum", r"partition",
            r"blockwork", r"brickwork", r"masonry", r"cladding", r"waterproof", r"tanking",
            r"\bmembrane", r"insulat", r"surfacing", r"asphalt", r"bituminous", r"wearing course",
            r"interlock", r"\bpaving", r"geotextile", r"site clearance", r"topsoil"]),
    # 7. weight -- SPECIFIC to steel (won't catch 'reinforced concrete')
    ("t", [r"\brebar\b", r"\breinforcement\b", r"reinforcing (bar|steel)", r"high[- ]yield",
           r"structural steel", r"steel ?work", r"\brsj\b", r"purlin", r"mild steel bar"]),
    # 8. volume (bulk material / works)
    ("m3", [r"excavat", r"earth ?work", r"back ?fill", r"\bfilling\b", r"imported fill",
            r"selected fill", r"\bfill material", r"disposal", r"cart away", r"muck away",
            r"remove surplus", r"\bconcrete", r"\brcc\b", r"blinding", r"grade [cm]",
            r"\bc\d{2}\b", r"sub-?base", r"road ?base", r"hardcore", r"granular"]),
    # 9. enumerated (buildings / MEP / accessories)
    ("nr", [r"\bdoor", r"\bwindow", r"ironmonger", r"sanitary", r"\bwc\b", r"\bbasin", r"\bsink",
            r"\bmirror", r"accessor", r"\bfixture", r"\bsocket", r"\bswitch", r"\bpanel\b",
            r"transformer", r"\bpump\b", r"chiller", r"\bahu\b", r"\bcrah", r"manhole cover",
            r"\blift\b", r"escalator", r"\btree\b", r"\bshrub", r"waste bin", r"extinguisher"]),
    # 10. lump sum
    ("sum", [r"preliminar", r"mobili[sz]", r"insurance", r"provisional sum", r"commission",
             r"\bday ?work", r"contingency", r"allow for", r"general item"]),
]

# The end of a pattern's word: a letter, then a closing \\b, a bracket or the end.
_WORD_END_RE = re.compile(r"([a-z])\\b(?=$|[|)])")
_WORD_Y_RE = re.compile(r"y(?:\\b)?(?=$|[|)])")


def plural_too(pattern: str) -> str:
    """``pattern`` made to match the plural of each word it closes: 'pump' and
    'pumps', 'branch' and 'branches', 'gully' and 'gullies'. A pattern that
    closes no word, or closes on a figure, is unchanged."""
    if "y" in pattern:
        pattern = _WORD_Y_RE.sub(lambda m: "(?:ys?|ies)" + m.group(0)[1:], pattern)
    return _WORD_END_RE.sub(lambda m: m.group(1) + r"(?:e?s)?\b", pattern)


_COMPILED = [(u, [re.compile(k, re.I) for k in ks]) for u, ks in _RULES]

# The one table of unit spellings for bills: the reader, the rate card pricing
# (boq_pricing.norm_unit), the benchmark and the answer checks all name a unit
# through it. Each name is followed by its spellings; case, spaces, dots,
# hyphens and "^" make no difference, nor does "per" or "/" before the unit.
_LENGTHS = {
    "m": "m metre metres meter meters mtr mtrs",
    "mm": "mm millimetre millimetres millimeter millimeters",
    "cm": "cm centimetre centimetres centimeter centimeters",
    "km": "km kilometre kilometres kilometer kilometers",
    "ft": "ft foot feet", "yd": "yd yds yard yards", "in": "in inch inches",
}
_POWERS = {"": ("linear", "lin", "running"), "2": ("square", "sq"), "3": ("cubic", "cu")}
_SPELLINGS = {
    "m": "lm rm ml rmt rmtr lmt lmtr mrun m/run metrerun meterrun", "m2": "mq smt sqmt", "m3": "mc cbm cumt",
    "ft": "lf lft rft", "ft2": "sf sft", "ft3": "cf cft", "yd2": "sy", "yd3": "cy",
    "ha": "ha hectare hectares", "acre": "acre acres",
    "nr": "nr no nos no's number ea each pcs pce pc piece pieces unit units",
    "t": "t tonne tonnes mt metricton metrictons metrictonne metrictonnes mton mtons ton tons",
    "kg": "kg kgs kilogram kilograms kilogramme kilogrammes kilo kilos",
    "g": "g gram grams", "lb": "lb lbs pound pounds",
    "l": "l litre litres liter liters ltr",
    "months": "month months mth mths", "week": "week weeks wk wks", "day": "day days", "hour": "hour hours hr hrs",
    "manday": "manday mandays", "manhour": "manhour manhours manhr manhrs",
    "sum": "sum ls l/s lumpsum item items lot provsum provisionalsum ps pcsum primecostsum",
    "roll": "roll rolls", "sheet": "sheet sheets", "system": "system systems",
    "set": "set sets", "pair": "pair pairs", "bay": "bay bays", "%": "% percent",
    "bag": "bag bags", "job": "job jobs", "trip": "trip trips", "visit": "visit visits", "point": "point points",
}


def _unit_table() -> Dict[str, str]:
    """Every spelling and the unit's one name."""
    table = {s: name for name, spelled in _SPELLINGS.items() for s in spelled.split()}
    for length, spelled in _LENGTHS.items():
        for word in spelled.split():
            for power, before in _POWERS.items():
                table[word + power] = length + power
                table.update({b + word: length + power for b in before})
    return table


_CANON = _unit_table()
PER_RE = re.compile(r"^\s*(?:per\b[\s/-]*|/\s*)", re.I)


def unit_key(u: str) -> str:
    """A unit as the table spells it: "Per Sq. M" is "sqm"."""
    u = (u or "").lower().replace("\u00b2", "2").replace("\u00b3", "3")
    whole, bare = (re.sub(r"[\s.^-]", "", text) for text in (u, PER_RE.sub("", u)))
    return whole if whole in _CANON else bare


def canon_unit(u: str) -> str:
    """Normalise a unit token (mq->m2, cum->m3, nos->nr, tonne->t, ls->sum ...)."""
    return _CANON.get(unit_key(u)) or PER_RE.sub("", (u or "").lower()).replace(
        "\u00b2", "2").replace("\u00b3", "3").replace(" ", "")


def is_unit(u: str) -> bool:
    """True for a unit the table holds."""
    return unit_key(u) in _CANON


#: The spellings that are a unit after a figure in a sentence too. The others
#: are a unit only in a cell: in "the 2 pieces above" and "laid 2 metres deep"
#: they are words.
_IN_A_SENTENCE = frozenset("lm rm mq sqm cum mc nos no ea each pcs tonne ton ls item lot".split())


def sentence_unit(token: str) -> str:
    """The unit a token after a figure in a sentence names; the token itself
    when it is a word there, or no unit."""
    key = unit_key(token)
    return _CANON.get(key, key) if key in _IN_A_SENTENCE else key


#: The units themselves, as the table names them.
BILL_UNITS = frozenset(_CANON.values())


def bill_unit(cell: Any) -> str:
    """The unit a bill's unit cell states, by the one table ("Sq. Mtrs" and
    "m2", "No's" and "nr"); the word as it stands when the table does not hold
    it, "" for a cell that states none."""
    text = "" if cell is None else str(cell).strip()
    if text.lower() in ("nan", "none") or not re.search(r"[^\W_]|%", text):  # "-" states no unit
        return ""
    plain = re.sub(r"['\u2019]", "", text)
    return canon_unit(plain if is_unit(plain) else text)


#: One word for two weights, a metric and a short ton: never turned into another unit.
TON_WORDS = ("ton", "tons")


def in_one_unit(quantity: Optional[float], written: str, stated: str) -> Tuple[Optional[float], str, str]:
    """A quantity whose own unit is ``written``, in the unit ``stated`` for its
    line: ``(quantity, unit, why)``. With one of them blank the other is the
    unit. Two ways of counting whole things (nr, set, item) hold no size to
    convert: the count stands. So does one of them against a lump sum. Two that
    do not turn into each other give no quantity, and ``why`` names both."""
    from app.agents.base.formulas.construction_formulas_planning import convert_units

    if quantity is None or not written or not stated or canon_unit(written) == canon_unit(stated):
        return quantity, stated or written, ""
    if all(canon_unit(u) in ("nr", "set") or unit_key(u) in ("item", "items") or (canon_unit(u) == "sum" and quantity == 1)
           for u in (written, stated)):
        return quantity, stated, ""
    known = [u if unit_key(u) in TON_WORDS else canon_unit(u) for u in (written, stated)]
    turned = convert_units(quantity, *known).get("value_out")
    if turned is None:
        return None, stated, (f"the quantity is in {written} and the unit stated is {stated}: one does not turn into "
                              "the other, so say which is meant")
    return turned, stated, ""


_FIGURE_WORD_RE = re.compile(r"\d+(?:[.,]\d+)?")


def split_unit_suffix(key: str) -> Tuple[str, str]:
    """A quantity key's name and the unit it ends with: "steel_kg" is
    ("steel", "kg"), "site_concrete" is ("site_concrete", ""). After a figure
    the unit is a size in the name ("blockwork_200_mm"), not the quantity's."""
    words = str(key).split("_")
    for n in range(min(3, len(words) - 1), 0, -1):
        unit = " ".join(words[-n:])
        if is_unit(unit) and any(words[:-n]):
            return (str(key), "") if _FIGURE_WORD_RE.fullmatch(words[-n - 1]) else ("_".join(words[:-n]), unit)
    return str(key), ""


def plain_name(text: str) -> str:
    """A name as it is compared: lower case, and every character that is not
    a letter or a figure is a space."""
    return " ".join(re.sub(r"[\W_]+", " ", str(text or "").lower()).split())


def infer_unit(description: str) -> Optional[str]:
    """The unit this kind of work is usually measured in, for the suspect-unit
    note only: no line is priced or changed by it. None when no rule fits."""
    d = (description or "").strip()
    for unit, pats in _COMPILED:
        for p in pats:
            if p.search(d):
                return unit
    return None


def reconcile_unit(parsed_unit: str, description: str) -> Tuple[str, str, bool, Optional[str]]:
    """The unit a line states, and whether its work type is usually measured
    in another.

    Returns ``(unit, source, suspect, expected)``:
      * ``source`` is ``"not stated"`` for a blank or unreadable unit, and the
        unit is then ``""``: none is guessed from the wording. Else ``"parsed"``.
      * ``suspect`` is True when a STATED unit contradicts the inferred unit --
        the stated unit is KEPT (never overwrite priced data) and flagged, with
        ``expected`` holding the work-type unit.
    """
    p = (parsed_unit or "").strip()
    if not p or p.lower() == "nan":
        return "", "not stated", False, None
    inferred = infer_unit(description)
    if inferred and canon_unit(p) != canon_unit(inferred):
        return p, "parsed", True, inferred
    return p, "parsed", False, None
