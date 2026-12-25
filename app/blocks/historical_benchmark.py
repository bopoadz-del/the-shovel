"""Historical benchmark block — lightweight, extensible unit-rate source.

Provides plausible, clearly-labeled construction unit rates for common items
(concrete, steel, formwork, etc.) with regional location factors. The block
is intentionally simple: no drifting hardcoded RS-Means snapshot, no ML model.
Rates can be overridden per-item via the learning_engine / record action so
the platform accumulates real project data over time.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.universal_base import UniversalBlock
from app.lib.boq_units import _PER_RE, canon_unit, is_unit, plain_name, split_unit_suffix


# Base rates for frequently-estimated construction items, in the currency their
# sources quote (data: config/rate_card.json), carried with each figure and never
# converted.
# INDICATIVE US-national-average general-knowledge figures — a day-one FALLBACK,
# not a priced rate book. Every response flags them as indicative and recommends
# loading the project's own rates / supplier quotes.
#
# `basis` states what each rate INCLUDES so a caller never sums inconsistent
# bases blindly:
#   "material"     — supply only (no placing/fixing labour)
#   "all_in"       — supply-and-fix / in-place (material + labour)
#   "plant_labour" — plant + labour only (no material)
BENCHMARK_CURRENCY = json.loads(
    (Path(__file__).resolve().parents[2] / "config" / "rate_card.json").read_text(encoding="utf-8")
)["benchmark_currency"]

_BASIS_NOTE = {
    "material": "supply only — placing/fixing labour NOT included",
    "all_in": "supply-and-fix (material + labour) in place",
    "plant_labour": "plant + labour only — no material",
}
_BASE_RATES: Dict[str, Dict[str, Any]] = {
    "concrete": {"unit": "m3", "base": 150.0, "basis": "material",
                 "note": "Ready-mix concrete supply, ~30 MPa (excl. place/pour/finish)."},
    "ready-mix concrete": {"unit": "m3", "base": 150.0, "basis": "material",
                 "note": "Ready-mix concrete supply, ~30 MPa (excl. place/pour/finish)."},
    "steel": {"unit": "kg", "base": 1.0, "basis": "material",
              "note": "Reinforcing steel / rebar supply (excl. cut/bend/fix)."},
    "rebar": {"unit": "kg", "base": 1.0, "basis": "material",
              "note": "Reinforcing steel / rebar supply (excl. cut/bend/fix)."},
    "reinforcing steel": {"unit": "kg", "base": 1.0, "basis": "material",
              "note": "Reinforcing steel / rebar supply (excl. cut/bend/fix)."},
    "structural steel": {"unit": "kg", "base": 2.5, "basis": "material",
              "note": "Fabricated structural steel sections supply (excl. erection)."},
    "formwork": {"unit": "m2", "base": 35.0, "basis": "all_in",
              "note": "Traditional formwork, incl. labour for erection/stripping."},
    "blockwork": {"unit": "m2", "base": 45.0, "basis": "all_in",
              "note": "CMU blockwork, supply and lay."},
    "block wall": {"unit": "m2", "base": 45.0, "basis": "all_in",
              "note": "CMU blockwork, supply and lay."},
    "plaster": {"unit": "m2", "base": 18.0, "basis": "all_in",
              "note": "Internal plaster finish, applied."},
    "paint": {"unit": "m2", "base": 12.0, "basis": "all_in",
              "note": "Emulsion paint, two coats, applied."},
    "tiles": {"unit": "m2", "base": 60.0, "basis": "all_in",
              "note": "Ceramic floor/wall tiles, incl. fixing."},
    "backfill": {"unit": "m3", "base": 20.0, "basis": "all_in",
              "note": "Imported granular backfill and compaction."},
    "asphalt": {"unit": "m2", "base": 40.0, "basis": "all_in",
              "note": "Asphalt paving, 50 mm, laid."},
    "excavation": {"unit": "m3", "base": 15.0, "basis": "plant_labour",
              "note": "Bulk excavation, machine (plant + operator)."},
    "earthworks": {"unit": "m3", "base": 15.0, "basis": "plant_labour",
              "note": "Bulk earthworks (plant + labour)."},
}

# Regional location cost factors (multipliers on the US-national-average base).
# INDICATIVE rough construction-cost indices from general knowledge — NOT a
# sourced index (Turner / RLB-style ballparks). Unknown location -> factor 1.0
# with `location_matched=False` so the caller knows it fell back to the US base.
_LOCATION_FACTORS: Dict[str, float] = {
    # North America
    "us national average": 1.0, "united states": 1.0, "usa": 1.0, "us": 1.0,
    "us nyc": 1.35, "new york": 1.35, "us sf": 1.40, "san francisco": 1.40,
    "canada": 1.15, "toronto": 1.20, "vancouver": 1.22,
    # Middle East / GCC
    "saudi arabia": 0.85, "saudi": 0.85, "ksa": 0.85, "riyadh": 0.85,
    "jeddah": 0.88, "dammam": 0.84, "neom": 0.95,
    "uae": 0.95, "united arab emirates": 0.95, "dubai": 0.95,
    "abudhabi": 0.95, "abu dhabi": 0.95, "sharjah": 0.92,
    "qatar": 0.98, "doha": 0.98, "kuwait": 0.92, "bahrain": 0.90,
    "oman": 0.82, "muscat": 0.82, "jordan": 0.70, "amman": 0.70,
    "lebanon": 0.72, "iraq": 0.80, "baghdad": 0.80,
    # North Africa
    "egypt": 0.55, "cairo": 0.55, "morocco": 0.60, "casablanca": 0.60,
    "algeria": 0.58, "tunisia": 0.55, "libya": 0.62,
    # Sub-Saharan Africa
    "south africa": 0.65, "johannesburg": 0.65, "cape town": 0.66,
    "nigeria": 0.70, "lagos": 0.70, "kenya": 0.60, "nairobi": 0.60,
    "ghana": 0.65, "ethiopia": 0.55, "tanzania": 0.58,
    # Europe
    "uk": 1.25, "united kingdom": 1.25, "london": 1.35, "ireland": 1.20,
    "dublin": 1.22, "germany": 1.30, "france": 1.25, "paris": 1.32,
    "netherlands": 1.30, "spain": 1.00, "madrid": 1.02, "italy": 1.05,
    "poland": 0.80, "switzerland": 1.70, "zurich": 1.75, "sweden": 1.35,
    "norway": 1.55, "portugal": 0.95, "turkey": 0.65, "istanbul": 0.65,
    # Asia-Pacific
    "australia": 1.30, "sydney": 1.35, "melbourne": 1.30,
    "new zealand": 1.20, "singapore": 1.20, "japan": 1.25, "tokyo": 1.35,
    "south korea": 1.00, "seoul": 1.02, "hong kong": 1.45,
    "china": 0.60, "shanghai": 0.70, "beijing": 0.68,
    "malaysia": 0.55, "kuala lumpur": 0.55, "indonesia": 0.50, "jakarta": 0.50,
    "philippines": 0.50, "manila": 0.50, "thailand": 0.55, "bangkok": 0.55,
    "vietnam": 0.45, "india": 0.35, "mumbai": 0.35, "delhi": 0.35,
    "pakistan": 0.35, "bangladesh": 0.35, "sri lanka": 0.40,
    # Latin America
    "brazil": 0.65, "sao paulo": 0.68, "mexico": 0.60, "mexico city": 0.62,
    "argentina": 0.55, "chile": 0.75, "colombia": 0.58, "peru": 0.55,
}

# Project-type factors.
_PROJECT_TYPE_FACTORS: Dict[str, float] = {
    "general_building": 1.0,
    "building": 1.0,
    "data_center": 1.15,
    "solar_plant": 0.95,
    "wind_farm": 1.05,
    "infrastructure": 0.95,
    "industrial": 1.10,
    "residential": 0.95,
    "commercial": 1.0,
    "healthcare": 1.20,
}


def _module_source_path() -> str:
    """This module's path relative to the repository (``app/...``)."""
    import os
    here = os.path.abspath(__file__)
    root = os.path.abspath(os.path.join(os.path.dirname(here), "..", ".."))
    return os.path.relpath(here, root).replace(os.sep, "/")


def _normalize(text: str) -> str:
    """Lower case; every character that is not a letter or a figure reads as a
    space, so a name is found whatever its punctuation ('Concrete, C30/37')."""
    return plain_name(text)


_ENDINGS_RE = re.compile(r"(?:ements?|ions?|ings?|al|ed|es|s)$")


def _stem(word: str) -> str:
    """A word without the ending its form gives it: 'tile', 'tiles', 'tiled'
    and 'tiling' share one, so do 'excavate' and 'excavation', and the two
    spellings 'centre' and 'center'."""
    word = re.sub(r"([bt])re(s?)$", r"\1er\2", word)
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    stem = _ENDINGS_RE.sub("", word)
    stem = stem if len(stem) >= 3 else word
    return stem[:-1] if stem.endswith("e") and len(stem) > 3 else stem


def _same_word(a: str, b: str) -> bool:
    """One word in two forms: 'beam' and 'beams', 'paint' and 'painted'."""
    return a == b or (min(len(a), len(b)) >= 3 and _stem(a) == _stem(b))


def _holds_words(name_words: list, key_words: list) -> bool:
    """True when ``key_words`` stand in ``name_words`` as a run of whole words."""
    return bool(_runs(name_words, key_words))


def _runs(name_words: list, key_words: list) -> list:
    """Where ``key_words`` stand in ``name_words`` as a run: the start of each."""
    n = len(key_words)
    return [i for i in range(len(name_words) - n + 1)
            if all(_same_word(a, b) for a, b in zip(name_words[i:i + n], key_words))]


def _trade_words(words: list) -> list:
    """``words`` with a trade's '-work' form read as the trade: 'plasterwork'
    is plaster applied. Only for a row that includes the work ('all_in'), or
    one its other words name too ('structural steelwork'): 'steelwork' alone is
    not the steel row's bar supply."""
    applied = [key for key, row in _BASE_RATES.items() if row["basis"] == "all_in" and " " not in key]
    out = []
    for word in words:
        bare = re.sub(r"works?$", "", word)
        held = any(_same_word(word, key) for key in _BASE_RATES)
        out.append(bare if not held and bare and any(_same_word(bare, key) for key in applied) else word)
    bared = [re.sub(r"(?<=\w{3})works?$", "", word) for word in out]
    long_rows = [_normalize(key).split() for key in _BASE_RATES if len(_normalize(key).split()) > 1]
    return bared if any(_holds_words(bared, kw) and not _holds_words(out, kw) for kw in long_rows) else out


# Words that begin what the work is done to: "formwork | to concrete slab".
_OBJECT_RE = re.compile(
    r"\b(?:for|to|around|round|under|underneath|beneath|below|behind|between|over|above|on)\b")


def _match_item(name: str) -> list:
    """The table rows a name could mean.

    The words naming the work are read before the words naming what it is
    done to ('formwork to concrete slab' is formwork). A row is found when its
    words stand there as whole words (so 'steel' is not found inside another
    word). A row whose words sit inside a longer row also found is dropped,
    and so is a material standing right before another row's words ('steel
    formwork', 'concrete tiles'): it says what that work is made of. Rows
    holding one and the same rate count once. More than one row left means
    the name alone does not say which: the caller decides by the unit asked,
    or refuses."""
    words = _trade_words(_normalize(name).split())
    keys = {key: _normalize(key).split() for key in _BASE_RATES}
    head = _trade_words(_OBJECT_RE.split(_normalize(name), maxsplit=1)[0].split())
    found = {key: kw for key, kw in keys.items() if _holds_words(head, kw)}
    if not found:
        head = words
        found = {key: kw for key, kw in keys.items() if _holds_words(head, kw)}

    def _describes(key: str, kw: list) -> bool:
        """The row is a material and each time it stands before another row's words."""
        ends = [i + len(kw) for i in _runs(head, kw)]
        starts = {i for other, okw in found.items() if other != key for i in _runs(head, okw)}
        return _BASE_RATES[key]["basis"] == "material" and all(end in starts for end in ends)

    rows: list = []
    rates: list = []
    for key, kw in found.items():
        inside_longer = any(len(other) > len(kw) and _holds_words(other, kw) for other in found.values())
        rate = [_BASE_RATES[key][field] for field in ("unit", "base", "basis")]
        if not inside_longer and not _describes(key, kw) and rate not in rates:
            rows.append(key)
            rates.append(rate)
    return [named for row in rows for named in _named_apart(row, head)]


def _named_apart(row: str, words: list) -> list:
    """``row``, or the longer rows it may stand for.

    'steel' alone is its own row, but the table also prices two kinds of steel
    apart. When the name says more than the shared word ('steel beams'), its
    other words choose the kind, by the words themselves in any order or by the
    work category they fall in; when they do not, every kind is returned."""
    from app.lib.boq_pricing import categorize

    words = [word for word in words if not is_unit(word)]
    kw = _normalize(row).split()
    kinds = [k for k in _BASE_RATES if len(_normalize(k).split()) > len(kw) and _holds_words(_normalize(k).split(), kw)]
    if len({_BASE_RATES[k]["base"] for k in kinds}) < 2 or len(words) == len(kw):
        return [row]
    said = [k for k in kinds if all(any(_same_word(w, k_word) for w in words) for k_word in _normalize(k).split())]
    said = said or [k for k in kinds if categorize(k) == categorize(" ".join(words))]
    if any(_BASE_RATES[k]["base"] == _BASE_RATES[row]["base"] for k in said) and len(said) == 1:
        return [row]
    return said or kinds


def _held_units_per(asked_unit: Optional[str], held_unit: str) -> Optional[float]:
    """How many of the table's unit make one of the unit asked for: 1.0 when
    none was asked or both are one unit, None when the unit converter cannot
    turn one into the other (a rate per m3 has no rate per m2). A unit is read
    by its own spelling, then by the bill readers' table of spellings ("MT");
    a "ton" may be metric or short, so it is never turned into another unit."""
    from app.agents.base.formulas.construction_formulas_planning import convert_units
    from app.lib.boq_pricing import norm_unit

    asked = str(asked_unit or "").strip()
    if not asked or canon_unit(asked) == canon_unit(held_unit):
        return 1.0
    per = convert_units(1.0, asked, held_unit).get("value_out")
    return per if per is not None else convert_units(1.0, norm_unit(asked), held_unit).get("value_out")


def _location_factor(location: Optional[str]) -> tuple[float, bool]:
    """Return (factor, matched). No location, or one the index does not hold,
    -> (1.0, False): the table's own base rates, with no factor applied."""
    norm = _normalize(location or "")
    if norm in _LOCATION_FACTORS:
        return _LOCATION_FACTORS[norm], True
    return 1.0, False


def _location_note(location: Optional[str], matched: bool) -> str:
    """What the answer says about the location behind its rates."""
    if matched:
        return ""
    given = f"'{location}' is not in the location index" if location else "No location was given"
    return (f" NOTE: {given}: these are the table's base rates (a US national "
            "average) with no location factor applied. Name a location to apply its factor.")


def _project_factor(project_type: Optional[str]) -> tuple[float, bool]:
    """Return (factor, matched). A project type the table does not hold ->
    (1.0, False): no project-type factor is applied and the answer says so.
    The name is read the same way on both sides ('data center', 'data-centre'
    and 'datacenter' are one type)."""
    def one_way(name: str) -> str:
        return "".join(_stem(word) for word in _normalize(name).split())

    held = {one_way(key): factor for key, factor in _PROJECT_TYPE_FACTORS.items()}
    joined = {_stem(_normalize(key).replace(" ", "")): factor for key, factor in _PROJECT_TYPE_FACTORS.items()}
    for names, norm in ((held, one_way(project_type or "")),
                        (joined, _stem(_normalize(project_type or "").replace(" ", "")))):
        if norm in names:
            return names[norm], True
    return 1.0, False


def _project_note(project_type: Optional[str], matched: bool) -> str:
    """What the answer says when the project type named is not one held."""
    if matched or not project_type:
        return ""
    return (f" NOTE: '{project_type}' is not a project type the benchmark holds, so no "
            f"project-type factor was applied. It holds: {', '.join(sorted(_PROJECT_TYPE_FACTORS))}.")


def supported_locations() -> list:
    """Distinct location keys the benchmark can price (deduped, sorted)."""
    return sorted(set(_LOCATION_FACTORS))


class HistoricalBenchmarkBlock(UniversalBlock):
    name = "historical_benchmark"
    version = "1.0.0"
    description = "Indicative multi-country construction unit-rate benchmark (day-one fallback)"
    layer = 2
    tags = ["construction", "cost", "benchmark", "unit-rates"]
    requires = []

    default_config = {
        "confidence": "low",
        "source_note": ("Indicative general-knowledge rates (multi-country cost "
                        "factors) — a day-one fallback. Replace with your project "
                        "rates / supplier quotes for pricing."),
    }

    async def process(self, input_data: Any, params: Dict = None) -> Dict:
        params = params or {}
        action = params.get("action") or input_data.get("action") if isinstance(input_data, dict) else None

        if action == "record" and isinstance(input_data, dict):
            # Future: persist user-supplied rates to learning_engine.
            return {
                "status": "success",
                "action": "record",
                "message": "Rate sample recorded (stub — learning_engine integration pending).",
            }

        # Enumerate the countries/locations this benchmark can price.
        if action == "list_locations":
            return {
                "status": "success",
                "action": "list_locations",
                "count": len(supported_locations()),
                "locations": supported_locations(),
            }

        item = params.get("item") or (input_data.get("item") if isinstance(input_data, dict) else "")
        unit = params.get("unit") or (input_data.get("unit") if isinstance(input_data, dict) else "")
        location = params.get("location") or (input_data.get("location") if isinstance(input_data, dict) else None)
        project_type = params.get("project_type") or (input_data.get("project_type") if isinstance(input_data, dict) else "general_building")

        # A name may be a quantity key that ends with its unit ("steel_kg").
        name, key_unit = split_unit_suffix(item or "")
        unit = unit or key_unit
        if key_unit and canon_unit(unit) != canon_unit(key_unit):
            return {
                "status": "error",
                "action": "lookup",
                "item": item,
                "unit": unit,
                "error": f"'{item}' names the unit {key_unit} and the unit given is {unit}. Say which one is meant.",
            }
        rows = _match_item(name)
        if not rows:
            near = [row for row in _BASE_RATES if _normalize(row) in _normalize(name)]
            return {
                "status": "error",
                "action": "lookup",
                "item": item,
                **({"near_rows": {row: _BASE_RATES[row]["unit"] for row in near}} if near else {}),
                "error": (f"No benchmark rate available for '{item}'. Provide a supplier quote or add a custom rate."
                          + (" It holds, inside a longer word: "
                             + ", ".join(f"'{row}' per {_BASE_RATES[row]['unit']}" for row in near)
                             + ". Name that row if it is the one meant." if near else "")),
            }
        # The unit asked decides between rows and is honoured: the rate comes
        # back per that unit, or the lookup refuses and names the unit held.
        held = {row: _BASE_RATES[row]["unit"] for row in rows}
        priced = {row: _held_units_per(unit, held[row]) for row in rows}
        priced = {row: per for row, per in priced.items() if per is not None}
        held_words = ", ".join(f"'{row}' per {held[row]}" for row in rows)
        if not priced:
            return {
                "status": "error",
                "action": "lookup",
                "item": item,
                "unit": unit,
                "held_units": held,
                "error": (f"The benchmark holds {held_words}; a rate per {_PER_RE.sub('', unit)} cannot be worked "
                          "from that. Ask for the rate in the unit held."),
            }
        if len(priced) > 1:
            return {
                "status": "error",
                "action": "lookup",
                "item": item,
                "candidates": sorted(priced),
                "held_units": held,
                "error": (f"'{item}' could mean more than one benchmark row: {held_words}. "
                          "Name the row meant, or the unit the rate is wanted in."),
            }
        key, per_asked = next(iter(priced.items()))

        base = _BASE_RATES[key]
        loc_factor, loc_matched = _location_factor(location)
        proj_factor, proj_matched = _project_factor(project_type)
        converted = per_asked != 1.0
        base_rate = base["base"] * per_asked
        adjusted = base_rate * loc_factor * proj_factor
        # A rate turned into another unit is not rounded to cents: a rate per
        # gram would be 0.00.
        base_rate = round(base_rate, 9) if converted else base["base"]
        adjusted = round(adjusted, 9 if converted else 2)
        basis = base.get("basis", "all_in")
        factor_note = _location_note(location, loc_matched) + _project_note(project_type, proj_matched)

        return {
            "status": "success",
            "action": "lookup",
            "item": item,
            "matched_key": key,
            "basis": basis,
            "basis_note": _BASIS_NOTE.get(basis, ""),
            "location_matched": loc_matched,
            "unit": unit or base.get("unit"),
            "held_unit": base.get("unit"),
            # Every row the name matched: when more than one, the unit asked chose.
            "rows_named": rows,
            "unit_conversion": {
                "held_rate": base["base"],
                "held_unit": base.get("unit"),
                "held_units_per_unit_asked": per_asked,
            } if converted else None,
            "rates": {
                "base": base_rate,
                "adjusted": adjusted,
                "currency": BENCHMARK_CURRENCY,
            },
            "factors": {
                "location_factor": loc_factor,
                "location_matched": loc_matched,
                "project_type_factor": proj_factor,
                "project_type_matched": proj_matched,
                "location": location,
                "project_type": project_type,
            },
            "note": base.get("note", ""),
            "source_note": self.config.get("source_note") + factor_note,
            # What was and was not applied, on its own: a caller that builds
            # its own answer from many lookups says it once.
            "factor_note": factor_note.strip(),
            "confidence": self.config.get("confidence"),
            # The rate is this block's encoded table, not a document: a line
            # stating differing rates names it as such.
            "origin": self.origin(),
        }

    def origin(self) -> Dict[str, str]:
        """Where this block's rates come from, in words a reader can name."""
        return {"kind": "encoded_table", "label": self.description,
                "source": _module_source_path()}
