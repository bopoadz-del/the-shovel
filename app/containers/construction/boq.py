"""Construction container — boq submodule."""

import math
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.core.construction_types import Measurement, SpecItem, RiskItem

from app.lib.boq_units import canon_unit, in_one_unit, is_unit, plain_name, split_unit_suffix
from app.lib.formula_registry import written_in_full
from app.lib.written_number import THE_CALL, lone_point_reading, point_use, point_use_in_a_sentence, read_number, reads_two_ways, scale_reading, scaled, unit_written

from .given import NOT_GIVEN, first_given, printed, the_rest
from .helpers import (_parse_money_str, _safe_float, _quantity_points, _safe_iso_date, _stated_quantity, as_rows,
                      numeric_date_order)
from .stated_quantities import QUANTITIES_ASKED, not_from_words

logger = logging.getLogger(__name__)

#: The answer when every measurement handed over was read out of a document's words.
_ONLY_WORDS = {
    "status": "error",
    "error": ("These figures were read out of a document's words, which do not say which of them are quantities of "
              f"work. Nothing was worked from them. For a drawing, give process_document {QUANTITIES_ASKED}."),
    "needs_input": ["quantities"],
}

# A money/quantity token: digits with optional thousands/decimal separators.
_FIG_NUM = r"([0-9][0-9,.]*[0-9]|[0-9])"
# Bounded label→number gap (currency code, "of", "total", spaces) — keeps a
# label from grabbing a figure that belongs to a later clause.
_FIG_GAP = r"[^0-9%]{0,30}?"
_FIG_PCT = r"([0-9]+(?:[.,][0-9]+)?)\s*(?:%|percent)"
# A word placing an amount before the current period ("previous",
# "previously", "prior", "earlier", "already").
_BEFORE_WORD = r"(?:previous(?:ly)?|prior|earlier|already)"
# A word stating an amount as a running total from the start of the works
# ("to date", "cumulative"), and the nouns that name a valuation of work.
_TO_DATE_WORD = r"(?:to\s+date|cumulative)"
_VALUE_NOUN = (r"(?:valuation|value(?:\s+of\s+(?:the\s+)?works?(?:\s+done)?)?"
               r"|work\s+done|work\s+valued)")


_CCY = r"(?:sar|aed|usd|qar|omr|bhd|kwd|\$)"
_MONEY_SUFFIX = {"m": 1e6, "mn": 1e6, "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9}

# Live: "Draft a variation order" succeeded with VO-001 / Total: 0.0 and
# the ask as the description. A draft-ask is not a variation.
_DRAFT_VO_ASK_RE = re.compile(
    r"(?:draft|issue|create|generate|write|prepare|make)\s+"
    r"(?:a(?:n)?\s+)?(?:variation(?:\s+order)?|vo\b|change\s+order)",
    re.I,
)


# What the draft says for an approval detail nobody gave to the call.
_VO_APPROVAL_NOT_GIVEN = {
    "required_approvers": ("Approvers", "not given; the contract sets who approves"),
    "estimated_approval_days": ("Approval days", "not given; the contract sets the approval time"),
}


def _given(value: Any) -> Any:
    """``value`` as given, or None when it holds nothing (None, blank, empty)."""
    if isinstance(value, str):
        value = value.strip()
    elif isinstance(value, (list, tuple)):
        value = [v for v in map(_given, value) if v is not None]
    return None if value is None or value == "" or value == [] else value


def _in_words(value: Any) -> str:
    """A given value as it is printed: a list of names on one line."""
    return ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)


def _vo_scope_after_ask(text: str) -> str:
    """Strip a draft-VO ask so leftover is actual works scope, if any."""
    cleaned = _DRAFT_VO_ASK_RE.sub(" ", text or "")
    cleaned = re.sub(
        r"\b(please|fidic|clause|under|a|an|the|for)\b",
        " ",
        cleaned,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", cleaned).strip(" .:-")


_VO_LINE_UNIT = (
    r"m[23]?|lm|sqm|cum|nr|nos?|ea|each|items?|fittings?|t|tonnes?|kg"
)
_VO_LINE_NUM = r"(?:[0-9][0-9,.]*[0-9]|[0-9])"
# Live tip d9d5971 ask2: "ADD: additional drainage 45 m @ AED 180/m" —
# optional colon/dash after the kind; "12 fittings @ AED 2500 each".
_VO_LINE_RE = re.compile(
    r"\b(?P<kind>ADD|OMIT|OMISSION|DELETE|DEDUCT)\b(?:\s*[:.\-])?\s+"
    r"(?:"
    r"(?P<qty1>" + _VO_LINE_NUM + r")\s*(?P<unit1>" + _VO_LINE_UNIT + r")\s+"
    r"(?P<desc1>[^\n@]+?)"
    r"|"
    r"(?P<desc2>[^\n@]+?)\s+(?P<qty2>" + _VO_LINE_NUM + r")\s*(?P<unit2>"
    + _VO_LINE_UNIT + r")"
    r")"
    r"\s+(?:@|at)\s*(?:(?:sar|aed|usd|qar|omr|bhd|kwd|\$)\s*)?"
    r"(?P<rate>" + _VO_LINE_NUM + r")(?![0-9]|[.,][0-9])"
    # A size is not a rate: "at 2.5 to 3 m deep", "at 4 m depth".
    r"(?!\s*(?:to|-|\u2013)\s*[0-9])(?!\s*(?:mm|cm|m|km)\b)"
    r"(?:\s*/\s*(?P<per>" + _VO_LINE_UNIT + r")\b)?",
    re.I,
)


def _parse_vo_priced_lines(text: str, unread: Optional[List[Dict[str, Any]]] = None,
                           cells: Optional[List[Tuple[str, str]]] = None) -> List[Dict[str, Any]]:
    """Parse ADD/OMIT qty-unit-desc @ rate lines from an operator ask. A line
    whose quantity or rate is not one number is added to ``unread`` as written.
    Each figure's name and text is added to ``cells``."""
    lines: List[Dict[str, Any]] = []
    if not text:
        return lines
    seen: set[tuple] = set()
    found = list(_VO_LINE_RE.finditer(text))
    point_groups = point_use((m.group(g) for m in found for g in ("qty1", "qty2", "rate")), given_in_the_call=True)
    for m in found:
        kind = m.group("kind").upper()
        if kind in {"OMISSION", "DELETE", "DEDUCT"}:
            kind = "OMIT"
        qty = _parse_money_str(m.group("qty1") or m.group("qty2") or "0", point_groups)
        unit = (m.group("unit1") or m.group("unit2") or "").strip()
        desc = (m.group("desc1") or m.group("desc2") or "").strip(" :-")
        rate = _parse_money_str(m.group("rate") or "0", point_groups)
        if qty is None or rate is None:
            if unread is not None and m.group(0).strip() not in [u["line"] for u in unread]:
                unread.append({"line": m.group(0).strip(), "why": "its quantity or rate could not be read as one number"})
            continue
        if qty <= 0 or rate <= 0:
            continue
        per = m.group("per") or ""
        if is_unit(per) and is_unit(unit):
            qty, unit, why = in_one_unit(qty, unit, per)
            if why:
                if unread is not None and m.group(0).strip() not in [u["line"] for u in unread]:
                    unread.append({"line": m.group(0).strip(), "why": why})
                continue
        amount = round(float(qty) * float(rate), 2)
        signed = -amount if kind == "OMIT" else amount
        key = (kind, float(qty), unit.lower(), desc.lower(), float(rate))
        if key in seen:
            continue
        seen.add(key)
        if cells is not None:
            cells += [(f"{desc} quantity", m.group("qty1") or m.group("qty2")), (f"{desc} rate", m.group("rate"))]
        lines.append({
            "kind": kind,
            "description": desc,
            "quantity": float(qty),
            "unit": unit,
            "rate": float(rate),
            "amount": signed,
        })
    return lines


def vo_line_text(line: Any) -> str:
    """A variation line in words, holding only what the line gives."""
    if not isinstance(line, dict):
        return str(line)
    has = {k: v for k, v in line.items() if v is not None and v != ""}
    words = [str(has[k]) for k in ("kind", "quantity", "unit", "description") if k in has]
    if "rate" in has:
        words.append(f"@ {has['rate']}")
    if "amount" in has:
        words.append(f"= {has['amount']}")
    return " ".join(words)


_VO_FIGURES = ("quantity", "rate", "amount")
_VO_NO_COST = "it holds no amount, and no quantity and rate"


def _vo_reading_notes(cells: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """What a variation says of the figures that were read by a choice: a lone
    mark, and a letter K, M or B after an amount or a rate."""
    point_groups = point_use((value for _, value in cells), given_in_the_call=True)
    points, said = lone_point_reading(cells, point_groups)
    notes = [said] + [scale_reading(name, value, point_groups=point_groups, amount=name.endswith("amount"))
                      for name, value in cells]
    notes = [note for note in notes if note]
    return {**({"reading_notes": notes} if notes else {}), **({"lone_point_cells": points} if points else {})}


def _vo_line_amount(line: Any, point_groups: Optional[bool] = THE_CALL) -> Optional[float]:
    """The signed cost of a supplied variation line, None when it has none
    (see _vo_line_read)."""
    return _vo_line_read(line, point_groups)["amount"]


def _vo_line_read(line: Any, point_groups: Optional[bool] = THE_CALL) -> Dict[str, Any]:
    """A supplied variation line with its signed ``amount``; when that is None,
    ``why`` names the figure that could not be read or the units that differ.

    A line states its cost either as ``amount`` directly, or as a
    ``quantity`` and a ``rate`` to be multiplied. The card names those exact
    fields, so a line given as {quantity, rate} (no amount) is priced here as
    quantity x rate rather than refused as "no cost". OMIT/DELETE/DEDUCT lines
    are negative; a line that names no kind keeps the sign its own quantity and
    rate give it. A quantity is turned into the unit the line states, and into
    the one its rate is per.
    """
    if not isinstance(line, dict):
        return {"amount": None}
    kind = str(line.get("kind") or "").upper()
    sign = -1.0 if kind in {"OMIT", "OMISSION", "DELETE", "DEDUCT"} else 1.0
    amt = line.get("amount")
    if amt is not None and str(amt) != "":
        val = _parse_money_str(amt, point_groups, amount=True) if isinstance(amt, str) else _safe_float(amt, None)
        if val is not None:
            # A signed amount keeps its sign; an unsigned magnitude takes the
            # line's kind.
            return {**line, "amount": val if val < 0 else sign * val}
    qty = line.get("quantity")
    rate = line.get("rate")
    if qty is not None and rate is not None:
        q = _parse_money_str(qty, point_groups) if isinstance(qty, str) else _safe_float(qty, None)
        r = _parse_money_str(rate, point_groups) if isinstance(rate, str) else _safe_float(rate, None)
        figure, per = q, unit_written(rate, rate=True)
        q, unit, why = in_one_unit(q, unit_written(qty), str(line.get("unit") or "").strip())
        if per and not why and (is_unit(unit) or not unit):
            q, unit, why = in_one_unit(q, unit, per)
        if why:
            return {**line, "amount": None, "why": why}
        if q is not None and r is not None and q != 0 and r != 0:
            turned = {"quantity": q, "unit": unit, "quantity_as_written": qty} if q != figure else {}
            return {**line, **turned,
                    "amount": round(sign * abs(q) * abs(r), 2) if kind else round(q * r, 2)}
    unread = [f"its {key} {line[key]!r} could not be read as one number" for key in _VO_FIGURES
              if isinstance(line.get(key), str) and line[key].strip()
              and _parse_money_str(line[key], point_groups, amount=key == "amount") is None]
    return {**line, "amount": None, "why": "; ".join(unread) or _VO_NO_COST}


def _vo_figures(lines: List[Any]) -> Tuple[List[Tuple[str, Any]], Optional[bool]]:
    """The figures of a variation's lines, each with its name, and how they use
    the point."""
    cells = [(f"{line.get('description') or f'line {n}'} {key}", line.get(key))
             for n, line in enumerate(lines, 1) if isinstance(line, dict) for key in _VO_FIGURES]
    return cells, point_use((value for _, value in cells), given_in_the_call=True)


def _variation_has_draft_facts(vo_data: Any, text: str) -> bool:
    """True when there is a works description and a positive cost.

    Priced ADD/OMIT lines in the operator ask are draft facts — live Phase 2
    ask1 used to refuse because only ``vo_data.direct_cost`` counted.
    """
    data = vo_data if isinstance(vo_data, dict) else {}
    # Pre-supplied priced lines (e.g. built from a top-level `amount`, or a line
    # given as quantity x rate with no amount) are draft facts in their own right.
    lines = data["lines"] if isinstance(data.get("lines"), list) else []
    point_groups = _vo_figures(lines)[1]
    if any(_vo_line_amount(l, point_groups) for l in lines if isinstance(l, dict)):
        return True
    desc = str(data.get("description") or "").strip()
    joined = " ".join(x for x in (desc, text) if x)
    if _parse_vo_priced_lines(joined):
        return True
    try:
        cost = float(data.get("direct_cost") or 0)
    except (TypeError, ValueError):
        cost = 0.0
    scope = _vo_scope_after_ask(joined)
    return bool(scope) and cost > 0


def _follow_on_rfi_from_text(text: str) -> Optional[Dict[str, Any]]:
    """Draft one follow-on RFI from the operator ask (live M10)."""
    t = text or ""
    if not re.search(
        r"follow-on rfi|\bdraft a(?:n)? (?:follow[- ]on )?rfi\b|"
        r"request for information",
        t,
        re.I,
    ):
        return None
    prior = re.search(r"\b(RFI\s*0*\d+)\b", t, re.I)
    prior_s = re.sub(r"\s+", "", prior.group(1)).upper() if prior else "the prior RFI"
    question = (
        t.strip()
        or f"Please confirm the Engineer response to {prior_s}."
    )
    return {
        "status": "success",
        "action": "rfi_generator",
        "rfi_number": "DRAFT-RFI",
        "question": question,
        "rfis": [{
            "rfi_number": "DRAFT-RFI",
            "subject": f"Follow-on to {prior_s}",
            "question": question,
        }],
        "total_rfis": 1,
        "note": (
            "Draft follow-on RFI from operator facts — not a submitted RFI. "
            "Do not rewrite this as a Work Inspection Request."
        ),
    }


#: What a message calls each amount it states.
_MESSAGE_AMOUNTS = {
    "contract_value": "contract value", "gross_valuation": "gross valuation", "measured_works": "measured works",
    "materials_on_site": "materials on site", "advance_payment": "advance payment",
    "previous_certified": "amount certified before",
}


def _two_ways_asked(unread: List[Tuple[str, str]]) -> Dict[str, Any]:
    """The amounts a message states whose one mark reads two ways, asked for by
    name with both readings: one left out would be taken as not given."""
    return {
        "status": "error", "needs_input": True, "missing": [name for name, _ in unread],
        "error": lone_point_reading([(_MESSAGE_AMOUNTS[name], text) for name, text in unread], None)[1],
        "question": " ".join(
            f"Is the {_MESSAGE_AMOUNTS[name]} "
            + " or ".join(written_in_full(read_number(text, point_groups=use)) for use in ("," in text, "," not in text)) + "?"
            for name, text in unread),
    }


def _still_unread(unread: List[Tuple[str, str]], *given: Any) -> List[Tuple[str, str]]:
    """The amounts of a message nothing else settles: the call gives no figure of
    its own under that name, or gives a contract value that is neither reading."""
    left = []
    for name, text in unread:
        names = (name, "advance_paid") if name == "advance_payment" else (name,)
        own = next((src[n] for src in given if isinstance(src, dict) for n in names if src.get(n) not in _IPC_EMPTY), None)
        readings = [read_number(text, point_groups=use) for use in (True, False)]
        if own is None or (name == "contract_value" and _stated_number(own) not in readings):
            left.append((name, text))
    return left


def _message_reading_note(cells: List[Tuple[str, str]], text: str) -> List[str]:
    """What to say of the amounts read as the message's other figures show."""
    note = lone_point_reading([(_MESSAGE_AMOUNTS[name], figure) for name, figure in cells], point_use_in_a_sentence(text))[1]
    return [note] if note else []


def _cashflow_figures_from_message(text: str, unread: Optional[List[Tuple[str, str]]] = None) -> Dict[str, float]:
    """Parse contract value + duration out of a cash-flow request.

    Same contract as _payment_figures_from_message: conservative, fills only
    gaps, callers let explicit params win. A currency-prefixed amount
    ("SAR 60M", "USD 24,000,000") counts as the contract value only when the
    message contains exactly ONE such amount — two amounts would be a guess.
    "18-month" / "18 months" supplies duration_months. An amount that reads two
    ways is added to ``unread``.
    """
    out: Dict[str, float] = {}
    if not text:
        return out
    t = str(text).lower()
    amounts = re.findall(
        rf"{_CCY}\s*([0-9][0-9,.]*)\s*(million|billion|mn|bn|m|b)?\b", t
    )
    if len(amounts) == 1:
        base = _parse_money_str(amounts[0][0], point_use_in_a_sentence(str(text)))
        if base is None and unread is not None and reads_two_ways(amounts[0][0].rstrip(".,")):
            unread.append(("contract_value", amounts[0][0].rstrip(".,")))
        if base:
            out["contract_value"] = scaled(base, _MONEY_SUFFIX.get(amounts[0][1], 1))
    d = re.search(r"\b([0-9]{1,3})\s*[- ]\s*month", t)
    if d:
        out["duration_months"] = float(d.group(1))
    else:
        _word_months = {
            "three": 3, "six": 6, "nine": 9, "twelve": 12,
            "eighteen": 18, "twenty-four": 24, "twenty four": 24,
        }
        for word, months in _word_months.items():
            if re.search(rf"\b{re.escape(word)}[- ]months?\b", t):
                out["duration_months"] = float(months)
                break
    return out


def _payment_figures_from_message(text: str, unread: Optional[List[Tuple[str, str]]] = None,
                                  cells: Optional[List[Tuple[str, str]]] = None) -> Dict[str, float]:
    """Deterministically parse IPC figures out of a chat message.

    The predefined dispatch path sends the raw chat envelope as ``input_data``
    with empty ``params`` — the router does not extract numbers — so a request
    like "gross valuation SAR 10,000,000, retention 10%" arrives with its
    figures only in ``message``. Labels are matched conservatively: a figure is
    used only when its label is explicit, and nothing is guessed. Callers must
    let explicit params/data override anything returned here. An amount whose one
    mark reads two ways ("900,000" with no other figure to show how the message
    writes them) is added to ``unread`` with its name; each amount read is added
    to ``cells`` as written.
    """
    out: Dict[str, float] = {}
    if not text:
        return out
    t = str(text).lower()
    point_groups = point_use_in_a_sentence(str(text))

    def _amount(name: str, *patterns: str) -> Optional[float]:
        # The first label that states an amount; one that reads two ways is it
        # too, so no later label puts another figure in its place.
        nil = None
        for pattern in patterns:
            value, figure = _stated(pattern) or (None, "")
            if value is None and reads_two_ways(figure):
                if unread is not None and (name, figure) not in unread:
                    unread.append((name, figure))
                return None
            if value is not None and cells is not None and (name, figure) not in cells:
                cells.append((name, figure))
            if value:
                return value
            nil = value if nil is None else nil
        return nil

    def _stated(pattern: str) -> Optional[Tuple[Optional[float], str]]:
        # A % right after the number means it is a rate, not an amount: the
        # label's amount is the next figure that is not a rate, if any.
        m = next((hit for hit in re.finditer(pattern, t)
                  if not t[hit.end(1):].lstrip().startswith(("%", "percent"))), None)
        if not m:
            return None
        base = _parse_money_str(m.group(1), point_groups)
        if base is None:
            return None, m.group(1)
        # Optional suffix group: "25M" / "25 million" on labelled amounts.
        suffix = ""
        if m.lastindex and m.lastindex >= 2:
            suffix = (m.group(2) or "").lower()
        return scaled(base, _MONEY_SUFFIX.get(suffix, 1)), m.group(1)

    def _percent(pattern: str) -> Optional[float]:
        # One mark in a percent is its decimal mark: "2,5%", "12.375%".
        m = re.search(pattern, t)
        return read_number(m.group(1), point_groups="," in m.group(1)) if m else None

    _SFX = r"(million|billion|mn|bn|m|b)?"

    v = (_amount("gross_valuation", rf"gross\s+(?:valuation|value|work\s+done(?:\s+to\s+date)?){_FIG_GAP}{_FIG_NUM}",
         # "gross 750000" — live F5; label without the word valuation.
         rf"gross{_FIG_GAP}{_FIG_NUM}",
         # "work valued at 900,000" / "work to the value of 900,000" — the
         # phrasing the live Q12 battery prompt uses (verified failing
         # 2026-08-02: the certificate refused for lack of a valuation).
         rf"work\s+valued\s+at{_FIG_GAP}{_FIG_NUM}",
         rf"value\s+of\s+(?:the\s+)?work(?:\s+done)?{_FIG_GAP}{_FIG_NUM}",
         rf"(?:this\s+period\s+)?certified\s+work{_FIG_GAP}{_FIG_NUM}"))
    if v:
        out["gross_valuation"] = v
    # Live Phase 2 ask2: "measured works SAR 1,200,000" is the QS label
    # for this-period executed work. Not a synonym of "gross valuation".
    v = (
        _amount("measured_works", rf"measured\s+works?{_FIG_GAP}{_FIG_NUM}\s*{_SFX}",
        rf"value\s+of\s+measured\s+works?{_FIG_GAP}{_FIG_NUM}\s*{_SFX}")
    )
    if v:
        out["measured_works"] = v
        out.setdefault("gross_valuation", v)
    v = (
        _amount("materials_on_site", rf"materials?\s+on\s+site{_FIG_GAP}{_FIG_NUM}\s*{_SFX}",
        rf"\bmos\b{_FIG_GAP}{_FIG_NUM}\s*{_SFX}")
    )
    if v:
        out["materials_on_site"] = v
    v = (
        _amount("contract_value", rf"(?:accepted\s+)?contract\s+(?:amount|value|sum|price)(?:\s+of)?{_FIG_GAP}{_FIG_NUM}\s*{_SFX}",
        rf"accepted\s+contract\s+amount{_FIG_GAP}{_FIG_NUM}\s*{_SFX}",
        # "SAR 25M contract" / "25 million contract" — require currency or a
        # scale word so "Package 1 contract" is not a contract_value.
        rf"{_CCY}\s*{_FIG_NUM}\s*{_SFX}\s+contract",
        rf"{_FIG_NUM}\s*(million|billion|mn|bn|m|b)\s+contract")
    )
    if v:
        out["contract_value"] = v
    v = (_percent(rf"{_FIG_PCT}\s*(?:of\s+)?(?:work\s+done|complete|completed|progress)")
         or _percent(rf"work\s+done{_FIG_GAP}{_FIG_PCT}"))
    if v:
        out["work_done_percent"] = v
    v = (_percent(rf"retention{_FIG_GAP}{_FIG_PCT}")
         # reversed order: "10 percent retention" / "10% retention"
         or _percent(rf"{_FIG_PCT}\s+retention"))
    if v:
        out["retention_percent"] = v
    v = (
        _percent(rf"advance(?:\s+payment)?\s+recover\w*{_FIG_GAP}{_FIG_PCT}")
        or _percent(rf"amortis[ae]tion{_FIG_GAP}{_FIG_PCT}")
        or _percent(rf"{_FIG_PCT}\s+amortis")
    )
    if v is not None:
        out["advance_recovery_percent"] = v
    # The advance amount is read whether or not a recovery rate was stated:
    # an ask giving both must not lose the advance (recovery would be 0).
    v = _amount("advance_payment", rf"advance(?:\s+payment)?(?:\s+recover\w*)?{_FIG_GAP}{_FIG_NUM}")
    if v:
        out["advance_payment"] = v
    # The advance's own size, never its recovery rate: a "recover" word
    # between the label and the rate (or right after the label, when the
    # rate comes first) makes it the recovery rate, read above.
    _not_recovery = r"(?![^0-9%]{0,30}?recover)"
    v = (
        _percent(rf"advance(?:\s+payment)?{_not_recovery}{_FIG_GAP}{_FIG_PCT}")
        or _percent(rf"{_FIG_PCT}\s+advance(?!\s+(?:payment\s+)?recover)")
    )
    if v is not None:
        out["advance_percent"] = v
    # The amount certified before this period is named by a word saying
    # "before" next to a form of "certify", in either order and in any of
    # its inflections: "previous certificates", "previously certified",
    # "prior certification", "certified previously". Reading only the one
    # spelling "previous certif..." dropped the adverb form, and the
    # certificate then ran with nothing certified before.
    v = _amount("previous_certified", rf"\b{_BEFORE_WORD}\s+certif\w*(?:\s+total)?{_FIG_GAP}{_FIG_NUM}")
    if v is None:
        v = _amount("previous_certified", rf"\bcertif\w*\s+{_BEFORE_WORD}{_FIG_GAP}{_FIG_NUM}")
    # A stated nil ("previously certified 0") is a stated amount, not a gap.
    if v is not None:
        out["previous_certified"] = v
    # A valuation the ask writes as a running total ("valuation to date",
    # "cumulative value of work done") already holds what earlier
    # certificates covered. Read it as the gross, and mark it: the payment
    # for this period then depends on the amount certified before, which
    # the certificate asks for rather than taking as nil.
    v = (_amount("gross_valuation", rf"\b(?:gross\s+)?{_VALUE_NOUN}\s+{_TO_DATE_WORD}{_FIG_GAP}{_FIG_NUM}\s*{_SFX}",
         rf"\b{_TO_DATE_WORD}\s+(?:gross\s+)?{_VALUE_NOUN}{_FIG_GAP}{_FIG_NUM}\s*{_SFX}"))
    if v:
        out.setdefault("gross_valuation", v)
        out["gross_to_date"] = True
    if unread is not None:
        unread[:] = [row for row in unread if row[0] not in out]
    return out


_IPC_EMPTY = (None, "", 0, 0.0)


def ipc_args_from_ask(text: str, existing: Optional[Dict] = None) -> Dict[str, Any]:
    """Fill an IPC tool-args dict from the operator ask.

    Forced tool_choice and the generic ``construction`` envelope often arrive
    as ``{}`` / ``{action: payment_certificate}``. The figures live in the
    user message. Merge them onto the invocation so ``payment_certificate``
    is never called empty when the ask supplied measured works, retention,
    MOS, or a contract sum. Explicit keys in ``existing`` win.
    """
    out: Dict[str, Any] = dict(existing or {})
    fig = _payment_figures_from_message(text)
    for key, val in fig.items():
        if out.get(key) in _IPC_EMPTY:
            out[key] = val
    if text:
        out.setdefault("message", text)
        out.setdefault("user_message", text)
        out.setdefault("text", text)
    return out



#: What a bought item still needs before it is on site, beside its lead time:
#: the row's field, in calendar days, and its name in words.
_BEFORE_NEED = {"approval_days": "approval of the submittal", "factory_test_days": "factory test",
                "delivery_days": "delivery"}


def _stated_number(value: Any) -> Optional[float]:
    """A figure as given, or written as text with or without its percent sign
    or thousands commas ("15", "8,5%", "1,200.00"); None when it is not a number,
    or is one the call's figures do not decide ("1,250" alone)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    number = read_number(str(value).strip().rstrip("%").strip())
    if number is None:
        return None
    return int(number) if number.is_integer() else number


def _as_share(value: Any) -> Optional[float]:
    """A payment term as a share: "10%", 10 and 0.1 are the same tenth."""
    number = _stated_number(value)
    if number is None or number < 0:
        return None
    return number / 100 if "%" in str(value) or number >= 1 else float(number)


def _value_by_month(activities: List[Dict], value: float) -> Tuple[List[str], List[float], str]:
    """The contract value placed in calendar months by the activities' dates:
    each activity's own value where every one has it, else in proportion to its
    days, spread evenly from its start to its finish. Nothing without dates."""
    spans = []
    dates = [[first_given(names, row) for names in (
        ("start", "planned_start", "early_start", "start_date"),
        ("finish", "planned_finish", "early_finish", "end_date", "end"))] for row in activities]
    month_first, two_ways = numeric_date_order(d for pair in dates for d in pair)
    for row, pair in zip(activities, dates):
        start, finish = (_safe_iso_date(d, month_first) for d in pair)
        if start and finish:
            first, last = (datetime.strptime(str(d)[:10], "%Y-%m-%d") for d in (start, finish))
            if last >= first:
                spans.append((first, (last - first).days + 1, _stated_number(row.get("value"))))
    if not spans:
        return [], [], ""
    own = all(worth is not None for _, _, worth in spans)
    all_days = sum(days for _, days, _ in spans)
    placed: Dict[int, float] = {}
    for first, days, worth in spans:
        daily = worth / days if own else value / all_days
        for n in range(days):
            day = first + timedelta(days=n)
            key = day.year * 12 + day.month - 1
            placed[key] = placed.get(key, 0.0) + daily
    keys = range(min(placed), max(placed) + 1)
    basis = "each activity's own value" if own else (
        "the activities' dates; assumed: each activity is worth its share of the days, as no value was given for each")
    left_out = len(activities) - len(spans)
    if left_out:
        basis += f"; {left_out} activities have no start and finish and are left out"
    if two_ways:
        basis += (f"; dates written like {two_ways} are read {'month' if month_first else 'day'} first")
    return ([f"{k // 12}-{k % 12 + 1:02d}" for k in keys], [placed.get(k, 0.0) for k in keys],
            basis + ", spread evenly over its calendar days")


class ConstructionBoqMixin:
    async def _process_bill_of_materials(self, input_data: Any, params: Dict) -> Dict:
        """A BOM is a BOQ in everything but name — same shape (line items,
        quantities, units, rates). Delegate to boq_processor, which already
        knows how to parse Excel/CSV/PDF bills.

        Forwards ``project_id`` in params so boq_processor can resolve a bare
        filename to the project's stored file_path. Without this, the LLM
        passing just the document name (e.g. "Demolition BOQ.pdf") causes
        boq_processor's ``os.path.exists`` check to fail and surface "File
        not found" through the chat.
        """
        data = input_data if isinstance(input_data, dict) else {}
        p = dict(params or {})
        file_path = (
            data.get("file_path") if isinstance(data, dict) else None
        ) or p.get("file_path") or (input_data if isinstance(input_data, str) else None)
        block = self._resolve_block("boq_processor")
        if block is None:
            return {"status": "error", "doc_type": "bom", "error": "boq_processor block unavailable"}
        # Make sure project_id is in params (it normally is, but data may also
        # carry it from synthetic agent calls).
        if "project_id" not in p and isinstance(data, dict) and data.get("project_id"):
            p["project_id"] = data["project_id"]
        result = await block.process({"file_path": file_path} if file_path else data, p)
        if isinstance(result, dict):
            result.setdefault("doc_type", "bom")
        return result
    async def generate_cost_estimate(self, input_data: Any, params: Dict) -> Dict:
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        quantities = p.get("quantities", data.get("quantities", {}))
        location = p.get("location") or data.get("location")
        project_type = p.get("project_type", "general_building")

        if not quantities:
            return {
                "status": "error",
                "action": "cost_estimate",
                "error": (
                    "No quantities supplied — provide quantities or a BOQ"
                ),
            }

        block = self._get_historical_benchmark_block()
        if block is None:
            # No benchmark source, so no figure and no currency to report —
            # say so plainly with currency None rather than omit the key.
            return {
                "status": "error",
                "action": "cost_estimate",
                "currency": None,
                "error": (
                    "Benchmark rate source unavailable (construction kit not "
                    "loaded). Provide unit rates directly in the BOQ, or request "
                    "supplier quotes."
                ),
            }

        line_items = []
        currencies = set()
        unpriced_items = []
        factor_notes: List[str] = []
        point_groups, point_cells, point_note = _quantity_points(quantities)
        no_unit = 0
        for item_name, qty_data in quantities.items():
            quantity, unit, unread = _stated_quantity(qty_data, point_groups, split_unit_suffix(item_name)[1])

            result = await block.process(
                {},
                {
                    "action": "lookup",
                    "item": item_name,
                    "unit": unit,
                    "location": location,
                    "project_type": project_type,
                },
            )
            if not unit and isinstance(result, dict) and result.get("status") == "success":
                # A rate is per a unit, and a quantity with none may be in any.
                no_unit += 1
                unread = unread or (f"no unit is stated; the benchmark holds '{result['matched_key']}' per "
                                    f"{result['held_unit']}: give the quantity's unit")
            if unread or not isinstance(result, dict) or result.get("status") != "success":
                # No benchmark for this item — record honestly, do not fabricate a rate.
                unpriced_items.append(item_name)
                reason = unread or (result.get("error") if isinstance(result, dict) else None)
                line_items.append({
                    "item": item_name,
                    "quantity": quantity,
                    "unit": unit,
                    "base_rate": None,
                    "adjusted_rate": None,
                    "location_factor": None,
                    "total": None,
                    "note": (reason or "no benchmark rate found") + " — excluded from totals",
                })
                continue

            rates = result.get("rates", {})
            factors = result.get("factors", {})
            currencies.add(rates.get("currency"))
            if result.get("factor_note") and result["factor_note"] not in factor_notes:
                factor_notes.append(result["factor_note"])
            # Backward-compat: a saved benchmark result may carry the old
            # ``base_usd`` / ``adjusted_usd`` keys; read them when the new
            # keys are absent (the figure keeps the currency it was saved in).
            base_rate = rates.get("base", rates.get("base_usd"))
            adjusted_rate = rates.get("adjusted", rates.get("adjusted_usd"))
            location_factor = factors.get("location_factor", 1.0)
            total = (quantity or 0) * (adjusted_rate or 0)

            line_items.append({
                "item": item_name,
                "quantity": quantity,
                "unit": unit,
                "base_rate": base_rate,
                "adjusted_rate": adjusted_rate,
                "currency": rates.get("currency"),
                "location_factor": location_factor,
                "project_type_factor": factors.get("project_type_factor"),
                "basis": result.get("basis"),
                "total": round(total, 2),
            })

        # Every benchmark rate is in the table's one currency; with no priced
        # line there is no figure for a currency to belong to.
        currency = currencies.pop() if len(currencies) == 1 else None
        subtotal = sum(item["total"] for item in line_items if item["total"] is not None)
        overhead = subtotal * 0.10
        profit = subtotal * 0.08
        contingency = subtotal * 0.05
        total = subtotal + overhead + profit + contingency

        # Honesty: the benchmark rates carry different bases (material-only vs
        # supply-and-fix vs plant+labour). Summing a material-only line (e.g.
        # concrete supply, no placing) with an all-in line understates the
        # labour-heavy trades — so flag when the priced lines mix bases.
        priced_bases = {li.get("basis") for li in line_items
                        if li.get("total") is not None and li.get("basis")}
        mixed_basis = len(priced_bases) > 1
        basis_warning = (
            "Indicative benchmark rates mix cost bases "
            f"({sorted(priced_bases)}): material-only lines exclude their "
            "placing/fixing labour, so this total understates labour-heavy "
            "trades. Load your own project rates for a coherent total."
        ) if mixed_basis else None

        return {
            "status": "success",
            "action": "cost_estimate",
            "location": location,
            "project_type": project_type,
            "line_items": line_items,
            "unpriced_items": unpriced_items,
            **({"lines_with_no_unit": no_unit} if no_unit else {}),
            **({"lone_point_cells": point_cells} if point_cells else {}),
            "rate_source": "indicative_benchmark_fallback",
            "currency": currency,
            "bases_used": sorted(priced_bases),
            "mixed_basis": mixed_basis,
            "basis_warning": basis_warning,
            "summary": {
                "subtotal": round(subtotal, 2),
                "overhead": round(overhead, 2),
                "profit": round(profit, 2),
                "contingency": round(contingency, 2),
                "total_estimate": round(total, 2),
                "currency": currency,
            },
            "confidence": "low",
            "note": ("Priced from indicative general-knowledge benchmark rates — "
                     "replace with your project/supplier rates for a real estimate."
                     + (f" {len(unpriced_items)} of {len(line_items)} lines are not priced; each says why."
                        if unpriced_items else "")
                     + "".join(f" {said}" for said in (*factor_notes, point_note) if said)),
        }
    async def _lookup_unit_cost(
        self, item_name: str, unit: str,
        location: Optional[str] = None,
        project_type: str = "general_building",
    ):
        """Delegate per-item unit-rate lookup to the historical_benchmark block.

        Returns the location/project-adjusted rate (rates.adjusted) as a float,
        or None when the block has no benchmark for the item. No fabricated
        fallback: an unknown item honestly yields None. Use
        ``_lookup_unit_cost_with_currency`` when the figure's currency is needed.
        """
        rate, _currency = await self._lookup_unit_cost_with_currency(
            item_name, unit, location, project_type)
        return rate

    async def _lookup_unit_cost_with_currency(
        self, item_name: str, unit: str,
        location: Optional[str] = None,
        project_type: str = "general_building",
    ):
        """Like ``_lookup_unit_cost`` but returns ``(adjusted_rate, currency)``
        -- the benchmark table's own currency beside the rate -- or
        ``(None, None)`` when the block has no benchmark for the item."""
        block = self._get_historical_benchmark_block()
        if block is None:
            return None, None

        result = await block.process(
            {},
            {
                "action": "lookup",
                "item": item_name,
                "unit": unit,
                "location": location,
                "project_type": project_type,
            },
        )
        if not isinstance(result, dict) or result.get("status") != "success":
            return None, None
        rates = result.get("rates", {})
        return rates.get("adjusted"), rates.get("currency")
    @staticmethod
    def _normalize_measurements(measurements: Any) -> List[Dict]:
        """Normalise measurements into the list-of-dicts shape _calculate_quantities expects.

        Supports:
        - list of dicts (passed through, with numeric values preserved)
        - flat dict of numbers (e.g. {"area": 500, "volume": 120})
        - dict of dicts with unit/value (e.g. {"concrete_slab": {"value": 50, "unit": "m3"}})
        """
        if isinstance(measurements, dict):
            converted = []
            for key, value in measurements.items():
                if isinstance(value, (int, float)):
                    converted.append({"type": key, "value": value, "item": key})
                elif isinstance(value, dict):
                    entry = dict(value)
                    entry.setdefault("item", key)
                    if not entry.get("type") and entry.get("unit"):
                        unit = str(entry["unit"]).lower()
                        if unit == "m3":
                            entry["type"] = "volume"
                        elif unit == "m2":
                            entry["type"] = "area"
                        elif unit in ("kg", "t", "tonne", "tonnes"):
                            entry["type"] = "weight"
                        elif unit in ("ea", "nr", "pcs", "each"):
                            entry["type"] = "count"
                    converted.append(entry)
                else:
                    converted.append({"type": key, "value": value, "item": key})
            measurements = converted

        if isinstance(measurements, list):
            normalized = []
            for m in measurements:
                if isinstance(m, dict):
                    normalized.append(m)
                elif isinstance(m, (int, float)):
                    normalized.append({"type": "count", "value": m})
                else:
                    normalized.append({"type": "unknown", "value": m})
            measurements = normalized

        return measurements or []

    async def extract_quantities(self, input_data: Any, params: Dict) -> Dict:
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        measurements = (
            data.get("measurements")
            or data.get("quantities")
            or p.get("measurements")
            or p.get("quantities")
            or []
        )
        if not measurements:
            return {
                "status": "error",
                "error": "No measurements found — upload a drawing or supply a measurements list",
                "quantities": {},
                "measurements": [],
            }
        measurements, left_out = not_from_words(self._normalize_measurements(measurements))
        if not measurements:
            # A drawing already processed with its quantities given hands them on.
            handed = data.get("quantities") or p.get("quantities")
            if isinstance(handed, dict) and handed and (data.get("measurements") or p.get("measurements")):
                return {"status": "success", "quantities": handed, "measurements": [], **left_out}
            return {**_ONLY_WORDS, "quantities": {}, "measurements": []}
        quantities = self._calculate_quantities(measurements)
        return {"status": "success", "quantities": quantities, "measurements": measurements, **left_out}
    async def estimate_costs(self, input_data: Any, params: Dict) -> Dict:
        """Public action: estimate costs from quantities, BOQ list, or process_document output."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        # Accept quantities from multiple upstream shapes
        quantities = p.get("quantities") or data.get("quantities") or {}

        left_out: Dict[str, Any] = {}
        # process_document output / raw measurements → derive quantities from measurements
        if not quantities and data.get("measurements"):
            measurements, left_out = not_from_words(self._normalize_measurements(data["measurements"]))
            if not measurements:
                return {**_ONLY_WORDS, "summary": {}, "line_items": []}
            raw_q = self._calculate_quantities(measurements)
            quantities = {
                "Concrete Works": {"quantity": raw_q.get("concrete_volume_m3", 0), "unit": "m3"},
                "Steel / Rebar": {"quantity": raw_q.get("steel_weight_kg", 0), "unit": "kg"},
                "Formwork": {"quantity": raw_q.get("floor_area_m2", 0) * 2, "unit": "m2"},
            }

        # BOQ list → convert to quantities dict
        boq = p.get("boq") or data.get("boq") or data.get("line_items", [])
        if not quantities and isinstance(boq, list) and boq:
            quantities = {
                item.get("description", item.get("item", f"Item {i+1}")): {
                    "quantity": item.get("quantity", 0),
                    "unit": item.get("unit") or "",  # not stated: never guessed
                }
                for i, item in enumerate(boq)
            }

        if not quantities:
            return {
                "status": "error",
                "error": "No quantities found — extract quantities or supply a BOQ first",
                "summary": {},
                "line_items": [],
            }

        estimate = await self.generate_cost_estimate(
            {"quantities": quantities},
            {
                "quantities": quantities,
                "location": p.get("location") or data.get("location"),
                "project_type": p.get("project_type", data.get("project_type", "general_building")),
            },
        )
        return {**estimate, **left_out}
    async def payment_certificate(self, input_data: Any, params: Dict) -> Dict:
        """Generate Interim Payment Certificate (IPC) for contractor billing."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        # Figures parsed from the chat message fill ONLY the gaps left by
        # explicit params/data (predefined dispatch sends the envelope with
        # empty params, so the numbers often live in `message` alone).
        ask = (
            " ".join(
                str(x)
                for x in (
                    data.get("message"),
                    data.get("user_message"),
                    data.get("text"),
                    p.get("message"),
                    p.get("user_message"),
                    p.get("brief"),
                    input_data if isinstance(input_data, str) else "",
                )
                if x
            )
        )
        unread: List[Tuple[str, str]] = []
        cells: List[Tuple[str, str]] = []
        fig = _payment_figures_from_message(ask, unread, cells)
        unread = _still_unread(unread, p, data)
        if unread:
            return {**_two_ways_asked(unread), "action": "payment_certificate"}
        message_note = _message_reading_note(cells, ask)

        # Operator-stated Accepted Contract Amount wins over a stored
        # project fact (a stale remembered value must not beat the
        # amount the operator typed in the brief).
        if fig.get("contract_value"):
            contract_value = float(fig["contract_value"])
        else:
            contract_value = float(
                p.get("contract_value") or data.get("contract_value", 0) or 0
            )
        work_done_pct = float(p.get("work_done_percent") or data.get("work_done_percent", 0)
                              or fig.get("work_done_percent", 0)) / 100.0
        # Stated when the ask writes it or a caller passes a figure for it. A
        # zero a caller fills in on its own is not the operator's statement.
        percent_stated = "work_done_percent" in fig or work_done_pct > 0
        previous_certified = float(p.get("previous_certified") or data.get("previous_certified", 0)
                                   or fig.get("previous_certified", 0))
        # The amount certified before is stated when the ask writes it (a
        # nil included) or a caller passes a figure for it. A zero a caller
        # fills in on its own is not the operator's statement.
        previous_stated = "previous_certified" in fig or any(
            isinstance(src, dict) and src.get("previous_certified") not in _IPC_EMPTY
            for src in (p, data)
        )
        # The stated retention wins wherever it was given (params or the
        # envelope); 0 is a stated value, not a missing one.
        stated_retention = next(
            (src[key] for src in (p, data) for key in ("retention_percent", "retention_rate")
             if isinstance(src, dict) and src.get(key) is not None and src.get(key) != ""),
            None,
        )
        retention_pct = float(stated_retention if stated_retention is not None
                              else fig.get("retention_percent", 10)) / 100.0
        advance_payment = float(p.get("advance_payment") or data.get("advance_paid", 0)
                                or data.get("advance_payment", 0) or fig.get("advance_payment", 0))
        advance_pct = float(
            p.get("advance_percent")
            or data.get("advance_percent")
            or fig.get("advance_percent")
            or 0
        )
        if advance_payment <= 0 and advance_pct > 0 and contract_value > 0:
            advance_payment = round(contract_value * (advance_pct / 100.0), 2)
        stated_recovery = next(
            (src["advance_recovery_percent"] for src in (p, data, fig)
             if isinstance(src, dict) and src.get("advance_recovery_percent") not in (None, "")),
            None,
        )
        advance_recovery_pct = float(20 if stated_recovery is None else stated_recovery) / 100.0
        # A rate the certificate took from its own default, not from the ask
        # or the args, is named -- never silent. Recovery counts only when an
        # advance is being recovered; with none it moves no figure.
        assumed = []
        if stated_retention is None and "retention_percent" not in fig:
            assumed.append(("retention_percent", "retention", retention_pct))
        if advance_payment > 0 and stated_recovery is None:
            assumed.append(("advance_recovery_percent", "advance recovery", advance_recovery_pct))
        payment_period = p.get("payment_period") or data.get("payment_period") or None
        contractor = (p.get("contractor_name") or p.get("contractor")
                      or data.get("contractor_name") or data.get("contractor") or None)

        measured_works = float(
            p.get("measured_works") or data.get("measured_works")
            or fig.get("measured_works") or 0
        )
        materials_on_site = float(
            p.get("materials_on_site") or data.get("materials_on_site")
            or fig.get("materials_on_site") or 0
        )
        # Accept gross_valuation directly if contract_value not provided.
        # QS ask2: measured works + MOS is the gross when no labelled gross.
        direct_gross = float(p.get("gross_valuation") or data.get("gross_valuation", 0)
                             or fig.get("gross_valuation", 0))
        if measured_works > 0:
            parts = measured_works + materials_on_site
            if direct_gross <= 0 or abs(direct_gross - measured_works) < 0.01:
                direct_gross = parts
        if direct_gross > 0 and fig.get("gross_to_date") and not previous_stated:
            # The valuation is a running total and nothing says what earlier
            # certificates covered: this period's payment cannot be worked
            # out without it, and nil is not a figure the operator gave. Ask
            # for that one input, in the same envelope as the gate below.
            return {
                "status": "error",
                "error": (
                    "The valuation given is to date; the amount certified "
                    "before this period was not supplied"
                ),
                "needs_input": True,
                "missing": ["previous_certified"],
                "question": (
                    "The valuation you gave is to date. What amount was "
                    "certified on earlier payment certificates, so I can "
                    "work out this period's payment?"
                ),
            }
        if contract_value <= 0:
            if direct_gross > 0:
                gross_valuation = round(direct_gross, 2)
            else:
                return {
                    "status": "error",
                    "error": (
                        "No contract value or gross valuation supplied — "
                        "provide 'contract_value' (with 'work_done_percent') "
                        "or 'gross_valuation' to issue a payment certificate"
                    ),
                    # The turn asked for inputs it did not get: name them as
                    # state (``missing`` + ``needs_input``) and in the user's
                    # words (``question``), the same shape the calculator's
                    # missing-operand envelope carries, so the turn records this
                    # as an ask and the route reads it from state, not prose
                    # (S1c). Not an additive offer -- the certificate cannot be
                    # issued without one of these.
                    "needs_input": True,
                    "missing": ["contract_value", "gross_valuation"],
                    "question": (
                        "What is the contract value (with the percentage of work "
                        "done), or the gross valuation, for the payment certificate?"
                    ),
                }
        elif direct_gross > 0:
            # Operator stated this-period certified work / gross. Do not
            # wipe it with contract_value × 0% when work_done_percent is
            # absent (live M7: ACA + SAR 42,800,000 this period).
            gross_valuation = round(direct_gross, 2)
        elif not percent_stated:
            # A contract value alone values nothing: with no progress and no
            # valuation the certificate would certify zero as if it were given.
            return {
                "status": "error",
                "error": (
                    "The contract value was given; the percentage of work done "
                    "or the gross valuation was not"
                ),
                "needs_input": True,
                "missing": ["work_done_percent", "gross_valuation"],
                "question": (
                    "What percentage of the work is done, or what is the gross "
                    "valuation, for this payment certificate?"
                ),
            }
        else:
            gross_valuation = round(contract_value * work_done_pct, 2)
        retention_held = round(gross_valuation * retention_pct, 2)
        advance_recovered = round(
            min(advance_payment, gross_valuation * advance_recovery_pct), 2
        )
        net_this_period = round(
            gross_valuation - retention_held - advance_recovered - previous_certified, 2
        )
        cumulative_certified = round(previous_certified + net_this_period, 2)
        remaining_balance = (
            round(contract_value - cumulative_certified, 2) if contract_value > 0 else None
        )
        percent_complete = round(work_done_pct * 100, 1) if percent_stated else None
        not_given = [label for label, value in (
            ("contract value", contract_value or None),
            ("percentage of work done", percent_complete),
            ("contractor", contractor),
            ("payment period", payment_period),
            ("amount certified before, taken as nil", next(
                (src["previous_certified"] for src in (p, data, fig)
                 if isinstance(src, dict) and src.get("previous_certified") not in (None, "")), None)),
        ) if value is None]
        not_given_line = f" Not given: {'; '.join(not_given)}." if not_given else ""
        defaults_used = [
            {"parameter": key, "label": label, "value": round(rate * 100, 4), "unit": "%"}
            for key, label, rate in assumed
        ]
        assumed_line = (
            " Assumed, not given: "
            + "; ".join(f"{row['label']} {row['value']:g}%" for row in defaults_used) + "."
        ) if defaults_used else ""

        return {
            "status": "success",
            "action": "payment_certificate",
            **({"reading_notes": message_note} if message_note else {}),
            "defaults_used": defaults_used,
            "certificate": {
                "period": payment_period,
                "contractor": contractor,
                "date_issued": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            },
            "valuation": {
                "contract_value": contract_value or None,
                "work_completed_percent": percent_complete,
                "gross_valuation": gross_valuation,
                "measured_works": measured_works or None,
                "materials_on_site": materials_on_site or None,
            },
            "deductions": {
                "retention_percent": retention_pct * 100,
                "retention_held": retention_held,
                "advance_recovery": advance_recovered,
                "previous_payments": previous_certified,
                "total_deductions": round(
                    retention_held + advance_recovered + previous_certified, 2
                ),
            },
            "payment": {
                "net_due_this_period": net_this_period,
                "cumulative_certified": cumulative_certified,
                "remaining_contract_balance": remaining_balance,
            },
            "certificate_summary": (
                "IPC" + (f" – {payment_period}" if payment_period else "") + ": "
                + (f"{percent_complete}% complete. " if percent_stated else "")
                + f"Gross: {gross_valuation:,.2f}. Net due: {net_this_period:,.2f}."
                + not_given_line + assumed_line
            ),
        }
    async def procurement_list_generator(self, input_data: Any, params: Dict) -> Dict:
        """What is to be bought, from bill rows or quantities, the first to be
        ordered on top, then what has no order date, longest lead time first. A
        price, lead time or trade nobody gave is named, never filled in."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        quantities = p.get("quantities") or data.get("quantities") or {}
        # The card declares both ``line_items`` and ``boq``; read either, from
        # whichever channel carried it, and read a plain-string row as that
        # row's description rather than crashing on it.
        boq = as_rows(p.get("boq") or data.get("boq")
                      or p.get("line_items") or data.get("line_items") or [])
        budget = _safe_float(p.get("budget") or data.get("budget") or 0)
        schedule_start = p.get("schedule_start_date") or data.get("schedule_start_date")

        rows: List[Dict] = []
        point_note = ""
        if boq:
            # Rows arrive under the names the sheet, the ingest and the indexed
            # line use; read them through one alias table.
            from app.agents.hats.procurement.tools import normalise_boq_rows

            read_rows, point_note = normalise_boq_rows(boq)
            for row in read_rows:
                priced = row.get("unit_price")
                if priced is None:
                    priced = row.get("adjusted_rate") or row.get("base_rate")
                rows.append({**row, "unit_price": priced})
        else:
            # Totals of the whole job are no items to buy.
            totals = {"floor_area_m2", "concrete_volume_m3", "steel_weight_kg", "rebar_length_m"}
            point_groups, _, point_note = _quantity_points({k: v for k, v in quantities.items() if k not in totals})
            for name, value in quantities.items():
                if name not in totals:
                    row = dict(value) if isinstance(value, dict) else {"quantity": value}
                    if isinstance(row.get("quantity"), str):
                        number, unit, why = _stated_quantity(row, point_groups, split_unit_suffix(name)[1])
                        row.update({"quantity": number, "unit": unit},
                                   **({"quantity_note": why} if why else {}))
                    rows.append({**row, "description": " ".join(str(name).split())})

        items = [self._procurement_item(row, schedule_start) for row in rows]
        if not items:
            return {
                "status": "error",
                "action": "procurement_list",
                "error": (
                    "No BOQ line items or discrete quantities supplied — "
                    "cannot generate a procurement list"
                ),
                "total_items": 0,
                "procurement_list": [],
            }
        # The first to be ordered on top; then those with no order date, the
        # longest lead time first; an item with neither stated comes last.
        items.sort(key=lambda x: (x["order_by"] == NOT_GIVEN, str(x["order_by"]),
                                  -x["lead_time_weeks"] if isinstance(x["lead_time_weeks"], (int, float)) else 1))
        priced = [i for i in items if isinstance(i["total_cost"], (int, float))]
        by_category: Dict[str, Dict] = {}
        for i in items:
            group = by_category.setdefault(str(i["category"]), {"items": [], "total": "not priced"})
            group["items"].append(i["item"])
            if i in priced:
                so_far = 0 if group["total"] == "not priced" else group["total"]
                group["total"] = round(so_far + i["total_cost"], 2)
        total = round(sum(i["total_cost"] for i in priced), 2) if priced else NOT_GIVEN
        return {
            "status": "success",
            "action": "procurement_list",
            "total_items": len(items),
            "total_procurement_cost": total,
            "items_not_priced": [i["item"] for i in items if i not in priced],
            "items_without_a_lead_time": [i["item"] for i in items if i["lead_time_weeks"] == NOT_GIVEN],
            **({"budget": budget,
                "budget_left_after_the_priced_items": round(budget - total, 2) if priced else NOT_GIVEN}
               if budget else {}),
            "procurement_list": items,
            "by_category": by_category,
            **({"reading_notes": [point_note]} if point_note else {}),
        }

    def _procurement_item(self, row: Dict, schedule_start: Optional[str]) -> Dict:
        names = {
            "item": ("description", "item", "name"), "unit": ("unit",),
            "category": ("category", "trade"), "supplier": ("supplier_type", "supplier"),
        }
        qty, price, stated_total = (_stated_number(row.get(k)) for k in ("quantity", "unit_price", "total"))
        lead = _stated_number(first_given(("lead_time_weeks", "lead_time"), row))
        in_days = _stated_number(row.get("lead_time_days")) if lead is None else None
        # What else stands between the order and the need: each is taken off
        # when it is given, and named when it is not.
        parts = {words: _stated_number(row.get(key)) for key, words in _BEFORE_NEED.items()}
        days = sum(v for v in (in_days, *parts.values()) if v is not None)
        lead_known = lead is not None or in_days is not None
        if price is None and stated_total is not None and qty:
            price = round(stated_total / qty, 2)
        total = stated_total if stated_total is not None else (
            round(qty * price, 2) if qty is not None and price is not None else None)
        needed = first_given(("required_date", "needed_by"), row) or schedule_start
        order_by = self._calculate_order_date(needed, lead or 0, days) if needed and lead_known else None
        given = {"quantity": qty, "unit_cost": price, "total_cost": total,
                 "lead_time_weeks": round(in_days / 7, 2) if in_days is not None else lead, "order_by": order_by}
        covers = {} if order_by is None else {
            "order_by_takes_off": ", ".join(["lead time", *(w for w, v in parts.items() if v is not None)]),
            **({"order_by_leaves_out": ", ".join(w for w, v in parts.items() if v is None) + ": not given"}
               if None in parts.values() else {})}
        words = {"unit_cost": "not priced", "total_cost": "not priced"}
        read = {**names, "": ("quantity", "unit_price", "total", "adjusted_rate", "base_rate",
                              "lead_time_weeks", "lead_time")}
        return {**printed(names, row),
                **{k: words.get(k, NOT_GIVEN) if v is None else v for k, v in given.items()},
                **covers, **the_rest(row, read)}
    def _calculate_order_date(self, needed: Optional[str], lead_time_weeks: float, days: float = 0) -> Optional[str]:
        try:
            start = datetime.strptime(str(needed)[:10], "%Y-%m-%d")
            return (start - timedelta(weeks=lead_time_weeks, days=days)).strftime("%Y-%m-%d")
        except (ValueError, OverflowError):
            return None
    async def generate_carbon_report(self, input_data: Any, params: Dict) -> Dict:
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        quantities = p.get("quantities", data.get("quantities", {}))
        if not quantities:
            return {
                "status": "error",
                "action": "carbon_report",
                "error": (
                    "No material quantities supplied — give the quantity of each "
                    "material in quantities, e.g. {'concrete_m3': .., 'rebar_kg': ..}"
                ),
            }

        from app.core.construction_constants import (
            EMBODIED_CARBON_FACTORS,
            EMBODIED_CARBON_FACTOR_SOURCE,
        )

        # A factor is held under the material's name and the unit it is per
        # ("rebar_kg"); a quantity in another unit is turned into that one.
        held = {plain_name(name): (key, per) for key in EMBODIED_CARBON_FACTORS
                for name, per in [split_unit_suffix(key)]}

        total_carbon = 0.0
        breakdown = []
        unknown_materials = []
        unread_materials = []

        point_groups, point_cells, point_note = _quantity_points(quantities)
        for material, qty_data in quantities.items():
            name, key_unit = split_unit_suffix(str(material).strip().lower())
            # A tonnage key says "ton" for the tonne its factor is worked from.
            quantity, unit, unread = _stated_quantity(qty_data, point_groups, canon_unit(key_unit))
            key, per = held.get(plain_name(name), ("", ""))
            if key and unit and quantity is not None:
                quantity, _, unread = in_one_unit(quantity, unit, per)
            if quantity is None:
                unread_materials.append(str(material))
                breakdown.append({
                    "material": material,
                    "quantity": None,
                    "factor_kg_co2_per_unit": None,
                    "total_kg_co2": None,
                    "note": f"{unread}; not in the total",
                })
                continue

            factor = EMBODIED_CARBON_FACTORS.get(key) if unit else None
            if factor is None:
                # No factor held for this material/unit — name it, never apply
                # a made-up default factor.
                unknown_materials.append(str(material))
                breakdown.append({
                    "material": material,
                    "quantity": quantity,
                    "factor_kg_co2_per_unit": None,
                    "total_kg_co2": None,
                    "note": (f"no unit is stated; the factor held is per {per}" if key
                             else "no embodied-carbon factor held for this material/unit"),
                })
                continue

            carbon = quantity * factor
            total_carbon += carbon
            breakdown.append({
                "material": material,
                "normalised_as": key,
                "quantity": quantity,
                "factor_kg_co2_per_unit": factor,
                "total_kg_co2": round(carbon, 2),
            })

        if unread_materials and not any(b["total_kg_co2"] is not None for b in breakdown):
            return {
                "status": "error",
                "action": "carbon_report",
                "error": "; ".join(f"{b['material']}: {b['note']}" for b in breakdown),
                "unknown_materials": unknown_materials,
                "unread_quantities": unread_materials,
            }
        if not any(b["total_kg_co2"] is not None for b in breakdown):
            return {
                "status": "error",
                "action": "carbon_report",
                "error": (
                    "No embodied-carbon factor held for any supplied material/unit: "
                    + ", ".join(unknown_materials)
                    + ". Provide a factor per material, or use one of: "
                    + ", ".join(sorted(EMBODIED_CARBON_FACTORS))
                ),
                "unknown_materials": unknown_materials,
            }

        return {
            "status": "success",
            "action": "carbon_report",
            "total_embodied_carbon_kg": round(total_carbon, 2),
            "total_tonnes_co2": round(total_carbon / 1000, 2),
            "breakdown": breakdown,
            **({"unread_quantities": unread_materials} if unread_materials else {}),
            **({"lone_point_cells": point_cells, "note": point_note} if point_cells else {}),
            # The factors are published rules of thumb, not project EPDs — say so.
            "factor_source": EMBODIED_CARBON_FACTOR_SOURCE,
            "unknown_materials": unknown_materials,
            "partial": bool(unknown_materials or unread_materials),
            "recommendations": [
                "Consider low-carbon concrete mixes",
                "Optimize steel tonnage through efficient design",
                "Specify recycled content where possible",
            ],
        }
    async def submittal_log_generator(self, input_data: Any, params: Dict) -> Dict:
        """The submittal register: one row for each thing the specification or
        the bill rows given ask for, with what each row was given."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        spec = as_rows(p.get("spec_sections") or data.get("specifications") or data.get("spec_sections") or [])
        boq = as_rows(p.get("boq") or data.get("boq") or p.get("line_items") or data.get("line_items") or [])
        fields = {
            "ref": ("ref", "reference", "submittal_number", "number"),
            "description": ("description", "value", "item", "name", "title"),
            "type": ("submittal_type", "type", "kind"),
            "status": ("status",),
            "due_date": ("due_date",),
        }
        review = {"review_days": ("review_days",)}
        register = [{**printed(fields, row), **printed(review, row, p, data), **the_rest(row, fields, review)}
                    for row in spec + boq]
        if not register:
            return {
                "status": "error",
                "action": "submittal_log",
                "error": (
                    "No specification sections or BOQ items supplied — "
                    "cannot invent a submittal register"
                ),
                "submittal_register": [],
            }
        missing = {label: n for label in (*fields, *review)
                   if (n := sum(1 for row in register if row[label] == NOT_GIVEN))}
        return {
            "status": "success",
            "action": "submittal_log",
            **printed({"project": ("project_name", "project"), "contract_start_date": ("contract_start_date",)}, p, data),
            "total_submittals": len(register),
            "by_type": self._group_submittals_by_type(register),
            "submittal_register": register,
            "rows_missing": missing,
        }
    async def risk_register_auto_populate(self, input_data: Any, params: Dict) -> Dict:
        """A risk register of the risks given, each with what was given for it."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        source_risks = as_rows(data.get("auto_risks") or data.get("risks") or p.get("risks") or p.get("auto_risks") or [])
        # Also pull from document_engine downstream feed
        doc_risks = as_rows(data.get("downstream", {}).get("risk_engine", {}).get("identified_risks", []))
        rows = source_risks + doc_risks

        def _figure(row: Dict, *names: str) -> Any:
            """The value as a number when it is one ("4" too), else as given."""
            value = first_given(names, row)
            number = _stated_number(value)
            return value if number is None else number

        def _is_number(value: Any) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        # A likelihood, an impact or a score the caller gives as a figure is
        # the project's own scale and is kept as given. A register in which no
        # risk carries a scored figure is scored from the severity word, and
        # says so; an impact told in words ("3 weeks late") is no scale.
        def _own_score(row: Dict) -> Any:
            score = _figure(row, "risk_score", "score")
            prob, impact = _figure(row, "probability", "likelihood"), _figure(row, "impact", "consequence")
            if _is_number(score):
                return score
            return round(prob * impact, 4) if _is_number(prob) and _is_number(impact) else None

        words = {"high": (0.7, 0.8), "medium": (0.4, 0.5), "low": (0.2, 0.3)}
        fields = {
            "category": ("category", "type"), "description": ("description", "context", "risk"),
            "severity": ("severity",), "mitigation": ("mitigation", "response"), "status": ("status",),
        }
        scored = {"id": ("id",), "owner": ("owner",),
                  "": ("probability", "likelihood", "impact", "consequence", "risk_score", "score")}
        scored_by_caller = any(_own_score(r) is not None for r in rows)
        risks: List[Dict] = []
        for n, r in enumerate(rows, 1):
            severity = str(first_given(("severity",), r) or "").strip().lower()
            prob = _figure(r, "probability", "likelihood")
            impact = _figure(r, "impact", "consequence")
            if scored_by_caller:
                score = _own_score(r)
                basis = "given" if score is not None else "not scored: no figure for both likelihood and impact"
            elif severity not in words:
                score = None
                basis = "not scored: no figure for likelihood and impact, and no severity of high, medium or low"
            else:
                p_own, i_own = words[severity]
                score = round(p_own * i_own * 100, 1)
                prob = p_own if prob is None else prob
                impact = i_own if impact is None else impact
                basis = "platform's own figures for the severity word; replace with the project's scale"
            risks.append({
                "id": first_given(("id",), r) or n,
                **printed(fields, r),
                "probability": NOT_GIVEN if prob is None else prob,
                "impact": NOT_GIVEN if impact is None else impact,
                "risk_score": score,
                "score_basis": basis,
                "owner": first_given(("owner",), r) or first_given(("default_owner",), p, data) or NOT_GIVEN,
                **the_rest(r, fields, scored),
            })

        if not risks:
            return {
                "status": "error",
                "action": "risk_register",
                "error": (
                    "No risks supplied — provide risks / auto_risks from a "
                    "document. Catalogue risks are not invented."
                ),
                "risk_register": [],
            }

        risks.sort(key=lambda x: x["risk_score"] if _is_number(x["risk_score"]) else float("-inf"),
                   reverse=True)
        unscored = sum(1 for r in risks if not _is_number(r["risk_score"]))
        levels = [str(r["severity"]).strip().lower() for r in risks]
        return {
            "status": "success",
            "action": "risk_register",
            "total_risks": len(risks),
            "high_risks": levels.count("high"),
            "medium_risks": levels.count("medium"),
            "low_risks": levels.count("low"),
            "risk_register": risks,
            # A top risk is named among scored risks only, and the ones left
            # out of the ranking are counted beside it.
            "ranking": (
                f"Highest score: {risks[0]['description']}"
                + (f" ({unscored} of {len(risks)} risks are not scored and not ranked)" if unscored else "")
                if unscored < len(risks) else
                "No risk is scored, so none is ranked: give a likelihood and an impact as figures, or a severity"
            ),
        }
    async def rfi_generator(self, input_data: Any, params: Dict) -> Dict:
        """Generate Request for Information (RFI) documents from drawing or spec issues."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        joined = " ".join(
            str(x)
            for x in (
                p.get("text"),
                p.get("user_message"),
                p.get("message"),
                data.get("text"),
                data.get("user_message"),
                data.get("message"),
                input_data if isinstance(input_data, str) else "",
            )
            if x
        )
        drafted = _follow_on_rfi_from_text(joined)
        if drafted and not (
            p.get("issues") or data.get("issues") or data.get("auto_risks")
        ):
            return drafted

        issues = (
            p.get("issues")
            or data.get("issues")
            or data.get("auto_risks")
            or []
        )
        fields = {
            "project": ("project_name", "project"),
            "drawing_reference": ("drawing_ref", "drawing_reference", "drawing_number", "file_name"),
            "discipline": ("discipline",),
            "priority": ("priority", "severity"),
            "date_issued": ("date_issued", "date"),
            "response_required_by": ("response_required_by", "required_by"),
            "issued_by": ("issued_by", "contractor_name"),
            "addressed_to": ("addressed_to", "engineer_name"),
        }
        own = {"rfi_number": ("rfi_number", "number"), "subject": ("subject", "title"),
               "question": ("question", "description", "context")}
        start = _stated_number(first_given(("start_number",), p, data))
        rfis = []
        for n, issue in enumerate(as_rows(issues)):
            question = str(first_given(own["question"], issue) or "")
            number = first_given(own["rfi_number"], issue)
            if number is None:
                number = "DRAFT-RFI" if start is None else f"RFI-{int(start) + n:04d}"
            rfis.append({
                "rfi_number": number,
                "subject": first_given(own["subject"], issue) or question.split("\n")[0],
                "question": question or NOT_GIVEN,
                **printed(fields, issue, p, data),
                **the_rest(issue, own, fields),
            })

        if not rfis:
            return {
                "status": "error",
                "action": "rfi_generator",
                "error": (
                    "No issues found to generate RFIs from. Provide an "
                    "'issues' list or a question in the message."
                ),
                "rfis": [],
            }

        return {
            "status": "success",
            "action": "rfi_generator",
            "total_rfis": len(rfis),
            "rfis": rfis,
        }
    async def procurement_analysis(self, input_data: Any, params: Dict) -> Dict:
        """Procurement analysis = generate the procurement list + run the
        supplier optimiser on top. Both methods exist on this container — wire
        them in sequence so 'procurement_analysis' delivers a real artefact
        (grouped material list + supplier comparison) instead of a stub error.
        """
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        # Step 1 — build the procurement list from the quantities / line items
        # in input_data (procurement_list_generator handles the grouping).
        list_result = await self.procurement_list_generator(data, p)
        if isinstance(list_result, dict) and list_result.get("status") == "error":
            return {
                "status": "error",
                "action": "procurement_analysis",
                "stage": "list_generation",
                "error": list_result.get("error", "procurement list generation failed"),
            }

        # Step 2 — optimisation. The optimiser reads procurement_list / items
        # off input_data, so merge the list result back in before calling.
        opt_input = dict(data)
        if isinstance(list_result, dict):
            opt_input.setdefault("procurement_list", list_result.get("procurement_list") or list_result.get("items"))
            opt_input.setdefault("items", list_result.get("items"))
        opt_result = await self.procurement_optimizer(opt_input, p)

        return {
            "status": "success",
            "action": "procurement_analysis",
            "procurement_list": list_result if isinstance(list_result, dict) else {"raw": list_result},
            "optimization": opt_result if isinstance(opt_result, dict) else {"raw": opt_result},
        }
    async def change_order_impact(self, input_data: Any, params: Dict) -> Dict:
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        given = {**data, **p}
        co_type = first_given(("change_type", "description"), p, data)
        direct_cost = given.get("direct_cost") or 0
        if not co_type and not direct_cost:
            return {
                "status": "error",
                "action": "change_order_analysis",
                "error": (
                    "Provide change_type / description and/or direct_cost — "
                    "cannot analyse a variation with no scope and no cost"
                ),
            }
        fractions, unread = [], []
        for k in ("overhead_percent", "profit_percent", "risk_percent"):
            value = given.get(k)
            if value in (None, ""):
                continue
            number = _stated_number(value)
            if number is None:
                unread.append(k)
            elif 0 < number < 1 and "%" not in str(value):
                fractions.append(k)
            given[k] = number
        if fractions or unread:
            return {
                "status": "error",
                "action": "change_order_analysis",
                "error": "; ".join(
                    ([", ".join(fractions) + ": give a percent as a percent, 10 for 10 percent"
                      " (under one percent, with its sign: 0.5%)"] if fractions else [])
                    + ([", ".join(unread) + ": not a number; give the percent as a figure"] if unread else [])),
            }
        return {
            "status": "success",
            "action": "change_order_analysis",
            "change_type": co_type or NOT_GIVEN,
            "cost_impact": self._calculate_co_cost_impact(direct_cost, given),
            **printed({
                "schedule_impact_days": ("schedule_impact_days",),
                "trade_involved": ("trade_involved",),
                "approvals_required": ("approvals_required", "required_approvers"),
            }, given),
        }
    def _calculate_co_cost_impact(self, direct_cost: float, given: Optional[Dict] = None) -> Dict:
        """The direct cost with the percentages given for it, zero included. One
        nobody gave is not added, and is named."""
        direct = float(direct_cost) if direct_cost else 0
        given = given or {}
        rates, missing, amounts = {}, [], {}
        for name in ("overhead_percent", "profit_percent", "risk_percent"):
            value = given.get(name)
            label = {"risk_percent": "risk_allowance"}.get(name, name.removesuffix("_percent"))
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                rates[name] = float(value)
                amounts[label] = round(direct * rates[name] / 100, 2)
            else:
                missing.append(name)
        return {
            "direct_cost": direct,
            **amounts,
            "total": round(direct + sum(amounts.values()), 2),
            "rates_applied": rates,
            "not_added_because_not_given": missing,
        }
    def _create_risk_item(self, category: str, description: str, probability: str, impact: str, mitigation: str, source: str) -> Dict:
        return {
            "category": category,
            "description": description,
            "probability": probability,
            "impact": impact,
            "mitigation": mitigation,
            "source": source,
            "id": f"RISK-{hash(description) % 10000:04d}"
        }
    def _calculate_quantities(self, measurements: List[Dict]) -> Dict:
        # Floor area derives from measurements explicitly tagged `type=area`
        # (or `type=floor_area`). Previously this summed every `type=dimension`
        # value — which captured wall heights, room widths, beam spans, etc.
        # — and any stray dimension cascaded into concrete_volume and
        # steel_weight_kg below. Stricter type filter prevents the cascade.
        total_area = sum(
            m.get("value", 0)
            for m in measurements
            if m.get("type") in ("area", "floor_area")
        )
        direct_volume = sum(m.get("value", 0) for m in measurements if m.get("type") == "volume")
        counts = {m.get("item", "unknown"): m.get("value", 0) for m in measurements if m.get("type") == "count"}

        # Sanity cap — largest buildings in the world are ~500k m²
        total_area = min(total_area, 500_000)
        # Default slab thickness and rebar-per-m³ ratio come from the central
        # construction constants module — see app/core/construction_constants.py
        # for the values and a discussion of when they're appropriate.
        from app.core.construction_constants import (
            DEFAULT_SLAB_THICKNESS_M,
            DEFAULT_REBAR_RATIO_KG_PER_M3,
        )
        concrete_volume = (
            direct_volume if direct_volume > 0
            else total_area * DEFAULT_SLAB_THICKNESS_M
        )
        concrete_volume = min(concrete_volume, 750_000)
        # Only keep steel weight — rebar_length is redundant (same material,
        # causes double-counting). This is a quantity ROUGH estimate; a real
        # rebar takeoff comes from bar schedules or BIM, not concrete volume.
        steel_weight_kg = round(concrete_volume * DEFAULT_REBAR_RATIO_KG_PER_M3, 2)

        result = {
            "floor_area_m2": round(total_area, 2),
            "concrete_volume_m3": round(concrete_volume, 2),
            "steel_weight_kg": steel_weight_kg,
        }
        # Whitelist of construction-material substrings — anything outside this is
        # noise (e.g. "Server hall", "Purpose and Structure"). Match on lowercase
        # substring so plurals + adjectives still hit (e.g. "fire door" → door).
        material_whitelist = (
            "door", "window", "column", "beam", "slab", "wall", "panel",
            "glazing", "lintel", "lift", "elevator", "stair", "balustrade",
            "louvre", "louver", "screen", "cladding", "roof", "rebar",
            "anchor", "bolt", "fixture", "fitting", "valve", "duct",
            "pipe", "cable", "luminaire", "lamp", "switch", "socket",
            "outlet", "tile", "block", "brick", "kerb", "curb", "manhole",
            "bollard", "gate", "fence", "railing", "handrail",
            "pump", "fan", "tank", "boiler", "chiller", "ahu", "vav",
            "fcu", "diffuser", "grille", "extinguisher", "sprinkler",
            "hydrant", "detector", "sensor", "transformer", "generator",
            "panelboard", "switchboard", "busbar",
        )
        for item_name, count in counts.items():
            if not item_name or item_name == "unknown":
                continue
            # Collapse all whitespace (including embedded newlines from regex matches)
            clean = " ".join(str(item_name).split()).lower()
            if not clean or not any(m in clean for m in material_whitelist):
                continue
            key = clean.replace(" ", "_")[:25] + "_count"
            result[key] = int(count)
        return result
    def _estimate_costs(self, quantities: Dict, rates: Optional[Dict] = None) -> Dict:
        """A cost estimate of the concrete and steel quantities given, at the
        caller's rates.

        No rate and no quantity is assumed. A quantity that is absent is left
        out of the total and named in ``not_priced``; with neither, there is no
        estimate. The caller may give ``rebar_kg_per_m3`` among the rates to
        have the steel worked from the concrete volume. (For an INDICATIVE
        benchmark-priced estimate, use `cost_estimate`.)
        """
        rates = rates or {}
        asked = ("Pass `rates={'concrete_usd_per_m3': X, 'steel_usd_per_kg': Y, ...}` from supplier quotes, the "
                 "BOQ, or learning_engine; optional: 'overhead_percent' (15 means 15%) and 'rebar_kg_per_m3' "
                 "(the reinforcement in one m3 of concrete).")
        concrete, steel = quantities.get("concrete_volume_m3"), quantities.get("steel_weight_kg")
        rate_names = {"concrete": "concrete_usd_per_m3", "steel": "steel_usd_per_kg"}
        if not rates:
            return {"status": "error",
                    "error": f"No rates supplied. {asked} Missing: {', '.join(rate_names.values())}"}
        overheads = {rates[k] for k in ("overhead_percent", "overhead_pct") if rates.get(k) is not None}
        if len(overheads) > 1:
            return {"status": "error", "error": "overhead_percent and overhead_pct are given and differ; give one."}
        if not concrete and not steel:
            return {"status": "error",
                    "error": "No cost was worked out: no concrete volume (m3) and no steel weight is given. "
                             "An area or a length is not turned into a volume without the thickness."}

        used = {}
        ratio = rates.get("rebar_kg_per_m3")
        if not steel and concrete and ratio:
            steel, used["rebar_kg_per_m3"] = concrete * ratio, ratio
        amounts, not_priced, missing = {}, [], []
        for thing, quantity, wanted in (("concrete", concrete, "no concrete volume in m3 is given"),
                                        ("steel", steel, "no steel weight is given; give it, or rebar_kg_per_m3")):
            rate = rates.get(rate_names[thing])
            if not quantity:
                amounts[thing] = None
                not_priced.append(f"{thing}: {wanted}")
            elif rate is None:
                missing.append(rate_names[thing])
            else:
                amounts[thing], used[rate_names[thing]] = quantity * rate, rate
        if missing:
            return {"status": "error", "error": f"No rate for a given quantity. {asked} Missing: {', '.join(missing)}"}

        subtotal = sum(a for a in amounts.values() if a is not None)
        percent = float(overheads.pop()) if overheads else 0.0
        if percent:
            used["overhead_percent"] = percent
        overhead = subtotal * percent / 100
        shown = {thing: None if a is None else round(a, 2) for thing, a in amounts.items()}
        return {
            "concrete_volume_m3": concrete or None,
            "steel_weight_kg": round(steel, 2) if steel else None,
            "concrete_cost": shown["concrete"],
            "steel_cost": shown["steel"],
            "subtotal": round(subtotal, 2),
            "overhead_percent": percent,
            "overhead": round(overhead, 2),
            "total": round(subtotal + overhead, 2),
            "rates_used": used,
            "rates_not_used": sorted(set(rates) - set(used) - {"overhead_pct", "overhead_percent"}),
            "not_priced": not_priced,
            "priced_from": list(quantities.get("rows") or []),
        }
    def _estimate_carbon(self, quantities: Dict) -> Dict:
        # Default kgCO2e factors live in the central construction_constants
        # module. These are rule-of-thumb values and vary substantially by
        # mix design / steel manufacturing route — production work should
        # override with project-specific EPDs.
        from app.core.construction_constants import (
            DEFAULT_CONCRETE_KGCO2_PER_M3,
            DEFAULT_STEEL_KGCO2_PER_KG,
        )
        concrete_carbon = quantities.get("concrete_volume_m3", 0) * DEFAULT_CONCRETE_KGCO2_PER_M3
        steel_carbon = quantities.get("steel_weight_kg", 0) * DEFAULT_STEEL_KGCO2_PER_KG
    
        return {
            "concrete_co2_kg": round(concrete_carbon, 2),
            "steel_co2_kg": round(steel_carbon, 2),
            "total_embodied_carbon_kg": round(concrete_carbon + steel_carbon, 2)
        }
    async def value_engineering(self, input_data: Any, params: Dict) -> Dict:
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        # A priced item may arrive as a plain string; normalise so the cost
        # sums below cannot crash on it.
        current_boq = as_rows(data.get("boq") or p.get("boq") or [])
        # The target is the caller's variable: shown as read, never invented.
        target_reduction = p.get("target_reduction", data.get("target_reduction"))

        if not current_boq:
            return {
                "status": "error",
                "action": "value_engineering_analysis",
                "error": (
                    "Provide a BOQ / priced items — cannot invent "
                    "value-engineering alternatives"
                ),
            }

        alternatives, without = [], []
        for item in current_boq:
            found = self._find_value_engineering_alternatives(item)
            alternatives.extend(found)
            if not found:
                without.append(first_given(("description", "material_type", "material", "id"), item) or NOT_GIVEN)

        def _as_read(v, unit="a fraction of project cost"):
            # Show the caller's figure as it was read, naming the unit the card
            # states — never silently reinterpreting it. A written percent keeps
            # its % sign; a bare number is shown with the unit it is read in; an
            # unreadable value is named as given-but-unreadable; only a value
            # that was not supplied is "not specified".
            if v is None:
                return "not specified"
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                # Written in full so the reader gets the same number back — no
                # digit-dropping :g format.
                return f"{written_in_full(v)} (as {unit})"
            s = str(v).strip()
            if re.fullmatch(r"-?\d+(?:\.\d+)?\s*%", s):
                return s
            if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
                return f"{s} (as {unit})"
            return f"given but could not be read: {s!r}"

        return {
            "status": "success",
            "action": "value_engineering_analysis",
            "current_project_cost": sum(self._boq_line_cost(i) for i in current_boq),
            "target_reduction": _as_read(target_reduction),
            # The substitution options below are indicative general-knowledge VE
            # moves (e.g. GGBS/fly-ash cement replacement, EAF steel); their cost
            # and carbon deltas must be confirmed against project rates / EPDs.
            "catalogue_basis": (
                "Indicative general-knowledge value-engineering substitutions; "
                "confirm cost and carbon deltas against project rates and EPDs. "
                "Alternatives for the same item replace each other: their savings are not added up."
            ),
            "alternatives": alternatives,
            "items_with_no_alternative_held": without,
        }
    @staticmethod
    def _boq_line_cost(item: Dict) -> float:
        """A priced line's value, however the caller spelled it: an explicit
        total (total_cost / total / amount), else quantity × a unit rate
        (unit_price / unit_cost / rate). Never invents a figure."""
        if not isinstance(item, dict):
            return 0.0
        for k in ("total_cost", "total", "amount"):
            v = item.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        qty = item.get("quantity")
        for k in ("unit_price", "unit_cost", "rate"):
            rate = item.get(k)
            if (isinstance(qty, (int, float)) and not isinstance(qty, bool)
                    and isinstance(rate, (int, float)) and not isinstance(rate, bool)):
                return float(qty) * float(rate)
        return 0.0
    def _find_value_engineering_alternatives(self, boq_item: Dict) -> List[Dict]:
        # Read the material the caller actually gave; do NOT assume concrete for
        # an item with no material — an unknown material yields no alternatives.
        material = str(
            boq_item.get("material_type")
            or boq_item.get("material")
            or boq_item.get("description")
            or ""
        ).lower()
        # material -> (alternative, what it is, cost change %, carbon change %, effect)
        held = {
            "concrete": [("concrete_with_ggbs", "Replace 40% cement with GGBS", -5, -35, "minimal"),
                         ("concrete_with_fly_ash", "Replace 30% cement with fly ash", -8, -25, "minimal")],
            "steel": [("high_recycled_steel", "Specify EAF steel with 95% recycled content", 0, -40, "none")],
            "block": [("aac_blocks", "Replace concrete blocks with AAC", 15, -30, "improved_insulation")],
            "formwork": [("plastic_formwork", "Reusable plastic formwork system; needs at least 10 reuses to break even",
                          -20, -60, "faster_stripping")],
        }
        moves = next((rows for name, rows in held.items() if name in material), [])
        cost, carbon = self._boq_line_cost(boq_item), _stated_number(boq_item.get("carbon_impact"))
        return [{
            "applies_to_boq_item": first_given(("id", "item_key", "description"), boq_item) or material,
            "original": material, "alternative": name, "description": words,
            "cost_delta_percent": d_cost, "carbon_delta_percent": d_carbon, "performance_impact": effect,
            "cost_delta_amount": round(cost * d_cost / 100, 2) if cost else "not priced",
            **({"carbon_delta_amount": round(carbon * d_carbon / 100, 2)} if carbon is not None else {}),
        } for name, words, d_cost, d_carbon, effect in moves]
    async def tender_bid_analysis(self, input_data: Any, params: Dict) -> Dict:
        """The bids side by side. They are scored only on the weights given, and
        ranked on price where none are."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        # A bid may arrive as a bare contractor name; normalise so the dict
        # reads below cannot crash on a string.
        bids = as_rows(data.get("bids") or p.get("bids") or [], text_key="contractor_name")
        weights = {str(k): n for k, v in (p.get("weights") or data.get("weights") or {}).items()
                   if (n := _stated_number(v)) is not None and n > 0}

        if not bids or len(bids) < 2:
            # Honest gate — NEVER fabricate bidders. A tender analysis that
            # invents contractors and prices could drive a real award decision.
            return {
                "status": "error",
                "action": "tender_bid_analysis",
                "error": (
                    "Tender bid analysis requires at least two real bids. Provide "
                    "bids as a list of {contractor_name, total_price, duration_days, "
                    "experience_score, financial_stability, safety_rating, quality_score}."
                ),
                "bids_supplied": len(bids),
            }

        read_fields = ("contractor_name, total_price, duration_days, experience_score, "
                       "financial_stability, safety_rating, quality_score, innovation_score")
        prices = [_stated_number(b.get("total_price")) for b in bids]
        durations = [_stated_number(b.get("duration_days")) for b in bids]
        unreadable = [b for b, price in zip(bids, prices) if not (b.get("contractor_name") or price is not None)]
        if unreadable:
            return {
                "status": "error",
                "action": "tender_bid_analysis",
                "error": (
                    f"{len(unreadable)} of {len(bids)} bids carry neither a contractor "
                    f"name nor a price this workflow can read. Give each bid as a dict "
                    f"with these field names: {read_fields}."
                ),
            }

        def _against_lowest(value: Optional[float], every: List[Optional[float]]) -> Optional[float]:
            """100 for the lowest, the others in proportion to it."""
            stated = [v for v in every if v is not None and v > 0]
            return round(min(stated) / value * 100, 2) if value and value > 0 and stated else None

        own_name = {"financial": "financial_stability", "safety": "safety_rating"}
        rows = []
        for bid, price, days in zip(bids, prices, durations):
            scores = {}
            for criterion in weights:
                stated = _stated_number(first_given(
                    (f"{criterion}_score", own_name.get(criterion, criterion), criterion), bid,
                    bid.get("scores")))
                if stated is None and criterion in ("price", "schedule"):
                    stated = _against_lowest(price, prices) if criterion == "price" else _against_lowest(days, durations)
                if stated is not None:
                    scores[criterion] = stated
            whole = bool(weights) and len(scores) == len(weights)
            used = {"": ("contractor_name", "total_price", "duration_days")}
            rows.append({
                "contractor": bid.get("contractor_name") or "Unnamed bidder",
                "bid_amount": NOT_GIVEN if price is None else price,
                "duration_days": NOT_GIVEN if days is None else days,
                **({"scores": scores, "unscored_criteria": [c for c in weights if c not in scores],
                    "weighted_score": round(sum(scores[c] * w for c, w in weights.items()) / sum(weights.values()), 2)
                    if whole else NOT_GIVEN} if weights else {}),
                **the_rest(bid, used),
            })

        priced = sorted((r for r in rows if r["bid_amount"] != NOT_GIVEN), key=lambda r: r["bid_amount"])
        no_price = [r["contractor"] for r in rows if r["bid_amount"] == NOT_GIVEN]
        scored = sorted((r for r in rows if weights and r["weighted_score"] != NOT_GIVEN),
                        key=lambda r: r["weighted_score"], reverse=True)
        ranked, basis = (scored, "weighted score") if weights else (priced, "price alone")
        for n, row in enumerate(ranked, 1):
            row["rank"] = n
        # Nobody is put first while a bid is missing the figure the ranking uses.
        if len(ranked) == len(rows):
            missing = None
        elif weights:
            missing = "not scored on every criterion given a weight: " + ", ".join(
                r["contractor"] for r in rows if r not in scored)
        else:
            missing = "no price given for: " + ", ".join(no_price)
        first = ranked[0] if missing is None else None
        low, high = (priced[0]["bid_amount"], priced[-1]["bid_amount"]) if priced else (None, None)
        return {
            "status": "success",
            "action": "tender_bid_analysis",
            "bids_received": len(bids),
            "weights": weights or "not given: the bids are not scored, only ranked on price",
            **({"how_price_and_time_are_scored": "the lowest is 100, the others in proportion to it, "
                "unless the bid gives its own score"} if set(weights) & {"price", "schedule"} else {}),
            "bid_comparison_matrix": rows,
            "price_analysis": {
                "bids_priced": len(priced),
                "bids_missing_price": no_price,
                "lowest_bid": low,
                "highest_bid": high,
                "average_bid": round(sum(r["bid_amount"] for r in priced) / len(priced), 2) if priced else None,
                "price_spread_percent": round((high / low - 1) * 100, 2) if low and low > 0 else None,
            },
            "not_assessed": ["each bidder's risk", "qualification gaps", "clarifications to ask for"],
            "recommendation": {
                "ranked_first": first["contractor"] if first else None,
                "ranked_on": basis,
                **({"nobody_ranked_first_because": missing} if missing else {}),
            },
            "award_summary": (
                f"First on {basis}: {first['contractor']} at {first['bid_amount']}"
                if first else f"No bidder is put first: {missing}"
            ),
        }
    async def variation_order_manager(self, input_data: Any, params: Dict) -> Dict:
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        vo_data = data.get("variation_data") or p.get("variation_data") or {}
        if not isinstance(vo_data, dict):
            vo_data = {}
        # The card declares `description` and `amount` at the top level, not only
        # nested in `variation_data`. Fold them in from either channel. A given
        # `amount` is the variation's value, so it becomes a single priced line
        # (no markup loaded on top of a figure the caller already stated).
        top_desc = data.get("description") or p.get("description")
        if top_desc and not vo_data.get("description"):
            vo_data = {**vo_data, "description": str(top_desc)}
        top_amount = data.get("amount") if data.get("amount") is not None else p.get("amount")
        if top_amount is not None and not vo_data.get("lines") and vo_data.get("direct_cost") is None:
            amt = _parse_money_str(top_amount, amount=True) if isinstance(top_amount, str) else _safe_float(top_amount)
            if amt:
                vo_data = {**vo_data, "lines": [{
                    "kind": "OMIT" if amt < 0 else "ADD",
                    "amount": amt,
                    "quantity": None,
                    "unit": None,
                    "description": str(top_desc or vo_data.get("description") or "variation"),
                }]}
        # `schedule_impact_days` is a card input at the top level too; read it
        # from either channel like description/amount. Not given stays unset so
        # the result can say "not given" rather than a fabricated 0.
        top_sched = data.get("schedule_impact_days")
        if top_sched is None:
            top_sched = p.get("schedule_impact_days")
        if top_sched is not None and vo_data.get("schedule_impact_days") is None:
            vo_data = {**vo_data, "schedule_impact_days": top_sched}
        # The order's number, its approvers and the approval days are the
        # caller's, from any of the same places; none is ever made up here.
        stated = {
            key: next((v for v in (_given(c.get(key)) for c in (vo_data, data, p))
                       if v is not None), None)
            for key in ("vo_number", *_VO_APPROVAL_NOT_GIVEN)
        }
        existing_vos = as_rows(data.get("existing_vos") or p.get("existing_vos") or [])
        contract_file = data.get("contract_file") or p.get("contract_file")
        contract_value = data.get("contract_value") or p.get("contract_value") or 0
        ask_text = " ".join(
            str(x)
            for x in (
                data.get("message"),
                data.get("text"),
                data.get("user_message"),
                p.get("user_message"),
                p.get("text"),
            )
            if x
        )

        if not vo_data and not ask_text:
            return {"status": "error", "error": "Provide vo_data with at least one variation"}
        if isinstance(top_amount, str) and top_amount.strip() and _parse_money_str(top_amount, amount=True) is None:
            return {
                "status": "error",
                "action": "variation_order_manager",
                "error": f"The amount {top_amount!r} could not be read as one number; give it as a plain number.",
            }
        if not _variation_has_draft_facts(vo_data, ask_text):
            unpriced: List[Dict[str, Any]] = []
            given_lines = vo_data["lines"] if isinstance(vo_data.get("lines"), list) else []
            _parse_vo_priced_lines(" ".join(str(x) for x in (vo_data.get("description"), ask_text) if x), unpriced)
            unpriced += [{"line": vo_line_text(l), "why": read["why"]} for l in given_lines if isinstance(l, dict)
                         for read in [_vo_line_read(l, _vo_figures(given_lines)[1])] if read.get("why", _VO_NO_COST) != _VO_NO_COST]
            return {
                "status": "error",
                "action": "variation_order_manager",
                "error": (
                    "; ".join(f"{u['line']}: {u['why']}" for u in unpriced) + ". Give that figure to price the line."
                    if unpriced else "Cannot draft a variation order with no scope and no cost"
                ),
                **({"lines_not_priced": unpriced} if unpriced else {}),
            }

        priced_lines = list(vo_data.get("lines") or []) if isinstance(vo_data.get("lines"), list) else []
        lines_not_priced: List[Any] = []
        cells, point_groups = _vo_figures(priced_lines)
        if isinstance(top_amount, str):
            cells.append(("amount", top_amount))
        if not priced_lines:
            priced_lines = _parse_vo_priced_lines(
                " ".join(
                    x for x in (
                        vo_data.get("description"),
                        ask_text,
                    ) if x
                ),
                lines_not_priced,
                cells,
            )
        supplied = priced_lines
        # Each supplied line carries its cost either as `amount` or as a
        # `quantity` and `rate` to multiply; price the latter here (card fields)
        # so a qty x rate line is not refused as "no cost".
        priced_lines = [
            _vo_line_read(l, point_groups) if isinstance(l, dict) else l
            for l in priced_lines
        ]
        # A line that names no kind is an omission when its cost is taken off.
        priced_lines = [
            {"kind": "OMIT" if l["amount"] < 0 else "ADD", **{k: v for k, v in l.items() if k != "kind"}}
            if isinstance(l, dict) and l["amount"] is not None and not l.get("kind") else l
            for l in priced_lines
        ]
        lines_not_priced += [
            {"line": vo_line_text(given), "why": l["why"]}
            for given, l in zip(supplied, priced_lines) if isinstance(l, dict) and l.get("amount") is None
        ]
        priced_lines = [
            l for l in priced_lines
            if not isinstance(l, dict) or l.get("amount") is not None
        ]
        priced_net = (
            round(sum(float(l.get("amount") or 0) for l in priced_lines), 2)
            if priced_lines else None
        )

        vo_description = str(vo_data.get("description") or "").strip()
        if priced_lines and (
            not vo_description or _DRAFT_VO_ASK_RE.search(vo_description)
        ):
            vo_description = "; ".join(
                vo_line_text({**l, "rate": None, "amount": None} if isinstance(l, dict) else l)
                for l in priced_lines
            )
        if not vo_description:
            vo_description = _vo_scope_after_ask(ask_text)

        if priced_lines:
            kinds = {str(l.get("kind") or "").upper() for l in priced_lines}
            if kinds == {"OMIT"}:
                default_type = "omission"
            elif kinds == {"ADD"}:
                default_type = "addition"
            else:
                default_type = "mixed"
        else:
            default_type = "addition"
        vo_type = vo_data.get("type", default_type)
        vo_number = stated["vo_number"]

        contract_terms = {}
        if contract_file:
            contract_data = await self.process_contract({"file_path": contract_file}, {})
            contract_terms = self._extract_variation_clauses(contract_data)

        category = self._categorize_variation(vo_description)
        if priced_lines and priced_net is not None:
            # Operator-stated ADD/OMIT rates are the draft; prelim / OH / profit
            # were NOT given on top of the net line rates, so they are reported
            # as "not given" — not as 0.0, which would read as "zero markup".
            pricing = {
                "direct": priced_net,
                "indirect": None,
                "overhead": None,
                "profit": None,
                "total": priced_net,
                "breakdown": vo_data.get("resource_breakdown", {}),
                "markup_basis": "not given — stated line rates are net; preliminaries/overhead/profit not provided",
            }
        else:
            pricing = self._calculate_variation_price(vo_data, vo_type)
        if contract_value:
            cumulative = self._calculate_cumulative_variations(
                existing_vos, pricing["total"], contract_value,
            )
            if isinstance(cumulative, dict) and cumulative.get("status") == "error":
                return cumulative
        elif priced_lines:
            # First-ask priced draft is self-contained; percent-of-contract
            # stays unset until a contract value is supplied.
            cumulative = {
                "previous_vo_count": len(existing_vos),
                "previous_vo_value": sum(
                    v.get("total", v.get("value", 0)) for v in existing_vos
                ),
                "this_vo_value": pricing["total"],
                "cumulative_value": sum(
                    v.get("total", v.get("value", 0)) for v in existing_vos
                ) + pricing["total"],
                "percent_of_contract": None,
                "approaching_cap": False,
            }
        else:
            cumulative = self._calculate_cumulative_variations(
                existing_vos, pricing["total"], contract_value,
            )
            if isinstance(cumulative, dict) and cumulative.get("status") == "error":
                return cumulative
        # Schedule impact is the caller's figure when given (either channel,
        # folded in above); when it is not given the result says "not given"
        # rather than a fabricated 0 days.
        _sched_raw = vo_data.get("schedule_impact_days")
        if _sched_raw is None:
            schedule_impact = "not given"
        else:
            _sched_num = (
                _parse_money_str(_sched_raw) if isinstance(_sched_raw, str)
                else _safe_float(_sched_raw, None)
            )
            schedule_impact = _sched_num if _sched_num is not None else _sched_raw
        vo_document = self._generate_vo_document(
            vo_number, vo_description, pricing, vo_type, lines=priced_lines,
        )
        vo_document = "\n".join([vo_document] + [
            f"{label}: {words if stated[key] is None else _in_words(stated[key])}"
            for key, (label, words) in _VO_APPROVAL_NOT_GIVEN.items()
        ])
    
        return {
            "status": "success",
            "action": "variation_order_processed",
            # Absent when none was given: no placeholder another draft would share.
            **({"vo_number": vo_number} if vo_number is not None else {}),
            "vo_type": vo_type,
            "category": category,
            "description": vo_description[:200] if vo_description else "",
            "lines": priced_lines,
            **_vo_reading_notes(cells),
            **({"lines_not_priced": lines_not_priced,
                "warning": f"{len(lines_not_priced)} line(s) are not in the net amount: see lines_not_priced."}
               if lines_not_priced else {}),
            "net": priced_net if priced_net is not None else pricing["total"],
            "pricing": {
                "direct_costs": pricing["direct"],
                "indirect_costs": pricing["indirect"],
                "overhead": pricing["overhead"],
                "profit": pricing["profit"],
                "total_value": pricing["total"],
                "breakdown_by_resource": pricing["breakdown"],
                # Present on the priced-net path; names overhead/profit as not
                # given rather than implying a zero markup.
                **({"markup_basis": pricing["markup_basis"]} if pricing.get("markup_basis") else {}),
                **({"rates_basis": pricing["rates_basis"], "rates_source": pricing["rates_source"]}
                   if pricing.get("rates_basis") else {}),
            },
            "cumulative_impact": cumulative,
            "approval_workflow": {
                key: words if stated[key] is None else stated[key]
                for key, (_, words) in _VO_APPROVAL_NOT_GIVEN.items()
            },
            "schedule_impact": {
                "days": schedule_impact,
                "critical_path": _given(vo_data.get("critical_path")),
                "justification": vo_data.get("delay_justification", "")
            },
            "contract_compliance": {
                "variation_clause": (
                    contract_terms.get("clause_reference")
                    or vo_data.get("clause_reference")
                ),
                "entitlement_clear": (
                    contract_terms["clear_entitlement"]
                    if "clear_entitlement" in contract_terms
                    else vo_data.get("entitlement_clear")
                ),
                "pricing_methodology": (
                    contract_terms.get("pricing_method")
                    or vo_data.get("pricing_method")
                ),
                "notice_requirements_met": (
                    vo_data["notice_given"] if "notice_given" in vo_data else None
                ),
                "time_bar_risk": self._check_time_bar(existing_vos, vo_data),
                "note": contract_terms.get("note"),
            },
            "supporting_documents": self._list_vo_documents(vo_data),
            "document_content": vo_document,
            "risk_flags": self._identify_vo_risks(vo_data, cumulative)
        }
    def _categorize_variation(self, description: str) -> str:
        desc_lower = description.lower()
        if any(w in desc_lower for w in ["drawing", "spec", "design", "architect"]):
            return "design_change"
        elif any(w in desc_lower for w in ["unforeseen", "ground", "condition", "rock"]):
            return "unforeseen_condition"
        elif any(w in desc_lower for w in ["accelerate", "crash", "fast", "speed"]):
            return "acceleration"
        elif any(w in desc_lower for w in ["omission", "delete", "remove", "reduce"]):
            return "scope_reduction"
        elif any(w in desc_lower for w in ["delay", "disruption", "waiting", "standby"]):
            return "prolongation"
        return "scope_addition"
    def _calculate_variation_price(self, vo_data: Dict, vo_type: str) -> Dict:
        # Preliminaries / overhead / profit rates are the contract's commercial
        # rates when the caller supplies them; otherwise the general-knowledge
        # defaults from construction_constants, flagged as such so the reader
        # knows to confirm them against the contract. Never silent inline magic.
        from app.core.construction_constants import (
            DEFAULT_OVERHEAD_PCT,
            DEFAULT_PROFIT_PCT,
            DEFAULT_PRELIM_PCT,
        )
        base_cost = vo_data.get("direct_cost", 0)
        quantity = vo_data.get("quantity", 1)
        direct = base_cost * quantity

        def _rate(key, default):
            v = vo_data.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v), "caller"
            return default, "knowledge"

        prelim_rate, prelim_src = _rate("prelim_percent", DEFAULT_PRELIM_PCT)
        oh_rate, oh_src = _rate("overhead_percent", DEFAULT_OVERHEAD_PCT)
        profit_rate, profit_src = _rate("profit_percent", DEFAULT_PROFIT_PCT)

        prelim_percent = prelim_rate if vo_type != "omission" else 0
        indirect = direct * prelim_percent
        overhead = (direct + indirect) * oh_rate if vo_type != "omission" else -(direct * oh_rate)
        profit = (direct + indirect) * profit_rate if vo_type != "omission" else -(direct * profit_rate)
        total = direct + indirect + overhead + profit
        return {
            "direct": round(direct, 2),
            "indirect": round(indirect, 2),
            "overhead": round(overhead, 2),
            "profit": round(profit, 2),
            "total": round(total, 2),
            "breakdown": vo_data.get("resource_breakdown", {}),
            # Which rates were applied and whether each came from the caller or a
            # general-knowledge default (confirm the latter against the contract).
            "rates_applied": {
                "preliminaries_percent": prelim_rate,
                "overhead_percent": oh_rate,
                "profit_percent": profit_rate,
            },
            "rates_basis": {
                "preliminaries": prelim_src,
                "overhead": oh_src,
                "profit": profit_src,
            },
            "rates_source": (
                "Preliminaries/overhead/profit percentages are general-knowledge "
                "defaults — confirm against the contract's commercial rates."
                if "knowledge" in (prelim_src, oh_src, profit_src) else "caller-supplied"
            ),
        }
    def _calculate_cumulative_variations(self, existing: List[Dict], new_amount: float, contract_value: float = 0) -> Dict:
        if not contract_value or contract_value <= 0:
            return {"status": "error", "error": "contract_value required for variation calculations"}
        # Each prior VO was emitted by `_calculate_variation_price` (line 3737)
        # under the key "total". The legacy reader looked for "value" which
        # this code never wrote, so every existing VO contributed 0 and the
        # cumulative figure was wrong for every multi-VO project. Read "total"
        # with a fallback to "value" for any legacy persisted data.
        current_total = sum(
            v.get("total", v.get("value", 0)) for v in existing
        )
        new_total = current_total + new_amount
        return {
            "previous_vo_count": len(existing),
            "previous_vo_value": current_total,
            "this_vo_value": new_amount,
            "cumulative_value": new_total,
            "percent_of_contract": (new_total / contract_value * 100),
        }
    async def cash_flow_forecast(self, input_data: Any, params: Dict) -> Dict:
        """The contract value month by month, from the monthly figures given or
        from the activities' dates, with the payment terms given."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        # Predefined dispatch sends the chat envelope with empty params — the
        # figures then live only in `message`. Parsed values fill gaps ONLY.
        seen: list[str] = []
        for x in (
            data.get("message"),
            data.get("text"),
            data.get("user_message"),
            p.get("user_message"),
            p.get("brief"),
            input_data if isinstance(input_data, str) else "",
        ):
            s = str(x).strip() if x else ""
            if s and s not in seen:
                seen.append(s)
        unread: List[Tuple[str, str]] = []
        read = _cashflow_figures_from_message(" ".join(seen), unread)

        def _given(*names: str) -> Any:
            return first_given(names, p, data)

        value = _stated_number(_given("contract_value")) or read.get("contract_value")
        if not value and unread and _given("contract_value") in _IPC_EMPTY:
            return {**_two_ways_asked(unread), "action": "cash_flow_forecast"}
        if not value or value <= 0:
            return {"status": "error", "error": "contract_value required for cash flow forecast"}
        duration = _stated_number(_given("duration_months")) or read.get("duration_months")
        start = _given("project_start_date", "start_date")
        activities = as_rows(_given("activities") or [])
        if not activities and _given("schedule_file"):
            schedule = await self._parse_xer_file(_given("schedule_file"))
            if schedule.get("status") == "error":
                return schedule
            activities = schedule.get("activities", [])

        months: List[Optional[str]] = []
        if _given("monthly_values"):
            values, basis = [_stated_number(v) for v in _given("monthly_values")], "the monthly values given"
        elif _given("cumulative_progress_percent"):
            done = [_stated_number(v) for v in _given("cumulative_progress_percent")]
            values = [None if v is None else value * (v - (done[n - 1] or 0 if n else 0)) / 100
                      for n, v in enumerate(done)]
            basis = "the progress given for each month"
        else:
            months, values, basis = _value_by_month(activities, value)
        if not values or any(v is None for v in values):
            return {
                "status": "error",
                "action": "cash_flow_forecast",
                "error": (
                    "A contract value alone cannot be spread over months. Give monthly_values, or "
                    "cumulative_progress_percent (one figure for each month), or the programme's activities with "
                    "their start and finish dates and, where known, the value of each."
                    + (f" The duration given, {written_in_full(duration)} months, says how many months, not how much falls in each."
                       if duration else "")
                ),
            }

        terms = _given("payment_terms") if isinstance(_given("payment_terms"), dict) else {}
        share = {k: _as_share(terms.get(k)) for k in ("advance_payment", "advance_recovery", "retention")}
        advance = value * share["advance_payment"] if share["advance_payment"] is not None else None
        paid_in = _stated_number(terms.get("advance_month"))
        release = {n: _as_share(v) for k, v in (terms.get("retention_release") or {}).items()
                   if (n := _stated_number(k)) is not None}
        rows, total, recovered, held = [], 0.0, 0.0, 0.0
        for n, amount in enumerate(values, 1):
            total += amount
            row: Dict[str, Any] = {"month": n}
            period = months[n - 1] if months else (self._add_months(str(start), n - 1) if start else None)
            if period:
                row["period"] = period
            row.update(monthly_value=round(amount, 2), cumulative_value=round(total, 2),
                       planned_progress_percent=round(total / value * 100, 2))
            net = amount
            if share["retention"] is not None:
                kept = amount * share["retention"]
                held += kept
                net -= kept
                row["retention_deduction"] = round(kept, 2)
            if advance is not None and share["advance_recovery"] is not None:
                back = min(amount * share["advance_recovery"], advance - recovered)
                recovered += back
                net -= back
                row["advance_recovery"] = round(back, 2)
            if advance is not None and paid_in == n:
                net += advance
                row["advance_paid"] = round(advance, 2)
            if release.get(n) is not None and share["retention"] is not None:
                row["retention_release"] = round(held * release[n], 2)
                net += held * release[n]
                held -= held * release[n]
            row["net_cash_in"] = round(net, 2)
            rows.append(row)
        for n, row in enumerate(rows):
            row["cumulative_cash"] = round(sum(r["net_cash_in"] for r in rows[:n + 1]), 2)

        open_points = []
        if not start and not months:
            open_points.append("start date: the months are numbered, not dated")
        for key, words in (("retention", "retention: none is taken off"),
                           ("advance_payment", "advance payment: none is shown")):
            if share[key] is None:
                open_points.append(words)
        if advance is not None and paid_in is None:
            open_points.append(f"month the advance of {round(advance, 2)} is paid (advance_month): it is in no month")
        if advance is not None and share["advance_recovery"] is None:
            open_points.append("how the advance is recovered (advance_recovery, percent of each payment): not taken off")
        if held > 0.005:
            open_points.append(f"when the retention is released: {round(held, 2)} is still held after the last month")
        peak = max(rows, key=lambda r: r["monthly_value"])
        return {
            "status": "success",
            "action": "cash_flow_forecast",
            "project_parameters": {"contract_value": value, "months": len(rows),
                                   "start_date": start or NOT_GIVEN, "payment_terms": terms or NOT_GIVEN},
            "months_come_from": basis,
            "s_curve_data": rows,
            "summary_metrics": {
                "total_planned_revenue": round(total, 2),
                "contract_value_in_no_month": round(value - total, 2),
                "peak_month": peak["month"],
                "peak_monthly_billing": peak["monthly_value"],
                "average_monthly_billing": round(total / len(rows), 2),
            },
            "not_given": open_points,
        }
    async def procurement_optimizer(self, input_data: Any, params: Dict) -> Dict:
        """Each material against the suppliers offered: who can supply it, how
        each is scored on what was given, and the latest day to order."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        boq = as_rows(data.get("boq") or p.get("boq") or [])
        suppliers = as_rows(data.get("suppliers") or p.get("suppliers") or [], text_key="name")
        no_lead = [str(s.get("name") or n) for n, s in enumerate(suppliers, 1)
                   if s.get("lead_time") is None]
        if no_lead:
            return {"status": "error",
                    "error": "each supplier offer needs its lead time in weeks (lead_time); "
                             "not given for: " + ", ".join(no_lead)}
        weights = first_given(("weights",), p, data) or {}
        required = first_given(("required_date",), p, data)

        # Score ONLY what the caller supplied: nothing in the platform produces
        # these, and a default gave every supplier the same invented scorecard.
        criteria = {
            "price": "price_score", "delivery": "delivery_score", "quality": "quality_score",
            "financial": "financial_score", "sustainability": "esg_score", "support": "support_score",
        }
        offers = []
        for supplier in suppliers:
            scores = {label: n for label, key in criteria.items()
                      if (n := _stated_number(supplier.get(key))) is not None}
            weighed = {label: _stated_number(weights.get(label)) if weights else 1.0 for label in scores}
            weighed = {label: w for label, w in weighed.items() if w}
            score = (round(sum(scores[label] * w for label, w in weighed.items()) / sum(weighed.values()), 1)
                     if weighed else None)
            used = {"": ("name", "lead_time", *criteria.values())}
            offers.append({
                "name": supplier.get("name"), "lead_time_weeks": supplier["lead_time"], "scores": scores,
                "total_score": NOT_GIVEN if score is None else score,
                **the_rest(supplier, used),
            })
        ranked = sorted(offers, key=lambda o: o["total_score"] if o["total_score"] != NOT_GIVEN else -1, reverse=True)

        fields = {"material": ("material_type", "material", "description"), "boq_item": ("id", "item_key"),
                  "quantity": ("quantity",), "unit": ("unit",)}
        plan = []
        for item in boq:
            material = first_given(fields["material"], item)
            able = [o for o in ranked if not o.get("capabilities") or material in o["capabilities"]]
            best = able[0] if able and able[0]["total_score"] != NOT_GIVEN else (able[0] if len(able) == 1 else None)
            needed = item.get("required_date") or required
            plan.append({
                **printed(fields, item),
                "required_date": needed or NOT_GIVEN,
                "suppliers_who_can_supply_it": [o["name"] for o in able],
                "first_on_the_scores_given": best["name"] if best else "no scores given to choose by" if able else "none",
                "order_date": (self._calculate_order_date(needed, best["lead_time_weeks"]) or NOT_GIVEN)
                if best and needed else NOT_GIVEN,
                "order_lead_time": best["lead_time_weeks"] if best else NOT_GIVEN,
                **the_rest(item, fields, {"": ("required_date",)}),
            })
        return {
            "status": "success",
            "action": "procurement_optimization",
            "suppliers_evaluated": len(suppliers),
            "scored_on": "the weights given" if weights else "the scores given, each counted equally (no weights given)",
            "suppliers": ranked,
            "procurement_plan": plan,
            "single_source_items": [r["material"] for r in plan if len(r["suppliers_who_can_supply_it"]) == 1],
        }
    async def esg_sustainability_report(self, input_data: Any, params: Dict) -> Dict:
        """The sustainability figures given for a period, and the ones that were
        not. It scores and certifies nothing: a rating needs its own method."""
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}
        project = first_given(("project_data",), data, p) or {}
        boq = as_rows(data.get("boq") or p.get("boq") or [])
        people = first_given(("manpower",), data, p) or {}
        safety = first_given(("safety_records",), data, p) or []
        governance = project.get("governance") if isinstance(project.get("governance"), dict) else {}

        env = await self._calculate_environmental_metrics(boq, project)
        # An empty list of records is no count of incidents; a given count is.
        incidents = len(safety) if isinstance(safety, list) and safety else None
        sections = {
            "environmental": printed({k: (k,) for k in env}, env),
            "social": printed({
                "total_workforce": ("total_workforce", "total_workers"),
                "local_hire_percent": ("local_hire_percent", "local_percent"),
                "safety_incidents": ("incidents", "safety_incidents"),
                "lost_time_injury_rate": ("lost_time_injury_rate", "ltifr"),
                "training_hours": ("training_hours",),
                "community_investment": ("community_investment", "community_spend"),
                "gender_diversity_percent": ("gender_diversity_percent", "gender_diversity"),
                "local_business_engagement_percent": ("local_business_engagement_percent", "local_procurement"),
            }, {"incidents": incidents}, people, project),
            "governance": printed({
                "ethics_training_compliance": ("ethics_training_compliance", "ethics_training"),
                "anti_corruption_policies": ("anti_corruption_policies", "anti_corruption"),
                "supply_chain_audit_percent": ("supply_chain_audit_percent", "supplier_audits"),
                "transparency_score": ("transparency_score", "transparency"),
            }, governance, project),
        }
        return {
            "status": "success",
            "action": "esg_sustainability_report",
            "reporting_period": first_given(("period",), p, data) or NOT_GIVEN,
            **sections,
            "not_given": [f"{name}: {key.replace('_', ' ')}" for name, section in sections.items()
                          for key, value in section.items() if value == NOT_GIVEN],
            **printed({"targets": ("esg_targets",), "benchmarks": ("esg_benchmarks",),
                       "ratings_and_certificates": ("esg_ratings", "certifications")}, project),
        }
    async def _calculate_environmental_metrics(self, boq: List[Dict], project: Dict) -> Dict:
        project = project or {}
        # Embodied carbon is computed from a material quantities mapping. Read an
        # explicit project.quantities if given; otherwise build one from the BOQ
        # lines that actually carry a material + quantity + unit (reading what
        # was supplied — not guessing a figure for a line that lacks them).
        quantities = dict(project.get("quantities") or {})
        for item in (boq or []):
            material = (item.get("material_type") or item.get("material")
                        or str(item.get("description") or "").strip().split(" ")[0])
            unit = item.get("unit")
            qty = item.get("quantity")
            if not material or not unit or not isinstance(qty, (int, float)) or isinstance(qty, bool):
                continue
            key = f"{str(material).strip().lower()}_{str(unit).strip().lower()}"
            quantities.setdefault(key, qty)

        # A caller may give the embodied carbon total directly (tonnes CO2);
        # use it. Otherwise compute it from the material quantities read above.
        carbon = _stated_number(first_given(("carbon_tonnes", "total_carbon", "carbon"), project))
        if carbon is None and quantities:
            carbon_data = await self.carbon_footprint_calculator({"quantities": quantities}, {})
            if carbon_data.get("status") == "success":
                carbon = (carbon_data.get("total_embodied_carbon_kg") or 0) / 1000
        costs = [_stated_number(i.get("total_cost") or 0) for i in boq]
        value = 0 if None in costs else sum(costs)  # a share of a sum with an unread cost in it is not worked
        # Energy / water / waste / diversion / recycled / local all need measured
        # project environmental data. Read what was supplied; invent nothing.
        return {
            "carbon_emissions_tons": carbon,
            "carbon_tons_per_unit_of_cost": carbon / value if carbon is not None and value else None,
            "energy_consumption_mwh": first_given(("energy_mwh", "energy"), project),
            "water_usage_m3": first_given(("water_m3", "water"), project),
            "waste_generated_tons": first_given(("waste_tons", "waste_tonnes", "waste"), project),
            "waste_diversion_percent": first_given(("waste_diversion_percent", "waste_diversion"), project),
            "recycled_materials_percent": first_given(("recycled_materials_percent", "recycled_content"), project),
            "local_materials_percent": first_given(("local_materials_percent", "local_content"), project),
        }
    async def extract_measurements(self, input_data: Any, params: Dict) -> Dict:
        """Extract measurements from construction drawings"""
        if self._looks_like_file(input_data, params):
            result = await self.process_document(input_data, params)
            if result.get("status") == "success":
                return {
                    "status": "success",
                    "measurements": result.get("measurements", []),
                    "specifications": result.get("specifications", []),
                    "count": len(result.get("measurements", [])),
                    # Pass the measured confidence through unchanged.
                    #
                    # This used to read `.get("measurement_extraction", 0)`.
                    # `measurement_extraction` is not a key `process_document`
                    # has ever produced — that line was its only occurrence in
                    # the codebase — so every successful extraction reported
                    # confidence 0, which reads as "the extractor is not sure"
                    # rather than "the wrong key was asked for". The real
                    # contract is a dict: {"overall": 0.857, "signals": {...},
                    # "measured": true, "caveats": [...]}. Forwarded whole
                    # rather than reduced to `overall`, because the caveats say
                    # WHY it is not 1.0 and dropping them would be a quieter
                    # version of the same defect. None when the document path
                    # genuinely computes no confidence.
                    "confidence": result.get("confidence")
                }
            return result
    
        # Fallback: non-file requests — extract from PDF text if a PDF block is available
        pdf_block = self.get_dep("pdf")
        if pdf_block and input_data:
            pdf_result = await pdf_block.process(input_data, {"extract_tables": True})
            if pdf_result.get("status") == "success":
                text = pdf_result.get("result", {}).get("text", "")
                measurements = self._extract_measurements_advanced(text, {})
                return {
                    "status": "success",
                    "source": "pdf_extraction",
                    "measurements": measurements,
                    "count": len(measurements),
                    "extracted_text": text[:500],
                }
            return pdf_result

        return {
            "status": "error",
            "error": (
                "Nothing to extract — supply a construction drawing/document "
                "(file path or PDF input) for measurement extraction"
            ),
        }
    async def boq_process(self, input_data: Any, params: Dict) -> Dict:
        """Delegate to BOQProcessorBlock: parse Excel/CSV BOQs."""
        block = self._resolve_block("boq_processor")
        if block is None:
            return {"status": "error", "error": "boq_processor block unavailable"}
        return await block.process(input_data, params)
    async def benchmark_lookup(self, input_data: Any, params: Dict) -> Dict:
        """Rate lookup: the typed rate-card first, the historical book second.

        This is the action behind the commercial hat's ``rate_card_lookup``,
        so it prices from the same card (``app.lib.boq_pricing``) the
        price-boq endpoint uses:

        - a bill (``line_items`` or a BOQ ``file_path``) is priced line by
          line from the card for the named ``asset_type``; each line keeps
          its ``rate_source`` and sample size, and a line with no comparable
          rate stays NO RATE (never invented);
        - a single ``item`` with an ``asset_type`` is priced from the card
          when the card has a comparable rate;
        - otherwise the historical_benchmark block answers, labelled
          indicative, with the card's asset types listed so the caller can
          ask for a card price.

        No asset type is ever guessed: a bill without one returns the card's
        valid asset types instead of a priced total.
        """
        data = input_data if isinstance(input_data, dict) else {}
        p = params or {}

        def _arg(key: str) -> Any:
            value = p.get(key)
            return value if value not in (None, "", []) else data.get(key)

        from app.lib import boq_pricing

        asset_arg = _arg("asset_type")
        asset, currency = boq_pricing.resolve_card(asset_arg, _arg("currency"))
        line_items = _arg("line_items")
        file_path = _arg("file_path")
        if line_items or file_path:
            return await self._price_bill_from_rate_card(
                line_items, file_path, asset, currency, asset_arg, boq_pricing,
                asked_currency=_arg("currency"),
            )
        item = _arg("item") or ""
        if item and asset and not currency and not _arg("currency"):
            return self._ask_which_currency(asset, boq_pricing)
        if item and asset and currency:
            # A stated quantity is kept as given, 0 included; only a missing
            # one defaults to a single unit.
            quantity = _arg("quantity")
            if quantity in (None, ""):
                quantity = 1
            priced, _summary = boq_pricing.price_line_items(
                [{"description": item, "unit": _arg("unit") or "",
                  "quantity": quantity}],
                asset, currency,
            )
            line = priced[0]
            if line["rate_source"] != "NO RATE":
                return {
                    "status": "success",
                    "item": item,
                    "unit": line["unit"],
                    "unit_rate": line["rate"],
                    "currency": currency,
                    "asset_type": asset,
                    "rate_source": line["rate_source"],
                    "n": line["n"],
                    "work_category": line["work_category"],
                    "rate_basis": (
                        f"rate card {asset}/{currency}: median of observed "
                        "rates, an ESTIMATE, not a tendered price"
                    ),
                    "card_source": boq_pricing.card_source(),
                }

        block = self._get_historical_benchmark_block()
        if block is None:
            return {
                "status": "error",
                "error": "historical_benchmark block unavailable",
            }
        lookup_params = {
            "action": "lookup",
            "item": p.get("item") or data.get("item", ""),
            "unit": p.get("unit") or data.get("unit", ""),
            "location": p.get("location") or data.get("location"),
            "project_type": p.get("project_type") or data.get("project_type", "general_building"),
        }
        result = await block.process(data, lookup_params)
        if isinstance(result, dict) and result.get("status") == "success":
            result = {
                **result,
                "rate_basis": (
                    "historical benchmark book (indicative), not the rate card"
                ),
                "rate_card_asset_types": boq_pricing.available_assets(),
            }
        return result

    @staticmethod
    def _ask_which_currency(asset: str, boq_pricing: Any) -> Dict:
        """The card holds this asset type in more than one currency and none
        was named. The figures are different observations, not conversions of
        one another, so the choice is the user's."""
        held = boq_pricing.available_assets()[asset]
        return {
            "status": "error",
            "error": (
                f"The rate card holds {asset} in {' and '.join(held)}. Which "
                "currency should the price be in?"
            ),
            "missing": ["currency"],
            "currencies": held,
            "rate_card_asset_types": boq_pricing.available_assets(),
        }

    async def _price_bill_from_rate_card(
        self, line_items: Any, file_path: Any, asset: Optional[str],
        currency: Optional[str], asset_arg: Any, boq_pricing: Any,
        asked_currency: Any = None,
    ) -> Dict:
        """Price a bill from the rate card: the chat twin of price-boq."""
        options = boq_pricing.available_assets()
        if asset and not currency and not asked_currency:
            return self._ask_which_currency(asset, boq_pricing)
        if not asset or not currency:
            named = f" '{asset_arg}'" if asset_arg else ""
            return {
                "status": "error",
                "error": (
                    f"The rate card has no asset type{named} with that "
                    "currency. Name one of the card's asset types to price "
                    "this bill."
                ),
                "missing": ["asset_type"] if not asset else ["currency"],
                "rate_card_asset_types": options,
            }
        reading: Dict[str, Any] = {}
        if not line_items:
            block = self._resolve_block("boq_processor")
            if block is None:
                return {"status": "error", "error": "boq_processor block unavailable"}
            parsed = await block.process({"file_path": file_path}, {}) or {}
            line_items = parsed.get("line_items") or []
            # What the reader left out or could not read goes with the price.
            reading = {k: parsed[k] for k in ("warnings", "rows_left_out", "unread_cells", "skipped_items",
                                              "lone_point_cells", "tables_not_read",
                                              "tables_read_without_header",
                                              "pages_skipped", "pages_skipped_reasons") if parsed.get(k)}
            if not line_items:
                return {
                    "status": "error",
                    "error": (
                        "No bill lines could be read from that file; a digital "
                        "or spreadsheet BOQ is needed."
                    ),
                    **reading,
                }
        if not isinstance(line_items, list):
            return {"status": "error", "error": "line_items must be a list of bill lines"}
        lines = []
        not_lines = [str(raw) for raw in line_items if not isinstance(raw, dict)]
        if not_lines:
            reading["warnings"] = [f"{len(not_lines)} entries are not bill lines and were not priced: "
                                   + "; ".join(not_lines)]
        for raw in line_items:
            if not isinstance(raw, dict):
                continue
            lines.append({
                **raw,
                "quantity": raw.get("quantity", raw.get("qty")),
            })
        if not lines:
            return {"status": "error", "error": "line_items held no bill lines"}
        priced, summary = boq_pricing.price_line_items(lines, asset, currency)
        if summary["no_quantity"]:
            reading["warnings"] = [*reading.get("warnings", []), (
                f"{summary['no_quantity']} line(s) hold no quantity that reads as one number in the line's unit: they "
                "are priced per unit only and add nothing to the total."
                + "".join(f" {note}." for note in summary.get("quantity_notes", [])))]
        if summary["no_unit"]:
            reading["warnings"] = [*reading.get("warnings", []), (
                f"{summary['no_unit']} line(s) state no unit and are not priced: a rate is per a unit.")]
        if summary.get("lone_point_note"):
            reading["warnings"] = [*reading.get("warnings", []), summary["lone_point_note"]]
        return {
            "status": "success",
            "priced_items": priced,
            "summary": summary,
            **reading,
            "rate_basis": (
                f"rate card {asset}/{currency}: medians of observed rates, an "
                "ESTIMATE, not tendered prices; NO RATE lines are left unpriced"
            ),
            "card_source": boq_pricing.card_source(),
        }
