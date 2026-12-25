"""
construction_knowledge.py
==========================
Live knowledge module for the construction platform.
Any block imports this to get procedure rules, validate inputs,
check a text against a project's own procedure, and generate document numbers.

Place at: app/core/construction_knowledge.py

Usage:
    from app.core.construction_knowledge import (
        ConstructionKnowledge,
        validate_design_status,
        generate_doc_number,
        get_procedure,
        enforce_critical_rules,
    )
"""
from __future__ import annotations

from app.lib.formula_registry import formula

import json

import logging

import re

from pathlib import Path

from typing import Any, Dict, List, Optional, Tuple

# Formulas (and the helpers only they use) live in their owner's package;
# imported back so existing imports of this module keep working.
from app.agents.hats.commercial.formulas.construction_knowledge import (  # noqa: F401 -- moved
    calculate_evm,
    calculate_payment,
)
from app.agents.hats.contracts.formulas.construction_knowledge import (  # noqa: F401 -- moved
    score_risk,
)
from app.agents.hats.procurement.formulas.construction_knowledge import (  # noqa: F401 -- moved
    evaluate_tender,
)

logger = logging.getLogger(__name__)

_DB_PATH = Path(__file__).parent.parent / "data" / "procedures" / "procedures_db.json"

_SYSTEM_PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "construction_expert.txt"

_procedures_db: Optional[Dict] = None

def _load_db() -> Dict:
    global _procedures_db
    if _procedures_db is None:
        if _DB_PATH.exists():
            _procedures_db = json.loads(_DB_PATH.read_text(encoding="utf-8"))
        else:
            _procedures_db = {}
    return _procedures_db

def get_procedure(procedure_id: str) -> Optional[Dict]:
    """Return the catalogue record for a procedure kind, e.g. ``"non_conformance"``."""
    db = _load_db()
    return db.get("procedures", {}).get(procedure_id)

def get_system_prompt() -> str:
    """Return the construction expert system prompt text for injection into chat."""
    if _SYSTEM_PROMPT_PATH.exists():
        return _SYSTEM_PROMPT_PATH.read_text(encoding="utf-8")
    return ""

def enforce_critical_rules(text: str, procedure_text: str,
                           document_names: Optional[List[str]] = None,
                           rule: Optional[Dict[str, Any]] = None) -> List[Dict]:
    """
    Check ``text`` against what the project's own design-review procedure
    states, and return one violation dict per status word the procedure
    forbids on design documents that ``text`` uses.

    The rule is read from ``procedure_text`` with ``design_review_rule_from_text``
    (the one reader); nothing is shipped. A procedure that forbids no status
    word yields no violation, because there is nothing to check against.

    Each violation is ``{rule_id, status, message, procedure, procedure_id}``.
    ``procedure`` is the catalogue kind. ``procedure_id`` is the live
    procedure document's own code when ``document_names`` (the active
    project's documents, read at run time) contains one of that kind, else
    the kind id. ``rule`` is the rule already read from the procedure
    (``design_review_rule_given``), when the caller has it.
    """
    rule = rule or design_review_rule_from_text(procedure_text)
    violations = []
    for status in rule["forbidden_statuses"]:
        if re.search(rf"(?<![A-Za-z]){re.escape(status)}(?![A-Za-z])", text or "",
                     re.IGNORECASE):
            violations.append({
                "rule_id": "forbidden_design_status",
                "status": status,
                "message": (f"The project's design-review procedure does not permit "
                            f"'{status}' on design documents, and the text uses it."),
                "procedure": "design_review",
            })
    if violations:
        from app.core.procedure_catalogue import resolve_procedure

        procedure_id = resolve_procedure("design_review", document_names)["procedure_id"]
        for v in violations:
            v["procedure_id"] = procedure_id
    return violations


# ── Project-sourced design-review rule (universal) ───────────────────────────
# The design-review advisory on the answer path is built from what the ACTIVE
# project's own procedure document states, read at run time — never from a
# shipped rule. These readers extract, from a procedure document's own text,
# only what it states: the status word(s) it forbids on design documents, and
# the minimum review-package distribution period it gives. They invent nothing;
# a document that states neither yields neither. The enforce_critical_rules
# calculator above checks a text against the same reader's result.
_FORBIDDEN_STATUS_RES = [
    re.compile(
        r"(?:word|term|status|label|stamp)\s*['\"\u2018\u2019\u201c\u201d]?"
        r"([A-Za-z][A-Za-z \-/]{1,40}?)['\"\u2018\u2019\u201c\u201d]?\s+"
        r"(?:is|are|shall\s+be|must\s+be|will\s+be|be)\s+(?:contractually\s+)?"
        r"(?:prohibited|forbidden|not\s+permitted|not\s+allowed|"
        r"not\s+to\s+be\s+used|never\s+(?:to\s+be\s+)?used)",
        re.IGNORECASE,
    ),
    # "do not use the word 'SIGNED OFF'": a quoted status is read whole, up to
    # its closing quote; an unquoted one is a single word.
    re.compile(
        r"(?:do\s+not|don'?t|never|shall\s+not|must\s+not)\s+use\s+"
        r"(?:the\s+(?:word|term|status|stamp)\s+)?"
        r"(?:['\"\u2018\u2019\u201c\u201d]([A-Za-z][A-Za-z \-/]{0,40}?)['\"\u2018\u2019\u201c\u201d]"
        r"|([A-Za-z][A-Za-z\-/]{1,40})(?=[\s.,;:]|$))",
        re.IGNORECASE,
    ),
    # Passive / negated-modal form: "'REJECTED' must not be used",
    # "APPROVED is not permitted", "'X' may not be applied".
    re.compile(
        r"['\"\u2018\u2019\u201c\u201d]([A-Za-z][A-Za-z \-/]{1,40}?)"
        r"['\"\u2018\u2019\u201c\u201d]\s+"
        r"(?:is|are|shall|must|may|should|will|can|to)\s+not\s+(?:be\s+)?"
        r"(?:used|permitted|allowed|applied|accepted)\b",
        re.IGNORECASE,
    ),
]
_NUMBER_WORDS = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split(), start=1)} | {"twenty-one": 21, "twenty-eight": 28, "thirty": 30}
_NUMBER = (r"(?:\d+|" + "|".join(sorted((w.replace("-", r"[\s-]") for w in _NUMBER_WORDS), key=len, reverse=True)) + ")")
#: "10 working days before", "fourteen (14) days prior to", "two weeks before",
#: "10 to 15 days ahead of". Of a range, the first number is the least.
_PERIOD_BEFORE_RE = re.compile(
    rf"(?<![\w.,-])(?P<least>{_NUMBER})(?:\s*\(\s*(?P<digits>\d+)\s*\))?(?:\s*(?:to|-|\u2013)\s*{_NUMBER})?[\s-]*"
    r"(?:(?:clear|full|complete|consecutive)\s+)?(?P<kind>calendar|working|business)?\s*(?P<span>day|week)s?['\u2019]?\s+"
    r"(?:notice\s+)?(?:before|prior\s+to|ahead\s+of|in\s+advance(?:\s+of)?)\b", re.IGNORECASE)
#: What is done to a review package when it goes out.
_SENT_OUT_RE = re.compile(
    r"\b(?:distribut\w*|circulat\w*|issu(?:e|es|ed|ing)|submit\w*|submission|sent|send(?:s|ing)?|provided|delivered"
    r"|uploaded|shared|forwarded|reach(?:es)?|received)\b", re.IGNORECASE)
_REVIEW_EVENT_RE = re.compile(r"\b(?:review\w*|meetings?|workshops?|sessions?)\b", re.IGNORECASE)
_REVIEW_THING_RE = re.compile(
    r"\b(?:designs?|drawings?|packages?|documents?|models?|submissions?|submittals?|reviews?|workshops?)\b", re.IGNORECASE)
_COMPARED_RE = re.compile(r"\b(less|fewer|later|more|greater|longer|earlier|sooner)\s+than\s*$", re.IGNORECASE)
_NOT_RE = re.compile(r"\b(?:not?|never|cannot|nor)\b|n['\u2019]t\b", re.IGNORECASE)
_AT_MOST_RE = re.compile(r"\b(?:within|at\s+most|up\s+to|(?:a\s+)?maximum(?:\s+of)?)(?:\s+the)?\s*$", re.IGNORECASE)


def _is_most_allowed(lead: str) -> bool:
    """True when the words in front of a number make it the most, not the
    least, time allowed: "within 5 days", "not more than", "shall not be issued
    earlier than"; "not less than" and "shall not be issued less than" are the
    least."""
    if _AT_MOST_RE.search(lead):
        return True
    compared = _COMPARED_RE.search(lead)
    if not compared:
        return False
    denied = bool(_NOT_RE.search(re.split(r"[,;:]", lead[:compared.start()])[-1]))
    return denied == (compared.group(1).lower() in ("more", "greater", "longer", "earlier", "sooner"))


def _sentences(text: str) -> List[str]:
    """The sentences of ``text``. A line that only wraps is joined to the next;
    a blank line or a new item starts another sentence."""
    joined = re.sub(r"[ \t]*\n(?!\s*(?:\n|[-*\u2022]|\(?\w{1,3}[.)]\s|\d+(?:\.\d+)+\s))[ \t]*", " ", text or "")
    return [s for s in re.split(r"\n|(?<=[.;?!])\s+(?=[A-Z\d(])", joined) if s.strip()]


def _review_period_from_text(text: str, is_design_review: bool) -> Optional[Tuple[int, str]]:
    """The first distribution period a procedure states for its review package,
    as ``(days, "calendar" | "working" | "business")``, or None. The sentence
    must send something out before a review, a meeting or a workshop; any other
    "28 days before" is another notice. A bare "7 days before", and a sentence
    that does not name the package, count only in a text about design-document
    review. A number of weeks is that many times seven calendar days; working
    weeks are not converted, since which days they hold is not stated."""
    for sentence in _sentences(text):
        for m in _PERIOD_BEFORE_RE.finditer(sentence):
            lead, rest = sentence[:m.start()], sentence[m.end():]
            sent_before = _SENT_OUT_RE.search(lead[-160:])
            opens = re.fullmatch(r"(?:.*[,:])?\W*(?:\w+\s+){0,5}", lead) is not None
            if not sent_before and not (opens and _SENT_OUT_RE.search(rest)):
                continue
            event = re.split(r"[,;]|\b(?:shall|must|will|should|is|are)\b", rest)[0]
            if event.strip(" .") and not _REVIEW_EVENT_RE.search(event):
                continue
            if not _REVIEW_THING_RE.search(sentence) or not (is_design_review or _REVIEW_EVENT_RE.search(event)):
                continue
            kind = (m.group("kind") or "calendar").lower()
            weeks = m.group("span").lower() == "week"
            if _is_most_allowed(lead) or (weeks and kind != "calendar"):
                continue
            if not is_design_review and not re.search(
                    r"\b(?:at\s+least|minimum|less\s+than|later\s+than|fewer\s+than)\b", lead, re.IGNORECASE):
                continue
            word = m.group("digits") or m.group("least")
            number = int(word) if word.isdigit() else _NUMBER_WORDS[re.sub(r"\s", "-", word.lower())]
            return number * (7 if weeks else 1), kind
    return None


# "The review statuses are FOR COMMENT, ACCEPTANCE and BUY-OFF": the list a
# procedure gives of the statuses a design document may carry.
_ALLOWED_STATUSES_RE = re.compile(
    r"statuses\s+(?:are|shall\s+be|will\s+be|:)\s*(?:one\s+of\s*:?\s*)?([^.\n]{2,200})",
    re.IGNORECASE,
)


def _status_token(raw: str) -> str:
    """A status word as written, without quotes or surrounding space."""
    return str(raw or "").strip().strip("'\"\u2018\u2019\u201c\u201d").strip()


# A procedure excerpt is read for a design-review rule only when it is about
# design-document review — so an unrelated "do not use" sentence elsewhere is
# not read as a design-status prohibition.
_DESIGN_REVIEW_CONTEXT_RE = re.compile(
    r"design", re.IGNORECASE,
)
_DESIGN_REVIEW_NOUNS = ("document", "drawing", "review", "status", "package", "submission")


def design_review_rule_from_text(procedure_text: str) -> Dict[str, Any]:
    """What a procedure document STATES about design-review status words and the
    review-package distribution period, read verbatim from its own text.

    Returns ``{"forbidden_statuses": [str, ...], "allowed_statuses": [str, ...],
    "review_period": (n, unit) | None}``. Nothing is shipped or assumed: a
    document that states none of them returns empty lists and ``None``. The excerpt must be about design-document review
    for a prohibition in it to count (so an unrelated prohibition is not read
    as a design-status rule).
    """
    t = procedure_text or ""
    low = t.lower()
    is_design_review = bool(_DESIGN_REVIEW_CONTEXT_RE.search(t)) and any(
        n in low for n in _DESIGN_REVIEW_NOUNS
    )
    forbidden: List[str] = []
    allowed: List[str] = []
    if is_design_review:
        for rx in _FORBIDDEN_STATUS_RES:
            for m in rx.finditer(t):
                tok = _status_token(next(g for g in m.groups() if g))
                # a status is a short controlled term (e.g. "APPROVED", "SIGNED
                # OFF"), not a clause
                if tok and len(tok.split()) <= 3 and tok.lower() not in (
                    f.lower() for f in forbidden
                ):
                    forbidden.append(tok)
        for m in _ALLOWED_STATUSES_RE.finditer(t):
            for part in re.split(r",|;|\bor\b|\band\b", m.group(1), flags=re.IGNORECASE):
                tok = _status_token(part)
                if tok and len(tok.split()) <= 3 and tok.lower() not in (
                    a.lower() for a in allowed
                ):
                    allowed.append(tok)
    return {"forbidden_statuses": forbidden, "allowed_statuses": allowed,
            "review_period": _review_period_from_text(t, is_design_review)}


def generate_doc_number(doc_type: str, sequence: int, year: Optional[int] = None) -> str:
    """
    Generate a correctly formatted document number, by the ``document_numbering``
    templates of the procedures catalogue (the one list of them). A template's
    year is left out when no year is given; a type the list does not name is
    numbered with 4 digits.

    Examples:
        generate_doc_number("RFI", 42)       -> "RFI-0042"
        generate_doc_number("NCR", 1, 2024)  -> "NCR-2024-001"
        generate_doc_number("VO", 15)        -> "VO-015"
        generate_doc_number("DD", 23)        -> "DD-023"
    """
    kind = doc_type.upper()
    template = _load_db().get("document_numbering", {}).get(kind)
    if template is None:
        return f"{kind}-{sequence:04d}"
    if not year:
        template = template.replace("{year}-", "")
    return template.format(sequence, year=year)

def _status_key(word: str) -> str:
    """A status compared the way it is written in any of its forms:
    'for comment', 'For-Comment' and 'FOR_COMMENT' are one status."""
    return re.sub(r"[\s_\-]+", " ", str(word or "")).strip().upper()


def _status_words(given: Any) -> List[str]:
    """Status words given as a list, or as one text with commas between."""
    parts = given if isinstance(given, (list, tuple)) else re.split(r"[,;\n]", str(given or ""))
    return [t for t in (_status_token(p).strip("`") for p in parts) if t]


def design_review_rule_given(procedure_text: str, forbidden: Any = None,
                             allowed: Any = None) -> Tuple[Optional[Dict[str, Any]], str]:
    """The rule as the caller read it from the procedure: the status words it
    forbids and the ones it lists. Reading a procedure is the caller's work;
    this only checks that each word stands in ``procedure_text``. What the
    caller leaves out is still read from the text: a forbidden word it did not
    name stays forbidden (unless it named that word as allowed), and the
    allowed list stands when it gave none. Returns ``(rule, "")``,
    ``(None, "")`` when no words are given, or ``(None, reason)`` when a word
    is not in the text."""
    words = {"forbidden_statuses": _status_words(forbidden), "allowed_statuses": _status_words(allowed)}
    if not any(words.values()):
        return None, ""
    body = _status_key(procedure_text)
    absent = [w for ws in words.values() for w in ws
              if not re.search(rf"(?<![A-Z]){re.escape(_status_key(w))}(?![A-Z])", body)]
    if absent:
        return None, "The procedure text given does not contain: " + ", ".join(absent) + "."
    read = design_review_rule_from_text(procedure_text)

    def _others(name: str, besides: List[str]) -> List[str]:
        held = {_status_key(w) for w in besides}
        return [w for w in read[name] if _status_key(w) not in held]

    named = words["forbidden_statuses"] + words["allowed_statuses"]
    words["forbidden_statuses"] += _others("forbidden_statuses", named)
    if not words["allowed_statuses"]:
        words["allowed_statuses"] = _others("allowed_statuses", words["forbidden_statuses"])
    return {**words, "review_period": None}, ""


def validate_design_status(status: str, procedure_text: str,
                           rule: Optional[Dict[str, Any]] = None) -> Tuple[Optional[bool], str]:
    """Whether ``status`` may be written on a design document under the
    project's own design-review procedure (``procedure_text``), read with
    ``design_review_rule_from_text``. Returns ``(valid, message)``.

    A status the procedure forbids is not valid. Where the procedure lists the
    statuses a design document may carry, a status outside that list is not
    valid. Where it forbids some and lists none, any other status is not
    forbidden by it. A procedure that states neither gives ``(None, message)``:
    there is nothing to check against. Nothing is shipped. ``rule`` is the
    rule already read (``design_review_rule_given``), when the caller has it.
    """
    rule = rule or design_review_rule_from_text(procedure_text)
    given = _status_key(status)
    forbidden = rule["forbidden_statuses"]
    allowed = rule["allowed_statuses"]
    for word in forbidden:
        if _status_key(word) == given:
            return False, f"The project's design-review procedure does not permit '{word}' on design documents."
    if allowed:
        for word in allowed:
            if _status_key(word) == given:
                return True, f"'{word}' is a status the project's design-review procedure lists."
        return False, ("'" + str(status).strip() + "' is not among the statuses the project's "
                       "design-review procedure lists: " + ", ".join(allowed) + ".")
    if forbidden:
        return True, ("The project's design-review procedure lists no allowed statuses; it forbids "
                      + ", ".join(forbidden) + ", and not '" + str(status).strip() + "'.")
    return None, "The procedure text given states no design-document status rule."


def check_review_timeline(distribution_date: str, workshop_date: str,
                          procedure_text: str) -> Tuple[Optional[bool], str]:
    """Whether the days between a design review package's distribution and the
    workshop meet the distribution period the project's own design-review
    procedure (``procedure_text``) states, read with
    ``design_review_rule_from_text``. Dates are 'YYYY-MM-DD'. Returns
    ``(compliant, message)``.

    A period in calendar days is counted in calendar days. A period in working
    or business days gives ``(None, message)``: which days are working days is
    not stated, so no verdict is formed. A procedure that states no period
    gives ``(None, message)``. Nothing is shipped.
    """
    from datetime import date

    try:
        dist = date.fromisoformat(distribution_date)
        workshop = date.fromisoformat(workshop_date)
    except ValueError as e:
        return False, f"Could not parse dates: {e}"
    delta = (workshop - dist).days
    period = design_review_rule_from_text(procedure_text)["review_period"]
    if period is None:
        return None, "The procedure text given states no review-package distribution period."
    need, unit = period
    if unit != "calendar":
        return None, (f"The project's procedure gives {need} {unit} days; which days are "
                      f"{unit} days is not stated, so the {delta} calendar days are not judged.")
    if delta < need:
        return False, (f"{delta} calendar days between distribution and workshop; the project's "
                       f"design-review procedure requires at least {need}.")
    return True, (f"{delta} calendar days between distribution and workshop; the project's "
                  f"design-review procedure requires at least {need}.")

VALID_NCR_DISPOSITIONS = {"USE_AS_IS", "REPAIR", "REJECT", "CONCESSION"}

NCR_WORKFLOW_SEQUENCE = [
    "RAISED", "ACKNOWLEDGED", "DISPOSITION_PROPOSED",
    "DISPOSITION_REVIEWED", "APPROVED", "IMPLEMENTING", "VERIFYING", "CLOSED"
]

def validate_ncr_disposition(disposition: str) -> Tuple[bool, str]:
    d = disposition.upper().replace(" ", "_").replace("-", "_")
    if d not in VALID_NCR_DISPOSITIONS:
        return (
            False,
            f"'{disposition}' is not a valid NCR disposition (non-conformance procedure). "
            f"Valid options: {', '.join(VALID_NCR_DISPOSITIONS)}"
        )
    descriptions = {
        "USE_AS_IS": "Non-conformance acceptable without repair",
        "REPAIR": "Bring into conformance by rework",
        "REJECT": "Remove and replace",
        "CONCESSION": "Waiver from Employer required",
    }
    return True, f"Valid disposition: {d} - {descriptions[d]}"

def next_ncr_status(current_status: str) -> Optional[str]:
    """Return the next status in the NCR workflow sequence."""
    current = current_status.upper()
    try:
        idx = NCR_WORKFLOW_SEQUENCE.index(current)
    except ValueError:
        logger.warning("unknown NCR status %r; no next step", current, exc_info=True)
        return None
    return NCR_WORKFLOW_SEQUENCE[idx + 1] if idx + 1 < len(NCR_WORKFLOW_SEQUENCE) else None

class ConstructionKnowledge:
    """
    Single import point for all construction domain knowledge.
    Blocks instantiate this once and call methods as needed.

    Example:
        from app.core.construction_knowledge import ConstructionKnowledge
        ck = ConstructionKnowledge()

        # Validate a design status against the project's own procedure text
        ok, msg = ck.validate_design_status("APPROVED", procedure_text)

        # Generate a doc number
        num = ck.generate_doc_number("NCR", 1, year=2024)  # -> "NCR-2024-001"

        # Get full procedure rules
        proc = ck.get_procedure("non_conformance")  # -> dict with all NCR rules

        # Score a risk
        risk = ck.score_risk(4, 3)  # -> {score: 12, band: "RED", ...}

        # Get system prompt for chat injection
        prompt = ck.get_system_prompt()
    """

    def validate_design_status(self, status: str, procedure_text: str) -> Tuple[Optional[bool], str]:
        return validate_design_status(status, procedure_text)

    def check_review_timeline(self, distribution_date: str, workshop_date: str,
                              procedure_text: str) -> Tuple[Optional[bool], str]:
        return check_review_timeline(distribution_date, workshop_date, procedure_text)

    def validate_ncr_disposition(self, disposition: str) -> Tuple[bool, str]:
        return validate_ncr_disposition(disposition)

    def next_ncr_status(self, current_status: str) -> Optional[str]:
        return next_ncr_status(current_status)

    def score_risk(self, probability: int, impact: int) -> Dict:
        return score_risk(probability, impact)

    def calculate_payment(self, claimed: float, certified: float, **kwargs) -> Dict:
        return calculate_payment(claimed, certified, **kwargs)

    def calculate_evm(
        self,
        bac=None,
        bcwp=None,
        bcws=None,
        acwp=None,
        *,
        pv=None,
        ev=None,
        ac=None,
    ) -> Dict:
        return calculate_evm(
            bac=bac, bcwp=bcwp, bcws=bcws, acwp=acwp, pv=pv, ev=ev, ac=ac,
        )

    def evaluate_tender(self, tenderers: List[Dict], weights: Optional[Dict] = None) -> Dict:
        return evaluate_tender(tenderers, weights)

    def generate_doc_number(self, doc_type: str, sequence: int, year: Optional[int] = None) -> str:
        return generate_doc_number(doc_type, sequence, year)

    def enforce_critical_rules(self, text: str, procedure_text: str) -> List[Dict]:
        return enforce_critical_rules(text, procedure_text)

    def get_procedure(self, procedure_id: str) -> Optional[Dict]:
        return get_procedure(procedure_id)

    def get_system_prompt(self) -> str:
        return get_system_prompt()

    def get_workflow(self, procedure_id: str) -> Optional[List[str]]:
        proc = get_procedure(procedure_id)
        if not proc:
            return None
        return proc.get("workflow") or proc.get("workflow_type_a")

    def get_roles(self, procedure_id: str) -> Optional[Dict]:
        proc = get_procedure(procedure_id)
        return proc.get("roles") if proc else None

    def list_procedures(self) -> List[str]:
        db = _load_db()
        return list(db.get("procedures", {}).keys())
