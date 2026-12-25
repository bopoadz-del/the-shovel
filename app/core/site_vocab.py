"""Site-language routing that must not wait on embeddings.

Keyword routing after the 415/420 vocabulary pass still missed WIR, hold
point, IFC drawings (Issued For Construction — drawings, not a BIM file),
SI vs VO, nominated sub, and "delivery has slipped". These helpers are the
deterministic layer: classify the phrasing, then the orchestrator / reasoner
route or refuse to auto-dispatch.
"""
from __future__ import annotations

import re


# ── Formal instruments that must not collapse onto analysis templates ──

_ISSUE_VERB = r"(?:issue|raise|generate|prepare|draft|submit|file|open)"

_ISSUE_NCR = re.compile(
    rf"\b{_ISSUE_VERB}\s+(?:an?\s+)?ncr\b|\bncr\s+(?:for|against)\b",
    re.IGNORECASE,
)

_ISSUE_STOP_WORK = re.compile(
    rf"\b{_ISSUE_VERB}\s+(?:a\s+|an\s+)?stop[-\s]?work"
    r"|\bstop[-\s]?work\s+order\b",
    re.IGNORECASE,
)

_ISSUE_PC_CERT = re.compile(
    rf"\b{_ISSUE_VERB}\s+(?:a\s+|an\s+|the\s+)?"
    r"(?:pc|practical\s+completion)\s+cert"
    r"|\b(?:pc|practical\s+completion)\s+cert(?:ificate)?\b",
    re.IGNORECASE,
)

# ── Drawings vs BIM ──

_IFC_DRAWINGS = re.compile(
    r"\b(?:ifc\s+drawings?|issued\s+for\s+construction(?:\s+drawings?)?)\b",
    re.IGNORECASE,
)

_IFC_MODEL = re.compile(
    r"\b(?:ifc\s+model|\.ifc\b|bim\s+model|revit|navisworks)\b",
    re.IGNORECASE,
)

# ── SI is not a VO ──

#: The number of a reference after its short name: "-012", "/45", "_044", " 12",
#: "012A", "-C-07" (a trade code between), " No. 14", " #14".
_REFERENCE_NUMBER = (
    r"(?:\s*(?:\b(?:no|nr|num|number|ref)\b\.?|#|:)\s*|[-/_]\s*|\s+)?"
    r"(?:[A-Z]{1,5}[-/_])*\d+(?:(?-i:[A-Z])|[-/_.]\d+)?(?![A-Za-z0-9])")
#: A figure with a unit after it is a quantity: "in SI 25 MPa units".
_QUANTITY_IN_UNITS = (
    r"(?![\s:]+\d[\d.,]*\s*(?-i:%|\u00b0|(?:[kMGmcdn\u00b5]?(?:Pa|N|m|g|J|W|V|Hz|s|l)|t|bar|h|min|minutes?|psi|ksi|ft|lb|ha"
    r"|metres?|meters?|tonnes?|units?|degrees?|hours?|seconds?|litres?|newtons?|kilo\w+|mega\w+|milli\w+|centi\w+)"
    r"[23\u00b2\u00b3]?(?:[/.\u00b7][A-Za-z\u00b2\u00b3\d]+)?(?![A-Za-z0-9])))")

_SITE_INSTRUCTION = re.compile(
    rf"\bsite\s+instructions?\b|(?<![A-Za-z0-9])sis?{_QUANTITY_IN_UNITS}{_REFERENCE_NUMBER}",
    re.IGNORECASE,
)

_VARIATION = re.compile(
    rf"\b(?:variations?(?:\s+orders?)?|change\s+orders?|vos?)\b|(?<![A-Za-z0-9])vo{_REFERENCE_NUMBER}",
    re.IGNORECASE,
)

# ── Hold point / WIR / nominated sub / slipped delivery (presence checks) ──

_HOLD_POINT = re.compile(r"\bhold[- ]points?\b", re.IGNORECASE)
_WIR = re.compile(
    r"\b(?:wir|work\s+inspection\s+request)\b",
    re.IGNORECASE,
)
_NOMINATED_SUB = re.compile(
    r"\bnominated\s+sub(?:contractor|contract)?\b",
    re.IGNORECASE,
)
_DELIVERY_SLIPPED = re.compile(
    r"\bdelivery\s+(?:has\s+)?slipped\b|\bhas\s+slipped\b",
    re.IGNORECASE,
)


def message_issues_ncr(text: str) -> bool:
    return bool(_ISSUE_NCR.search(text or ""))


def message_issues_stop_work(text: str) -> bool:
    return bool(_ISSUE_STOP_WORK.search(text or ""))


def message_issues_pc_cert(text: str) -> bool:
    return bool(_ISSUE_PC_CERT.search(text or ""))


def message_wants_ifc_drawings(text: str) -> bool:
    """Issued-For-Construction drawings — not an IFC/BIM model file."""
    raw = text or ""
    if not _IFC_DRAWINGS.search(raw):
        return False
    if _IFC_MODEL.search(raw):
        return False
    return True


def message_is_site_instruction_not_vo(text: str) -> bool:
    """A site instruction is not a variation order unless both are named."""
    raw = text or ""
    if not _SITE_INSTRUCTION.search(raw):
        return False
    return not _VARIATION.search(raw)


def message_wants_hold_point(text: str) -> bool:
    return bool(_HOLD_POINT.search(text or ""))


def message_wants_wir(text: str) -> bool:
    return bool(_WIR.search(text or ""))


def message_wants_nominated_sub(text: str) -> bool:
    return bool(_NOMINATED_SUB.search(text or ""))


def message_reports_slipped_delivery(text: str) -> bool:
    return bool(_DELIVERY_SLIPPED.search(text or ""))


# Live Phase 2: "draft a variation order" + priced ADD/OMIT must stay on
# variation_order_manager. The bare word "variation" used to score
# change_order_impact first, so ask1 never drafted.
_VO_DRAFT = re.compile(
    r"(?:draft|issue|create|generate|write|prepare|make)\s+"
    r"(?:a(?:n)?\s+)?(?:variation(?:\s+order)?|vo\b|vo-\w+|change\s+order)"
    r"|variation_order_manager\s*:\s*draft"
    # Live tip 0a95d03 ask2: "DRAFT VO-D-002 content … ADD:/OMIT:" still
    # called construction+sympy_reasoning. Match DRAFT VO-D-* / VO-D-* draft.
    r"|draft\s+vo-d-\w+"
    r"|vo-d-\w+\s+content"
    r"|\badd\s*:.*\bomit\s*:",
    re.IGNORECASE | re.DOTALL,
)


def message_wants_vo_draft(text: str) -> bool:
    """True for a VO / change-order *draft* intent, not impact or log Q&A."""
    return bool(_VO_DRAFT.search(text or ""))


# Post/send to Aconex/CDE — not a local draft. Bare "rfi" + "clash"
# used to steal rfi_generator onto cde_post_rfi (live tip 50c37f ask1).
_CLASH_CDE_RFI = re.compile(
    r"(?:"
    r"\b(?:post|send|upload|submit)\s+(?:an?\s+|the\s+|this\s+)?"
    r"(?:rfi|request\s+for\s+information|draft)\b"
    r"|"
    r"\b(?:aconex|(?:the\s+)?cde)\b.{0,40}\b(?:rfi|request\s+for\s+information)\b"
    r"|"
    r"\b(?:rfi|request\s+for\s+information)\b.{0,40}\b(?:aconex|(?:the\s+)?cde)\b"
    r")",
    re.IGNORECASE,
)



_INLINE_BOQ_LINES = re.compile(
    # A pasted bill line is code, description, quantity. The description
    # field is words: it must hold a letter. Without that, a plain series
    # of decimals the user typed ("1.5, 2.5, 4") read as a bill line and
    # hid every calculator from the turn.
    r"(?is)(?:\d+\.\d+\s*,\s*[^,\n]*?[^\W\d_][^,\n]*,\s*\d+)",
)


def message_has_inline_boq_lines(text: str) -> bool:
    """True when the operator pasted BOQ/CSV lines for boq_process (no file)."""
    t = text or ""
    low = t.lower()
    # Uploaded-file asks name a path/extension — not inline paste.
    if re.search(r"\.(xlsx|xls|csv|pdf)\b", low):
        return False
    return bool(_INLINE_BOQ_LINES.search(t))


def message_wants_clash_cde_rfi(text: str) -> bool:
    """True only for an explicit CDE/Aconex RFI post, not a local draft.

    Clash + the word RFI is not enough — live ask1 drafts an RFI from a
    synthetic clash and must stay on rfi_generator.
    """
    return bool(_CLASH_CDE_RFI.search(text or ""))
