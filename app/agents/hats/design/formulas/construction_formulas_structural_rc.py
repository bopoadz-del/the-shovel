"""Formulas from app.lib.construction_formulas_structural_rc owned by the design hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Constant, Constants, Param, formula, written_in_full
from app.agents.hats.design.formulas import EUROCODE as _EC, US as _ACI, HeldCodes, read_design_code
from app.agents.hats.design.formulas.support_condition import read_support, support_param
import math
import re

#: The codes this module is worked to.
_CODES = HeldCodes("ACI 318", (2,))


# ACI 318-19 Table 25.4.2.5. ψg holds for fy up to the stated limit.
_GRADE_FACTOR = ((420.0, 1.0), (550.0, 1.15), (float("inf"), 1.3))


#: Declared constants of rebar_lap_length: the platform's lap with no code named,
#: and the two ends of the ACI confinement term shown when none is given.
_LAP_K = Constants(
    rule_of_thumb_diameters=Constant(50.0, "count", "tension lap in bar diameters with no design code named",
                                     source="owner's site rule of thumb, 26 Dec 2026"),
    confinement_low=Constant(1.5, "ratio", "ACI confinement term (cb + Ktr) / db with the bar's cover to its "
                             "centre, or half its spacing, at 1.5 bar diameters and no ties counted",
                             source="ACI 318-19 §25.4.2.4"),
    confinement_high=Constant(2.5, "ratio", "ACI confinement term (cb + Ktr) / db at the most the code lets it "
                              "count: cover to the centre and half the spacing of 2.5 bar diameters or more, or "
                              "ties making up the rest", source="ACI 318-19 §25.4.2.4"),
)


#: The value of rebar_lap_length's code input that names no design code.
_RULE_OF_THUMB = "rule_of_thumb"
_LAP_CODE = Param("-", label="design code", choices=(
    (_RULE_OF_THUMB, "no design code: the platform's site rule of thumb in bar diameters, not a code check"),
    *_CODES.choices))


def _grade_factor(fy_mpa: float) -> float:
    fy = float(fy_mpa)
    for limit, factor in _GRADE_FACTOR:
        if fy <= limit:
            return factor
    return _GRADE_FACTOR[-1][1]

@formula(
    owner='design',
    display_name='Concrete beam bending capacity',
    description='Design flexural capacity of a singly reinforced rectangular concrete beam.',
    inputs={
        'steel_area_mm2': Param('mm2', 0, 1e7, label='steel area'),
        'fy_mpa': Param('MPa', 100, 1500, label='reinforcement yield strength', grade='rebar'),
        'width_mm': Param('mm', 50, 10000, label='section width'),
        'eff_depth_mm': Param('mm', 20, 10000, label='effective depth'),
        'fc_mpa': Param('MPa', 5, 150, label='concrete compressive strength', grade='concrete'),
        'code': _CODES.param,
    },
    outputs={'moment_capacity_kn_m': 'kN.m'},
)
def rc_beam_moment_capacity(
    steel_area_mm2: float,
    fy_mpa: float,
    width_mm: float,
    eff_depth_mm: float,
    fc_mpa: float,
    code: str = _ACI,
) -> dict:
    """Design flexural capacity of a singly-reinforced rectangular RC beam.

    ACI 318-19: a = As*fy/(0.85*fc*b); phi.Mn = 0.9*As*fy*(d - a/2).
    EN 1992-1-1: fcd=fc/1.5, fyd=fy/1.15; x = As*fyd/(0.8*b*fcd); z = d - 0.4x;
    MRd = As*fyd*z.
    """
    cc, refused = read_design_code(code, _CODES)
    if refused:
        return refused
    As, b, d = float(steel_area_mm2), float(width_mm), float(eff_depth_mm)
    if cc == _EC:
        fcd, fyd = fc_mpa / 1.5, fy_mpa / 1.15
        x = As * fyd / (0.8 * b * fcd)
        z = d - 0.4 * x
        m_nmm = As * fyd * z
        std = "EN 1992-1-1 §6.1 (gc=1.5, gs=1.15)"
        note = (f"fcd={fcd:.1f}, fyd={fyd:.1f}; x=As*fyd/(0.8*b*fcd)={x:.1f} mm; "
                f"z=d-0.4x={z:.1f} mm; MRd=As*fyd*z={m_nmm/1e6:.2f} kN.m")
        cap = m_nmm / 1e6
    else:
        a = As * fy_mpa / (0.85 * fc_mpa * b)
        m_nmm = 0.9 * As * fy_mpa * (d - a / 2.0)
        std = "ACI 318-19 §22.2 (phi=0.9)"
        note = (f"a=As*fy/(0.85*fc*b)={a:.1f} mm; "
                f"phi.Mn=0.9*As*fy*(d-a/2)={m_nmm/1e6:.2f} kN.m")
        cap = m_nmm / 1e6
    return {
        "code": cc,
        "moment_capacity_kn_m": round(cap, 2),
        "standard": std,
        "note": note,
    }

@formula(
    owner='design',
    display_name='Concrete section shear capacity',
    description='Shear capacity of a concrete section without shear reinforcement.',
    inputs={
        'width_mm': Param('mm', 50, 10000, label='section width'),
        'eff_depth_mm': Param('mm', 20, 10000, label='effective depth'),
        'fc_mpa': Param('MPa', 5, 150, label='concrete compressive strength', grade='concrete'),
        'code': _CODES.param,
        'rho_l': Param('fraction', 0, 0.1, label='longitudinal reinforcement ratio'),
    },
    outputs={'shear_capacity_kn': 'kN'},
)
def rc_beam_shear_capacity(
    width_mm: float,
    eff_depth_mm: float,
    fc_mpa: float,
    code: str = _ACI,
    rho_l: float = 0.01,
) -> dict:
    """Concrete shear capacity (no shear reinforcement).

    ACI 318-19 Table 22.5.5.1, Av < Av,min: Vc = 0.66*λs*(ρw)^(1/3)*√fc'*bw*d,
    λs = √(2/(1+0.004*d)) ≤ 1 (d in mm), √fc' ≤ 8.3 MPa, and Vc not above
    0.42*√fc'*bw*d. φ = 0.75. The 0.17√fc' equation is the row for members
    that already have Av ≥ Av,min, which this calculator does not.
    EN 1992-1-1 §6.2.2: VRd,c = CRd,c*k*(100*rho_l*fck)^(1/3)*bw*d,
    CRd,c=0.12, k=1+sqrt(200/d)<=2.0, rho_l<=0.02.
    """
    cc, refused = read_design_code(code, _CODES)
    if refused:
        return refused
    bw, d = float(width_mm), float(eff_depth_mm)
    if cc == _EC:
        k = min(1.0 + math.sqrt(200.0 / d), 2.0)
        rho = min(rho_l, 0.02)
        vrd_n = 0.12 * k * (100.0 * rho * fc_mpa) ** (1.0 / 3.0) * bw * d
        expr = "0.12*k*(100*rho*fck)^(1/3)*bw*d"
        vmin = 0.035 * (k ** 1.5) * (fc_mpa ** 0.5)  # EN 1992-1-1 Eq. 6.3N
        if vmin * bw * d > vrd_n:
            vrd_n = vmin * bw * d
            expr = "0.035*k^1.5*sqrt(fck)*bw*d (the minimum, Eq. 6.3N, governs)"
        std = "EN 1992-1-1 §6.2.2 (CRd,c=0.12)"
        k_free = 1.0 + math.sqrt(200.0 / d)
        held = f", k held at 2.0 (1+sqrt(200/d)={k_free:.3f})" if k_free > k else ""
        note = f"k=1+sqrt(200/d)={k:.3f}" if not held else "k=2.000"
        if "rho" in expr and rho < rho_l:
            held += f", rho held at 0.02 ({written_in_full(rho_l)} given)"
        note += f"; VRd,c={expr} = {vrd_n/1000.0:.2f} kN{held}"
        cap = vrd_n / 1000.0
    else:
        sqrt_fc = min(math.sqrt(fc_mpa), 8.3)
        lam_s = min(1.0, math.sqrt(2.0 / (1.0 + 0.004 * d)))
        rho = max(float(rho_l), 0.0)
        vc = 0.66 * lam_s * (rho ** (1.0 / 3.0)) * sqrt_fc
        expr = f"0.75*0.66*lambda_s*(rho)^(1/3)*sqrt(fc)*bw*d (lambda_s={lam_s:.3f})"
        if vc > 0.42 * sqrt_fc:
            vc = 0.42 * sqrt_fc
            expr = "0.75*0.42*sqrt(fc)*bw*d (the upper limit on Vc governs)"
        if math.sqrt(fc_mpa) > 8.3:
            expr += ", sqrt(fc) held at 8.3 MPa"
        vc_n = 0.75 * vc * bw * d
        std = "ACI 318-19 Table 22.5.5.1 (Av < Av,min, phi=0.75)"
        note = f"phi.Vc={expr} = {vc_n/1000.0:.2f} kN"
        cap = vc_n / 1000.0
    return {
        "code": cc,
        "shear_capacity_kn": round(cap, 2),
        "standard": std,
        "note": note,
    }

# Span/depth (L/ratio) minimum-thickness ratios by support condition.
_ACI_RATIOS = {"simply_supported": 20.0, "one_end_continuous": 24.0,
               "both_ends_continuous": 28.0, "cantilever": 10.0}

_EC_RATIOS = {"simply_supported": 20.0, "one_end_continuous": 26.0,
              "both_ends_continuous": 30.0, "cantilever": 8.0}

@formula(
    owner='design',
    display_name='Minimum slab thickness',
    description='Minimum one-way slab thickness for deflection control, from span and support condition.',
    inputs={
        'span_mm': Param('mm', 100, 200000, label='span'),
        'support_condition': support_param(tuple(_ACI_RATIOS)),
        'code': _CODES.param,
        'fy_mpa': Param('MPa', 100, 1500, label='reinforcement yield strength', grade='rebar'),
        'cover_mm': Param('mm', 0, 200, label='nominal cover'),
        'bar_diameter_mm': Param('mm', 0, 60, label='bar diameter'),
    },
    outputs={'min_thickness_mm': 'mm', 'support_condition': '-'},
)
def slab_thickness_min(
    span_mm: float,
    support_condition: str = None,
    code: str = _ACI,
    fy_mpa: float = 420.0,
    cover_mm: float = 25.0,
    bar_diameter_mm: float = 0.0,
) -> dict:
    """Minimum one-way slab thickness for deflection control (span/ratio).

    ACI 318-19 Table 7.3.1.1 (fy=420): SS L/20, one-end L/24, both-ends L/28,
    cantilever L/10; x(0.4 + fy/700) for other fy. Those ratios are overall
    thickness.
    EN 1992-1-1 §7.4.2 basic span/depth (effective depth): SS 20, end 26,
    interior 30, cantilever 8. Thickness is that depth plus nominal cover
    plus half the bar diameter. Cover defaults to §4.4.1 XC1 class S4:
    cmin,dur 15 mm + Δcdev 10 mm.
    """
    cc, refused = read_design_code(code, _CODES)
    if refused:
        return refused
    L = float(span_mm)
    sc, refused = read_support(support_condition, tuple(_ACI_RATIOS), "support_condition")
    if refused:
        return refused
    if cc == _EC:
        ratio = _EC_RATIOS[sc]
        depth = L / ratio
        t = depth + float(cover_mm) + float(bar_diameter_mm) / 2.0
        std = "EN 1992-1-1 §7.4.2 (basic span/depth) + §4.4.1 cover"
        note = (f"d=L/{ratio:.0f}={depth:.1f} mm; h=d+cover+φ/2 "
                f"= {depth:.1f}+{float(cover_mm):.1f}+{float(bar_diameter_mm)/2:.1f} "
                f"= {t:.1f} mm")
    else:
        ratio = _ACI_RATIOS[sc]
        fy_mod = 0.4 + fy_mpa / 700.0
        t = (L / ratio) * fy_mod
        std = "ACI 318-19 Table 7.3.1.1"
        note = (f"L/{ratio:.0f} = {L/ratio:.1f} mm; x(0.4+fy/700)={fy_mod:.3f} "
                f"-> {t:.1f} mm")
    return {
        "code": cc,
        "min_thickness_mm": round(t, 1),
        "support_condition": sc,
        "standard": std,
        "note": note,
        "not_read": ["fy_mpa"] if cc == _EC else ["cover_mm", "bar_diameter_mm"],
    }

# Plain-engineer ACI slab asks ("minimum thickness of a one-way solid slab
# spanning 4.8 m") do not contain the registry name slab_thickness_min, and
# "thickness of a … slab" is not the intent-map phrase "slab thickness".
_ONE_WAY_SLAB_RE = re.compile(
    r"\bone[\s-]?way\b(?:\s+\w+){0,6}\s+slab\b",
    re.IGNORECASE,
)

# "spanning 4.8 m" is the original shape. The same span is also written
# "spans 6.0 m", "span length of 4.8 m", "span: 7.2 m", and "8.4 m span".
_SPAN_UNIT = r"mm|m"

_SPAN_NUM = r"\d+(?:\.\d+)?"

_SPAN_RE = re.compile(
    rf"\bspann(?:ing|ed)\s+(?P<num>{_SPAN_NUM})\s*(?P<unit>{_SPAN_UNIT})\b"
    rf"|\bspans\s+(?P<num_spans>{_SPAN_NUM})\s*(?P<unit_spans>{_SPAN_UNIT})\b"
    rf"|\bspan(?:\s+length)?(?:\s+of)?\s*[:=]?\s*"
    rf"(?P<num_span>{_SPAN_NUM})\s*(?P<unit_span>{_SPAN_UNIT})\b"
    rf"|(?P<num_pre>{_SPAN_NUM})\s*(?P<unit_pre>{_SPAN_UNIT})\s+"
    rf"(?:clear\s+)?span\b",
    re.IGNORECASE,
)

_SPAN_GROUP_PAIRS = (
    ("num", "unit"),
    ("num_spans", "unit_spans"),
    ("num_span", "unit_span"),
    ("num_pre", "unit_pre"),
)

_FY_RE = re.compile(
    r"\bfy\s*=?\s*(?P<fy>\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

_BOTH_ENDS_RE = re.compile(r"both[\s-]+ends?[\s-]+continuous", re.IGNORECASE)

# "one end continuous" and "continuous at one end" are the same support.
_ONE_END_RE = re.compile(
    r"one[\s-]+end[\s-]+continuous"
    r"|continuous(?:\s+at)?[\s-]+one[\s-]+end\b",
    re.IGNORECASE,
)

_EC_ASK_RE = re.compile(r"\beurocode\b|\bEN\s*1992\b", re.IGNORECASE)

_ACI_ASK_RE = re.compile(r"\bACI\b", re.IGNORECASE)

# thickness, "minimum depth" / "minimum-depth", and h_min / "h min".
_THICKNESS_RE = re.compile(
    r"\bthickness\b"
    r"|\bh[_\s]?min\b"
    r"|\bminimum[\s-]+(?:thickness|depth)\b",
    re.IGNORECASE,
)

# A cover or bill-of-quantities ask can share those words and a span.
_NOT_SLAB_THICKNESS_RE = re.compile(
    r"\b(?:boq|bill\s+of\s+quantit(?:y|ies))\b"
    r"|\bcover\b",
    re.IGNORECASE,
)

def _span_mm_from_ask(text: str) -> float | None:
    match = _SPAN_RE.search(text or "")
    if match is None:
        return None
    raw = None
    unit = None
    for num_key, unit_key in _SPAN_GROUP_PAIRS:
        if match.group(num_key):
            raw = match.group(num_key)
            unit = (match.group(unit_key) or "m").lower()
            break
    if raw is None:
        return None
    value = float(raw)
    if unit == "m":
        return value * 1000.0
    return value

def _support_from_ask(text: str) -> str:
    raw = text or ""
    if _BOTH_ENDS_RE.search(raw):
        return "both_ends_continuous"
    # One end wins over the simply-supported fallback, including
    # "continuous at one end, the other end simply supported" (L/24).
    if _ONE_END_RE.search(raw):
        return "one_end_continuous"
    if re.search(r"\bcantilever\b", raw, re.IGNORECASE):
        return "cantilever"
    return "simply_supported"

def looks_like_slab_thickness_min_ask(text: str) -> bool:
    """True when a registered slab_thickness_min call can answer the ask.

    Requires a one-way slab, a thickness word (thickness, minimum depth,
    or h_min), and a span the user supplied. Cover and bill-of-quantities
    asks stay on retrieval, as does a lookup that names neither a span
    nor a one-way slab.
    """
    raw = text or ""
    if not raw.strip():
        return False
    if _NOT_SLAB_THICKNESS_RE.search(raw):
        return False
    if not _ONE_WAY_SLAB_RE.search(raw):
        return False
    if not _THICKNESS_RE.search(raw):
        return False
    return _span_mm_from_ask(raw) is not None

def slab_thickness_params_from_ask(text: str) -> dict:
    """Span, support, fy, and code taken from the ask. Never invents a span."""
    out: dict = {}
    span = _span_mm_from_ask(text)
    if span is None:
        return out
    out["span_mm"] = span
    out["support_condition"] = _support_from_ask(text)
    fy = _FY_RE.search(text or "")
    if fy is not None:
        out["fy_mpa"] = float(fy.group("fy"))
    euro = bool(_EC_ASK_RE.search(text or ""))
    aci = bool(_ACI_ASK_RE.search(text or ""))
    if euro and not aci:
        out["code"] = "eurocode"
    elif aci:
        out["code"] = "aci"
    return out

def _format_mm(value: float) -> str:
    number = float(value)
    if number == int(number):
        return str(int(number))
    return f"{number:.1f}"

def format_slab_thickness_answer(result: dict) -> str:
    """User-facing line. Provenance is the calculator's own standard field."""
    if not isinstance(result, dict):
        return ""
    mm = result.get("min_thickness_mm")
    standard = str(result.get("standard") or "").strip()
    if mm is None or not standard:
        return ""
    note = str(result.get("note") or "").strip()
    line = (
        f"Minimum thickness is {_format_mm(float(mm))} mm. "
        f"Calculator: slab_thickness_min. "
        f"Standard: {standard}."
    )
    if note:
        line = f"{line} {note}"
    return line

def answer_states_slab_thickness_result(ask: str, answer: str) -> bool:
    """True when ``answer`` already states this ask's calculator result."""
    if not looks_like_slab_thickness_min_ask(ask):
        return False
    params = slab_thickness_params_from_ask(ask)
    if "span_mm" not in params:
        return False
    result = slab_thickness_min(
        span_mm=params["span_mm"],
        support_condition=params.get("support_condition", "simply_supported"),
        code=params.get("code", _ACI),
        fy_mpa=float(params.get("fy_mpa", 420.0)),
    )
    standard = str(result.get("standard") or "")
    mm = result.get("min_thickness_mm")
    if mm is None or not standard or standard not in (answer or ""):
        return False
    shown = _format_mm(float(mm))
    return bool(re.search(
        rf"\b{re.escape(shown)}\s*mm\b",
        answer or "",
        re.IGNORECASE,
    ))

@formula(
    owner='design',
    display_name='Reinforcement lap length',
    description=('Tension lap-splice length of a deformed reinforcing bar. With no design code named it is the '
                 "platform's site rule of thumb in bar diameters, said as such; with a code named it is worked to "
                 'that code, with the factors for a top bar, an epoxy-coated bar and lightweight concrete (ACI) or '
                 'for poor bond (Eurocode), each 1 when not given. Every answer is also given in bar diameters.'),
    inputs={
        'bar_diameter_mm': Param('mm', 4, 60, label='bar diameter'),
        'fy_mpa': Param('MPa', 100, 1500, label='reinforcement yield strength', grade='rebar'),
        'fc_mpa': Param('MPa', 5, 150, label='concrete compressive strength', grade='concrete'),
        'code': _LAP_CODE,
        'confinement_ratio': Param('ratio', 1, 2.5, label='confinement term'),
        'casting_position_factor': Param('ratio', 1, 1.3, label='top-bar factor (ACI)'),
        'coating_factor': Param('ratio', 1, 1.5, label='bar coating factor (ACI)'),
        'lightweight_factor': Param('ratio', 0.75, 1, label='lightweight-concrete factor (ACI)'),
        'bond_condition_factor': Param('ratio', 0.7, 1, label='bond condition factor (Eurocode)'),
    },
    outputs={'lap_length_mm': 'mm', 'lap_in_bar_diameters': 'count'},
)
def rebar_lap_length(
    bar_diameter_mm: float,
    fy_mpa: float = None,
    fc_mpa: float = None,
    code: str = _RULE_OF_THUMB,
    confinement_ratio: float = None,
    casting_position_factor: float = None,
    coating_factor: float = None,
    lightweight_factor: float = None,
    bond_condition_factor: float = None,
) -> dict:
    """Tension lap-splice length for a deformed bar.

    ACI 318-19 §25.4.2: ld = (fy*ψt*ψe*ψs*ψg/(1.1*λ*sqrt(fc)*((cb+Ktr)/db)))*db;
    ψs = 0.8 for No. 19 and smaller, else 1.0. Table 25.4.2.5: ψg = 1.0 for
    fy ≤ 420 MPa, 1.15 above that up to 550 MPa, and 1.3 above 550 MPa.
    Same table: ψt (``casting_position_factor``) = 1.3 with more than 300 mm of
    fresh concrete below the bar; ψe (``coating_factor``) = 1.2 or 1.5 for an
    epoxy-coated bar, ψt*ψe not above 1.7; λ (``lightweight_factor``) = 0.75 in
    lightweight concrete. Each is 1 when not given, and reported as assumed.
    Class B lap = 1.3*ld. ``confinement_ratio`` = (cb+Ktr)/db, capped 2.5.
    EN 1992-1-1 §8.4/8.7: lb,rqd = (db/4)*(fyd/fbd), fbd=2.25*η1*η2*fctd,
    η1 = ``bond_condition_factor`` (1 good bond, 0.7 otherwise), η2 = 1 for db ≤ 32 mm and
    (132-db)/100 above that, fctd=0.7*0.3*fck^(2/3)/1.5;
    lap l0 = 1.5*lb,rqd (>50% lapped).

    With no code named the lap is the platform's rule of thumb in bar
    diameters (``_LAP_K``), said as a rule of thumb and not a code check.
    With a code named fy and fc are asked for when missing; to ACI with no
    confinement term the lap is given at both ends of it, each labelled.
    """
    db = float(bar_diameter_mm)
    if code is None or "_".join(str(code).lower().split()) in ("", _RULE_OF_THUMB):
        n = _LAP_K.rule_of_thumb_diameters
        unread = sorted(k for k, v in (("fy_mpa", fy_mpa), ("fc_mpa", fc_mpa), ("confinement_ratio", confinement_ratio),
                                       ("casting_position_factor", casting_position_factor),
                                       ("coating_factor", coating_factor), ("lightweight_factor", lightweight_factor),
                                       ("bond_condition_factor", bond_condition_factor)) if v is not None)
        note = "A site rule of thumb, not a code check. Name a design code for the code figure."
        if unread:
            note += f" Given but not applied without a code: {', '.join(unread)}."
        return {
            "lap_length_mm": round(n * db, 1),
            "lap_in_bar_diameters": n,
            "basis": "platform rule of thumb",
            "source": _LAP_K.declared()["rule_of_thumb_diameters"].source,
            "note": note,
        }
    cc, refused = read_design_code(code, _CODES)
    if refused:
        return refused
    missing = [k for k, v in (("fy_mpa", fy_mpa), ("fc_mpa", fc_mpa)) if v is None]
    if missing:
        return {"status": "error",
                "error": (f"A lap worked to {'EN 1992-1-1' if cc == _EC else 'ACI 318-19'} needs "
                          f"{' and '.join(missing)}: the strengths are the project's materials and are not assumed."),
                "needs_input": missing}
    fy_mpa, fc_mpa = float(fy_mpa), float(fc_mpa)
    aci_only = {"casting_position_factor": casting_position_factor, "coating_factor": coating_factor,
                "lightweight_factor": lightweight_factor}
    ec_only = {"bond_condition_factor": bond_condition_factor}
    own_factors, foreign = (ec_only, aci_only) if cc == _EC else (aci_only, ec_only)
    given = [k for k, v in foreign.items() if v is not None and float(v) != 1.0]
    if given:
        return {"error": f"{', '.join(given)} is not a factor of the code this lap is worked to; "
                         f"that code takes {', '.join(own_factors)}."}
    factor = {k: 1.0 if v is None else float(v) for k, v in own_factors.items()}
    if cc == _EC:
        fyd = fy_mpa / 1.15
        fctm = 0.3 * fc_mpa ** (2.0 / 3.0)
        fctd = 0.7 * fctm / 1.5
        eta2 = 1.0 if db <= 32.0 else (132.0 - db) / 100.0
        eta1 = factor["bond_condition_factor"]
        fbd = 2.25 * eta1 * eta2 * fctd
        lb_rqd = (db / 4.0) * (fyd / fbd)
        lap = 1.5 * lb_rqd
        std = "EN 1992-1-1 §8.4/8.7"
        note = (f"fbd=2.25*eta1*eta2*fctd={fbd:.3f} MPa (eta1={eta1}, eta2={eta2:.3f}); "
                f"lb,rqd=(db/4)*(fyd/fbd)={lb_rqd:.1f} mm; l0=1.5*lb,rqd={lap:.1f} mm")
        if confinement_ratio is not None:
            note += "; confinement_ratio is an ACI term and is not read to EN 1992-1-1"
    else:
        psi_s = 0.8 if db <= 19.0 else 1.0
        psi_g = _grade_factor(fy_mpa)
        psi_free = factor["casting_position_factor"] * factor["coating_factor"]
        psi_te = min(psi_free, 1.7)
        held = f" held at 1.7, not {written_in_full(round(psi_free, 4))}" if psi_free > 1.7 else ""
        lam = factor["lightweight_factor"]
        std = "ACI 318-19 §25.4.2 (Class B lap)"
        assumed = {k: factor[k] for k, v in own_factors.items() if v is None}

        def aci_lap(conf):
            ld = (fy_mpa * psi_te * psi_s * psi_g / (1.1 * lam * math.sqrt(fc_mpa) * conf)) * db
            return ld, 1.3 * ld

        factors = f"ψt*ψe={written_in_full(psi_te)}{held}, λ={written_in_full(lam)}, ψs={psi_s}, ψg={psi_g}"
        if confinement_ratio is None:
            ends = []
            for name in ("confinement_low", "confinement_high"):
                conf = getattr(_LAP_K, name)
                ld, lap = aci_lap(conf)
                ends.append({"confinement_ratio": conf, "lap_length_mm": round(lap, 1),
                             "lap_in_bar_diameters": round(lap / db, 1),
                             "when": _LAP_K.declared()[name].meaning})
            return {
                "code": cc,
                "lap_length_mm": None,
                "lap_in_bar_diameters": None,
                "laps_by_confinement": ends,
                "standard": std,
                "note": (f"The confinement term (cb + Ktr) / db was not given, so none is assumed: at "
                         f"{written_in_full(ends[0]['confinement_ratio'])} the lap is {ends[0]['lap_length_mm']} mm "
                         f"({ends[0]['lap_in_bar_diameters']} bar diameters) and at "
                         f"{written_in_full(ends[1]['confinement_ratio'])} it is {ends[1]['lap_length_mm']} mm "
                         f"({ends[1]['lap_in_bar_diameters']} bar diameters) ({factors}). Give confinement_ratio "
                         "from the cover, the bar spacing and the ties (ACI 318-19 §25.4.2.4) for one figure."),
                "assumed_inputs": assumed,
            }
        conf = min(float(confinement_ratio), _LAP_K.confinement_high)
        ld, lap = aci_lap(conf)
        note = (f"ld=(fy*ψt*ψe*ψs*ψg/(1.1*λ*sqrt(fc)*{written_in_full(conf)}))*db={ld:.1f} mm "
                f"({factors}); lap=1.3*ld={lap:.1f} mm; confinement term {written_in_full(conf)} as given")
        return {
            "code": cc,
            "lap_length_mm": round(lap, 1),
            "lap_in_bar_diameters": round(lap / db, 1),
            "confinement_ratio": conf,
            "standard": std,
            "note": note,
            "assumed_inputs": assumed,
        }
    return {
        "code": cc,
        "lap_length_mm": round(lap, 1),
        "lap_in_bar_diameters": round(lap / db, 1),
        "standard": std,
        "note": note,
        "assumed_inputs": {k: factor[k] for k, v in own_factors.items() if v is None},
    }

ADDITIONAL_CALCULATORS = {
    "rc_beam_moment_capacity": rc_beam_moment_capacity,
    "rc_beam_shear_capacity": rc_beam_shear_capacity,
    "slab_thickness_min": slab_thickness_min,
    "rebar_lap_length": rebar_lap_length,
}
