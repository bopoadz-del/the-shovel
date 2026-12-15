"""Formulas from app.lib.construction_formulas_loads owned by the design hat.

Moved unchanged by scripts/move_formulas.py (F-DRIVER Phase A).
"""
from __future__ import annotations
from app.lib.formula_registry import Param, formula
from typing import Optional
from app.agents.hats.design.formulas import read_as_eurocode_by_a_design_reader
import math


_ACI = "aci"

_EC = "eurocode"

_EC_SPELLINGS = ("ec", "eurocode", "en")


def _reads_eurocode(code) -> bool:
    return (code or "").strip().lower() in _EC_SPELLINGS


def _norm_code(code: str) -> Optional[str]:
    if _reads_eurocode(code):
        return _EC
    if read_as_eurocode_by_a_design_reader(code):
        # Another design reader takes this text as the Eurocode: computing it
        # to the default (US) family would be computing it to another code.
        return None
    return _ACI


def _code_refusal(code) -> dict:
    return {"error": f"design code {str(code)!r} reads as the Eurocode, but not in a form this formula "
                     f"takes as the Eurocode ({', '.join(_EC_SPELLINGS)}). It is refused, not computed to "
                     "the US code. Give the Eurocode in one of those forms, or name the US code."}


def _site_values_refusal(code: str, standard: str, missing: list) -> dict:
    """Refuse a base-shear run whose site/system values the chosen code needs
    were not given, naming exactly those and nothing else — they belong to the
    site and the structural system, not to a default."""
    return {
        "status": "error",
        "code": code,
        "error": (
            f"{standard} base shear needs the site and structural-system "
            f"value(s) {', '.join(missing)}, which belong to the site and the "
            "chosen lateral system and are not assumed. Provide them, or give "
            "seismic_coefficient (Cs) directly."
        ),
        "missing": missing,
    }

@formula(
    owner='design',
    display_name='Wind pressure',
    description="Wind velocity pressure from a wind speed and the selected code's coefficients.",
    inputs={
        'wind_speed_m_s': Param('m/s', 0, 120, label='wind speed'),
        'code': Param('-', label='design code'),
        'kz': Param('ratio', 0, 3, label='velocity pressure exposure coefficient (Kz)'),
        'kzt': Param('ratio', 1, 4, label='topographic factor (Kzt)'),
        'kd': Param('ratio', 0, 1, label='directionality factor (Kd)'),
        'air_density_kg_m3': Param('kg/m3', 0.5, 2, label='air density'),
    },
    outputs={'velocity_pressure_pa': 'Pa', 'velocity_pressure_kn_m2': 'kN/m2'},
)
def wind_pressure(
    wind_speed_m_s: float,
    code: str = _ACI,
    kz: float = 1.0,
    kzt: float = 1.0,
    # Unity, not 0.85. A directionality factor the caller never supplied is an
    # invented site assumption: a live wind-load ask wanted the BASIC velocity
    # pressure at 40 m/s and got 833.7 Pa instead of 980.8, 15% low, with
    # "Kd = 0.85" printed in the working as though it had been given.
    kd: float = 1.0,
    air_density_kg_m3: float = 1.25,
) -> dict:
    """Wind velocity pressure (Pa).

    ASCE 7-16 §26.10 (SI): qz = 0.613 * Kz * Kzt * Kd * V^2  (V in m/s -> Pa).
    EN 1991-1-4 §4.5: basic velocity pressure qb = 0.5 * rho * vb^2 (rho=1.25).
    (These are different reference quantities — ASCE includes exposure/directional
    factors; EC gives the basic pressure before exposure. Noted, not conflated.)
    """
    cc = _norm_code(code)
    if cc is None:
        return _code_refusal(code)
    v = float(wind_speed_m_s)
    if cc == _EC:
        q = 0.5 * air_density_kg_m3 * v * v
        std = "EN 1991-1-4 §4.5 (basic velocity pressure)"
        expr = f"0.5*rho*vb^2 = 0.5*{air_density_kg_m3}*{v}^2"
    else:
        q = 0.613 * kz * kzt * kd * v * v
        std = "ASCE 7-16 §26.10 (SI, qz)"
        expr = f"0.613*Kz*Kzt*Kd*V^2 = 0.613*{kz}*{kzt}*{kd}*{v}^2"
    return {
        "code": cc,
        "velocity_pressure_pa": round(q, 1),
        "velocity_pressure_kn_m2": round(q / 1000.0, 4),
        "standard": std,
        "note": f"{expr} = {q:.1f} Pa = {q/1000.0:.3f} kN/m2.",
    }

@formula(
    owner='design',
    display_name='Seismic base shear',
    description='Equivalent lateral-force base shear from the seismic coefficient and the seismic weight.',
    inputs={
        'seismic_weight_kn': Param('kN', 0, 1e8, label='seismic weight'),
        'code': Param('-', label='design code'),
        'sds': Param('ratio', 0, 3, label='design spectral acceleration (SDS)'),
        'r': Param('ratio', 1, 8, label='response modification factor'),
        'ie': Param('ratio', 1, 1.5, label='importance factor'),
        'ag_g': Param('ratio', 0, 1, label='design ground acceleration (ag/g)'),
        'soil_factor_s': Param('ratio', 1, 2, label='soil factor'),
        'behaviour_factor_q': Param('ratio', 1, 8, label='behaviour factor'),
        'lambda_factor': Param('ratio', 0.5, 1, label='correction factor'),
        'seismic_coefficient': Param('fraction', 0, 5, label='seismic coefficient'),
    },
    outputs={'base_shear_kn': 'kN', 'seismic_response_coefficient_cs': '-'},
)
def seismic_base_shear(
    seismic_weight_kn: float,
    code: str = _ACI,
    sds: Optional[float] = None,
    r: Optional[float] = None,
    ie: float = 1.0,
    ag_g: Optional[float] = None,
    soil_factor_s: Optional[float] = None,
    behaviour_factor_q: Optional[float] = None,
    lambda_factor: float = 0.85,
    seismic_coefficient: Optional[float] = None,
) -> dict:
    """Equivalent lateral-force base shear V = Cs * W.

    A seismic coefficient the caller states is Cs. Otherwise
    ASCE 7-16 §12.8.1: Cs = SDS * Ie / R.
    EN 1998-1 §4.3.3.2: Cs = (ag/g * S * 2.5 / q) * lambda  (design spectral
    acceleration on the plateau, as a fraction of g).

    SDS, R, ag/g, the soil factor S and the behaviour factor q belong to the
    site and the structural system, so they are not assumed: when the chosen
    code needs one and it is not given, the call is refused naming it. Ie
    (ASCE) and lambda (EN) carry their code default, shown as an assumption the
    caller can change.
    """
    cc = _norm_code(code)
    if cc is None:
        return _code_refusal(code)
    w = float(seismic_weight_kn)
    if seismic_coefficient is not None:
        cs = float(seismic_coefficient)
        std = "supplied seismic coefficient"
        expr = f"Cs = {cs}"
    elif cc == _EC:
        missing = [n for n, v in (("ag_g", ag_g), ("soil_factor_s", soil_factor_s),
                                  ("behaviour_factor_q", behaviour_factor_q)) if v is None]
        if missing:
            return _site_values_refusal(cc, "EN 1998-1", missing)
        cs = (ag_g * soil_factor_s * 2.5 / behaviour_factor_q) * lambda_factor
        std = "EN 1998-1 §4.3.3.2 (plateau Sd, lambda)"
        expr = (f"Cs = (ag/g*S*2.5/q)*lambda = ({ag_g}*{soil_factor_s}*2.5/"
                f"{behaviour_factor_q})*{lambda_factor}")
    else:
        missing = [n for n, v in (("sds", sds), ("r", r)) if v is None]
        if missing:
            return _site_values_refusal(cc, "ASCE 7-16", missing)
        cs = sds * ie / r
        std = "ASCE 7-16 §12.8.1.1"
        expr = f"Cs = SDS*Ie/R = {sds}*{ie}/{r}"
    v = cs * w
    return {
        "code": cc,
        "base_shear_kn": round(v, 2),
        "seismic_response_coefficient_cs": round(cs, 4),
        "standard": std,
        "note": f"{expr} = {cs:.4f}. V = Cs*W = {cs:.4f}*{w} = {v:.1f} kN.",
    }

@formula(
    owner='design',
    display_name='Live load reduction',
    description='Reduced design live load on a member with a large tributary area.',
    inputs={
        'base_live_load_kn_m2': Param('kN/m2', 0, 100, label='unreduced live load'),
        'tributary_area_m2': Param('m2', 0, 100000, label='tributary area'),
        'code': Param('-', label='design code'),
        'kll': Param('ratio', 1, 4, label='live load element factor'),
        'psi0': Param('fraction', 0, 1, label='combination factor'),
        'min_factor': Param('fraction', 0, 1, label='minimum reduction factor'),
    },
    outputs={'reduced_live_load_kn_m2': 'kN/m2', 'reduction_factor': '-'},
)
def live_load_reduction(
    base_live_load_kn_m2: float,
    tributary_area_m2: float,
    code: str = _ACI,
    kll: float = 4.0,
    psi0: float = 0.7,
    min_factor: float = 0.5,
) -> dict:
    """Reduced design live load on a member with a large tributary area.

    ASCE 7-16 §4.7.2 (SI): L = L0 * (0.25 + 4.57/sqrt(KLL*AT)), not less than
    min_factor*L0 (0.5 one floor / 0.4 multi). Reduction only when KLL*AT >= 37.2 m2.
    EN 1991-1-1 §6.3.1.2: alphaA = (5/7)*psi0 + A0/A <= 1.0 (A0 = 10 m2).
    """
    cc = _norm_code(code)
    if cc is None:
        return _code_refusal(code)
    l0 = float(base_live_load_kn_m2)
    at = float(tributary_area_m2)
    if cc == _EC:
        alpha = (5.0 / 7.0) * psi0 + 10.0 / at
        alpha = min(alpha, 1.0)
        reduced = alpha * l0
        std = "EN 1991-1-1 §6.3.1.2"
        note = (f"alphaA = (5/7)*psi0 + A0/A = 0.714*{psi0} + 10/{at} = "
                f"{alpha:.3f} (<=1.0). L = {alpha:.3f}*{l0} = {reduced:.3f} kN/m2.")
        factor = round(alpha, 3)
    else:
        if kll * at < 37.2:
            reduced = l0
            factor = 1.0
            std = "ASCE 7-16 §4.7.2 (no reduction: KLL*AT < 37.2 m2)"
            note = (f"KLL*AT = {kll}*{at} = {kll*at:.1f} < 37.2 m2 -> no reduction; "
                    f"L = L0 = {l0} kN/m2.")
        else:
            raw = 0.25 + 4.57 / math.sqrt(kll * at)
            factor = max(raw, min_factor)
            reduced = factor * l0
            std = "ASCE 7-16 §4.7.2 (SI, Eq. 4.7-1)"
            note = (f"L = L0*(0.25 + 4.57/sqrt(KLL*AT)) = {l0}*(0.25 + 4.57/"
                    f"sqrt({kll}*{at})) = {l0}*{raw:.3f}; floor {min_factor}*L0 -> "
                    f"factor {factor:.3f}; L = {reduced:.3f} kN/m2.")
    return {
        "code": cc,
        "reduced_live_load_kn_m2": round(reduced, 3),
        "reduction_factor": round(factor, 3),
        "standard": std,
        "note": note,
    }

ADDITIONAL_CALCULATORS = {
    "wind_pressure": wind_pressure,
    "seismic_base_shear": seismic_base_shear,
    "live_load_reduction": live_load_reduction,
}
