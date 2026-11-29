"""Every design kernel reads its ``code`` input through one reader.

A written code is read from its own name: the Eurocode family or the US family
(ACI / ASCE / AISC / TMS, the IBC that adopts them, US / USA / American). A name of neither family is refused in words that
quote it; it is never computed to the other family's formula. Each test builds
its own inputs and runs them through the public ``run_calculation`` path.
"""
from __future__ import annotations

import importlib

import pytest

from app.lib.construction_formulas import run_calculation

_MODULES = [
    "app.agents.hats.design.formulas.construction_formulas_columns",
    "app.agents.hats.design.formulas.construction_formulas_loads",
    "app.agents.hats.design.formulas.construction_formulas_masonry",
    "app.agents.hats.design.formulas.construction_formulas_structural_rc",
    "app.agents.hats.design.formulas.construction_formulas_structural_steel",
]

# One kernel per row, with inputs it computes on in either family.
_KERNELS = {
    "column_axial_capacity": {"gross_area_mm2": 160000, "steel_area_mm2": 3200,
                              "fc_mpa": 30, "fy_mpa": 420},
    "wind_pressure": {"wind_speed_m_s": 38},
    "seismic_base_shear": {"seismic_weight_kn": 12000},
    "live_load_reduction": {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 90},
    "masonry_wall_capacity": {"masonry_strength_mpa": 12, "net_area_mm2": 190000,
                              "height_mm": 3200, "thickness_mm": 190},
    "rc_beam_moment_capacity": {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300,
                                "eff_depth_mm": 540, "fc_mpa": 32},
    "rc_beam_shear_capacity": {"width_mm": 350, "eff_depth_mm": 610, "fc_mpa": 28},
    "slab_thickness_min": {"span_mm": 4600},
    "rebar_lap_length": {"bar_diameter_mm": 20, "fy_mpa": 420, "fc_mpa": 35},
    "steel_tension_capacity": {"gross_area_mm2": 4200, "net_area_mm2": 3600},
    "bolt_shear_capacity": {"bolt_area_mm2": 245},
    "weld_capacity": {"leg_size_mm": 8, "length_mm": 250, "electrode_strength_mpa": 480},
}

_EUROCODE_TEXTS = ["EC2", "EN 1991-1-4", "Eurocode 3", "BS EN 1993-1-8", "en1996"]
_US_TEXTS = ["ACI 318-19", "ASCE 7-16", "AISC 360", "TMS 402", "asce"]
_UNKNOWN_TEXTS = ["BS 8110", "IS 875", "ENV 1992", "Acier", "CSA A23.3"]


def _run(kernel: str, code=None) -> dict:
    params = dict(_KERNELS[kernel])
    if code is not None:
        params["code"] = code
    return run_calculation(kernel, params)


def _figures(env: dict) -> dict:
    """The numeric outputs of a result, without the code it names."""
    return {k: v for k, v in (env.get("result") or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)}


def test_every_design_module_uses_the_one_reader():
    readers = {importlib.import_module(m)._norm_code for m in _MODULES}
    refusals = {importlib.import_module(m)._code_refusal for m in _MODULES}
    assert len(readers) == 1 and len(refusals) == 1


@pytest.mark.parametrize("kernel", sorted(_KERNELS))
@pytest.mark.parametrize("text", _EUROCODE_TEXTS)
def test_a_eurocode_name_computes_to_the_eurocode(kernel, text):
    env = _run(kernel, text)
    base = _run(kernel, "eurocode")
    assert env["status"] == "success", env
    assert env["result"]["code"] == "eurocode"
    assert _figures(env) == _figures(base) and _figures(env)


@pytest.mark.parametrize("kernel", sorted(_KERNELS))
@pytest.mark.parametrize("text", _US_TEXTS)
def test_a_us_name_computes_to_the_us_family(kernel, text):
    env = _run(kernel, text)
    base = _run(kernel, "aci")
    assert env["status"] == "success", env
    assert env["result"]["code"] == "aci"
    assert _figures(env) == _figures(base) and _figures(env)


@pytest.mark.parametrize("kernel", sorted(_KERNELS))
@pytest.mark.parametrize("text", _UNKNOWN_TEXTS)
def test_an_unknown_code_is_refused_in_words_quoting_it(kernel, text):
    env = _run(kernel, text)
    assert env["status"] == "error", env
    assert f"'{text}'" in env["error"]
    assert "not computed to another code" in env["error"]
    assert not env.get("raised")
    assert not _figures(env)


@pytest.mark.parametrize("kernel", ["wind_pressure", "rc_beam_shear_capacity", "weld_capacity"])
def test_code_left_out_takes_the_declared_default(kernel):
    env = _run(kernel)
    assert env["status"] == "success", env
    assert env["result"]["code"] == "aci"
    assert _figures(env) == _figures(_run(kernel, "aci"))


@pytest.mark.parametrize("kernel, euro, us", [
    ("wind_pressure", "EN 1992", "ACI 318"),
    ("slab_thickness_min", "EC2", "ASCE"),
    ("steel_tension_capacity", "Eurocode 3", "AISC 360"),
])
def test_the_two_families_give_different_figures(kernel, euro, us):
    """The family read decides the formula, so the property tests above are
    not passing on a kernel that ignores its code."""
    assert _figures(_run(kernel, euro)) != _figures(_run(kernel, us))


@pytest.mark.parametrize("text, family", [
    (None, "aci"), ("", "aci"), ("   ", "aci"),
    ("EC", "eurocode"), ("ec 7", "eurocode"), ("Eurocode", "eurocode"),
    ("EN", "eurocode"), ("EN 1998-1", "eurocode"),
    ("ACI", "aci"), ("aisc360", "aci"), ("TMS", "aci"),
    ("ECCS", None), ("Eurocodes", None), ("ENV", None), ("EN 2000", None), ("EN 206", None), ("EC 10", None), ("Eurocode 12", None), ("EC2:2004", "eurocode"),
    ("ACIER", None), ("tmsx", None), ("SP 63", None),
    # A hyphen or dot may part the name from its number, as a space may.
    ("EC-3", "eurocode"), ("Eurocode-3", "eurocode"), ("EN-1993", "eurocode"),
    ("EC.3", "eurocode"), ("BS-EN-1993", "eurocode"), ("en.1992-1-1", "eurocode"),
    ("EN 19920", None), ("EN 1993x", None), ("EN-19930", None), ("EC-X", None), ("EC-", None),
    # The IBC adopts the US family; US / USA / American name it.
    ("IBC 2021", "aci"), ("ibc", "aci"), ("USA", "aci"), ("American", "aci"),
    ("USB", None), ("Ibcx", None), ("imperial", None), ("americana", None),
])
def test_the_reader_reads_each_written_name(text, family):
    reader = importlib.import_module(_MODULES[0])._norm_code
    assert reader(text) == family


@pytest.mark.parametrize("text, outcome", [
    ("EN 1990", "eurocode"), ("ec 4", "eurocode"),
    ("ASCE 7-22", "aci"), ("aci318", "aci"),
    ("SANS 10160", "refused"), ("NZS 3101", "refused"),
])
def test_the_five_kernels_read_one_text_the_same(text, outcome):
    """For one text, every kernel in every design module ends the same way:
    all to the Eurocode, all to the US family, or all refused."""
    outcomes = set()
    for kernel in _KERNELS:
        env = _run(kernel, text)
        outcomes.add(env["result"]["code"] if env["status"] == "success" else "refused")
    assert outcomes == {outcome}, (text, outcomes)


# What main's five readers returned, kept wherever main read the text to the
# family it names (the table is in the PR body). Per module: one of its
# kernels, and two or more such texts per family.
_MAIN_READ_RIGHT = [
    ("column_axial_capacity", ["ec", "en1992", "Eurocode"], ["ACI 318-19", "IBC 2021", "US"]),
    ("wind_pressure", ["EC", "EN"], ["ASCE 7-16", "American"]),
    ("masonry_wall_capacity", ["ec6", "en1996"], ["TMS 402", "USA"]),
    ("rc_beam_moment_capacity", ["eurocode", "en1992"], ["aci318", "IBC"]),
    ("steel_tension_capacity", ["EC-3", "Eurocode-3", "EN-1993", "EC.3"], ["AISC 360-16", "IBC 2021"]),
    ("bolt_shear_capacity", ["EC-3", "Eurocode-3", "EN-1993"], ["AISC", "US"]),
    ("weld_capacity", ["EC-3", "Eurocode-3", "EN-1993", "BS EN 1993"], ["AISC 360-16", "American"]),
]


@pytest.mark.parametrize("kernel, texts, family", [
    (k, t, fam) for k, eu, us in _MAIN_READ_RIGHT for t, fam in ((eu, "eurocode"), (us, "aci"))
])
def test_what_main_read_right_still_reads_the_same(kernel, texts, family):
    base = _figures(_run(kernel, family))
    for text in texts:
        env = _run(kernel, text)
        assert env["status"] == "success", (text, env)
        assert env["result"]["code"] == family, text
        assert _figures(env) == base and base, text
