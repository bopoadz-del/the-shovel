"""A design code text a kernel's reader does not know is refused in words.

Before this change each of the five design ``_norm_code`` readers sent a text
it did not know to its default (US) family, so a Eurocode spelling such as
``EC2`` or a British code such as ``BS 8110`` was computed to ACI, ASCE, AISC
or TMS and shown as right. The fall-through is now a refusal that quotes the
text; each reader's Eurocode branch is unchanged, and a text naming a US code
body, or no code at all, keeps the default family.

_MAIN_TABLE is what each reader on main returned for each text (E = Eurocode,
U = the default family), in the reader order of _READERS, with the family
the text is written in (E, U, or N for neither).
"""
from __future__ import annotations

import pytest

from app.agents.hats.design.formulas import construction_formulas_columns as columns
from app.agents.hats.design.formulas import construction_formulas_loads as loads
from app.agents.hats.design.formulas import construction_formulas_masonry as masonry
from app.agents.hats.design.formulas import construction_formulas_structural_rc as structural_rc
from app.agents.hats.design.formulas import construction_formulas_structural_steel as structural_steel
from app.lib import construction_formulas as cf

_READERS = (columns, loads, masonry, structural_rc, structural_steel)
_FAMILY = {"E": "eurocode", "U": "aci"}

_MAIN_TABLE = [
    ('EC', 'E', 'EEEEE'),
    ('ec', 'E', 'EEEEE'),
    ('EC3', 'E', 'UUUUE'),
    ('EC 3', 'E', 'UUUUE'),
    ('EC-3', 'E', 'UUUUE'),
    ('EC.3', 'E', 'UUUUE'),
    ('EC2', 'E', 'UUUUE'),
    ('ec6', 'E', 'UUEUE'),
    ('EC3-1-8', 'E', 'UUUUE'),
    ('Eurocode', 'E', 'EEEEE'),
    ('eurocode', 'E', 'EEEEE'),
    ('Eurocode 3', 'E', 'UUUUE'),
    ('Eurocode-3', 'E', 'UUUUE'),
    ('Eurocode.2', 'E', 'UUUUE'),
    ('Eurocode3', 'E', 'UUUUE'),
    ('EN', 'E', 'EEEEE'),
    ('en1992', 'E', 'EUUEU'),
    ('EN 1992', 'E', 'UUUUE'),
    ('EN-1992', 'E', 'UUUUE'),
    ('EN1993', 'E', 'UUUUE'),
    ('EN-1993', 'E', 'UUUUE'),
    ('EN.1993', 'E', 'UUUUE'),
    ('EN 1993-1-8', 'E', 'UUUUE'),
    ('en1996', 'E', 'UUEUU'),
    ('EN 1991-1-4', 'E', 'UUUUE'),
    ('BS EN 1993', 'E', 'UUUUE'),
    ('BS-EN-1993', 'E', 'UUUUU'),
    ('BS EN 1992-1-1', 'E', 'UUUUE'),
    ('ACI', 'U', 'UUUUU'),
    ('ACI 318-19', 'U', 'UUUUU'),
    ('aci318', 'U', 'UUUUU'),
    ('ACI-318', 'U', 'UUUUU'),
    ('ASCE 7-16', 'U', 'UUUUU'),
    ('ASCE-7', 'U', 'UUUUU'),
    ('AISC 360-16', 'U', 'UUUUU'),
    ('AISC', 'U', 'UUUUU'),
    ('TMS 402', 'U', 'UUUUU'),
    ('TMS-402', 'U', 'UUUUU'),
    ('IBC 2021', 'U', 'UUUUU'),
    ('IBC', 'U', 'UUUUU'),
    ('US', 'U', 'UUUUU'),
    ('USA', 'U', 'UUUUU'),
    ('American', 'U', 'UUUUU'),
    ('BS 5950', 'N', 'UUUUU'),
    ('BS 8110', 'N', 'UUUUU'),
    ('IS 456', 'N', 'UUUUU'),
    ('IS 1893', 'N', 'UUUUU'),
    ('AS 4100', 'N', 'UUUUU'),
    ('CSA S16', 'N', 'UUUUU'),
    ('imperial', 'N', 'UUUUU'),
    ('english', 'N', 'UUUUU'),
    ('EC12', 'N', 'UUUUE'),
    ('EC 10', 'N', 'UUUUE'),
    ('EC-X', 'N', 'UUUUE'),
    ('EN 19920', 'N', 'UUUUE'),
    ('EN 1993x', 'N', 'UUUUE'),
    ('ENV 1993', 'N', 'UUUUU'),
    ('ECX', 'N', 'UUUUU'),
    ('metric', 'N', 'UUUUU'),]


def _head_should_read(main: str, written: str):
    # Main's Eurocode reading is kept as it was; a default-family reading is
    # kept only for a text written as a US code, and is a refusal otherwise.
    if main == "E":
        return "eurocode"
    return "aci" if written == "U" else None


_CASES = [(text, i, _head_should_read(mains[i], written))
          for text, written, mains in _MAIN_TABLE for i in range(len(_READERS))]


@pytest.mark.parametrize("text,reader,want", _CASES,
                         ids=[f"{t}-{_READERS[i].__name__.rsplit('_', 1)[-1]}" for t, i, _ in _CASES])
def test_each_reader_keeps_what_main_read_right_and_refuses_the_fall_through(text, reader, want):
    assert _READERS[reader]._norm_code(text) == want


# The official titles of the US codes and Eurocode spellings that the steel
# reader took on main; each reads as on main.
@pytest.mark.parametrize("text", ["ANSI/AISC 360-16", "SEI/ASCE 7-02", "ANSI/ASCE 7-95", "U.S.", "LRFD"])
def test_official_us_titles_keep_the_default_family_in_every_reader(text):
    assert [r._norm_code(text) for r in _READERS] == ["aci"] * len(_READERS)


@pytest.mark.parametrize("text", ["EC–3", "EN–1993", "Eurocode (UK NA)", "EC (Eurocode)", "EN standard"])
def test_eurocode_spellings_the_steel_reader_took_stay_eurocode_there(text):
    assert structural_steel._norm_code(text) == "eurocode"


@pytest.mark.parametrize("text", ["EC–3", "Eurocode (UK NA)"])
def test_those_spellings_are_refused_not_computed_by_the_exact_readers(text):
    assert [r._norm_code(text) for r in _READERS[:4]] == [None] * 4


@pytest.mark.parametrize("text", ["", None, "   "])
def test_no_code_keeps_the_default_family(text):
    assert [r._norm_code(text) for r in _READERS] == ["aci"] * len(_READERS)


@pytest.mark.parametrize("text", ["bus code", "asce7", "AISC"])
def test_a_us_body_is_read_as_a_word_not_a_substring(text):
    # 'bus' holds 'us' inside a word and is not a US code; 'asce7' and
    # 'AISC' name a body.
    want = None if text == "bus code" else "aci"
    assert [r._norm_code(text) for r in _READERS] == [want] * len(_READERS)


# Each kernel that reads a design code, run through the public path.
_KERNELS = [
    ("column_axial_capacity", {"gross_area_mm2": 160000, "steel_area_mm2": 3200, "fc_mpa": 30, "fy_mpa": 420},
     "axial_capacity_kn"),
    ("wind_pressure", {"wind_speed_m_s": 40}, "velocity_pressure_pa"),
    ("masonry_wall_capacity", {"masonry_strength_mpa": 10, "net_area_mm2": 200000, "height_mm": 3000,
                               "thickness_mm": 200}, "capacity_kn"),
    ("rc_beam_moment_capacity", {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300, "eff_depth_mm": 450,
                                 "fc_mpa": 30}, "moment_capacity_kn_m"),
    ("steel_tension_capacity", {"gross_area_mm2": 2000, "net_area_mm2": 1600}, "capacity_kn"),
    ("bolt_shear_capacity", {"bolt_area_mm2": "M20"}, "capacity_kn"),
    ("weld_capacity", {"leg_size_mm": 8, "length_mm": 200}, "capacity_kn"),
    ("seismic_base_shear", {"seismic_weight_kn": 10000}, "base_shear_kn"),
    ("live_load_reduction", {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50}, "reduced_live_load_kn_m2"),
    ("rc_beam_shear_capacity", {"width_mm": 300, "eff_depth_mm": 450, "fc_mpa": 30}, "shear_capacity_kn"),
    ("slab_thickness_min", {"span_mm": 4800}, "min_thickness_mm"),
    ("rebar_lap_length", {"bar_diameter_mm": 16, "fy_mpa": 420, "fc_mpa": 30}, "lap_length_mm"),
]


@pytest.mark.parametrize("name,inputs,output", _KERNELS)
@pytest.mark.parametrize("code", ["BS 8110", "IS 456"])
def test_a_code_of_neither_family_is_refused_in_words_quoting_it(name, inputs, output, code):
    env = cf.run_calculation(name, dict(inputs, code=code))
    assert env["status"] == "error" and not env.get("raised"), env
    assert f"'{code}'" in env["error"]
    assert output not in (env.get("result") or {})


@pytest.mark.parametrize("name,inputs,output", _KERNELS)
@pytest.mark.parametrize("code", ["ANSI/AISC 360-16", "ACI 318-19"])
def test_a_us_title_computes_the_same_figure_as_no_code(name, inputs, output, code):
    plain = cf.run_calculation(name, dict(inputs))
    named = cf.run_calculation(name, dict(inputs, code=code))
    assert plain["status"] == named["status"] == "success", (plain, named)
    assert named["result"][output] == plain["result"][output]
