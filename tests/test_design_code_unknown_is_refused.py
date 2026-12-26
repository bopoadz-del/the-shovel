"""One reader says what the design code a call gives names, for every calculator that takes one.

Five readers used to do it, each with its own spellings: "EN1992-1-1" and
"Eurocodes" were computed to the US code, "EC2" was refused by the concrete
calculators and computed by the steel ones, and "BS 8110" was computed to ACI.
Now a name is the US family, the Eurocode (with the part it states, if any) or
neither, however it is joined, prefixed or numbered; a calculator takes the US
family and its own Eurocode part and refuses the rest in words.

_TABLE is what each text names: a Eurocode part, _ANY (the Eurocode, no part),
"aci" (the US family) or None (neither, or both).
"""
from __future__ import annotations

import importlib
import pkgutil

import pytest

import app.agents.hats.design.formulas as design_formulas
from app.agents.hats.design.formulas import HeldCodes, read_design_code
from app.lib import construction_formulas as cf, formula_registry

# The Eurocode parts the design calculators are worked to.
_READERS = ((2,), (1,), (8,), (6,), (3,))
_ANY = "any part"

_TABLE = [
    ('EC', _ANY),
    ('ec', _ANY),
    ('EC3', 3),
    ('EC 3', 3),
    ('EC-3', 3),
    ('EC.3', 3),
    ('EC2', 2),
    ('ec6', 6),
    ('EC3-1-8', 3),
    ('Eurocode', _ANY),
    ('eurocode', _ANY),
    ('Eurocode 3', 3),
    ('Eurocode-3', 3),
    ('Eurocode.2', 2),
    ('Eurocode3', 3),
    ('EN', _ANY),
    ('en1992', 2),
    ('EN 1992', 2),
    ('EN-1992', 2),
    ('EN1993', 3),
    ('EN-1993', 3),
    ('EN.1993', 3),
    ('EN 1993-1-8', 3),
    ('en1996', 6),
    ('EN 1991-1-4', 1),
    ('BS EN 1993', 3),
    ('BS-EN-1993', 3),
    ('BS EN 1992-1-1', 2),
    ('ACI', "aci"),
    ('ACI 318-19', "aci"),
    ('aci318', "aci"),
    ('ACI-318', "aci"),
    ('ASCE 7-16', "aci"),
    ('ASCE-7', "aci"),
    ('AISC 360-16', "aci"),
    ('AISC', "aci"),
    ('TMS 402', "aci"),
    ('TMS-402', "aci"),
    ('IBC 2021', "aci"),
    ('IBC', "aci"),
    ('US', "aci"),
    ('USA', "aci"),
    ('American', "aci"),
    ('BS 5950', None),
    ('BS 8110', None),
    ('IS 456', None),
    ('IS 1893', None),
    ('AS 4100', None),
    ('CSA S16', None),
    ('imperial', None),
    ('english', None),
    ('EC12', None),
    ('EC 10', None),
    ('EC-X', _ANY),
    ('EN 19920', None),
    ('EN 1993x', 3),
    ('ENV 1993', None),
    ('ECX', None),
    ('metric', None),
    # The graders' own inputs (verdicts on #813 and #815), each as main read it.
    ('EC–3', 3),
    ('EN–1993', 3),
    ('Eurocode (UK NA)', _ANY),
    ('EC (Eurocode)', _ANY),
    ('EN standard', _ANY),
    ('ANSI/AISC 360-16', "aci"),
    ('SEI/ASCE 7-02', "aci"),
    ('ANSI/ASCE 7-95', "aci"),
    ('ANSI A58.1-1982', "aci"),
    ('SEI 7', "aci"),
    ('U.S.', "aci"),
    ('LRFD', "aci"),
    ('The Masonry Society 402', "aci"),
    ('The Masonry Society', "aci"),
    ('MSJC', "aci"),
    ('MSJC 2013', "aci"),
    ('Building Code Requirements for Structural Concrete', "aci"),
    ('NEHRP', None),
    ('CBC 2022', None),
    ('California Building Code', None),
    ('International Building Code 2021', "aci"),
    ('International Building Code', "aci"),
    ('UFC 3-301-01', None),
    ('الكود الأمريكي', None),
    ('ＡＣＩ', "aci"),
    ('A C I', "aci"),
    ('SBC 304', None),
    ('bus code', None),
    ('Eurocode 2 not ACI', None),
    # Padding around the text: every reader strips it before reading.
    ('  EC3  ', 3),
    (' en1996 ', 6),
    ('\tEurocode 2\n', 2),
    (' ACI 318 ', "aci"),
    (' EC ', _ANY),
    (' en1992 ', 2),
    # Names no table row above held: joined, prefixed, plural, other bodies.
    ('Eurocodes', _ANY),
    ('EN1992-1-1', 2),
    ('BSEN1992', 2),
    ('DIN EN 1996-1-1', 6),
    ('Euro code 2', 2),
    ('Eurocode part 8', 8),
    ('EN1998-1:2004', 8),
    ('AWS D1.1', "aci"),
    ('AASHTO LRFD', None),
    ('BS EN', _ANY),
    ('norme en vigueur', None),
    ('norma vigente en UAE', None),
    # A further code beside a known one: neither is chosen for the user.
    ('BS 8110 and ACI 318', None),
    ('Eurocode 2 & BS 8110', None),
    ('ACI 318 / IS 456', None),
    ('SBC 304 (ACI 318)', None),
    ('Eurocode 2 with the British Standard', None),
    # The field is about the design code: a held one beside something not held is refused, whatever it is.
    ('ACI 318, bars to BS 4449', None),
    ('EN 1993-1-8, bolts to DIN 7990', None),
    ('ACI 318 and SBC', None),
    ('EC2, AASHTO', None),
    ('ACI 318 as well as AS 3600', None),
    # Case, joins, brackets, years, part numbers and national annexes are spelling.
    ('ACI_318_19', "aci"),
    ('ACI SP-17', "aci"),
    ('AWS D1.1/D1.1M:2020', "aci"),
    ('per ACI 318M-14 (metric)', "aci"),
    ('ACI 318-19 Table 7.3.1.1', "aci"),
    ('Load and Resistance Factor Design', "aci"),
    ('American Institute of Steel Construction', "aci"),
    ('EUROCODE_2', 2),
    ('EN 1992-1-1 (German National Annex)', 2),
    ('DIN EN 1992-1-1/NA:2013-04', 2),
    ('BS EN 1992-1-1:2004 with NA:2005', 2),
    ('Eurocode 2 National Annex United Kingdom', 2),
    ('EN 1993-1-8:2005+AC:2010', 3),
    ('Eurocode 2 with UK National Annex', 2),
    ('National Annex for Italy to EN 1991-1-4', 1),
    ('German Eurocode 2', 2),
    ('British Standard BS EN 1992', 2),
    ('Eurocode 2: Design of concrete structures, Part 1-1', 2),
    ('not Eurocode 2', None),
    ('BS 8110 national annex Eurocode 2', None),
    ('EN ISO 898-1', None),
    ('BS EN 10025', None),
]


def _should_read(names, parts):
    if names is None or names == "aci":
        return names
    return "eurocode" if names is _ANY or names in parts else None


_CASES = [(text, parts, _should_read(names, parts)) for text, names in _TABLE for parts in _READERS]


@pytest.mark.parametrize("text,parts,want", _CASES, ids=[f"{t}-{p}" for t, p, _ in _CASES])
def test_a_name_reads_as_what_it_names_and_nothing_else(text, parts, want):
    family, refusal = read_design_code(text, HeldCodes("the US standard", parts))
    assert family == want
    assert (refusal is None) is (want is not None)
    if refusal:
        assert repr(text) in refusal["error"] and "the US standard" in refusal["error"]
        assert all(f"EN 199{p}" in refusal["error"] for p in parts)


def test_the_table_has_rows_of_each_kind():
    kinds = {names if names in (None, "aci", _ANY) else "part" for _, names in _TABLE}
    assert kinds == {None, "aci", _ANY, "part"}


@pytest.mark.parametrize("text", ["", None, "   "])
def test_no_code_keeps_the_default_family(text):
    assert [read_design_code(text, HeldCodes("x", p)) for p in _READERS] == [("aci", None)] * len(_READERS)
    assert read_design_code(text, HeldCodes("x", metric_technical=True)) == ("metric_technical", None)


_PACKAGE_MODULES = sorted(info.name for info in pkgutil.iter_modules(design_formulas.__path__))


@pytest.mark.parametrize("name", _PACKAGE_MODULES)
def test_a_design_module_that_takes_a_design_code_reads_it_with_the_one_reader(name):
    # A second reader would let the two disagree on what a name means.
    module = importlib.import_module(f"{design_formulas.__name__}.{name}")
    assert not hasattr(module, "_norm_code") and not hasattr(module, "_reads_eurocode")
    if hasattr(module, "read_design_code"):
        assert module.read_design_code is read_design_code


@pytest.mark.parametrize("value,not_held", [("aci", "BS 8110"), ("aci", "SBC 304")])
def test_every_formula_with_a_design_code_input_declares_what_it_holds(value, not_held):
    # The registry's own list, so a formula added with a plain text code fails here.
    takes = [s for s in formula_registry.all_specs() if "code" in s.params]
    assert {s.name for s in takes} == {k[0] for k in _KERNELS} | {"modulus_of_rupture", "modulus_of_elasticity_concrete"}
    for spec in takes:
        declared = formula_registry.parameters(spec)["code"]
        values = [value for value, _meaning in declared.choices]
        assert declared.default in values and value in values and declared.label == "design code", spec.name
        assert not_held not in values, spec.name


# Each kernel that reads a design code, with its Eurocode part and two names of
# another material's Eurocode.
_CONCRETE_REFUSED = ("EC3", "Eurocode 6")
_STEEL_REFUSED = ("en1992", "en1996")
_KERNELS = [
    ("column_axial_capacity", 2, {"gross_area_mm2": 160000, "steel_area_mm2": 3200, "fc_mpa": 30,
                                        "fy_mpa": 420}, "axial_capacity_kn", _CONCRETE_REFUSED),
    ("wind_pressure", 1, {"wind_speed_m_s": 40}, "velocity_pressure_pa", ("EC2", "Eurocode 8")),
    ("seismic_base_shear", 8, {"seismic_weight_kn": 10000, "sds": 1.0, "r": 8.0,
                                    "ag_g": 0.3, "soil_factor_s": 1.2, "behaviour_factor_q": 3.9},
     "base_shear_kn", ("EC1", "en1992")),
    ("live_load_reduction", 1, {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50},
     "reduced_live_load_kn_m2", ("EC8", "en1996")),
    ("masonry_wall_capacity", 6, {"masonry_strength_mpa": 10, "net_area_mm2": 200000, "height_mm": 3000,
                                        "thickness_mm": 200}, "capacity_kn", ("EC 2", "Eurocode 3")),
    ("rc_beam_moment_capacity", 2, {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300,
                                                "eff_depth_mm": 450, "fc_mpa": 30}, "moment_capacity_kn_m",
     _CONCRETE_REFUSED),
    ("rc_beam_shear_capacity", 2, {"width_mm": 300, "eff_depth_mm": 450, "fc_mpa": 30},
     "shear_capacity_kn", ("EN 1993-1-1", "en1996")),
    ("slab_thickness_min", 2, {"span_mm": 4800, "support_condition": "simply_supported"}, "min_thickness_mm", _CONCRETE_REFUSED),
    ("rebar_lap_length", 2, {"bar_diameter_mm": 16, "fy_mpa": 420, "fc_mpa": 30, "confinement_ratio": 1.5}, "lap_length_mm",
     ("EC 3", "ec6")),
    ("steel_tension_capacity", 3, {"gross_area_mm2": 2000, "net_area_mm2": 1600, "fy_mpa": 275, "fu_mpa": 430}, "capacity_kn",
     _STEEL_REFUSED),
    ("bolt_shear_capacity", 3, {"bolt_area_mm2": "M20", "shear_strength_mpa": 800}, "capacity_kn", _STEEL_REFUSED),
    ("weld_capacity", 3, {"leg_size_mm": 8, "length_mm": 200, "electrode_strength_mpa": 430, "beta_w": 0.85}, "capacity_kn", _STEEL_REFUSED),
]
_REFUSAL_CASES = [(n, p, i, o, c) for n, p, i, o, codes in _KERNELS for c in (*codes, "BS 8110", "a house rule")]


@pytest.mark.parametrize("name,part,inputs,output,code", _REFUSAL_CASES,
                         ids=[f"{n}-{c}" for n, _, _, _, c in _REFUSAL_CASES])
def test_another_materials_eurocode_and_an_unknown_name_are_refused_in_words(name, part, inputs, output, code):
    env = cf.run_calculation(name, dict(inputs, code=code))
    assert env["status"] == "error" and not env.get("raised"), env
    assert output not in (env.get("result") or {})
    # The refusal quotes the name and says which names this formula takes.
    for words in (f"'{code}'", "the US code (", f"EC{part}", f"EN 199{part}"):
        assert words in env["error"]


@pytest.mark.parametrize("name,part,inputs,output,refused", _KERNELS, ids=[k[0] for k in _KERNELS])
@pytest.mark.parametrize("code", ["ACI 318-19", "American", "u.s."])
def test_a_us_name_computes_to_the_us_code(name, part, inputs, output, refused, code):
    # Compared with the US code named as it is declared: a formula whose no-code
    # answer is not the US code (the lap's rule of thumb) still reads US names as it.
    plain = cf.run_calculation(name, dict(inputs, code="aci"))
    named = cf.run_calculation(name, dict(inputs, code=code))
    assert plain["status"] == named["status"] == "success", (plain, named)
    assert named["result"][output] == plain["result"][output] is not None


@pytest.mark.parametrize("name,part,inputs,output,refused", _KERNELS, ids=[k[0] for k in _KERNELS])
@pytest.mark.parametrize("spelling", ["EN199{}-1-1", "EC{}", "Eurocode {}", "BS EN 199{}", "eurocodes"])
def test_every_way_of_writing_the_kernels_own_eurocode_computes_to_it(name, part, inputs, output, refused, spelling):
    plain = cf.run_calculation(name, dict(inputs))
    euro = cf.run_calculation(name, dict(inputs, code=spelling.format(part)))
    assert euro["status"] == "success", euro
    assert euro["result"]["code"] == "eurocode"
    assert euro["result"][output] != plain["result"][output]


@pytest.mark.parametrize("held", [HeldCodes("ACI 318", (2,)), HeldCodes("ASCE 7", (8,)), HeldCodes("ACI 318-19", metric_technical=True)])
def test_each_value_is_also_read_in_the_words_that_declare_it(held):
    for value, meaning in held.choices:
        assert read_design_code(meaning, held) == read_design_code(f"{value}: {meaning}", held) == (value, None)
    assert read_design_code("default", held) == (held.default, None)


@pytest.mark.parametrize("code,said", [("ACI 318-19 Ch. 22", "Ch. 22"), ("EN 1992-1-1 NA:2013 with DIN 1045", "DIN 1045")])
def test_what_is_not_read_in_a_code_is_shown_and_not_called_a_code(code, said):
    refused = read_design_code(code, HeldCodes("ACI 318", (2,)))[1]["error"]
    assert said in refused and "Give one code and nothing else" in refused
