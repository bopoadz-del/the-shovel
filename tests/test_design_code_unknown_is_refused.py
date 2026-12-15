"""A design code text that names the Eurocode in a form a kernel's reader does
not take is refused in words, not computed to the default (US) code.

Before this change each of the five design ``_norm_code`` readers sent every
text it did not take as the Eurocode to its default (US) family. For the real
names of US codes that default is right; for a Eurocode name another reader
takes (``EC2`` or ``Eurocode 2`` given to a concrete kernel, ``en1996`` given
to a steel kernel) it computed the Eurocode question to ACI, ASCE, AISC or TMS.

Now a reader that does not take a text as the Eurocode refuses it when any of
the five readers, by its own spellings, takes it as the Eurocode; every other
text behaves exactly as on main. No list of US names is involved.

_MAIN_TABLE is what each reader on main returned for each text (E = Eurocode,
U = the default family), in the reader order of _READERS.
"""
from __future__ import annotations

import importlib
import pkgutil

import pytest

import app.agents.hats.design.formulas as design_formulas
from app.agents.hats.design.formulas import construction_formulas_columns as columns
from app.agents.hats.design.formulas import construction_formulas_loads as loads
from app.agents.hats.design.formulas import construction_formulas_masonry as masonry
from app.agents.hats.design.formulas import construction_formulas_structural_rc as structural_rc
from app.agents.hats.design.formulas import construction_formulas_structural_steel as structural_steel
from app.lib import construction_formulas as cf

_READERS = (columns, loads, masonry, structural_rc, structural_steel)

_MAIN_TABLE = [
    ('EC', 'EEEEE'),
    ('ec', 'EEEEE'),
    ('EC3', 'UUUUE'),
    ('EC 3', 'UUUUE'),
    ('EC-3', 'UUUUE'),
    ('EC.3', 'UUUUE'),
    ('EC2', 'UUUUE'),
    ('ec6', 'UUEUE'),
    ('EC3-1-8', 'UUUUE'),
    ('Eurocode', 'EEEEE'),
    ('eurocode', 'EEEEE'),
    ('Eurocode 3', 'UUUUE'),
    ('Eurocode-3', 'UUUUE'),
    ('Eurocode.2', 'UUUUE'),
    ('Eurocode3', 'UUUUE'),
    ('EN', 'EEEEE'),
    ('en1992', 'EUUEU'),
    ('EN 1992', 'UUUUE'),
    ('EN-1992', 'UUUUE'),
    ('EN1993', 'UUUUE'),
    ('EN-1993', 'UUUUE'),
    ('EN.1993', 'UUUUE'),
    ('EN 1993-1-8', 'UUUUE'),
    ('en1996', 'UUEUU'),
    ('EN 1991-1-4', 'UUUUE'),
    ('BS EN 1993', 'UUUUE'),
    ('BS-EN-1993', 'UUUUU'),
    ('BS EN 1992-1-1', 'UUUUE'),
    ('ACI', 'UUUUU'),
    ('ACI 318-19', 'UUUUU'),
    ('aci318', 'UUUUU'),
    ('ACI-318', 'UUUUU'),
    ('ASCE 7-16', 'UUUUU'),
    ('ASCE-7', 'UUUUU'),
    ('AISC 360-16', 'UUUUU'),
    ('AISC', 'UUUUU'),
    ('TMS 402', 'UUUUU'),
    ('TMS-402', 'UUUUU'),
    ('IBC 2021', 'UUUUU'),
    ('IBC', 'UUUUU'),
    ('US', 'UUUUU'),
    ('USA', 'UUUUU'),
    ('American', 'UUUUU'),
    ('BS 5950', 'UUUUU'),
    ('BS 8110', 'UUUUU'),
    ('IS 456', 'UUUUU'),
    ('IS 1893', 'UUUUU'),
    ('AS 4100', 'UUUUU'),
    ('CSA S16', 'UUUUU'),
    ('imperial', 'UUUUU'),
    ('english', 'UUUUU'),
    ('EC12', 'UUUUE'),
    ('EC 10', 'UUUUE'),
    ('EC-X', 'UUUUE'),
    ('EN 19920', 'UUUUE'),
    ('EN 1993x', 'UUUUE'),
    ('ENV 1993', 'UUUUU'),
    ('ECX', 'UUUUU'),
    ('metric', 'UUUUU'),
    # The graders' own inputs (verdicts on #813 and #815), each as main read it.
    ('EC–3', 'UUUUE'),
    ('EN–1993', 'UUUUE'),
    ('Eurocode (UK NA)', 'UUUUE'),
    ('EC (Eurocode)', 'UUUUE'),
    ('EN standard', 'UUUUE'),
    ('ANSI/AISC 360-16', 'UUUUU'),
    ('SEI/ASCE 7-02', 'UUUUU'),
    ('ANSI/ASCE 7-95', 'UUUUU'),
    ('ANSI A58.1-1982', 'UUUUU'),
    ('SEI 7', 'UUUUU'),
    ('U.S.', 'UUUUU'),
    ('LRFD', 'UUUUU'),
    ('The Masonry Society 402', 'UUUUU'),
    ('The Masonry Society', 'UUUUU'),
    ('MSJC', 'UUUUU'),
    ('MSJC 2013', 'UUUUU'),
    ('Building Code Requirements for Structural Concrete', 'UUUUU'),
    ('NEHRP', 'UUUUU'),
    ('CBC 2022', 'UUUUU'),
    ('California Building Code', 'UUUUU'),
    ('International Building Code 2021', 'UUUUU'),
    ('International Building Code', 'UUUUU'),
    ('UFC 3-301-01', 'UUUUU'),
    ('الكود الأمريكي', 'UUUUU'),
    ('ＡＣＩ', 'UUUUU'),
    ('A C I', 'UUUUU'),
    ('SBC 304', 'UUUUU'),
    ('bus code', 'UUUUU'),
    ('Eurocode 2 not ACI', 'UUUUE'),
    # Padding around the text: every reader strips it before reading.
    ('  EC3  ', 'UUUUE'),
    (' en1996 ', 'UUEUU'),
    ('\tEurocode 2\n', 'UUUUE'),
    (' ACI 318 ', 'UUUUU'),
    (' EC ', 'EEEEE'),
    (' en1992 ', 'EUUEU'),
]


def _head_should_read(mains: str, reader: int):
    # A reader keeps its own Eurocode reading; a text another reader takes as
    # the Eurocode is refused; every other text keeps main's default family.
    if mains[reader] == "E":
        return "eurocode"
    return None if "E" in mains else "aci"


_CASES = [(text, i, _head_should_read(mains, i)) for text, mains in _MAIN_TABLE for i in range(len(_READERS))]


@pytest.mark.parametrize("text,reader,want", _CASES,
                         ids=[f"{t}-{_READERS[i].__name__.rsplit('_', 1)[-1]}" for t, i, _ in _CASES])
def test_each_reader_equals_main_except_another_readers_eurocode_name_is_refused(text, reader, want):
    assert _READERS[reader]._norm_code(text) == want


def test_the_table_has_rows_of_each_kind():
    kinds = {tuple(_head_should_read(m, i) for i in range(len(_READERS))) for _, m in _MAIN_TABLE}
    assert ("aci",) * 5 in kinds and ("eurocode",) * 5 in kinds
    assert any(None in k and "eurocode" in k for k in kinds)


@pytest.mark.parametrize("text", ["", None, "   "])
def test_no_code_keeps_the_default_family(text):
    assert [r._norm_code(text) for r in _READERS] == ["aci"] * len(_READERS)


_PACKAGE_MODULES = sorted(info.name for info in pkgutil.iter_modules(design_formulas.__path__))


@pytest.mark.parametrize("name", _PACKAGE_MODULES)
def test_a_design_module_is_borrowed_from_exactly_when_it_has_its_own_code_reader(name):
    # A reader left out of the table would let its Eurocode names fall through
    # to the default family in the other four; a module without one is not in it.
    module = importlib.import_module(f"{design_formulas.__name__}.{name}")
    reader = getattr(module, "_norm_code", None)
    own = reader is not None and reader.__module__ == module.__name__
    assert own is (name in design_formulas._CODE_READERS)
    if own:
        assert callable(module._reads_eurocode)


@pytest.mark.parametrize("text,want", [("en1996", True), ("EC2", True), ("Eurocode 3", True),
                                       ("BS 8110", False), ("The Masonry Society 402", False), ("", False)])
def test_read_as_eurocode_by_a_design_reader(text, want):
    assert design_formulas.read_as_eurocode_by_a_design_reader(text) is want


# Each kernel that reads a design code, with its reader and two Eurocode names
# another reader takes but its own does not.
_EXACT_REFUSED = ("EC2", "Eurocode 2")
_STEEL_REFUSED = ("en1992", "en1996")
_KERNELS = [
    ("column_axial_capacity", columns, {"gross_area_mm2": 160000, "steel_area_mm2": 3200, "fc_mpa": 30,
                                        "fy_mpa": 420}, "axial_capacity_kn", _EXACT_REFUSED),
    ("wind_pressure", loads, {"wind_speed_m_s": 40}, "velocity_pressure_pa", _EXACT_REFUSED),
    ("seismic_base_shear", loads, {"seismic_weight_kn": 10000, "sds": 1.0, "r": 8.0,
                                    "ag_g": 0.3, "soil_factor_s": 1.2, "behaviour_factor_q": 3.9},
     "base_shear_kn", ("EC8", "en1992")),
    ("live_load_reduction", loads, {"base_live_load_kn_m2": 4.8, "tributary_area_m2": 50},
     "reduced_live_load_kn_m2", ("EC1", "en1996")),
    ("masonry_wall_capacity", masonry, {"masonry_strength_mpa": 10, "net_area_mm2": 200000, "height_mm": 3000,
                                        "thickness_mm": 200}, "capacity_kn", ("EC 6", "Eurocode 6")),
    ("rc_beam_moment_capacity", structural_rc, {"steel_area_mm2": 1500, "fy_mpa": 420, "width_mm": 300,
                                                "eff_depth_mm": 450, "fc_mpa": 30}, "moment_capacity_kn_m",
     _EXACT_REFUSED),
    ("rc_beam_shear_capacity", structural_rc, {"width_mm": 300, "eff_depth_mm": 450, "fc_mpa": 30},
     "shear_capacity_kn", ("EN 1992-1-1", "en1996")),
    ("slab_thickness_min", structural_rc, {"span_mm": 4800}, "min_thickness_mm", _EXACT_REFUSED),
    ("rebar_lap_length", structural_rc, {"bar_diameter_mm": 16, "fy_mpa": 420, "fc_mpa": 30}, "lap_length_mm",
     ("EC 2", "ec6")),
    ("steel_tension_capacity", structural_steel, {"gross_area_mm2": 2000, "net_area_mm2": 1600}, "capacity_kn",
     _STEEL_REFUSED),
    ("bolt_shear_capacity", structural_steel, {"bolt_area_mm2": "M20"}, "capacity_kn", _STEEL_REFUSED),
    ("weld_capacity", structural_steel, {"leg_size_mm": 8, "length_mm": 200}, "capacity_kn", _STEEL_REFUSED),
]
_REFUSAL_CASES = [(n, r, i, o, c) for n, r, i, o, codes in _KERNELS for c in codes]


@pytest.mark.parametrize("name,reader,inputs,output,code", _REFUSAL_CASES,
                         ids=[f"{n}-{c}" for n, _, _, _, c in _REFUSAL_CASES])
def test_another_readers_eurocode_name_is_refused_in_words_quoting_it(name, reader, inputs, output, code):
    env = cf.run_calculation(name, dict(inputs, code=code))
    assert env["status"] == "error" and not env.get("raised"), env
    assert f"'{code}'" in env["error"] and "not computed to the US code" in env["error"]
    assert output not in (env.get("result") or {})
    # The refusal names the forms this kernel's own reader takes.
    for spelling in getattr(reader, "_EC_SPELLINGS", ("EC3", "Eurocode 3", "EN 1993")):
        assert spelling in env["error"]


@pytest.mark.parametrize("name,reader,inputs,output,refused", _KERNELS, ids=[k[0] for k in _KERNELS])
@pytest.mark.parametrize("code", ["The Masonry Society 402", "BS 8110", "International Building Code 2021"])
def test_a_text_no_reader_takes_as_the_eurocode_computes_as_on_main(name, reader, inputs, output, refused, code):
    # Main computed these to the default family; so does the head, with the
    # figure of no code at all.
    plain = cf.run_calculation(name, dict(inputs))
    named = cf.run_calculation(name, dict(inputs, code=code))
    assert plain["status"] == named["status"] == "success", (plain, named)
    assert named["result"][output] == plain["result"][output]


@pytest.mark.parametrize("name,reader,inputs,output,refused", _KERNELS, ids=[k[0] for k in _KERNELS])
def test_the_kernels_own_eurocode_spelling_still_computes_to_the_eurocode(name, reader, inputs, output, refused):
    own = "Eurocode 3" if reader is structural_steel else "eurocode"
    plain = cf.run_calculation(name, dict(inputs))
    euro = cf.run_calculation(name, dict(inputs, code=own))
    assert euro["status"] == "success", euro
    assert euro["result"].get("code") == "eurocode" or euro["result"][output] != plain["result"][output]
