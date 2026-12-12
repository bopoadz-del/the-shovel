"""Oracle tests for the quantities + earthwork additive formulas.

Geometry/arithmetic — values hand-derived and shown in comments.
"""
import pytest

from app.lib.construction_formulas import CALCULATORS


# ── concrete_volume ────────────────────────────────────────────────────────

def test_concrete_volume_rectangular():
    # 10*5*0.3 = 15 m3; +5% = 15.75.
    r = CALCULATORS["concrete_volume"](length_m=10, width_m=5, thickness_m=0.3, waste_percent=5)
    assert r["net_volume_m3"] == pytest.approx(15.0, abs=0.001)
    assert r["volume_with_waste_m3"] == pytest.approx(15.75, abs=0.001)


def test_concrete_volume_cylinder():
    # pi*(0.6/2)^2*10 = pi*0.09*10 = 2.827 m3.
    r = CALCULATORS["concrete_volume"](shape="cylinder", diameter_m=0.6, height_m=10)
    assert r["net_volume_m3"] == pytest.approx(2.827, abs=0.001)


def test_concrete_volume_trapezoidal():
    # ((2+4)/2*1.5)*10 = 4.5*10 = 45 m3; +5% = 47.25.
    r = CALCULATORS["concrete_volume"](shape="trapezoidal", top_width_m=2,
                                       bottom_width_m=4, depth_m=1.5, length_m=10,
                                       waste_percent=5)
    assert r["net_volume_m3"] == pytest.approx(45.0, abs=0.001)
    assert r["volume_with_waste_m3"] == pytest.approx(47.25, abs=0.001)


@pytest.mark.parametrize("given, said", [
    # D11 / D1: a missing or 0 dimension of the shape used to give 0.0 m3.
    ({"length_m": 10}, "width_m and thickness_m not given: a rectangular element needs "
                       "length_m, width_m and thickness_m."),
    ({"length_m": 10, "width_m": 5}, "thickness_m not given: a rectangular element needs "
                                     "length_m, width_m and thickness_m."),
    ({"length_m": 10, "width_m": 5, "thickness_m": 0}, "thickness_m is 0: a rectangular element "
                                                       "needs length_m, width_m and thickness_m, each more than 0."),
    ({"shape": "cylinder", "diameter_m": 0.6}, "height_m not given: a cylinder needs diameter_m and height_m."),
    ({"diameter_m": 0.6}, "height_m not given: a cylinder needs diameter_m and height_m."),
    ({"shape": "cylinder", "height_m": 3}, "diameter_m not given: a cylinder needs diameter_m and height_m."),
    ({"shape": "trapezoidal", "top_width_m": 2, "depth_m": 1.5, "length_m": 10},
     "bottom_width_m not given: a trapezoidal section needs top_width_m, bottom_width_m, depth_m and length_m."),
    ({"shape": "trapezoidal", "top_width_m": 0, "bottom_width_m": 0, "depth_m": 1.5, "length_m": 10},
     "top_width_m and bottom_width_m are 0: a trapezoidal section needs"),
])
def test_concrete_volume_refuses_a_missing_or_zero_dimension_of_its_shape(given, said):
    r = CALCULATORS["concrete_volume"](**given)
    assert said in r["error"], r
    assert "volume_m3" not in r and "net_volume_m3" not in r


def test_concrete_volume_shape_picked_by_the_dimensions_given():
    # pi*(0.6/2)^2*3 = 0.848 m3 a pile; x 4 = 3.393. No shape named, no width:
    # a diameter makes it a cylinder.
    r = CALCULATORS["concrete_volume"](diameter_m=0.6, height_m=3, quantity=4)
    assert r["shape"] == "cylinder" and r["net_volume_m3"] == pytest.approx(3.393, abs=0.001)
    # ((1+0)/2*0.8)*10 = 4 m3: one width of 0 is a triangular section, taken.
    r = CALCULATORS["concrete_volume"](top_width_m=1, bottom_width_m=0, depth_m=0.8, length_m=10)
    assert r["shape"] == "trapezoidal" and r["net_volume_m3"] == pytest.approx(4.0, abs=0.001)


@pytest.mark.parametrize("inputs,shape,volume,taken_defaults", [
    ({"length_m": 10, "width_m": 5, "thickness_m": 0.2}, "rectangular", 10.0, ["shape", "quantity"]),  # 10 x 5 x 0.2
    # the shape read from the sizes is not the default rectangular, so it is not listed as one
    ({"diameter_m": 1, "height_m": 2}, "cylinder", 1.571, ["quantity"]),                               # pi x 0.5^2 x 2
])
def test_concrete_volume_lists_no_dimension_of_another_shape_as_a_default(inputs, shape, volume, taken_defaults):
    from app.lib.construction_formulas import run_calculation

    env = run_calculation("concrete_volume", inputs)
    assert env["status"] == "success" and env["result"]["shape"] == shape
    assert env["result"]["volume_m3"] == pytest.approx(volume, abs=0.001)
    taken = [row["parameter"] for row in env["result"].get("defaults_used") or []]
    assert taken == taken_defaults, taken


@pytest.mark.parametrize("given, said", [
    ({"length_m": 20, "width_m": 10, "depth_m": 0}, "depth_m is 0"),
    ({"length_m": 0, "width_m": 10, "depth_m": 3}, "length_m is 0"),
    ({"length_m": 20, "width_m": 0, "depth_m": 0}, "width_m and depth_m are 0"),
])
def test_excavation_volume_refuses_a_zero_dimension(given, said):
    r = CALCULATORS["excavation_volume"](**given)
    assert r["error"].startswith(said + ": an excavation needs length_m, width_m and depth_m"), r
    assert "bank_volume_m3" not in r


@pytest.mark.parametrize("bank", [600, 250])
def test_backfill_volume_refuses_an_excavation_of_0_and_takes_a_structure_of_0(bank):
    r = CALCULATORS["backfill_volume"](excavation_bank_m3=0, structure_volume_m3=0)
    assert r["error"].startswith("excavation_bank_m3 is 0"), r
    assert "void_volume_m3" not in r
    # bank - 0 = bank m3 void: nothing built, the whole excavation is refilled.
    r = CALCULATORS["backfill_volume"](excavation_bank_m3=bank, structure_volume_m3=0)
    assert r["void_volume_m3"] == pytest.approx(float(bank))


# ── rebar_weight / rebar_by_area ───────────────────────────────────────────

def test_rebar_weight_16mm():
    # unit mass = (pi/4)*(0.016)^2*7850 = 1.578 kg/m (matches BS 8666 table);
    # x12m x50 = 947.0 kg. 12 m is the length of one bar: a total length with
    # a number of bars is refused as two readings of one figure.
    r = CALCULATORS["rebar_weight"](bar_diameter_mm=16, length_per_bar_m=12, quantity=50)
    assert r["unit_mass_kg_m"] == pytest.approx(1.578, abs=0.002)
    assert r["total_mass_kg"] == pytest.approx(947.0, abs=0.5)
    assert "error" in CALCULATORS["rebar_weight"](bar_diameter_mm=16, total_length_m=12, quantity=50)


def test_rebar_weight_to_length_12_tonnes_y16():
    """Live A2-2: 12 t of Y16 → metres run, not a 1 m demo."""
    r = CALCULATORS["rebar_weight"](
        bar_diameter_mm=16, total_weight_kg=12000, mode="weight_to_length",
    )
    assert r.get("error") is None
    metres = r.get("metres_run") or r["total_length_m"]
    assert metres == pytest.approx(12000 / r["unit_mass_kg_m"], abs=1.0)
    assert metres > 1000


def test_rebar_by_area_one_way():
    # d=12 -> unit mass 0.888 kg/m; 1000/200 = 5 bars/m; 5*20*1 = 100 m; *0.888 = 88.8 kg.
    r = CALCULATORS["rebar_by_area"](area_m2=20, spacing_mm=200, bar_diameter_mm=12,
                                     both_ways=False)
    assert r["bars_per_m"] == pytest.approx(5.0, abs=0.001)
    assert r["total_mass_kg"] == pytest.approx(88.8, abs=0.3)


# ── earthwork ──────────────────────────────────────────────────────────────

def test_excavation_volume():
    # 20*10*3 = 600 bank; *1.25 = 750 loose.
    r = CALCULATORS["excavation_volume"](length_m=20, width_m=10, depth_m=3, bulking_factor=1.25)
    assert r["bank_volume_m3"] == pytest.approx(600.0, abs=0.01)
    assert r["loose_volume_m3"] == pytest.approx(750.0, abs=0.01)


def test_backfill_volume():
    # void = 600 - 200 = 400; *1.20 = 480 loose.
    r = CALCULATORS["backfill_volume"](excavation_bank_m3=600, structure_volume_m3=200,
                                       swell_factor=1.2)
    assert r["void_volume_m3"] == pytest.approx(400.0, abs=0.01)
    assert r["loose_backfill_needed_m3"] == pytest.approx(480.0, abs=0.01)


def test_cut_fill_balance_surplus():
    # 5000 - 3500 = 1500 surplus; loose 1500*1.25 = 1875.
    r = CALCULATORS["cut_fill_balance"](cut_volume_m3=5000, fill_volume_m3=3500,
                                        bulking_factor=1.25)
    assert r["balance_bank_m3"] == pytest.approx(1500.0, abs=0.01)
    assert r["status"] == "export_surplus"
    assert r["haul_loose_m3"] == pytest.approx(1875.0, abs=0.01)


def test_compaction_control_pass():
    # 1.90/2.00*100 = 95.0% -> pass at 95%.
    r = CALCULATORS["compaction_control"](field_dry_density=1.90, max_dry_density=2.00)
    assert r["compaction_percent"] == pytest.approx(95.0, abs=0.01)
    assert r["passed"] is True


def test_slope_fos_cohesionless():
    # tan(30)/tan(20) = 0.5774/0.3640 = 1.586.
    r = CALCULATORS["slope_fos_simple"](friction_angle_deg=30, slope_angle_deg=20)
    assert r["factor_of_safety"] == pytest.approx(1.586, abs=0.002)


def test_slope_fos_with_cohesion():
    # cohesive = 5/(18*3*sin20*cos20) = 5/17.355 = 0.288; + 1.586 = 1.874.
    r = CALCULATORS["slope_fos_simple"](friction_angle_deg=30, slope_angle_deg=20,
                                        cohesion_kpa=5, unit_weight_kn_m3=18, depth_m=3)
    assert r["cohesive_term"] == pytest.approx(0.288, abs=0.003)
    assert r["factor_of_safety"] == pytest.approx(1.874, abs=0.003)
