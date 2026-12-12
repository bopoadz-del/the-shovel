"""Owner's ruling 12 Dec (seat run on PR 963, CP5 and CP18), "A for both":

- A percentage on a factor input (a multiplier whose range starts at 1) is
  read as 1 plus that share only when the % sign is written: "25%" is 1.25.
  A bare 25 is still refused, and the refusal names the form that would be
  read (25% reads as the factor 1.25). A share input (a range within 0 to 1)
  keeps reading "25%" as 0.25, and its bare 25 is refused naming 25%.
- A list input on the working sheet names the user's numbers by pointer
  (given ids, earlier step ids); code fetches each number from the sheet,
  and the exit check follows each pointer. A number typed into the list is
  still the model's own.

Every figure below is invented for the test."""
import pytest

from app.agents.driver import sheet as ws
from app.lib import formula_registry as fr


def _factor_input():
    spec = fr.get("mobilization_cost_estimate")
    return spec.name, fr.parameters(spec)["remote_area_factor"]


def _share_input():
    spec = fr.get("cut_fill_balance")
    return spec.name, fr.parameters(spec)["bulking_factor"]


def _read(name, key, value):
    read = fr.normalise_inputs(name, {key: value})
    refusals = [r for r in read.refusals() if r.get("parameter") == key]
    # values() hands a refused input back as supplied; only an accepted one
    # is a value the formula runs on.
    return (None if refusals else read.values().get(key)), refusals


# --- the % sign on a factor ---------------------------------------------------

@pytest.mark.parametrize("written,factor", [("15%", 1.15), ("15 %", 1.15), ("40%", 1.4),
                                            ("2.5%", 1.025)])
def test_a_percentage_written_with_its_sign_reads_as_the_factor(written, factor):
    name, p = _factor_input()
    assert fr._is_factor(p)
    value, refusals = _read(name, p.name, written)
    assert refusals == []
    assert value == pytest.approx(factor)


@pytest.mark.parametrize("bare,factor", [(15, 1.15), (40, 1.4)])
def test_a_bare_figure_on_a_factor_is_refused_and_the_percent_form_is_named(bare, factor):
    name, p = _factor_input()
    value, refusals = _read(name, p.name, bare)
    assert value is None
    assert [r["reason"] for r in refusals] == ["out_of_range"]
    assert refusals[0]["percent"] == {"written": f"{bare}%", "factor": pytest.approx(factor),
                                      "reads": "factor"}


@pytest.mark.parametrize("written", ["100%", "150%", "250%"])
def test_a_percentage_of_a_hundred_or_more_on_a_factor_is_not_read(written):
    # 100% or more says either the uplift or the whole; it is not guessed.
    name, p = _factor_input()
    value, refusals = _read(name, p.name, written)
    assert value is None and refusals


def test_a_bare_share_below_one_on_a_factor_gets_no_percent_hint():
    name, p = _factor_input()
    _value, refusals = _read(name, p.name, 0.15)
    assert refusals and "percent" not in refusals[0]


def test_a_factor_written_as_a_factor_is_unchanged():
    name, p = _factor_input()
    value, refusals = _read(name, p.name, 1.15)
    assert refusals == [] and value == pytest.approx(1.15)


# --- a share input is unchanged -----------------------------------------------

def test_a_percentage_on_a_share_input_still_reads_as_the_share():
    name, p = _share_input()
    assert not fr._is_factor(p)
    value, refusals = _read(name, p.name, "25%")
    assert refusals == [] and value == pytest.approx(0.25)


@pytest.mark.parametrize("bare,share", [(25, 0.25), (12.5, 0.125)])
def test_a_bare_figure_on_a_share_input_is_refused_and_the_percent_form_is_named(bare, share):
    name, p = _share_input()
    value, refusals = _read(name, p.name, bare)
    assert value is None
    assert refusals[0]["reason"] == "out_of_range"
    assert refusals[0]["percent"] == {"written": f"{bare:g}%", "factor": pytest.approx(share),
                                      "reads": "share"}


@pytest.mark.parametrize("bulking,named", [(25, "25% reads as the share 0.25"),
                                           (30, "30% reads as the share 0.3")])
def test_the_sheet_refusal_names_the_percent_form(bulking, named):
    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {
        "givens": [{"id": "g1", "value": 14500, "unit": "m3"},
                   {"id": "g2", "value": 9800, "unit": "m3"},
                   {"id": "g3", "value": bulking, "unit": "-"}],
        "plan": [{"id": "s1", "entry": "formula:cut_fill_balance", "output": "balance_bank_m3",
                  "inputs": {"cut_volume_m3": "g1", "fill_volume_m3": "g2",
                             "bulking_factor": "g3"}}]})
    assert problems == []
    step = ws.run_step(s, "s1", "c1")["steps"][0]
    assert step["status"] == "failed"
    assert named in step["error"]


# --- lists name the user's numbers by pointer -----------------------------------

_DURATIONS = [[10, 20, 12, 25, 18, 35], [4, 7, 5, 9, 8, 14]]


def _durations_sheet(low, likely, high, checked=True, figures=(10, 20, 12, 25, 18, 35)):
    givens = [{"id": f"g{i}", "value": v, "unit": "days"}
              for i, v in enumerate(figures, start=1)]
    s = ws.new_sheet("t-1", "q")
    s, problems = ws.apply_update(s, {"givens": givens, "plan": [
        {"id": "s1", "entry": "formula:monte_carlo_percentiles", "output": "p80",
         "inputs": {"low": low, "most_likely": likely, "high": high}}]})
    assert problems == []
    if checked:
        for g in s["givens"]:
            g["checked"] = "user"
    return s


@pytest.mark.parametrize("figures", _DURATIONS)
def test_a_list_of_given_ids_is_fetched_from_the_sheet(figures):
    s = ws.run_step(_durations_sheet(["g1", "g2"], ["g3", "g4"], ["g5", "g6"], figures=figures),
                    "s1", "c1")
    step = s["steps"][0]
    assert step["status"] == "done", step.get("error")
    assert step["inputs"]["low"] == [float(figures[0]), float(figures[1])]
    assert step["inputs"]["high"] == [float(figures[4]), float(figures[5])]


@pytest.mark.parametrize("figures", _DURATIONS)
def test_the_exit_check_follows_each_pointer_in_a_list(figures):
    lists = (["g1", "g2"], ["g3", "g4"], ["g5", "g6"])
    s = ws.run_step(_durations_sheet(*lists, figures=figures), "s1", "c1")
    assert ws.rests_quantities(s, "s1") == []  # every number is the user's, checked
    unchecked = ws.run_step(_durations_sheet(*lists, checked=False, figures=figures), "s1", "c1")
    assert sorted(n for n, _u in ws.rests_quantities(unchecked, "s1")) == sorted(figures)


@pytest.mark.parametrize("typed", [11, 9])
def test_a_number_typed_into_a_list_stays_the_models_own(typed):
    s = ws.run_step(_durations_sheet([typed, "g2"], ["g3", "g4"], ["g5", "g6"]), "s1", "c1")
    assert s["steps"][0]["status"] == "done"
    assert [n for n, _u in ws.rests_quantities(s, "s1")] == [typed]


@pytest.mark.parametrize("low,named", [(["g1", "g9"], ("low item 2", "g9")),
                                       (["s7", "g2"], ("low item 1", "s7"))])
def test_a_list_pointer_to_nothing_fails_the_step_and_says_which(low, named):
    s = ws.new_sheet("t-1", "q")
    s, _problems = ws.apply_update(s, {"givens": [
        {"id": f"g{i}", "value": v, "unit": "days"}
        for i, v in enumerate([10, 20, 12, 25, 18, 35], start=1)], "plan": [
        {"id": "s1", "entry": "formula:monte_carlo_percentiles", "output": "p80",
         "inputs": {"low": low, "most_likely": ["g3", "g4"], "high": ["g5", "g6"]}}]})
    step = ws.run_step(s, "s1", "c1")["steps"][0]
    assert step["status"] == "failed"
    assert all(word in step["error"] for word in named)


@pytest.mark.parametrize("figures", _DURATIONS)
def test_a_list_typed_in_full_is_unchanged(figures):
    low, likely, high = figures[0:2], figures[2:4], figures[4:6]
    s = ws.run_step(_durations_sheet(low, likely, high, figures=figures), "s1", "c1")
    assert s["steps"][0]["inputs"]["low"] == [float(v) for v in low]
    assert sorted(n for n, _u in ws.rests_quantities(s, "s1")) == sorted(figures)
