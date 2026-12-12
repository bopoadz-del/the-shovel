"""A number format that drops digits (``:g``, ``%g``, ``:.Ng`` with N under
15) is allowed in app/ only at the sites listed here, none of which is read
back by code as a number. A new one fails this test: a figure that code reads
back is written with ``formula_registry.written_in_full``.

A site is listed by its file and its line text, so moving a line does not
fail the test; a changed line must be listed again, by hand, after reading
whether its text is read back."""
import re
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Text shown to a person or the model; no code reads a number back from it.
DISPLAY_ONLY = [
    ('app/agents/base/formulas/construction_formulas_planning.py', '"note": f"{value} {src} = {converted:.8g} {out[\'to_unit_read_as\']}" + (f" ({context})" if context else ""),'),
    ('app/agents/base/formulas/construction_formulas_planning.py', 'context = ", ".join(f"{CONVERSION_CONTEXT[k]} {v:g}" for k, v in out["context"].items())'),
    ('app/agents/base/formulas/construction_formulas_quantities.py', 'expr = f"{qty:g}*({expr})"'),
    ('app/agents/driver/render.py', 'shown = f"{value:,.2f}".rstrip("0").rstrip(".") if abs(value) >= 1000 else f"{value:g}"'),
    ('app/agents/driver/tools.py', 'bits.append(f"more than {p.lo:g}, up to {p.hi:g}" if getattr(p, "above_lo", False)'),
    ('app/agents/driver/tools.py', 'else f"{p.lo:g} to {p.hi:g}")'),
    ('app/agents/hats/contracts/formulas/construction_formulas_commercial.py', 'f"{pct:g}% of {_money(base)} = {_money(daily)} "'),
    ('app/agents/hats/contracts/formulas/construction_formulas_commercial.py', 'out["note"] += f" Over {n_days:g} days: {_money(total)}."'),
    ('app/agents/hats/design/formulas/construction_formulas.py', 'f"i_mm4={i_mm4:g} is too small to be mm4 -- a value this size is "'),
    ('app/agents/hats/design/formulas/construction_formulas.py', 'f"{i_beam_weight_t:g} t is not an area; pass steel_area_mm2."'),
    ('app/agents/hats/planning/formulas/construction_formulas_planning.py', '"error": f"The {label} must be greater than zero; {value:g} was given, so it cannot be used.",'),
    ('app/agents/hats/planning/formulas/construction_formulas_planning.py', 'f"{float(quantity):g} / {float(daily_production):g} = "'),
    ('app/agents/hats/planning/formulas/construction_formulas_planning.py', 'f"{results[\'duration\']:g} days"'),
    ('app/agents/hats/planning/formulas/construction_formulas_planning.py', 'f"{results[\'duration\']:g} × {results[\'crew_cost_per_day\']:g} = "'),
    ('app/agents/hats/planning/formulas/construction_formulas_planning.py', 'f"{results[\'total_cost\']:g}"'),
    ('app/agents/hats/planning/formulas/productivity_benchmarks.py', 'return value, f"{float(quantity):.10g} {quantity_unit} = {value:.10g} {row_unit}"'),
    ('app/agents/hats/procurement/formulas/construction_formulas.py', 'return f"{value + 0.0:,.12g}"'),
    ('app/agents/hats/qaqc/validation.py', 'span = (f"more than {lo:g} and at most {hi:g}" if above else f"between {lo:g} and {hi:g}")'),
    ('app/agents/hats/quantities/formulas/construction_formulas.py', 'f"total {total_r:.0f}{_cu} for {quantity_m3:g} m3."'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', '"proportions": f"{c:g}:{s:g}:{a:g}",'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'f"agg={agg_vol:.4g}."'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'f"dry={dry:.4g}; cement={cement_vol:.4g}, sand={sand_vol:.4g}, "'),
    ('app/agents/hats/quantities/formulas/construction_formulas_quantities.py', 'f"{unit_mass:.4f} kg/m; {mass_kg:g} kg / {unit_mass:.4f} "'),
    ('app/agents/hats/safety/formulas/construction_formulas_safety.py', 'f"The load {load:g} t exceeds the net capacity {net:g} t."'),
    ('app/agents/hats/safety/formulas/construction_formulas_safety.py', 'f"The load {load:g} t exceeds the net capacity {net:g} t."'),
    ('app/agents/runtime.py', 'lines.append(f"- `{expr}` is **{_derivation_figure(computed)}**, not {stated:,.10g}.")'),
    ('app/agents/runtime.py', 'return f"{round(num, 4):g}"'),
    ('app/agents/runtime.py', 'return f"{value:g}"'),
    ('app/blocks/validation_pipeline.py', 'f"({span:g} m / {depth:g} m) is physically implausible "'),
    ('app/blocks/validation_pipeline.py', 'f"{w:g} kN/m on a {depth*1000:.0f} mm deep section "'),
    ('app/containers/construction/boq.py', '+ "; ".join(f"{row[\'label\']} {row[\'value\']:g}%" for row in defaults_used) + "."'),
    ('app/containers/construction/documents.py', 'f"({pct:g}%). Not a drawing-to-drawing dimensional comparison."'),
    ('app/containers/construction/documents.py', 'f"As-built volume note from operator figures: planned {p_m3:g} m³ "'),
    ('app/containers/construction/documents.py', 'f"versus poured {a_m3:g} m³ — shortfall {shortfall:g} m³ "'),
    ('app/containers/construction/schedule.py', 'f"Access was given {days:g} calendar days after the Engineer "'),
    ('app/containers/construction/schedule.py', 'f"{rate:g}% × Contract Price × {days:g} calendar days. "'),
    ('app/containers/construction/schedule.py', 'rate_s = f"{rate:g}% of the Contract Price per calendar day" if rate else ('),
    ('app/lib/boq_schedule.py', 'f"{hours_per_day:g} h shift), rounded up to whole working days "'),
    ('app/lib/boq_schedule.py', 'out.append(f"{cat}: {manhours_per_unit[cat]:g} man-hours/unit, crew of {crew}")'),
    ('app/lib/construction_formulas.py', 'f"the request: {quantity:g} × {unit_rate:g} = {total:g}. "'),
    ('app/lib/construction_formulas.py', 'f"{expr} = {value:g}. No document was consulted."'),
    ('app/lib/construction_formulas_commercial.py', 'f"({count} × {length:g} × {width:g} × {depth:g} = {net_s} m³ net)."'),
    ('app/lib/construction_formulas_commercial.py', 'f"({pct:g}% of Accepted Contract Amount {cur} {base:,.2f})."'),
    ('app/lib/construction_formulas_commercial.py', 'f"({pct:g}% of Accepted Contract Amount {cur} {base:,.2f})."'),
    ('app/lib/construction_formulas_commercial.py', 'f"({pct:g}% of the Contract Price {cur} {base:,.2f})."'),
    ('app/lib/construction_formulas_commercial.py', 'f"({pct:g}% of the contract amount you gave, {prefix}{base:,.2f})."'),
    ('app/lib/construction_formulas_commercial.py', 'f"At {cur} {rate:g}/m³: {waste_s} × {rate:g} = {cur} {total:,.2f}."'),
    ('app/lib/construction_formulas_commercial.py', 'f"Plus {contingency_pct:g}% contingency: {cur} {total:,.2f}."'),
    ('app/lib/construction_formulas_commercial.py', 'f"The {label} is {pct:g}% of the Accepted Contract Amount."'),
    ('app/lib/construction_formulas_commercial.py', 'f"With {waste_pct:g}% waste: {_format_qty(with_waste)} m3."'),
    ('app/lib/construction_formulas_commercial.py', 'f"With {waste_pct:g}% waste: {net_s} × {factor:g} = {waste_s} m³."'),
    ('app/lib/construction_formulas_commercial.py', 'rate_txt = ", ".join(f"{float(r):g}%" for r in rates) or "the stated rate"'),
    ('app/lib/construction_formulas_planning.py', 'f"Duration = {float(qty):g} / {float(daily):g} = {dur_f:.2f} gang-days"'),
    ('app/lib/construction_formulas_quantities.py', 'f"Concrete volume including documented {pct:g}% waste: "'),
    ('app/lib/construction_formulas_quantities.py', 'f"{vol_s} m³ (net {net_s} × {factor:g})."'),
    ('app/lib/formula_registry.py', 'f"field {self.field_path!r} states {value:g}, outside what the calculator "'),
    ('app/lib/formula_registry.py', 'return f"from knowledge entry {self.entry_id} ({self.resolve().value:g})"'),
    ('app/lib/formula_registry.py', 'span = f"at most {hi:g}"'),
    ('app/lib/formula_registry.py', 'span = f"more than {lo:g}" if above_lo else f"at least {lo:g}"'),
    ('app/lib/formula_registry.py', 'span = f"more than {lo:g}, up to {hi:g}" if above_lo else f"{lo:g} to {hi:g}"'),
    ('app/lib/formula_registry.py', 'text = f"{number:.6g}"'),
    ('app/lib/pm_excel.py', 'cols += ["Planned man-hours", f"Man-hours @ {_hours_per_day:g}h (=Man-days x shift)"]'),
    # Refusal messages and notes of the owner's 12 Dec 2026 policy (percent,
    # factor and margin refusals, working notes): read, none is read back.
    ('app/agents/hats/planning/formulas/project_control.py', 'f"percent: write {float(value) * 100:g} for {float(value) * 100:g} percent.")}'),
    ('app/agents/hats/planning/formulas/project_control.py', 'man_hours_note = f"man-hours = crew-days x {persons:g} persons x {h:g} h = {man_hours:.1f}. "'),
    ('app/agents/hats/planning/formulas/project_control.py', 'return {"error": (f"{field} {float(value):g} reads as a fraction, and {field} is in "'),
    ('app/agents/hats/procurement/formulas/construction_formulas.py', 'f"percent: write {u * 100:g} for {u * 100:g} percent.")}'),
    ('app/agents/hats/procurement/formulas/construction_formulas.py', 'return {"error": (f"utilization_pct {u:g} reads as a fraction, and utilization_pct is in "'),
    ('app/agents/hats/procurement/formulas/construction_knowledge.py', 'f"the weights add to {total:g}: give weights in percent that add to 100; "'),
    ('app/agents/hats/procurement/formulas/construction_knowledge.py', 'as_percent = ", ".join(f"{name} {n * 100:g}" for name, n in numbers.items())'),
    ('app/agents/hats/procurement/formulas/construction_knowledge.py', 'bad.append(f"{rows[i].get(\'name\', i + 1)}\'s {criterion} is {number:g}")'),
    ('app/agents/hats/planning/formulas/project_control.py', 'f"contract value = {contract_value:,.2f}; advance {ap * 100:g}% = "'),
    ('app/agents/hats/planning/formulas/project_control.py', 'f"valuation; retention {rp * 100:g}% = {retention_total:,.2f} held "'),
    ('app/agents/hats/planning/formulas/project_control.py', 'return {"error": (f"weights add to {sum(wt):g}: give at least one weight of more than 0, "'),
    ('app/blocks/_knowledge.py', 'return f"{name} is in percent and must be 0 or more (given {v:g})"'),
    ('app/blocks/_knowledge.py', 'return (f"{name} {v:g} reads as a fraction, and {name} is in percent: "'),
    ('app/blocks/_knowledge.py', 'f"write {v * 100:g} for {v * 100:g} percent")'),
    ('app/blocks/_knowledge.py', 'return f"{name} must be more than 0 (given {v:g})"'),
    ('app/agents/hats/procurement/formulas/construction_knowledge.py', 'out_of_range.append(f"{name}\'s {criterion} score {score:g} is outside 0 to 100")'),
    ('app/agents/hats/quantities/formulas/construction_formulas.py', 'f"= direct × (1+{indirect_percent:g}%) / (1-{margin_percent:g}% margin on selling price); "'),
    ('app/agents/hats/quantities/formulas/construction_formulas.py', 'f"Material {material_cost:.2f}{_cu}/m3 × (1+{waste_percent:g}% waste) "'),
    ('app/agents/hats/quantities/formulas/construction_formulas.py', 'f"write {v * 100:g} for {v * 100:g} percent.")'),
    ('app/agents/hats/quantities/formulas/construction_formulas.py', 'return (f"{field} {v:g} reads as a fraction, and {field} is in percent: "'),
    ('app/agents/hats/quantities/formulas/construction_formulas_earthwork.py', 'f"({status}); loose to haul = |bal| x {factor:g} = {loose:.1f} m3."),'),
    ('app/agents/hats/quantities/formulas/construction_formulas_earthwork.py', 'return {"error": (f"bulking_factor {factor:g} is below 1: bulking_factor is the multiplier "'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'f"1:{s/c:g}:{a/c:g} mix on wet={wet}; "'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'f"percent: write {w * 100:g} for {w * 100:g} percent.")}'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'f"percent: write {w * 100:g} for {w * 100:g} percent.")}'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'formulas.append(f"Dry Volume × (1 + {waste_percent:g}/100) waste")'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'return {"error": (f"waste_percent {w:g} reads as a fraction, and waste_percent is in "'),
    ('app/agents/hats/quantities/formulas/construction_formulas_planning.py', 'return {"error": (f"waste_percent {w:g} reads as a fraction, and waste_percent is in "'),
    ('app/agents/hats/quantities/formulas/construction_formulas_quantities.py', 'working = f"x {float(length_per_bar_m):g} m x {qty} bars"'),
    ('app/agents/hats/quantities/formulas/construction_formulas_quantities.py', 'working = f"x {run:g} m run"'),
]

# Text code searches for in other text (a percent in a clause, a figure in an
# answer); it is matched as written, not read back as a number.
SEARCHED_IN_TEXT = [
    ('app/lib/construction_formulas_commercial.py', 'token = f"{float(percent):g}"'),
    ('app/lib/construction_formulas_commercial.py', 'token = f"{float(percent):g}"'),
    ('app/lib/construction_formulas_quantities.py', 'return f"{number:g}"'),
    ('app/lib/source_labels.py', 'rendered = f"{value:g}"'),
]

# A float rounded to a float inside arithmetic (strips float noise). No text
# is read back; left alone: no formula's arithmetic is touched here.
FLOAT_ROUNDING = [
    ('app/agents/base/formulas/construction_formulas_planning.py', 'return {"value_out": float(f"{out:.12g}"), "dimension": route, "context": used,'),
    ('app/blocks/sympy_reasoning.py', 'value = float(format(value, ".12g"))'),
    ('app/lib/construction_formulas.py', 'return float(format(value, ".12g"))'),
    ('app/lib/source_labels.py', 'return float(f"{number:.6g}")'),
]

_DROPS = re.compile(r"\{[^{}]*?:[<>=^]?[+\- ]?#?0?\d*[,_]?(?:\.(\d+))?g\}"
                    r"|%(?:\.(\d+))?g\b"
                    r"|format\([^)]*,\s*[\"'][^\"']*?(?:\.(\d+))?g[\"']\)")


def drops_digits(line: str) -> bool:
    """True when ``line`` holds a general-format spec that keeps fewer than 15
    significant digits (a bare ``g`` keeps six)."""
    for m in _DROPS.finditer(line):
        precision = next((g for g in m.groups() if g is not None), None)
        if precision is None or int(precision) < 15:
            return True
    return False


def sites(root: Path) -> Counter:
    found: Counter = Counter()
    for path in sorted((root / "app").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        for line in path.read_text(encoding="utf-8").splitlines():
            if drops_digits(line):
                found[(rel, line.strip())] += 1
    return found


def test_no_digit_dropping_format_outside_the_listed_sites():
    allowed = Counter(DISPLAY_ONLY + SEARCHED_IN_TEXT + FLOAT_ROUNDING)
    extra = sites(ROOT) - allowed
    assert not extra, (
        "a number format that drops digits, not listed as display only: "
        + "; ".join(f"{p}: {t}" for p, t in extra)
        + ". Write a figure code reads back with formula_registry.written_in_full.")


@pytest.mark.parametrize("line", [
    'x = f"{n:g} {u}"', 'x = f"{n:.6g}"', 'x = f"{n:,.12g}"', 'x = "%g" % n',
    'x = "%.8g" % n', 'x = float(format(v, ".12g"))', 'x = f"{n:>10g}"',
])
def test_a_digit_dropping_format_is_found(line):
    assert drops_digits(line)


@pytest.mark.parametrize("line", [
    'x = f"{n:.15g}"', 'x = f"{n:.17g}"', 'x = f"{n:.2f}"', 'x = f"{n} {u}"',
    'x = f"{written_in_full(n)} {u}"', 'x = "%.15g" % n', 'm.group("g")',
])
def test_a_full_or_fixed_format_is_not_flagged(line):
    assert not drops_digits(line)


@pytest.mark.parametrize("bad", ['return f"{n:g} {u}"', 'return "%.6g" % n'])
def test_a_new_site_in_a_scanned_tree_fails(tmp_path, bad):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "m.py").write_text(f"def f(n, u):\n    {bad}\n", encoding="utf-8")
    (tmp_path / "app" / "ok.py").write_text('def f(n):\n    return f"{n:.2f}"\n', encoding="utf-8")
    assert sites(tmp_path) == Counter({("app/m.py", bad): 1})
