# Cost Build-up and Planning Norms: General Layer

The values below are the general layer. They hold for ANY project, in any
country, and are never edited for one project. A currency printed beside a figure
is the one it was published in (2025 prices), a citation only: the figure is
stated in the currency the user asks for, or else the project's, never converted.

The platform's standing norms for pricing, resourcing and planning construction
work. A user should never have to type these. Use them whenever the project
documents and the user give no figure of their own.

Every figure below carries its source. A row is either a Shovel golden norm or
a row of a live reference file (named, with the arithmetic where the figure is
worked out from it), a formula's own factor, the project's documents, or the
owner (named, with the date).

Figures with no source are not taught: the model works them out from the
project's documents, uses a Shovel golden norm or a reference row, or asks.

## Order of priority, highest first

1. A figure the user gives in the conversation (their own price for a tonne of steel, for example).
   Re-price with it and say which figure changed.
2. The client's own rates (the company layer, added at deployment).
3. The project's own documents (bill rates, specification, drawings, programme).
4. **The Shovel golden norms**: every figure from the platform's encoded courses
   (rates, productivities, factors and worked rate analyses), cited simply as
   "Shovel golden norm". They are the most trusted general source.
5. These general norms: the LAST place to look, used only when the project's own documents do not give the figure.

## Rules for every answer that uses a norm

- **More than one figure for the same thing** (two bill rates, a project figure
  against a golden norm, a golden norm against these norms): list every one with
  its source and let the user choose. Never pick one silently.
- **Declare every norm and rate used**, in a table: the item, the value, and
  the source ("general norm, cost_buildup_norms" or the market rate reference).
- **Each rate is the user's variable.** Say that any figure can be changed, and
  re-price on request.
- Market material and plant prices come from the market rate reference
  (construction_benchmark_rates_2025 / construction_catalog_rates_2025).
  Where the reference gives low, mid and high, list all three with their
  source and let the user choose; never pick one silently.
- **Indirects and margin:** indirects go on the direct cost. Margin goes on the
  selling price: selling price = (direct + indirects) / (1 - margin).
- **A named row always carries its figure.** A row that is named in a table is
  never left blank.
- **A figure that cannot be found is asked for and marked missing**, never
  guessed.
- **The norms never become a code default.** Calculators require every input;
  the value is read here and passed in.

Course currency is written "cu". A golden norm in cu is stated in the currency the user asks for, or else the project's, the figure unchanged.

## 1. Reinforcement (rebar), per tonne

| Norm | Value | Source |
|---|---|---|
| Steel | market rate: low, mid and high listed, the user chooses | construction_catalog_rates_2025, rebar row (the market rate reference) |
| Steel | 2,600 cu a tonne | Shovel golden norm |
| Waste | 5% to 10% on steel: both ends listed, the user chooses | productivity_norms_planning_defaults, rebar waste and laps allowance 5 to 10% |
| Waste | 10% on steel | Shovel golden norm |
| Fixing labour | 23 man-hours a tonne | productivity_norms_planning_defaults, rebar fixing typical 350 kg a day on an 8-hour shift: 8 ÷ 0.35 = 22.9 |
| Fixing labour | 90 man-hours a tonne | Shovel golden norm |
| Labour rate | steel fixer day rate: helper, skilled and master listed, the user chooses; an hour is the day rate ÷ the shift hours | construction_catalog_rates_2025, steel fixer row |
| Labour rate | 4.1 cu an hour | Shovel golden norm |
| Crane | 2 crane-hours a tonne | Shovel golden norm |
| Indirects | 18% on the direct cost | Shovel golden norm |
| Margin | 15% on the selling price (÷ 0.85) | Shovel golden norm |

## 2. Formwork, per m2

| Norm | Value | Source |
|---|---|---|
| Plywood shutters | 55 cu a m2 | Shovel golden norm |
| Plywood write-off | over 6 uses | Shovel golden norm |
| Scaffold / props | 2.15 cu a m2 a day, on a 10-day cycle | Shovel golden norm |
| Labour | 0.8 man-hours a m2 | productivity_norms_planning_defaults, formwork to slabs typical 10 m2 a day on an 8-hour shift: 8 ÷ 10 = 0.8 |
| Labour | 9 man-hours a m2 | Shovel golden norm |
| Labour rate | carpenter day rate: helper, skilled and master listed, the user chooses; an hour is the day rate ÷ the shift hours | construction_catalog_rates_2025, carpenter row |
| Labour rate | 4.1 cu an hour | Shovel golden norm |
| Crane placing | 134.6 cu an hour, placing 30 m2 an hour | Shovel golden norm |
| Indirects | 18% on the direct cost | Shovel golden norm |
| Margin | 15% on the selling price (÷ 0.85) | Shovel golden norm |

## 3. Structural concrete, per m3

| Norm | Value | Source |
|---|---|---|
| Cement content | 400 kg | Shovel golden norm |
| Cement, sulfate-resisting (below ground) | SAR 320 to 420 a tonne: the range listed, the user chooses | construction_benchmark_rates_2025, cement (sulfate resistant) 320 to 420 a tonne |
| Waste | 3% | Shovel golden norm |
| Placing labour | 6.5 man-hours a m3 at 4.1 cu an hour | Shovel golden norm |
| Indirects | 18% on the direct cost | Shovel golden norm |
| Margin | 15% on the selling price (÷ 0.85) | Shovel golden norm |

## 4. Blinding and nominal mixes

| Norm | Value | Source |
|---|---|---|
| Blinding thickness | read from the drawing | the project's drawings |
| Dry volume factor | 1.54 (dry materials for 1 m3 of wet concrete) | formula concrete_mix_proportions, the factor it uses |
| Cement bag | 50 kg | construction_benchmark_rates_2025, cement (50 kg bag) |
| Nominal mix for blinding | 1:3:6 | owner, 13 Dec 2026 |
| Blinding width | the excavation width at formation level (from the drawing or the excavation design) | the project's drawings |

## 5. Waterproofing (membrane)

| Norm | Value | Source |
|---|---|---|
| Material | market rate for waterproofing: low, mid and high listed, the user chooses | construction_catalog_rates_2025, waterproofing row |

## 6. Earthworks

| Norm | Value | Source |
|---|---|---|
| Measurement | follow the method of measurement named in the project's bill preamble. Under CESMM4 Class E (and most civil methods) excavation, filling and disposal are measured as the net volume in place; bulking is priced in the rate and never added to the measured quantity | the project's bill preamble |
| Bulking factor, excavated soil | 1.25 (for haulage loads only) | formulas excavation_volume and cut_fill_balance, bulking factor input |
| Backfill | the excavated volume less the volume of the structure (outside envelope) | the project's drawings |

## 7. Lifting (cranes)

| Norm | Value | Source |
|---|---|---|
| Crane hire | market monthly rate for a mobile crane | construction_catalog_rates_2025, mobile crane row |
| Operator | crane operator day rate: helper, skilled and master listed, the user chooses | construction_catalog_rates_2025, crane operator row |

## 8. Planning

| Norm | Value | Source |
|---|---|---|
| Shift | 9.5 hours | construction_catalog_rates_2025, its stated shift |
| Shift | 8 hours | productivity_norms_planning_defaults, the shift its daily outputs are on |

The working week, the shift hours and the holidays come first from the project:
the project profile, the contract, or the programme's calendar
(`knowledge:where_to_find_it`). The general shifts above apply only when none of
these gives one, and are declared as general norms. When they apply, the two
shifts are both sourced: show both and let the user choose, unless the daily
report or the user gives the shift.
