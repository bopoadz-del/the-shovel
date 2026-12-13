# Cost Build-up and Planning Norms: General Layer (KSA, 2025)

The platform's standing norms for pricing, resourcing and planning construction
work. A user should never have to type these. Use them whenever the project
documents and the user give no figure of their own.

## Order of priority, highest first

1. A figure the user gives in the conversation ("use SAR 3,000 a tonne").
   Re-price with it and say which figure changed.
2. The client's own rates (the company layer, added at deployment).
3. The project's own documents (bill rates, specification, drawings, programme).
4. These general norms.

## Rules for every answer that uses a norm

- **Declare every norm and rate used**, in a table: the item, the value, and
  the source ("general norm, cost_buildup_norms" or the KSA rate reference).
- **Each rate is the user's variable.** Say that any figure can be changed, and
  re-price on request.
- Market material and plant prices come from the KSA rate reference
  (construction_rates_gulf_ksa_2025 / construction_catalog_rates_ksa_2025).
  Use the **mid** rate unless the user asks for low or high.
- **Indirects and margin:** indirects go on the direct cost. Margin goes on the
  selling price: selling price = (direct + indirects) / (1 - margin).
- **A named row always carries its figure.** A row that is named in a table is
  never left blank.
- **A figure that cannot be found is asked for and marked missing**, never
  guessed.
- **The norms never become a code default.** Calculators require every input;
  the value is read here and passed in.

## 1. Reinforcement (rebar), per tonne

| Norm | Value |
|---|---|
| Steel | market mid rate (KSA reference) |
| Waste | 5% on steel |
| Fixing labour | 23 man-hours a tonne |
| Labour rate | SAR 31 an hour |
| Crane | 0.5 crane-hours a tonne at SAR 300 an hour |
| Indirects | 10% |
| Margin | 8% |

## 2. Formwork, per m2

| Norm | Value |
|---|---|
| Plywood shutters | SAR 95 a m2, written off over 6 uses |
| Scaffold / props | SAR 1.2 a m2 a day, on a 7-day cycle |
| Labour | 0.8 man-hours a m2 at the skilled carpenter's market day rate (KSA reference), on the reference's own shift hours |
| Crane placing | SAR 180 an hour, placing 40 m2 an hour |
| Indirects | 10% |
| Margin | 8% |

## 3. Structural concrete, per m3 (site batched)

| Norm | Value |
|---|---|
| Cement | 400 kg at SAR 370 a tonne (sulfate-resisting below ground) |
| Aggregate | 1,900 kg at SAR 45 a tonne |
| Water | 180 litres at SAR 12 a m3 |
| Plasticiser | 4 litres at SAR 6 a litre |
| Plant | SAR 35 |
| Labour | SAR 40 |
| Placing | SAR 10 |
| Power | SAR 5 |
| Waste | 3% |
| Indirects | 10% |
| Margin | 8% |

## 4. Blinding and nominal mixes

| Norm | Value |
|---|---|
| Blinding mix | **1:3:6** (cement : sand : aggregate) by volume, nominal mix, mixed on site |
| Blinding thickness | read from the drawing; where the drawing is silent, 75 mm |
| Dry volume factor | 1.54 (dry materials for 1 m3 of wet concrete) |
| Waste | 5% |
| Cement bulk density | 1,440 kg a m3; one bag is 50 kg |
| Blinding width | the excavation width at formation level (from the drawing or the excavation design) |

## 5. Waterproofing (membrane)

| Norm | Value |
|---|---|
| Material | market mid rate for waterproofing (KSA reference) |
| Rolls | 10 m2 a roll |
| Laps and waste | 10% |
| Gang output | 60 m2 a day |
| Gang cost | SAR 1,300 a day |
| Plant | 10% of labour |

## 6. Earthworks

| Norm | Value |
|---|---|
| Measurement (CESMM4 Class E) | excavation, filling and disposal are measured as the net volume in place; bulking is priced in the rate and never added to the measured quantity |
| Bulking factor, excavated soil | 1.25 (for haulage loads only) |
| Excavator output | 600 m3 a day (one 10-hour shift) |
| Dump truck | 20 m3 a load, 8 loads a truck a day |
| Backfill | the excavated volume less the volume of the structure (outside envelope) |

## 7. Lifting (cranes)

| Norm | Value |
|---|---|
| Lift | 3 t bundles |
| Cycle | 20 minutes a lift |
| Utilisation | 70% |
| Shift | one 10-hour shift a day, 26 working days a month |
| Crane hire | market monthly rate for a mobile crane (KSA reference) |
| Operator | market day rate, 26 days a month |
| Mobilisation | SAR 20,000 a crane |
| Demobilisation | SAR 15,000 a crane |

## 8. Site supervision and staff

| Norm | Value |
|---|---|
| Supervisors | 1 for every 2,000 m3 of concrete, and 1 for every 400 t of steel |
| HSE officers | 1 for every 4 supervisors |
| Document controllers | 1 for every 10 staff |
| Site office | SAR 1,500 a person a month |
| Transport | SAR 900 a person a month |
| Office set-up | SAR 60,000 |

## 9. Electrical installation in culverts (crew outputs, m2 of culvert floor a day)

| Activity | m2 a day |
|---|---|
| Brackets and trays | 60 |
| Cable pulling | 40 |
| Terminations | 80 |
| Testing | 120 |

Culvert floor area = the culvert length × its internal width, taken from the
bill or the drawing. The activities run one after the other.

## 10. Progress measurement, box culvert structure

| Element | Weight |
|---|---|
| Raft (base slab) | 40 |
| Level 1 walls | 35 |
| Level 1 roof | 25 |

## 11. Planning

| Norm | Value |
|---|---|
| Shop drawings (rebar) | 25 days from the start, before rebar fixing can start |
| Shift | 10 hours, unless the daily report or the user says otherwise |
| Contractor's cost | 92% of the value of work (an 8% margin), for cash-flow forecasts |

## 12. Subcontract tender evaluation (default)

| Norm | Value |
|---|---|
| Price score | lowest price ÷ the tenderer's price × 100 |
| Weights | price 60, technical 40 |
| Ranking | highest weighted score first |
