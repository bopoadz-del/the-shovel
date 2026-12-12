# Sheet 1, the owner's final text, 10 Dec 2026 (verbatim as he sent it)

> **12 Dec 2026:** five lines below were changed to follow the owner's standing policy of 12 Dec (call C3: bulking_factor 1.25 and swell_factor 1.15 as multipliers, waste_percent 5 for 5 percent, and none of them assumed when not given). The rest is the 10 Dec text, unchanged. Changed: formula:backfill_volume, formula:concrete_volume, formula:diaphragm_wall_panel_volume, formula:excavation_volume, pit_dig_place_backfill. formula:concrete_volume was changed again the same day (P3, P6, P7): each shape's own sizes are required and a missing or 0 one is refused by name, and the rectangular shape and count of 1 taken when not given are stated. formula:backfill_volume was changed again the same day (P6, P7): a structure larger than the excavation is refused by name.

**Final sheet 1: 35 items (19 formulas, 4 knowledge, 9 skills, 3 chains). 31 are final as written; 4 are marked because their wording depends on the calculator.** This is edited from the text only; I did not open the code, so nothing here has been run through the calculators.

## What I changed
- **Removed (3):**
  - `package_cost_per_area` is dropped (no trap).
  - `monthly_values_to_delay_damages` is taken out (it builds the contract amount from a forecast).
  - `leed_points_estimate` moves to the design sheet.
- **`score_risk` and `contracts.c6`:** each now points at the other, so the fixed 1 to 25 score and "no score without the project's scales" no longer clash.
- **`cost_per_area`:** the two clauses that contradicted each other are rewritten as two cases.
- **`delay_range_to_damages_exposure`:** the purpose now promises what the figures show (mean and P80), and "seeded" is removed because no seed is passed.
- **FIDIC line:** both time-bars now say "from awareness".
- **`commercial.q1` and `q4`:** confusion lines put in the same voice as the contracts skills.
- **Untouched:** your seven approved lines, word for word as pasted.

## Marked: one calculator run each before switch-on
1. **`cost_per_area`:** my two-case wording is my reading of the old line and needs confirming against the code.
2. **`delay_range_to_damages_exposure`:** confirm the default run is repeatable, or add iterations and seed to step 3 and regenerate the figures.
3. **`generate_doc_number`:** unchanged, because the seven type codes can only be spelled out from the code's own table.
4. **`calendar_date_step`:** your approved wording; it is true only once the code takes plural units.

## Owed, not in this sheet
- **One chain to replace the one taken out:** damages total, then the contract's limit, then off the amount due. Its figures must come from the calculators, so I have not written it by hand.
- **Names used but not on this sheet:** `monte_carlo_cost_percentiles`, `validate_design_status` and the EVM calculator must already be approved elsewhere, or the lines that use them wait.
- **`enforce_critical_rules`:** AMENDED by the owner, 11 Dec ~12:30 AM his clock (relayed in the Advisor update of 10 Dec 14:21Z): the word "beside" in the purpose became "in the same text as", nothing else; the line below is that amended text. The calculator is not touched.

## MONEY (8)

```
- formula:break_even_point: Break-even quantity and revenue: fixed costs divided by the contribution per unit (price less variable cost per unit), with the smallest whole quantity that covers the fixed costs; when the price is not above the variable cost there is no break-even and it says so.
  not to be confused with formula:roi_calculator: roi_calculator gives the return of one gain against one cost; break_even_point gives the quantity at which income covers the fixed costs.

- formula:cost_plus_additions: Selling price from a cost plus the percentage additions a tender states (overheads, profit, risk), on_cost (each rate a share of the cost) or compounding (each rate a share of the running total), with the price on the other basis and the margin on the selling price; the rates and the basis are supplied, never assumed.
  not to be confused with formula:roi_calculator: roi_calculator gives the return of one gain against one cost; cost_plus_additions builds a selling price from a cost and stated percentage additions.

- formula:roi_calculator: Return on investment as a percentage of cost, (gain less cost) over cost, with the net profit; the gain is the whole amount returned, not the profit. A zero cost is refused.
  not to be confused with formula:break_even_point: break_even_point gives the quantity at which income covers fixed costs; roi_calculator gives the return of one gain against one cost.

- knowledge:evm_thresholds_and_traffic_lights: How to read CPI and SPI: their definitions, the traffic-light bands, TCPI and forecasting, to read after a performance index has been computed.

- knowledge:procurement.interim_payment_flow: The steps an interim payment passes through, from the registered payment request to the cost consultant's recommendation, the payment-certificate checklist and the payment advice; no payment advice is issued before the checklist has passed.

- skill:commercial.q1: Unit-rate consistency review before a bid goes in: line by line, what looks wrong in the rates and quantities, why, what to check and who owns it; internal consistency only, it says nothing of what the market pays and supplies no rate.
  not to be confused with skill:commercial.q4: q4 explains how a change is priced, from numbers given with their sources; q1 checks whether supplied rates and quantities hang together before a bid.

- skill:commercial.q4: Change pricing narrative: the pricing method the contract prescribes explained before the numbers, the numbers taken as given inputs with their sources, the exclusions and a hold-point line; it proposes no rate or markup.
  not to be confused with skill:commercial.q1: q1 checks whether supplied rates and quantities hang together before a bid; q4 explains how a change is priced, from numbers given with their sources.

- risk_cost_to_return: Return on an investment at a risk-adjusted cost: the cost is the 80th percentile of a three-point cost estimate, not its most likely value, and the gain is the whole amount returned, not the profit.
  step 0: formula:monte_carlo_cost_percentiles(low=400000, most_likely=460000, high=600000, iterations=10000, seed=7)
  step 1: formula:roi_calculator(gain=560000, cost=step 0's p80)
  gives: step 0 p80 = 525336.3; step 1 net_profit = 34663.7; step 1 roi_percent = 6.6
```

## CONTRACT (15)

```
- formula:delay_damages_daily: Delay damages per calendar day and their total over the days of delay (daily amount times days): 100 per day over 3 days gives a total of 300.00, while 100 per day over 0 days gives the daily amount and no total. Pass either a flat amount per day or a rate as a percent of the contract amount, FIDIC Sub-Clause 8.8.
  not to be confused with formula:interim_payment_to_date: That one gives the amount due on an interim payment certificate and takes no delay damages; this one gives the damages only. Taking the damages off an amount due is a separate step.
  not to be confused with formula:arithmetic_step: That one does one step on two values, such as taking the damages total off an amount due; this one gives the damages. This one applies no limit: its total is the daily amount times the days, so compare it with the limit of delay damages the contract states before using it.

- formula:enforce_critical_rules: Checks document text for one critical rule, an approval word (approve, approves, approved, approval) in the same text as a design word (design, drawing, package, review, consultant, architect, engineer, document), and gives the words to use instead (accepted, for comment, buy-off); the other critical rules are not checked and nothing is rewritten.
  not to be confused with formula:validate_design_status: validate_design_status checks one status word written on a design document against the allowed and forbidden statuses; enforce_critical_rules scans free text for the word approved in a design context.

- formula:generate_doc_number: The register number of a project document from its type and sequence number, by a fixed template per type: RFI, IR, JR, PR and WP with 4 digits; VO, RFM and DD with 3; NCR and PDN with 3 and the year when one is given; a type outside the list still gives a number, and it reads no register.

- formula:next_ncr_status: The next step of the non-conformance (NCR) workflow after a given status, in the fixed sequence RAISED, ACKNOWLEDGED, DISPOSITION_PROPOSED, DISPOSITION_REVIEWED, APPROVED, IMPLEMENTING, VERIFYING, CLOSED; after CLOSED there is no next step. It moves no status and knows the NCR sequence only.

- formula:score_risk: Risk score as probability times impact, each a whole-number rating from 1 to 5, out of 25, with its band: GREEN up to 4, AMBER 5 to 9, RED 10 and above; a rating, not money or time, and a rating off the 1 to 5 scale is refused.
  not to be confused with formula:monte_carlo_cost_percentiles: monte_carlo_cost_percentiles gives cost percentiles from three-point cost ranges; score_risk gives a 1 to 25 rating and its band from two 1 to 5 ratings, with no money.
  not to be confused with skill:contracts.c6: c6 builds the risk register and rates on the project's own scales, or marks a risk UNRATED; score_risk only multiplies two 1 to 5 ratings already given, and serves a register only where the project's scales are 1 to 5.

- knowledge:fidic_2017_administration: FIDIC 2017 contract administration in practice: document precedence, the Engineer's determinations, time and EOT grounds, taking-over and defects, measurement and payment, securities, suspension and termination, the Clause 20 claims time-bars (notice within 28 days and fully detailed claim within 84 days, both from awareness) and the DAAB. Delay damages are at a pre-agreed rate capped in the Contract Data. The contract governs.

- knowledge:procurement.change_management: The change-management cycle as states: Request for Modification raised, internal Back-up Sheet, Variation Settlement Recommendation, Employer's Instruction. The recommendation cannot proceed until the Back-up Sheet is attached with its cost, quality and schedule impacts assessed, and the instruction follows only an approved recommendation; approval roles Contract Administrator and Project Director. A general procurement pattern, not checked against a standard.

- skill:contracts.c1: Variation or extension-of-time notice in four lanes kept apart (fact chronology, entitlement, time, money), ending on the hold-point line; it invents no clause, date or amount and asserts no entitlement.
  not to be confused with skill:contracts.c2: c2 is the short notice letter under one named clause that reserves the position; c1 lays out the whole variation or delay case in four lanes.

- skill:contracts.c2: Contract notice letter under a named clause and its time limit: the evidenced facts with dates, what is reserved and what the recipient is asked to do, neutral and under 400 words; it asserts no entitlement and invents no date.
  not to be confused with skill:contracts.c1: c1 lays out the whole variation or delay case in four lanes; c2 is the short notice that reserves the position under one clause.

- skill:contracts.c3: Request for information: one question to the designer or engineer, with the documents and revisions cited, a proposed interpretation and the required-by date or UNKNOWN; never more than one question, never a design solution as if agreed.

- skill:contracts.c4: Change-event timeline: every dated event from the documents named, each with its source and marked trigger, response, background or consequence, in date order, with gaps flagged; no date is invented or inferred.
  not to be confused with skill:contracts.c5: c5 grades each statement's evidence before a conclusion; c4 puts the dated events in order.

- skill:contracts.c5: Evidence ledger: the statements offered split into single items, each typed (fact, document, inference, assumption, hearsay, missing) and rated for strength, each key gap a check with an owner; it does not conclude when the ledger says not yet.
  not to be confused with skill:contracts.c4: c4 puts the dated events in order; c5 grades each statement's evidence before a conclusion.

- skill:contracts.c6: Risk register with controls: each risk as event, cause and consequence, rated on the project's own scales or marked UNRATED, with a response, owner and due date; no numeric score where the project has not defined its scales.
  not to be confused with formula:score_risk: score_risk gives a 1 to 25 score from two 1 to 5 ratings supplied; c6 builds the register and gives no score where the project's scales are not defined.

- skill:contracts.c7: Contract clause map: the indexed contract searched by category (payment, variations, time, notices, disputes, insurance, warranty and defects, indemnity, liquidated damages, taking over), each hit with document, page and the clause's own heading, every category with no hit marked NOT FOUND; no clause number outside the index and no legal conclusion.

- delay_range_to_damages_exposure: Delay-damages exposure as a cost risk: the total at an optimistic, a most likely and a pessimistic number of days of delay, each by the same flat daily amount, then those three totals as one item's three-point range in a cost Monte Carlo, giving the mean and the P80 exposure. No cap is applied.
  step 0: formula:delay_damages_daily(amount_per_day=5000, days=10)
  step 1: formula:delay_damages_daily(amount_per_day=5000, days=25)
  step 2: formula:delay_damages_daily(amount_per_day=5000, days=60)
  step 3: formula:monte_carlo_cost_percentiles(low=step 0's total_amount, most_likely=step 1's total_amount, high=step 2's total_amount)
  gives: step 0 total_amount = 50000.0; step 1 total_amount = 125000.0; step 2 total_amount = 300000.0; step 3 mean = 158046.3721; step 3 p80 = 207094.8305
```

## BASE (12)

```
- formula:arithmetic_step: One step of add, subtract, multiply or divide on two values with their units; in a sum or difference the second value is put into the first one's unit when the unit table holds both as one kind by a scale alone; another kind, two named currencies, any other operator and a division by zero are refused, never guessed.
  not to be confused with formula:pe_unit_convert: pe_unit_convert changes one value from one unit to another and gives it; arithmetic_step combines two values and gives only the combined one.

- formula:backfill_volume: Backfill needed around a structure: the excavated volume less the structure's volume, and the loose volume to bring in once swell is allowed for (void times swell_factor, 1.15 for 15 percent). The swell factor is never assumed: without it the void is given and the loose volume is not. A factor below 1, or a structure larger than the excavation, is refused by name.
  not to be confused with formula:excavation_volume: excavation_volume gives the dug volume from the pit's dimensions; backfill_volume starts from that volume and subtracts the structure.

- formula:calendar_date_step: Gives the calendar days between two dates, or the date a whole number of days, weeks, months or years from a start date. The inputs go together in two forms only: start_date with end_date gives the days between them; start_date with a period count AND its period unit gives the end date. A duration already known in days is not passed to this calculator at all.

- formula:concrete_volume: Concrete volume of a rectangular element (length, width, thickness), a cylinder (diameter, height) or a trapezoid (top and bottom width, depth, length), times the count (1 if not given), plus waste_percent (5 for 5 percent). No shape named: rectangular, unless the sizes are another shape's. A needed size missing or 0 is refused by name. Waste is never assumed; 0.05 or waste_factor is refused.
  not to be confused with formula:excavation_volume: excavation_volume is the soil dug out of a pit or trench, with bulking to loose volume; concrete_volume is the concrete placed in an element.
  not to be confused with formula:backfill_volume: backfill_volume is the void left around a structure after it is built; concrete_volume is the structure's own concrete.

- formula:cost_per_area: A total cost divided by its area. A bare area number is taken in the caller's area unit (m2 when not given), which only labels the result; an area written with its own unit is put into m2 first and the result is per m2. A zero or negative area is refused.
  not to be confused with formula:unit_cost_total: unit_cost_total multiplies a quantity by its unit rate to give a total; cost_per_area divides a total by an area.

- formula:diaphragm_wall_panel_volume: Concrete volume of diaphragm wall panels: panel length x wall thickness x excavation depth per panel, times the number of panels, and that total with a fixed 1.10 tremie allowance.
  not to be confused with formula:concrete_volume: concrete_volume's waste is an input in percent (5 for 5 percent) and is never assumed; diaphragm_wall_panel_volume's allowance is a fixed 1.10 on the neat volume, not an input.

- formula:excavation_volume: In-situ (bank) volume of soil dug from a rectangular pit or trench, and the loose volume after bulking (bank times bulking_factor, 1.25 for 25 percent), for haulage and disposal. The factor is never assumed: without it only the bank volume is given and the result says the factor is needed; a figure below 1, or a bulking_percent, is refused with the factor form named.
  not to be confused with formula:backfill_volume: backfill_volume takes an excavated volume and the structure's volume and gives what must be filled back; excavation_volume gives what is dug out.
  not to be confused with formula:concrete_volume: concrete_volume is the concrete placed in an element, with a waste allowance, not soil removed.

- formula:pe_unit_convert: Converts one value between units of the same dimension (length, area, volume, force, pressure, mass, time, angle, temperature, ratios of these) and labour effort into working time; a conversion across dimensions is refused, and labour effort without the crew size and hours per day is asked for.
  not to be confused with formula:arithmetic_step: arithmetic_step combines two values; pe_unit_convert changes the unit of one value.
  not to be confused with formula:productivity_rate: productivity_rate gives output per man-hour from an output and the man-hours spent; pe_unit_convert turns man-hours into working time for a crew.

- formula:productivity_rate: Output per man-hour from an output quantity and the man-hours spent; with the crew size, also the crew-hours and the output per crew-hour, which without it are not computed and the crew size is asked for.
  not to be confused with formula:pe_unit_convert: pe_unit_convert turns man-hours into working time for a crew; productivity_rate gives output per man-hour.

- formula:tolerance_check: Whether a measured value lies within a specified value plus or minus its tolerances, with the deviation, the two limits and the margin left (negative when outside); the minus tolerance is the plus one when not given, and the specified value and tolerance are asked for, never assumed.
  not to be confused with formula:arithmetic_step: arithmetic_step gives only the difference of two values; tolerance_check also gives the limits and whether the measured value is within them.

- formula:unit_cost_total: A line extension: quantity times unit rate, rounded to two decimals.
  not to be confused with formula:cost_per_area: cost_per_area divides a total cost by an area; unit_cost_total multiplies a quantity by a rate.

- pit_dig_place_backfill: Earthwork round a footing: the bank volume dug from the pit, the footing's own concrete, and the backfill left once the footing is in, with the loose volume to bring in. The footing's net volume, not its volume with waste, is what takes up the pit.
  step 0: formula:excavation_volume(length_m=6, width_m=4, depth_m=1.5, bulking_factor=1.25)
  step 1: formula:concrete_volume(length_m=5, width_m=3, thickness_m=0.6, waste_percent=5, shape=rectangular, quantity=1)
  step 2: formula:backfill_volume(excavation_bank_m3=step 0's bank_volume_m3, structure_volume_m3=step 1's net_volume_m3, swell_factor=1.15)
  gives: step 0 bank_volume_m3 = 36.0; step 1 net_volume_m3 = 9.0; step 1 volume_with_waste_m3 = 9.45; step 2 void_volume_m3 = 27.0; step 2 loose_backfill_needed_m3 = 31.05
```
