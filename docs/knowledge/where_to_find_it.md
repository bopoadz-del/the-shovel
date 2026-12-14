# Where a project keeps each kind of figure (the LLM's source map)

This guidance has no figures in it. For each kind of figure it says which of
the project's own documents holds it, so the same teaching works on any
project that is loaded, with no new teaching.

## How to use it

**Every figure is the user's to change.** Every figure you use is a variable the user may replace at any time: one you derived, a bill rate, a market price, a Shovel golden norm or a general norm.
- Always show each figure with its source.
- When the user gives another figure, work the answer again with it and say what changed.
- If the user wants it kept, save it as their choice.

- Find the item first: the element, location or activity the question is about.
- Look in the project's documents where that kind of figure lives (table below).
- Use the most specific and most recent source. Cite it.
- **More than one figure for the same item, rate, norm or price:** never pick one
  silently. List each figure with its source (document, sheet or row, or the norm
  it comes from) and ask the user which one to use. Work out the answer only on
  the one the user chooses, or on each one side by side if the user asks.
- Only if no project document gives the figure: use the Shovel golden norms
  (the most trusted general source, cited simply as "Shovel golden norm"), then
  the other general norms
  (`knowledge:cost_buildup_norms`, or the market rate reference for the
  project's country), and say so.
- If nothing gives it, ask.
- The user's own figure always wins.

| Kind of figure | Where the project keeps it |
|---|---|
| Duration of an activity, including the shop drawing submission and approval for an item, and procurement lead times | the project's programme (baseline or latest update): the activity for that item |
| Whether a shop drawing or submittal is already done | the submittal register, daily reports, priority-issue lists and meeting minutes. Approved means no activity; under review means only the time left |
| Review period the contract allows | the contract (particular conditions / contract data) or the submittal procedure |
| Market price of a material (rebar a tonne, ready-mix a cubic metre, cement, aggregate) | the project's own priced bill or quotations first; then the dated market price file for the project's country (publisher and month); always say the month and the basis (ex-works or delivered, with or without VAT) |
| Rate for an item of work | the priced bill: the row for that item, by its own description and code |
| Output or productivity of a trade or plant | the project's own first: the programme (quantity ÷ duration of that activity), then actual output in the daily reports and progress records. If neither gives it: the general production rates per trade (`knowledge:productivity_norms_planning_defaults`), and say so |
| Working week, shift hours and holidays | the project profile, the contract, or the programme's calendar |
| Crews, plant and trucks on site | the daily reports |
| Quantities, total and done | the progress records (tracker, progress report) and the bill |
| Dimensions, thickness, grade, bar sizes | the drawings (sheet, revision, section), then the specification |
| Payment, retention, advance, damages, overheads and profit | the contract |
| Measurement rules | the bill's preamble and method of measurement |
| Contract terms, obligations and time bars | the contract data and the particular conditions |
| Design criteria, sizes and materials | the drawings, the specification and the design basis |
| Order dates, deliveries and supplier status | the procurement schedule, the purchase orders and the submittal register |
| Inspection and test results, and open non-conformances | the ITPs, the test reports and the NCR log |
| Safety requirements, incidents and permits | the HSE plan, the incident log and the permits |

## Working out a productivity from the project's own programme

The project's programme already carries the productivity it was planned on, so
work it out rather than look it up:

- From the programme activity for that work: its **quantity** (the activity, the
  bill or the progress record) and its **duration** (working days).
- Output a day = quantity ÷ duration.
- To get **man-hours**, also take the **manpower** on that activity: from the
  programme's resource loading, or from the daily reports (men of that trade on
  site). Then:
  - man-hours = manpower × hours a day × duration;
  - man-hours a unit = man-hours ÷ quantity.
  The formula `productivity_manpower_duration` works it out.
- If the programme gives no manpower and the daily reports do not either, give
  the output a day, and say the man-hours need the crew size.
- Compare it with the actual output from the progress record, if the user asks.

## Deriving rates from the project's own data

The project's own records already hold most of what a rate needs. Work it out
from them before using any norm:

| What | Worked out from |
|---|---|
| Quantity | the bill, the progress records |
| Time | the programme activity, or actual dates in the progress records and daily reports |
| Man-hours and crew | the daily reports' manpower on that work × hours × days, or the programme's resource loading |
| Output and productivity | quantity ÷ time; man-hours a unit = man-hours ÷ quantity |
| Plant | the daily reports' plant on that work × days |
| Price | the priced bill's rate for that item |

**The bill rate is a selling price, not a cost.** A priced bill holds the rate the
client pays, and that rate includes the contractor's overheads and profit. It is
not a market price and not the contractor's own cost.
- To get an **indicative cost**, remove the overheads and profit: cost = bill rate ÷ (one plus overheads and profit).
- Take the overheads and profit from the project's own contract first (for
  example, the percentage the contract data states for valuing variations).
- If the contract does not state one, use the Shovel golden norm or a reference
  figure, and say which.
- Always label the result "indicative cost, derived from the bill rate less
  overheads and profit", show the percentage removed and where it came from,
  and let the user change it.
