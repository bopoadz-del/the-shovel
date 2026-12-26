"""Cost-loaded L2 schedule + EVM workbook generators (formula-linked).

Matches the Anthropic / Kenya 200MW / Canada 1GW L2 exemplars:
  L2 Schedule        - CPM (ES/EF/LS/LF/float/critical) + cost per activity
  Cost Loading       - cost baseline / S-curve with cumulative =prev+curr
  Manpower Histogram - man-days = =Dur*Manpower
  Summary            - links to total cost, duration, critical count

EVM workbook (from PV/EV/AC + BAC):
  CV=EV-AC, SV=EV-PV, CPI=EV/AC, SPI=EV/PV, EAC=BAC/CPI, ETC=EAC-AC, VAC=BAC-EAC
  — all LIVE Excel formulas, so the client can audit performance, not pasted.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import openpyxl
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill

from app.lib.formula_registry import written_in_full
from app.lib.xlsx_cell_text import as_text, write_formula

_HDR_FILL = PatternFill("solid", fgColor="122B49")
_HDR_FONT = Font(bold=True, color="FFFFFF")
_TITLE = Font(bold=True, size=16)
_BOLD = Font(bold=True)
_INPUT = Font(color="0000FF")   # blue = inputs
_XREF = Font(color="008000")    # green = cross-sheet
_MONEY = "#,##0.00"


def _header(ws, row: int, labels: List[str]) -> None:
    for j, h in enumerate(labels, start=1):
        c = ws.cell(row=row, column=j, value=h)
        c.font, c.fill, c.alignment = _HDR_FONT, _HDR_FILL, Alignment(horizontal="center")


class ScheduleNetworkError(ValueError):
    """The CPM kernel refused the network (a loop, an unknown predecessor, a
    duration that is not a whole number of working days). The message is the
    kernel's own reason, so a caller can hand it to the user unchanged."""


def _activity_id(a: Dict[str, Any]) -> str:
    """An activity's id as the CPM kernel keys it (surrounding blanks off)."""
    return str(a.get("id") if a.get("id") is not None else "").strip()


def activity_links(a: Dict[str, Any]) -> Any:
    """An activity's links in the form the CPM kernel reads.

    A schedule built from rows (``schedule_rows.build_from_rows``) keeps each
    link's type and lag in ``links`` (``{"id", "type", "lag_days"}``) and only
    the bare ids in ``predecessors``; those typed links are the ones the
    built schedule was dated on, so they are carried with their type and
    lag. An activity with no ``links`` hands over its ``predecessors`` as
    given."""
    typed = a.get("links")
    if isinstance(typed, list) and typed:
        return [{"id": link.get("id"), "predecessor_id": link.get("predecessor_id"), "type": link.get("type"),
                 "lag": link.get("lag", link.get("lag_days"))}
                if isinstance(link, dict) else link for link in typed]
    return a.get("predecessors")


def _links_label(raw: Any) -> str:
    """The workbook's Preds cell: each link as the kernel reads it -- the
    predecessor id, its type when it is not FS, and its lag when it has one."""
    from app.agents.hats.planning.formulas.construction_formulas_planning import (
        _network_links,
    )

    out = []
    for link in _network_links(raw):
        lag = link.get("lag") or 0
        text = link["predecessor_id"]
        if link.get("type") and link["type"] != "FS":
            text += f" {link['type']}"
        if lag:
            text += f"{'+' if float(lag) > 0 else ''}{lag}"
        out.append(text)
    return ",".join(out)


def _cpm(activities: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, int]], int, List[str]]:
    """Forward/backward CPM pass for the workbook, by the ONE CPM kernel.

    The network is run through the calculation envelope: the registered
    ``cpm_network`` kernel (which calls ``pm_computations.compute_cpm``) is
    run by ``run_calculation``, so the workbook's dates and floats are the
    same numbers every other schedule path computes. Each activity's
    predecessors are handed to the kernel as given -- an id, a
    comma-separated string of ids, or a mapping with ``id`` and optional
    ``type`` (FS/SS/FF/SF) and ``lag`` -- so a typed or lagged link is
    scheduled as typed, not flattened to a string. There is no second
    forward/backward pass here.

    Returns ``({id: {es,ef,ls,lf,tf,critical}}, project_duration, order)``
    where ``order`` is the activities' own listed order and every id is
    keyed as the kernel keys it (see ``_activity_id``). A network the
    kernel cannot schedule raises ``ScheduleNetworkError`` carrying the
    kernel's own reason: a workbook is never written from numbers the
    kernel refused.
    """
    from app.lib.construction_formulas import run_calculation

    ids = [_activity_id(a) for a in activities]
    if not ids:
        return {}, 0, []
    network = [{"id": _activity_id(a), "name": str(a.get("name") or ""),
                "duration": a.get("duration") or 0,
                "predecessors": activity_links(a)}
               for a in activities]
    envelope = run_calculation("cpm_network", {"activities": network})
    result = envelope.get("result") if isinstance(envelope, dict) else None
    if (not isinstance(envelope, dict) or envelope.get("status") != "success"
            or not isinstance(result, dict)):
        reason = ((envelope.get("error") if isinstance(envelope, dict) else None)
                  or "the CPM kernel returned no result")
        raise ScheduleNetworkError(f"schedule network not computed: {reason}")
    rows = {str(r["id"]): r for r in result.get("activities") or []}
    missing = [i for i in ids if i not in rows]
    if missing:
        raise ScheduleNetworkError(
            "schedule network not computed: the CPM kernel returned no dates for "
            + ", ".join(missing))
    out = {i: {"es": rows[i]["early_start"], "ef": rows[i]["early_finish"],
               "ls": rows[i]["late_start"], "lf": rows[i]["late_finish"],
               "tf": rows[i]["total_float"], "critical": bool(rows[i]["is_critical"])}
           for i in ids}
    return out, int(result.get("project_duration") or 0), ids


def _add_working_days(start, n: int, calendar):
    """Calendar date ``n`` working days after ``start`` on the project's
    declared working week and holidays — used only when both a start date
    and a declared week are given."""
    return calendar.nth_working_day(start, n)


def _period_rows(calendar) -> Tuple[int, str]:
    """Working days per time-phased row and that row's name.

    A row is one of the project's own weeks (its declared working days) when a
    week is declared; without one there is no week to group by, so each row is
    one working day.
    """
    if calendar is None:
        return 1, "Working day"
    return calendar.days_per_week, "Week"


def time_phased_man_days(activities: List[Dict[str, Any]], calendar=None) -> Dict[str, Any]:
    """Man-days per period and their running total: the S-curve's figures.

    One function for the workbook's S-curve sheet and the schedule's answer.
    A period is one of the project's declared weeks, else one working day
    (``_period_rows``). An activity adds its headcount for each of its ES->EF
    days inside the period; a row with no headcount or no duration adds nothing
    here, and the caller says which rows those are. The last cumulative figure
    is the total man-days.
    """
    def neat(v: float) -> float:  # 9.9 and not 9.899999999999999, 107 and not 107.0
        v = round(v, 6)
        return int(v) if float(v).is_integer() else v

    cpm, proj, order = _cpm(activities)
    acts = {_activity_id(a): a for a in activities}
    period, period_name = _period_rows(calendar)
    rows: List[Dict[str, Any]] = []
    cum = 0
    for k in range(max(1, (proj + period - 1) // period)):
        w_start, w_end = k * period, k * period + period
        md = 0
        for i in order:
            # max(0, overlap): a period the activity does not span adds 0
            overlap = min(cpm[i]["ef"], w_end) - max(cpm[i]["es"], w_start)
            md += (acts[i].get("manpower", 0) or 0) * max(0, overlap)
        md = neat(md)
        cum = neat(cum + md)
        rows.append({"period": k + 1, "working_days": f"{w_start + 1}-{min(w_end, proj)}",
                     "man_days": md, "cumulative_man_days": cum})
    return {"period_name": period_name, "rows": rows}


def generate_cost_loaded_schedule(meta: Dict[str, Any], activities: List[Dict[str, Any]]):
    from app.core.project_calendar import declared_work_calendar, needs_working_week

    cpm, proj, order = _cpm(activities)
    # The project's declared working week (``meta["working_week"]``): it sizes
    # the weekly rows and dates the milestones. None is assumed.
    calendar = declared_work_calendar(meta.get("working_week"))
    period, period_name = _period_rows(calendar)
    acts = {_activity_id(a): a for a in activities}
    # An activity nobody gave a duration has none here. While one is open its
    # own dates, everyone's float and the project's duration are not known.
    unknown = [i for i in order if acts[i].get("duration") is None]
    ccy = meta.get("currency") or ""
    # Cost is only rendered when a real/indicative figure was supplied — a
    # schedule from a brief has no estimate, so we never show a fabricated
    # zero-cost column. Man-days (schedule-derived) carry the S-curve instead.
    has_cost = any(float(a.get("cost", 0) or 0) for a in activities)
    cost_label = meta.get("cost_basis") or "Cost"
    wb = openpyxl.Workbook()

    # ── L2 Schedule ─────────────────────────────────────────────────────────
    s = wb.active; s.title = "L2 Schedule"
    s["A1"] = f"L2 SCHEDULE — {meta.get('project', '')}"; s["A1"].font = _TITLE
    _header(s, 3, ["ID", "WBS", "Activity", "Dur", "Preds", "ES", "EF", "LS", "LF",
                   "Float", "Critical", f"Cost ({ccy})"])
    r = 4
    first = r
    for i in order:
        a, c = acts[i], cpm[i]
        # What the programme was given is written as words (as_text): an
        # activity name that starts with "=" is not a formula.
        as_text(s.cell(r, 1), i); as_text(s.cell(r, 2), a.get("wbs", "")); as_text(s.cell(r, 3), a.get("name", ""))
        as_text(s.cell(r, 4), a.get("duration")); as_text(s.cell(r, 5), _links_label(activity_links(a)))
        if not unknown:
            s.cell(r, 6, c["es"]); s.cell(r, 7, c["ef"]); s.cell(r, 8, c["ls"]); s.cell(r, 9, c["lf"])
            s.cell(r, 10, c["tf"]); s.cell(r, 11, "YES" if c["critical"] else "")
        cc = as_text(s.cell(r, 12), (a.get("cost", 0) if has_cost else None)); cc.font = _INPUT; cc.number_format = _MONEY
        r += 1
    s.cell(r, 3, "TOTAL").font = _BOLD
    tc = write_formula(s.cell(r, 12), f"=SUM(L{first}:L{r - 1})"); tc.font = _BOLD; tc.number_format = _MONEY
    total_cost_row = r
    s.cell(r + 2, 3, "Project Duration (days)").font = _BOLD
    s.cell(r + 2, 4, "not known" if unknown else proj).font = _BOLD

    # ── Progress baseline / S-curve (cumulative man-days, time-phased) ───────
    # The honest S-curve for a schedule is cumulative man-days over TIME, not
    # cost: man-days (crew x duration) are schedule-derived, whereas cost from a
    # brief would be fabricated. Cost is cumulated only when `has_cost`.
    cl = wb.create_sheet("Cost Loading")
    cl["A1"] = "PROGRESS BASELINE / S-CURVE (cumulative man-days)"; cl["A1"].font = _TITLE
    if calendar is None:
        cl["A2"] = needs_working_week("Weekly periods")
    phased = time_phased_man_days(activities, calendar)["rows"]
    n_periods = len(phased)
    _header(cl, 3, [period_name, "Working days", "Man-days", "Cumulative Man-days", "% Complete"])
    sfirst = 4
    sr = sfirst
    for row in phased:
        cl.cell(sr, 1, row["period"])
        cl.cell(sr, 2, row["working_days"])
        cl.cell(sr, 3, row["man_days"]).font = _INPUT
        cum = f"=C{sr}" if sr == sfirst else f"=D{sr - 1}+C{sr}"   # live cumulative
        write_formula(cl.cell(sr, 4), cum).number_format = "#,##0"
        last_cum = f"$D${sfirst + n_periods - 1}"
        write_formula(cl.cell(sr, 5), f"=IF({last_cum}=0,0,D{sr}/{last_cum})").number_format = "0%"
        sr += 1
    slast = sr - 1
    cl.cell(sr, 2, "TOTAL MAN-DAYS").font = _BOLD
    write_formula(cl.cell(sr, 3), f"=SUM(C{sfirst}:C{slast})").font = _BOLD
    # S-curve: cumulative man-days vs week — a real time-phased curve.
    scurve = LineChart(); scurve.title = "Progress S-Curve (cumulative man-days)"
    scurve.y_axis.title = "Man-days"; scurve.x_axis.title = period_name
    sdata = Reference(cl, min_col=4, min_row=3, max_row=slast)
    scats = Reference(cl, min_col=1, min_row=sfirst, max_row=slast)
    scurve.add_data(sdata, titles_from_data=True); scurve.set_categories(scats)
    cl.add_chart(scurve, "G3")

    # Cost baseline — only when a real/indicative cost was supplied.
    if has_cost:
        crow = sr + 3
        cl.cell(crow, 1, f"COST BASELINE ({cost_label}, {ccy}) — cumulative =prev+curr").font = _BOLD
        chrow = crow + 1
        _header(cl, chrow, ["ID", "Activity", f"{cost_label} ({ccy})", f"Cumulative ({ccy})"])
        cfirst = chrow + 1
        cr = cfirst
        for idx, i in enumerate(order):
            as_text(cl.cell(cr, 1), i); as_text(cl.cell(cr, 2), acts[i].get("name", ""))
            lk = write_formula(cl.cell(cr, 3), f"='L2 Schedule'!L{first + idx}"); lk.font = _XREF; lk.number_format = _MONEY
            cum = f"=C{cfirst}" if cr == cfirst else f"=D{cr - 1}+C{cr}"   # live cumulative
            write_formula(cl.cell(cr, 4), cum).number_format = _MONEY
            cr += 1

    # ── Manpower Histogram (man-days table + time-phased demand + chart) ────
    mp = wb.create_sheet("Manpower Histogram")
    mp["A1"] = "MANPOWER HISTOGRAM"; mp["A1"].font = _TITLE
    # Planned man-hours are shown beside the schedule-derived man-days whenever
    # the activities were planned in man-hours (BOQ-derived programmes are:
    # man-hours = quantity x norm). Both describe the same labour, so a reader
    # can reconcile them in the sheet -- Dur x Manpower x shift should equal the
    # planned man-hours, and a gap means the crew or duration was changed
    # without re-deriving. Column is omitted entirely when nothing carries
    # man-hours, so template-driven schedules look exactly as before.
    _has_mh = any(isinstance(a.get("manhours"), (int, float)) and a.get("manhours")
                  for a in acts.values())
    cols = ["ID", "Activity", "Dur", "Manpower", "Man-days"]
    if _has_mh:
        cols += ["Planned man-hours", "Shift (h a day)", "Man-hours (=Man-days x shift)"]
    _header(mp, 3, cols)
    rr = 4
    for i in order:
        a = acts[i]
        as_text(mp.cell(rr, 1), i); as_text(mp.cell(rr, 2), a.get("name", ""))
        as_text(mp.cell(rr, 3), a.get("duration")).font = _INPUT
        as_text(mp.cell(rr, 4), a.get("manpower", 0)).font = _INPUT
        write_formula(mp.cell(rr, 5), f"=C{rr}*D{rr}").number_format = "#,##0"   # man-days = Dur*Manpower
        if _has_mh:
            as_text(mp.cell(rr, 6), a.get("manhours", 0)).number_format = "#,##0"
            # The shift the activity was planned on, else the programme's; with
            # neither the cell stays empty and so does the check beside it.
            shift = a.get("shift_hours") or meta.get("hours_per_day")
            if shift:
                mp.cell(rr, 7, float(shift)).font = _INPUT
                write_formula(mp.cell(rr, 8), f"=E{rr}*G{rr}").number_format = "#,##0"
        rr += 1
    mp.cell(rr, 2, "TOTAL").font = _BOLD
    write_formula(mp.cell(rr, 5), f"=SUM(E4:E{rr - 1})").font = _BOLD
    if _has_mh:
        write_formula(mp.cell(rr, 6), f"=SUM(F4:F{rr - 1})").font = _BOLD
        write_formula(mp.cell(rr, 8), f"=SUM(H4:H{rr - 1})").font = _BOLD

    # Time-phased staffing demand: each activity contributes its manpower
    # on the days of its ES->EF window; each row (one project week, or one
    # working day when no week is declared) shows its busiest day.
    label_row = rr + 3
    mp.cell(label_row, 1, f"TIME-PHASED MANPOWER DEMAND (heads on the busiest day of each {period_name.lower()})").font = _BOLD
    hrow = label_row + 1
    _header(mp, hrow, [period_name, "Working days", "Manpower"])
    pfirst = hrow + 1
    pr = pfirst
    for k in range(n_periods):
        w_start, w_end = k * period, k * period + period
        # The heads on the period's busiest day, the one meaning of peak
        # manpower (pm_computations.peak_crew): crews that follow each other
        # inside a week are never on site together, so they are not added.
        demand = max((sum(
            (acts[i].get("manpower", 0) or 0) for i in order
            if cpm[i]["es"] <= day < cpm[i]["ef"]
        ) for day in range(int(w_start), int(min(w_end, proj)))), default=0)
        mp.cell(pr, 1, k + 1)
        mp.cell(pr, 2, f"{w_start + 1}-{min(w_end, proj)}")
        mp.cell(pr, 3, demand)
        pr += 1
    plast = pr - 1
    mp.cell(pr + 1, 1, "Peak Manpower").font = _BOLD
    write_formula(mp.cell(pr + 1, 3), f"=MAX(C{pfirst}:C{plast})").font = _BOLD
    hist = BarChart(); hist.type = "col"; hist.title = f"Manpower Histogram (demand per {period_name.lower()})"
    data = Reference(mp, min_col=3, min_row=hrow, max_row=plast)
    cats = Reference(mp, min_col=1, min_row=pfirst, max_row=plast)
    hist.add_data(data, titles_from_data=True); hist.set_categories(cats)
    mp.add_chart(hist, "J3" if _has_mh else "G3")

    # ── Milestones (phase completions + project completion) ──────────────────
    ms = wb.create_sheet("Milestones")
    ms["A1"] = "MILESTONES"; ms["A1"].font = _TITLE
    start_date = None
    if meta.get("start_date"):
        try:
            from datetime import date as _date
            start_date = _date.fromisoformat(str(meta["start_date"])[:10])
        except (ValueError, TypeError):
            start_date = None
    dated = start_date is not None and calendar is not None
    if start_date is not None and calendar is None:
        ms["A2"] = needs_working_week("Milestone dates")
    hdr = ["Milestone", "WBS", "Finish (working day)"]
    if dated:
        hdr.append("Finish Date")
    hdr.append("Critical")
    _header(ms, 3, hdr)
    # A phase completion is the latest-finishing activity within each WBS group.
    phase_end: Dict[str, str] = {}
    for i in order:
        w = str(acts[i].get("wbs", "")) or "(unassigned)"
        if w not in phase_end or cpm[i]["ef"] > cpm[phase_end[w]]["ef"]:
            phase_end[w] = i
    milestones = [
        (f"Complete: {w} — {acts[i].get('name', '')}", w, cpm[i]["ef"], cpm[i]["critical"])
        for w, i in phase_end.items()
    ]
    milestones.append(("PROJECT COMPLETION", "", proj, True))
    if unknown:  # no completion can be dated while a duration is open
        milestones = []
        week = f"; {ms['A2'].value}" if ms["A2"].value else ""
        ms["A2"] = f"Not dated: {len(unknown)} activities have no duration (see Summary)" + week
    milestones.sort(key=lambda m: m[2])
    mrow = 4
    for label, w, ef, crit in milestones:
        as_text(ms.cell(mrow, 1), label); as_text(ms.cell(mrow, 2), w); ms.cell(mrow, 3, ef)
        col = 4
        if dated:
            # ef counts the worked days, so the date a reader works until is
            # the LAST worked day (offset ef - 1), not the morning after.
            ms.cell(mrow, 4, _add_working_days(start_date, max(ef - 1, 0), calendar).isoformat()); col = 5
        ms.cell(mrow, col, "YES" if crit else "")
        mrow += 1
    # Target milestones extracted from the source RFP/BOD (document_engine),
    # shown alongside the computed completions so the gap is visible.
    targets = meta.get("target_milestones") or []
    if targets:
        trow = mrow + 2
        ms.cell(trow, 1, "TARGET MILESTONES (from source document)").font = _BOLD
        thdr = trow + 1
        _header(ms, thdr, ["Milestone", "Target Date"])
        tr = thdr + 1
        for t in targets:
            nm = t.get("name") or t.get("context") or "Target"
            dt = t.get("target_date") or t.get("date") or t.get("year") or ""
            as_text(ms.cell(tr, 1), str(nm)[:80]); as_text(ms.cell(tr, 2), str(dt))
            tr += 1
    ms.sheet_view.showGridLines = False

    # ── Summary ─────────────────────────────────────────────────────────────
    summ = wb.create_sheet("Summary")
    summ["A1"] = f"SCHEDULE SUMMARY — {meta.get('project', '')}"; summ["A1"].font = _TITLE
    summ["B3"] = "Project Duration (days)"; write_formula(summ["C3"], f"='L2 Schedule'!D{total_cost_row + 2}")
    summ["B4"] = "Total Man-days"
    # a total over a part of the work is not the programme's
    if unknown:
        summ["C4"] = "not known"
    else:
        write_formula(summ["C4"], f"='Manpower Histogram'!E{rr}")
    summ["B5"] = "Peak Manpower"; write_formula(summ["C5"], f"='Manpower Histogram'!C{plast + 2}")
    summ["B6"] = "Critical Activities"
    summ["C6"] = "not known" if unknown else sum(1 for i in order if cpm[i]["critical"])
    summ["B7"] = "Milestones"; summ["C7"] = len(milestones)
    if has_cost:
        summ["B8"] = f"Total {cost_label} ({ccy})"
        tcl = write_formula(summ["C8"], f"='L2 Schedule'!L{total_cost_row}")
        tcl.font = _XREF; tcl.number_format = _MONEY
    said = [str(line) for line in meta.get("assumptions") or []]
    said += list(dict.fromkeys(str(a["order_basis"]) for a in activities if a.get("order_basis")))
    said += [f"No duration given: {i} {acts[i].get('name', '')}".rstrip() for i in unknown]
    said += [f"Not in this programme: {rid} ({', '.join(why) or 'not built'})"
             for rid, why in (meta.get("not_built") or {}).items()]
    if said:
        summ["B10"] = "WHAT THIS RESTS ON"; summ["B10"].font = _BOLD
        for n, line in enumerate(said):
            as_text(summ.cell(11 + n, 2), line)
    summ.sheet_view.showGridLines = False
    return wb


def generate_evm_workbook(meta: Dict[str, Any], periods: List[Dict[str, Any]]):
    """EVM workbook: PV/EV/AC inputs per period; CV/SV/CPI/SPI/EAC/ETC/VAC as
    live formulas. BAC drives EAC/VAC."""
    bac = meta.get("bac", 0)
    ccy = meta.get("currency") or ""
    wb = openpyxl.Workbook()
    e = wb.active; e.title = "EVM"
    e["A1"] = f"EARNED VALUE MANAGEMENT — {meta.get('project', '')}"; e["A1"].font = _TITLE
    e["A2"] = "BAC (Budget at Completion):"
    bc = as_text(e["B2"], bac); bc.font = _INPUT; bc.number_format = _MONEY
    _header(e, 4, ["Period", f"PV ({ccy})", f"EV ({ccy})", f"AC ({ccy})",
                   "CV (EV-AC)", "SV (EV-PV)", "CPI (EV/AC)", "SPI (EV/PV)",
                   f"EAC ({ccy})", f"ETC ({ccy})", f"VAC ({ccy})"])
    r = 5
    for p in periods:
        as_text(e.cell(r, 1), p.get("period", ""))
        as_text(e.cell(r, 2), p.get("pv", 0)).font = _INPUT
        as_text(e.cell(r, 3), p.get("ev", 0)).font = _INPUT
        as_text(e.cell(r, 4), p.get("ac", 0)).font = _INPUT
        write_formula(e.cell(r, 5), f"=C{r}-D{r}").number_format = _MONEY          # CV = EV - AC
        write_formula(e.cell(r, 6), f"=C{r}-B{r}").number_format = _MONEY          # SV = EV - PV
        # A figure that would divide by zero is left blank, as the registered
        # calculator leaves it, and so is every figure worked from it.
        write_formula(e.cell(r, 7), f'=IF(N(D{r})=0,"",C{r}/D{r})').number_format = "0.000"    # CPI = EV / AC
        write_formula(e.cell(r, 8), f'=IF(N(B{r})=0,"",C{r}/B{r})').number_format = "0.000"    # SPI = EV / PV
        write_formula(e.cell(r, 9), f'=IF(N(G{r})=0,"",$B$2/G{r})').number_format = _MONEY      # EAC = BAC / CPI
        write_formula(e.cell(r, 10), f'=IF(I{r}="","",I{r}-D{r})').number_format = _MONEY      # ETC = EAC - AC
        write_formula(e.cell(r, 11), f'=IF(I{r}="","",$B$2-I{r})').number_format = _MONEY      # VAC = BAC - EAC
        for col in (2, 3, 4):
            e.cell(r, col).number_format = _MONEY
        r += 1
    e.sheet_view.showGridLines = False
    return wb
