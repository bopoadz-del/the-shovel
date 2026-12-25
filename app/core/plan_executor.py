"""Plan executor — Reasoning Engine Plan 5.

Runs an ExecutionPlan's steps against a ProjectSession. No AI: each step type
maps to a handler that calls a tested app/lib function (Plans 1/1b) or the
Plan-4 code generator, then writes the result into session.data.
"""

import json
from typing import Any
from datetime import date

from app.schemas.cpm import CPMInput
from app.schemas.execution_plan import (
    ExecutionPlan, PlanRunResult, PlanStep, StepResult,
)
from app.schemas.project_session import ProjectSession
from app.lib.pm_computations import (
    run_cpm, resource_histogram, gantt_data, compress_schedule,
)


class PlanExecutionError(Exception):
    """A step could not run (bad args, missing state)."""


# Keys generated code may pull from session.data. The LLM controls
# `from_session`, so anything outside this allowlist is silently skipped.
_FROM_SESSION_ALLOWLIST = {
    "cpm_results", "manpower", "gantt", "compressed", "activities",
}

# Bound for a single step's `output` snapshot so the DELIVER prompt stays sane.
_STEP_OUTPUT_LIMIT = 2000


def _summarize_output(value):
    """Return `value` for the StepResult, replacing it with a compact summary
    string when its JSON form is large."""
    if value is None:
        return None
    try:
        rendered = json.dumps(value, default=str)
    except Exception:                                     # noqa: BLE001
        return str(value)[:_STEP_OUTPUT_LIMIT]
    if len(rendered) <= _STEP_OUTPUT_LIMIT:
        return value
    return rendered[:_STEP_OUTPUT_LIMIT] + "… (truncated)"


def _require_cpm_input(session: ProjectSession) -> CPMInput:
    activities = session.data.get("activities")
    if not activities:
        raise PlanExecutionError(
            "No activities in the session — load a schedule first."
        )
    return CPMInput.model_validate({"activities": activities})


def _given_cpm_input(rows: Any) -> CPMInput:
    """The caller's own activity rows as CPM input. Each row carries ``id``,
    ``duration`` in working days (``duration_days`` is the same thing),
    ``predecessors`` as ids, and ``resources`` as ``{trade: headcount}`` or a
    list of ``{trade, count}``. A row that cannot be read is refused by its
    id and field; nothing is filled in for it."""
    if not isinstance(rows, list) or not rows:
        raise PlanExecutionError("activities must be a list of rows: id, name, duration, predecessors, resources")
    out = []
    for n, row in enumerate(rows, 1):
        if not isinstance(row, dict) or not str(row.get("id") or "").strip():
            raise PlanExecutionError(f"activity {n} has no id")
        rid = str(row["id"]).strip()
        duration = row.get("duration", row.get("duration_days"))
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or duration != int(duration) or duration < 0:
            raise PlanExecutionError(
                f"activity {rid}: duration must be a whole number of working days, not {duration!r}")
        resources = row.get("resources") or []
        if isinstance(resources, dict):
            resources = [{"trade": k, "count": v} for k, v in resources.items()]
        if not isinstance(resources, list) or not all(
                isinstance(r, dict) and str(r.get("trade") or "").strip()
                and isinstance(r.get("count"), (int, float)) and not isinstance(r.get("count"), bool)
                for r in resources):
            raise PlanExecutionError(
                f"activity {rid}: resources must give each trade with its headcount, "
                "as {trade: count} or a list of {trade, count}")
        preds = row.get("predecessors") or []
        if not isinstance(preds, list):
            raise PlanExecutionError(f"activity {rid}: predecessors must be a list of activity ids")
        out.append({
            "id": rid, "name": str(row.get("name") or ""), "duration": int(duration),
            "wbs_code": str(row.get("wbs_code") or row.get("wbs") or ""),
            "predecessors": [p if isinstance(p, dict) else {"predecessor_id": str(p)} for p in preds],
            "resources": [{"trade": str(r["trade"]).strip(), "count": float(r["count"])} for r in resources],
        })
    try:
        return CPMInput.model_validate({"activities": out})
    except Exception as exc:  # noqa: BLE001 -- the schema's own words name the row
        raise PlanExecutionError(f"activities could not be read: {exc}") from exc


def _iso(d):
    return d.isoformat() if d is not None else None


def _network_for(step, session) -> CPMInput:
    """The network a schedule step runs on: the caller's own activity rows
    when the step carries them, else the session's. Dates come only from a
    declared working week and a start date; without them the pass is in
    working days and session.data["dates_missing"] says what dates need."""
    from app.core.project_calendar import (
        WorkingWeekError, calendar_for_call, needs_working_week,
    )
    given = step.args.get("activities")
    cpm_input = _given_cpm_input(given) if given else _require_cpm_input(session)
    try:
        calendar = calendar_for_call(step.args, session.data)
    except WorkingWeekError as exc:
        raise PlanExecutionError(str(exc)) from exc
    start = step.args.get("project_start") or step.args.get("start_date")
    session.data["dates_missing"] = None
    if calendar is None:
        session.data["dates_missing"] = needs_working_week("calendar dates")
        return cpm_input
    if not start:
        session.data["dates_missing"] = "calendar dates need the project start date."
        return cpm_input
    try:
        return cpm_input.model_copy(update={
            "calendar": calendar, "project_start": date.fromisoformat(str(start))})
    except ValueError as exc:
        raise PlanExecutionError(f"start date {start!r} is not YYYY-MM-DD") from exc


class PlanExecutor:
    """Dispatches ExecutionPlan steps. Stateless — safe to reuse."""

    def __init__(self, code_block=None):
        """`code_block` is a FormulaExecutorV2Block (Plan 4). Constructed
        lazily on first use when not injected, so library-only plans need no
        LLM block."""
        self._code_block = code_block

    def _get_code_block(self):
        if self._code_block is None:
            from app.blocks.formula_executor_v2 import FormulaExecutorV2Block
            self._code_block = FormulaExecutorV2Block()
        return self._code_block

    async def run(
        self, plan: ExecutionPlan, session: ProjectSession
    ) -> PlanRunResult:
        results = []
        any_error = False
        for step in plan.steps:
            try:
                value = await self._run_step(step, session)
                results.append(StepResult(
                    type=step.type,
                    output_key=step.output_key,
                    status="success",
                    output=_summarize_output(value),
                ))
            except Exception as e:                       # noqa: BLE001
                any_error = True
                results.append(StepResult(
                    type=step.type,
                    output_key=step.output_key,
                    status="error",
                    error=str(e),
                ))
        if not any_error:
            status = "success"
        elif any(r.status == "success" for r in results):
            status = "partial"
        else:
            status = "error"
        return PlanRunResult(status=status, step_results=results)

    async def _run_step(self, step: PlanStep, session: ProjectSession):
        """Run one step. Returns the value written into session.data so the
        caller can record it on the StepResult."""
        handler = getattr(self, f"_step_{step.type}", None)
        if handler is None:
            raise PlanExecutionError(f"Unknown step type: '{step.type}'")
        return await handler(step, session)

    # ── library step handlers ────────────────────────────────────────────
    async def _step_compute_cpm(self, step, session):
        out = run_cpm(_require_cpm_input(session))
        value = out.model_dump(mode="json")
        session.data[step.output_key or "cpm_results"] = value
        return value

    async def _step_resource_histogram(self, step, session):
        given = step.args.get("activities")
        try:
            cpm_input = _given_cpm_input(given) if given else _require_cpm_input(session)
        except PlanExecutionError:
            if given:
                raise
            cpm_input = None
        except Exception:
            cpm_input = None
        if cpm_input is None:
            # Session activities came from generate_wbs (histogram-from-brief
            # plan), whose shape predates the CPM schema. Bridge them the same
            # way cost_load does, then express crews as a single General
            # resource so the synthetic-distribution path time-phases them.
            from pydantic import ValidationError  # noqa: F401 — clarity
            from app.lib.schedule_bridge import bridge_wbs_to_cost_loaded
            acts = (session.data.get("wbs") or {}).get("activities") \
                or session.data.get("activities") or []
            if not acts:
                raise PlanExecutionError(
                    "No activities in the session — run build_wbs first.")
            # The caller's crew or none: a crew not given is never filled in.
            bridged = bridge_wbs_to_cost_loaded(
                acts, crew_per_trade=step.args.get("crew_per_trade"))
            no_crew = [f"{b['id']} {b['name']}".strip()
                       for b in bridged if b.get("id") and b.get("manpower") is None]
            if no_crew:
                raise PlanExecutionError(
                    f"Workers per period are missing: no crew was given for "
                    f"{len(no_crew)} activities ({', '.join(no_crew)}). They need "
                    f"the crew per trade (crew_per_trade) or a crew size on each row.")
            cpm_input = CPMInput.model_validate({"activities": [
                {
                    "id": b["id"], "name": b["name"], "duration": b["duration"],
                    "wbs_code": b.get("wbs", ""),
                    "predecessors": [{"predecessor_id": p} for p in b["predecessors"]],
                    "resources": [{"trade": "General", "count": b["manpower"]}],
                }
                for b in bridged if b.get("id")
            ]})
        from app.core.project_calendar import calendar_for_call

        # The project's own working week sizes the periods; none is assumed.
        start_in = step.args.get("project_start") or session.data.get("project_start")
        out = run_cpm(cpm_input)
        try:
            calendar = calendar_for_call(step.args, session.data)
            hist = resource_histogram(
                out.results, cpm_input.activities,
                period_unit=step.args.get("period_unit") or "week",
                calendar=calendar,
                project_start=date.fromisoformat(str(start_in)) if start_in else None,
                hours_per_day=step.args.get("hours_per_day"),
            )
        except ValueError as exc:
            raise PlanExecutionError(str(exc)) from exc
        value = hist.model_dump(mode="json")
        session.data[step.output_key or "manpower"] = value
        session.data["manpower_from_given_activities"] = bool(given)
        return value

    async def _step_gantt(self, step, session):
        cpm_input = _network_for(step, session)
        try:
            out = run_cpm(cpm_input)
        except ValueError as exc:
            raise PlanExecutionError(str(exc)) from exc
        dated = {r.id: r for r in out.results}
        value = [{**b.model_dump(mode="json"),
                  "start": _iso(dated[b.id].early_start),
                  "finish": _iso(dated[b.id].last_worked_day)}
                 for b in gantt_data(out.results)]
        session.data[step.output_key or "gantt"] = value
        session.data["gantt_project_duration"] = out.project_duration
        return value

    async def _step_compress(self, step, session):
        """Take off each activity the working days the caller names and run
        the network again. The cuts are the caller's; none is proposed here."""
        reductions = step.args.get("reductions")
        if not isinstance(reductions, dict) or not reductions:
            raise PlanExecutionError(
                "compression needs reductions: the working days to take off each "
                "activity, as {activity id: days}")
        cuts = {}
        for rid, days in reductions.items():
            if isinstance(days, bool) or not isinstance(days, (int, float)) \
                    or days != int(days) or days < 0:
                raise PlanExecutionError(
                    f"reduction for {rid}: give a whole number of working days, not {days!r}")
            cuts[str(rid)] = int(days)
        cpm_input = _network_for(step, session)
        try:
            revised, days_saved = compress_schedule(cpm_input, cuts)
        except ValueError as exc:
            raise PlanExecutionError(str(exc)) from exc
        value = {
            "reductions": cuts,
            "baseline_duration": revised.project_duration + days_saved,
            "revised": revised.model_dump(mode="json"),
            "days_saved": days_saved,
        }
        session.data[step.output_key or "compressed"] = value
        return value

    # ── schedule-workflow step handlers (predefined reasoning) ───────────
    # These call the SAME blocks/libs the export endpoints call (one execution
    # surface), writing staged state into session.data / session.artifacts.
    async def _step_extract_document(self, step, session):
        """document_engine over RFP/BOD docs -> real lead times + milestones."""
        from app.lib.schedule_feed import extract_schedule_feed
        doc_ids = step.args.get("document_ids") or []
        lead_times, milestones = await extract_schedule_feed(doc_ids)
        session.data["procurement_lead_times"] = lead_times
        session.data["target_milestones"] = milestones
        value = {"lead_times": lead_times, "target_milestones": milestones}
        session.data[step.output_key or "schedule_feed"] = value
        return value

    async def _step_build_wbs(self, step, session):
        """generate_wbs, consuming any lead times/milestones the extract step
        staged. Writes the WBS + its activities into the session."""
        from app.containers.construction import ConstructionContainer
        params = {
            # Every arg the plan gave reaches the door; the keys below fill
            # what this step works out itself.
            **step.args,
            "brief": step.args.get("brief") or "",
            "target_count": step.args.get("target_count"),
            "project_type": step.args.get("project_type"),
            "start_date": step.args.get("start_date"),
            "user_message": step.args.get("user_message") or step.args.get("brief") or "",
            "duration_overrides": step.args.get("duration_overrides"),
            "procurement_lead_times": session.data.get("procurement_lead_times") or [],
            "target_milestones": session.data.get("target_milestones") or [],
            "project_id": step.args.get("project_id") or session.data.get("project_id"),
            "boq_items": step.args.get("boq_items"),
            "document_ids": step.args.get("document_ids"),
        }
        wbs = await ConstructionContainer().generate_wbs({}, params)
        # The engine refuses in its own words (what scope it needs). That is a
        # failed step, not a successful one with nothing in it: reported as a
        # success, the refusal vanished and only cost_load's "run build_wbs
        # first" was left to explain the empty schedule.
        if isinstance(wbs, dict) and wbs.get("status") == "error":
            raise PlanExecutionError(str(wbs.get("error") or "the work breakdown was not built"))
        session.data["wbs"] = wbs
        session.data["activities"] = wbs.get("activities") or []
        value = {
            "actual_count": wbs.get("actual_count"),
            "duration_days": (wbs.get("summary") or {}).get("total_duration_days"),
            "procurement_injected": wbs.get("procurement_injected"),
            "duration_overrides_applied": wbs.get("duration_overrides_applied") or [],
        }
        session.data[step.output_key or "wbs_summary"] = value
        return value

    async def _step_cost_load(self, step, session):
        """Bridge the WBS -> cost-loaded workbook. Builds + STAGES it (temp
        path + summary in session.data); does not expose it. render_artifact
        does the exposing — so a plan without render_artifact answers inline."""
        import os as _os, tempfile
        from app.lib.schedule_bridge import bridge_wbs_to_cost_loaded
        from app.lib.pm_excel import generate_cost_loaded_schedule, time_phased_man_days
        wbs = session.data.get("wbs") or {}
        acts = wbs.get("activities") or session.data.get("activities") or []
        if not acts:
            raise PlanExecutionError("no WBS activities staged — run build_wbs first")
        day_rate = step.args.get("day_rate")
        bridged = bridge_wbs_to_cost_loaded(
            acts, crew_per_trade=step.args.get("crew_per_trade"), day_rate=day_rate)
        meta = {"project": step.args.get("project_name") or "Project",
                "currency": step.args.get("currency") or ""}
        sd = step.args.get("start_date") or wbs.get("start_date")
        if sd:
            meta["start_date"] = sd
        if day_rate:
            meta["cost_basis"] = "Indicative Labor"
        milestones = session.data.get("target_milestones") or []
        if milestones:
            meta["target_milestones"] = milestones
        # The project's declared working week sizes the weekly rows and dates
        # the milestones: the step's own work_weekdays/holidays, else the week
        # the staged WBS was dated on, else the profile of the step's project.
        from app.core.project_calendar import WorkingWeekError, calendar_for_call
        try:
            calendar = calendar_for_call(
                step.args, wbs.get("working_week"), session.data)
        except WorkingWeekError as exc:
            raise PlanExecutionError(str(exc)) from exc
        if calendar is not None:
            meta["working_week"] = calendar.model_dump(mode="json")
        wb = generate_cost_loaded_schedule(meta, bridged)
        fd, path = tempfile.mkstemp(prefix="sched_plan_", suffix=".xlsx"); _os.close(fd)
        wb.save(path)
        # an activity with no headcount (no crew given, none on its row) or no
        # duration has no man-days: it is named, and neither the S-curve nor the
        # total is given over a part of the work. The total is the last figure of
        # the S-curve the answer prints beside it.
        no_crew = [a.get("name") or a.get("id") for a in bridged if a.get("manpower") is None]
        whole = not no_crew and all(a.get("duration") is not None for a in bridged)
        s_curve = time_phased_man_days(bridged, calendar) if whole else None
        total_mandays = s_curve["rows"][-1]["cumulative_man_days"] if whole else None
        summary = {
            "duration_days": (wbs.get("summary") or {}).get("total_duration_days"),
            "critical_count": (wbs.get("summary") or {}).get("critical_count"),
            "procurement_injected": wbs.get("procurement_injected", 0),
            "activities": wbs.get("actual_count") or len(acts),
            "total_man_days": total_mandays,
            "target_milestones": milestones,
            "duration_overrides_applied": wbs.get("duration_overrides_applied") or [],
            # the door's own rows with no duration: not scheduled, never counted as 0 days
            "unscheduled_activities": wbs.get("unscheduled_activities") or [],
            "unscheduled_reasons": wbs.get("unscheduled_reasons") or {},
            "scheduled_rows": (wbs.get("summary") or {}).get("scheduled_rows"),
            "schedule_problem": wbs.get("cpm_error"),
            "activities_without_crew": no_crew,
            # the S-curve the workbook draws, as figures
            "s_curve": s_curve,
        }
        session.data["schedule_workbook_path"] = path
        session.data["schedule_summary"] = summary
        session.data[step.output_key or "cost_load"] = summary
        return summary

    async def _step_render_artifact(self, step, session):
        """MATERIALIZE the staged workbook — expose it as a session artifact.
        Only included in a plan when the intent asks for a deliverable."""
        from app.schemas.project_session import Artifact
        path = session.data.get("schedule_workbook_path")
        if not path:
            raise PlanExecutionError("no staged workbook — run cost_load first")
        name = step.args.get("name") or "Schedule.xlsx"
        art = Artifact(name=name, path=path, type=step.args.get("type", "excel"))
        session.artifacts.append(art)
        value = {"name": name, "path": path, "type": art.type}
        session.data[step.output_key or "artifact"] = value
        return value

    async def _step_deliver(self, step, session):
        """Caller-handled delivery step (NO_AUTO_DISPATCH / needs_caller_render).

        Marks the plan as ready for the caller to materialize exports. Does
        not invent files — only records intent when an artifact was staged.
        """
        arts = list(getattr(session, "artifacts", None) or [])
        value = {
            "needs_caller_render": True,
            "artifact_count": len(arts),
            "artifacts": [
                {"name": getattr(a, "name", None), "path": getattr(a, "path", None)}
                for a in arts[:10]
            ],
        }
        session.data[step.output_key or "deliver"] = value
        return value

    async def run_cm_plan_steps(self, steps, session):
        """Execute MultiDomainPlanBuilder steps that PlanExecutor can handle.

        Construction-block steps that need files are skipped with
        ``status=skipped`` (not fabricated). ``needs_caller_render`` /
        ``dispatch=False`` steps map to ``render_artifact`` / ``deliver``
        handlers when the step_type matches.
        """
        from app.schemas.execution_plan import PlanStep

        results = []
        for raw in steps:
            step_type = raw.get("step_type") or (raw.get("params") or {}).get("action")
            if not step_type:
                results.append({"step_type": None, "status": "skipped", "reason": "no step_type"})
                continue
            if raw.get("needs_caller_render") or raw.get("dispatch") is False:
                handler = getattr(self, f"_step_{step_type}", None)
                if handler is None:
                    results.append({
                        "step_type": step_type,
                        "status": "needs_caller_render",
                        "reason": "NO_AUTO_DISPATCH — caller must materialize",
                    })
                    continue
                try:
                    pseudo = PlanStep(
                        type=step_type,
                        args=dict(raw.get("params") or {}),
                        description=raw.get("description") or "",
                    )
                    value = await handler(pseudo, session)
                    results.append({
                        "step_type": step_type,
                        "status": "success",
                        "output": value,
                    })
                except Exception as exc:  # noqa: BLE001
                    results.append({
                        "step_type": step_type,
                        "status": "error",
                        "error": str(exc),
                    })
                continue
            handler = getattr(self, f"_step_{step_type}", None)
            if handler is None:
                results.append({
                    "step_type": step_type,
                    "status": "skipped",
                    "reason": "no PlanExecutor handler — use ConstructionContainer.route",
                    "block": raw.get("block"),
                    "action": (raw.get("params") or {}).get("action"),
                })
                continue
            try:
                pseudo = PlanStep(
                    type=step_type,
                    args=dict(raw.get("params") or {}),
                )
                value = await handler(pseudo, session)
                results.append({
                    "step_type": step_type,
                    "status": "success",
                    "output": value,
                })
            except Exception as exc:  # noqa: BLE001
                results.append({
                    "step_type": step_type,
                    "status": "error",
                    "error": str(exc),
                })
        any_error = any(r.get("status") == "error" for r in results)
        any_ok = any(r.get("status") == "success" for r in results)
        if not any_error:
            status = "success"
        elif any_ok:
            status = "partial"
        else:
            status = "error"
        return {"status": status, "step_results": results}

    # ── code-generation step handler (delegates to Plan 4) ───────────────
    async def _step_generate_code(self, step, session):
        task = step.args.get("task")
        if not task:
            raise PlanExecutionError("generate_code step needs an args.task")
        variables = dict(step.args.get("variables") or {})
        # let generated code read prior session state when asked — but only
        # from known computed keys, since the LLM controls `from_session`
        for key in step.args.get("from_session", []):
            if key in _FROM_SESSION_ALLOWLIST and key in session.data:
                variables[key] = session.data[key]
        out = await self._get_code_block().process({
            "task": task, "variables": variables, "session": session,
        })
        if out.get("status") != "success":
            raise PlanExecutionError(
                out.get("error", "code generation failed")
            )
        session.data[step.output_key or "generated"] = out
        return out