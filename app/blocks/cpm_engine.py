"""CPM Engine block — roadmap-named shim over app.lib.pm_computations.

The L2 Schedule Engine roadmap expected ``app/blocks/cpm_engine.py``. The real
forward/backward pass, float, and critical-path logic lives in
``app.lib.pm_computations.run_cpm``. This block is a thin wrapper that
exposes the same capability under the roadmap name.
"""

from typing import Any, Dict, List, Optional

from app.core.universal_base import UniversalBlock


class CPMEngineBlock(UniversalBlock):
    auto_validate = False
    name = "cpm_engine"
    version = "1.0.0"
    description = "Critical Path Method engine: ES/EF/LS/LF, total/free float, critical path"
    layer = 3
    tags = ["domain", "construction", "schedule", "cpm", "critical-path"]
    requires = []

    # No working week is configured here: the project declares its own
    # (``work_weekdays`` / ``holidays`` on the call, or the project profile's
    # ``working_week``). Without one the network still runs in working days,
    # and calendar dates are refused naming what is missing.

    async def process(self, input_data: Any, params: Dict = None) -> Dict:
        """Run CPM over an activity network.

        Accepts either:
          * a raw ``CPMInput`` dict (recommended): ``{"activities": [...]}``
          * a list of activity dicts in ``input_data`` / ``params["activities"]``
        """
        params = params or {}
        data = input_data if isinstance(input_data, dict) else {}

        activities = data.get("activities") or params.get("activities") or []
        if not activities:
            return {"status": "error", "error": "No activities provided"}

        project_start = data.get("project_start") or params.get("project_start")

        from app.lib.pm_computations import parse_near_critical_band
        band_in = data.get("near_critical_band_days")
        if band_in is None:
            band_in = params.get("near_critical_band_days")
        try:
            band = parse_near_critical_band(band_in)
        except ValueError as exc:
            return {"status": "error", "error": str(exc)}

        try:
            from app.core.project_calendar import WorkingWeekError, calendar_for_call
            from app.lib.pm_computations import run_cpm
            from app.schemas.cpm import Activity, CPMInput

            try:
                cal = calendar_for_call(params, data)
            except WorkingWeekError as exc:
                return {"status": "error", "error": str(exc),
                        "needs_input": ["work_weekdays"]}
            cpm_activities = [
                Activity(**a) if isinstance(a, dict) else a for a in activities
            ]
            cpm_input = CPMInput(
                activities=cpm_activities,
                project_start=project_start,
                calendar=cal,
                near_critical_band_days=band,
            )
            output = run_cpm(cpm_input)
            return {
                "status": "success",
                "project_duration": output.project_duration,
                "project_finish": output.project_finish.isoformat()
                if output.project_finish
                else None,
                "project_last_worked_day": output.project_last_worked_day.isoformat()
                if output.project_last_worked_day
                else None,
                "critical_path": output.critical_path,
                "critical_percentage": output.critical_percentage,
                "near_critical": output.near_critical,
                "near_critical_band_days": output.near_critical_band_days,
                "results": [r.model_dump() for r in output.results],
            }
        except Exception as exc:  # noqa: BLE001
            return {"status": "error", "error": f"CPM computation failed: {exc}"}
