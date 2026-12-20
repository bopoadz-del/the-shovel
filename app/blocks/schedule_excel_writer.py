"""Schedule Excel Writer block — roadmap-named shim over app.lib.pm_excel.

The L2 Schedule Engine roadmap expected ``app/blocks/schedule_excel_writer.py``.
The platform's Excel rendering lives in ``app.lib.pm_excel`` (CPM workbook and
cost-loaded L2 schedule workbook). This block is a thin wrapper that exposes
the same capability under the roadmap name.
"""

import os
import shutil
import tempfile
from typing import Any, Dict, List, Optional

from app.core.universal_base import UniversalBlock


class ScheduleExcelWriterBlock(UniversalBlock):
    auto_validate = False
    name = "schedule_excel_writer"
    version = "1.0.0"
    description = "Write CPM or cost-loaded L2 schedule workbooks to Excel"
    layer = 3
    tags = ["domain", "construction", "schedule", "excel", "export"]
    requires = []

    default_config = {
        "output_dir": None,  # None -> tempfile
    }

    async def process(self, input_data: Any, params: Dict = None) -> Dict:
        """Write a schedule workbook.

        Modes:
          * ``cpm_output``: dict matching ``CPMOutput`` -> writes a CPM/Gantt sheet
            via ``app.lib.pm_computations.write_schedule_excel``.
          * ``activities``: list of cost-loaded activity dicts -> writes a full
            cost-loaded L2 schedule via ``generate_cost_loaded_schedule``.
        """
        params = params or {}
        data = input_data if isinstance(input_data, dict) else {}

        cpm_output = data.get("cpm_output") or params.get("cpm_output")
        activities = data.get("activities") or params.get("activities") or []
        meta = data.get("meta") or params.get("meta") or {}
        histogram = data.get("histogram") or params.get("histogram")

        base_dir = self.config.get("output_dir") or tempfile.gettempdir()
        own_dir: Optional[str] = None

        def own_folder() -> str:
            # Each export writes into a folder of its own: two exports at the
            # same moment must never write, or read back, the same file. It is
            # made only when a workbook is about to be written, so an export
            # that is refused leaves nothing behind.
            nonlocal own_dir
            os.makedirs(base_dir, exist_ok=True)
            own_dir = tempfile.mkdtemp(prefix="schedule_", dir=base_dir)
            return own_dir

        try:
            if cpm_output:
                from app.lib.pm_computations import write_schedule_excel
                from app.schemas.cpm import CPMOutput

                output = CPMOutput(**cpm_output) if isinstance(cpm_output, dict) else cpm_output
                hist = None
                if histogram:
                    from app.schemas.cpm import ResourceHistogram

                    hist = ResourceHistogram(**histogram) if isinstance(histogram, dict) else histogram
                # The Early Finish column steps one WORKING day back, so it
                # needs the project's declared week: from meta["working_week"],
                # the call's own work_weekdays/holidays, or the project's profile.
                from app.core.project_calendar import (
                    WorkingWeekError,
                    calendar_for_call,
                )

                try:
                    cpm_calendar = calendar_for_call(
                        meta.get("working_week"), meta, data, params)
                except WorkingWeekError as exc:
                    return {"status": "error", "error": str(exc)}
                path = os.path.join(own_folder(), "schedule.xlsx")
                written = write_schedule_excel(output, path, histogram=hist,
                                               calendar=cpm_calendar)
                return {
                    "status": "success",
                    "file_path": written,
                    "format": "cpm",
                }

            if activities:
                from app.lib.pm_excel import generate_cost_loaded_schedule

                project = meta.get("project", "Project")
                currency = meta.get("currency") or ""
                schedule_meta = {"project": project, "currency": currency}
                if meta.get("start_date"):
                    schedule_meta["start_date"] = meta["start_date"]
                if meta.get("cost_basis"):
                    schedule_meta["cost_basis"] = meta["cost_basis"]
                if meta.get("target_milestones"):
                    schedule_meta["target_milestones"] = meta["target_milestones"]
                # The project's declared working week sizes the weekly rows and
                # dates the milestones: from meta["working_week"], the call's own
                # work_weekdays/holidays, or the profile of the project it names.
                from app.core.project_calendar import (
                    WorkingWeekError,
                    calendar_for_call,
                )

                try:
                    calendar = calendar_for_call(
                        meta.get("working_week"), meta, data, params)
                except WorkingWeekError as exc:
                    return {"status": "error", "error": str(exc)}
                if calendar is not None:
                    schedule_meta["working_week"] = calendar.model_dump(mode="json")

                wb = generate_cost_loaded_schedule(schedule_meta, activities)
                path = os.path.join(own_folder(), "l2_schedule.xlsx")
                wb.save(path)
                return {
                    "status": "success",
                    "file_path": path,
                    "format": "l2_cost_loaded",
                    "sheets": wb.sheetnames,
                }

            return {"status": "error", "error": "Provide cpm_output or activities"}
        except Exception as exc:  # noqa: BLE001
            if own_dir:
                # the write failed part way: its folder goes with it
                shutil.rmtree(own_dir, ignore_errors=True)
            return {"status": "error", "error": f"Excel write failed: {exc}"}
