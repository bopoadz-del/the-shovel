"""Pydantic schemas for the CPM engine — Reasoning Engine Plan 1."""

from __future__ import annotations

from datetime import date, timedelta
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class DependencyType(str, Enum):
    FS = "FS"  # finish-to-start (default)
    SS = "SS"  # start-to-start
    FF = "FF"  # finish-to-finish
    SF = "SF"  # start-to-finish


class Dependency(BaseModel):
    predecessor_id: str
    type: DependencyType = DependencyType.FS
    lag: int = 0  # working days; may be negative


class WorkCalendar(BaseModel):
    """A project's working-day calendar. Monday=0 .. Sunday=6.

    The working week is the project's own and has no default: a calendar is
    only built from weekdays the project declared (``app.core.project_calendar``).
    """

    work_weekdays: List[int] = Field(min_length=1)
    holidays: List[date] = Field(default_factory=list)

    @field_validator("work_weekdays")
    @classmethod
    def _weekdays_in_a_week(cls, days: List[int]) -> List[int]:
        out_of_week = [d for d in days if not 0 <= d <= 6]
        if out_of_week:
            raise ValueError(
                f"work_weekdays {out_of_week} are not weekdays: Monday=0 .. Sunday=6")
        if len(set(days)) != len(days):
            raise ValueError(f"work_weekdays {days} name a weekday twice")
        return days

    @property
    def days_per_week(self) -> int:
        """Working days in one of this project's weeks."""
        return len(self.work_weekdays)

    def is_working(self, d: date) -> bool:
        return d.weekday() in self.work_weekdays and d not in self.holidays

    def nth_working_day(self, start: date, n: int) -> date:
        """Calendar date of the n-th working day (0-indexed); offset 0 is the
        first working day on or after `start`."""
        if n < 0:
            raise ValueError("nth_working_day: n must be >= 0")
        d = start
        while not self.is_working(d):
            d += timedelta(days=1)
        count = 0
        while count < n:
            d += timedelta(days=1)
            if self.is_working(d):
                count += 1
        return d

    def working_day_before(self, d: date) -> date:
        """The last working day strictly before ``d``."""
        d -= timedelta(days=1)
        while not self.is_working(d):
            d -= timedelta(days=1)
        return d

    def working_dates(self, start: date, count: int) -> List[date]:
        """The first ``count`` working dates on or after ``start``, in order."""
        dates: List[date] = []
        d = start
        while len(dates) < count:
            if self.is_working(d):
                dates.append(d)
            d += timedelta(days=1)
        return dates


class ResourceAssignment(BaseModel):
    trade: str
    count: float = 1.0  # crew size / headcount on the activity


class Activity(BaseModel):
    id: str = Field(min_length=1)
    name: str = ""
    duration: int = Field(ge=0)  # working days
    predecessors: List[Dependency] = Field(default_factory=list)
    wbs_code: str = ""
    resources: List[ResourceAssignment] = Field(default_factory=list)


class CPMResult(BaseModel):
    id: str
    name: str
    duration: int
    early_start_day: int
    early_finish_day: int
    late_start_day: int
    late_finish_day: int
    total_float: int
    free_float: int
    is_critical: bool
    early_start: Optional[date] = None
    early_finish: Optional[date] = None
    late_start: Optional[date] = None
    late_finish: Optional[date] = None
    #: The last day the activity is worked. ``early_finish`` is the working
    #: day AFTER that (the early-finish offset projected, EF+1), so a finish
    #: shown to a reader is this one. For an activity ending at offset 0 there
    #: is no worked day before it and it is ``early_finish``.
    last_worked_day: Optional[date] = None


class CPMInput(BaseModel):
    activities: List[Activity]
    project_start: Optional[date] = None
    #: The project's declared working week. It is needed only to turn
    #: working-day offsets into calendar dates, so it has no default: with a
    #: ``project_start`` and no calendar the pass refuses rather than assume
    #: a week (``app.core.project_calendar.MISSING_WORKING_WEEK``).
    calendar: Optional[WorkCalendar] = None
    #: Total-float band (working days) inside which a non-critical activity
    #: is reported as near-critical. A project or client choice, so it has no
    #: default: when it is not supplied no activity is labelled near-critical.
    near_critical_band_days: Optional[float] = Field(default=None, gt=0)


class CPMOutput(BaseModel):
    results: List[CPMResult]
    project_duration: int
    project_finish: Optional[date] = None
    #: The last day the project is worked: ``project_finish`` is the working
    #: day after it.
    project_last_worked_day: Optional[date] = None
    critical_path: List[str]
    critical_percentage: float
    #: ``None`` when no near-critical band was supplied (not computed);
    #: a list (possibly empty) when one was.
    near_critical: Optional[List[str]] = None
    near_critical_band_days: Optional[float] = None


class HistogramPeriod(BaseModel):
    index: int
    label: str
    total: float
    by_trade: Dict[str, float]
    # The busiest day's headcount inside this period: the measure
    # ``ResourceHistogram.peak_total`` takes over the whole span.
    peak_persons: float


class ResourceHistogram(BaseModel):
    period_unit: Literal["week", "month"]
    periods: List[HistogramPeriod]
    peak_total: float
    peak_period: str
    by_trade_totals: Dict[str, float]
    # None when the man-hours need a working day's hours nobody declared
    total_manhours: Optional[float] = None
    # crew x working days, summed; needs no hours per day
    total_man_days: Optional[float] = None


class GanttBar(BaseModel):
    id: str
    name: str
    start_day: int
    end_day: int
    is_critical: bool
