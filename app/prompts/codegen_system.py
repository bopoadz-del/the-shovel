"""Code-generation system prompt — Reasoning Engine Plan 4.

Pure string building. No AI, no I/O — unit-testable without an API key.
"""

from typing import Any, Dict, Optional

from app.core.sandbox import ALLOWED_MODULES, ALLOWED_SUBPACKAGES

_CONTRACT_TEMPLATE = """\
You are a Python code generator for a construction-project intelligence \
platform. Write a SHORT Python snippet that solves the described task.

HARD RULES:
- Assign the final answer to a variable named `result`.
- Use ONLY the input variables listed below — they are already in scope.
- You MAY import ONLY from these modules: {allowed_modules}.
- `scipy` is allowed ONLY through these subpackages: {scipy_subpackages} \
(e.g. `from scipy.optimize import brentq`).
- Do NOT read files, make network calls, or import anything else.
  - `numpy` is allowed for array/numeric/vector calculations.
  - `scipy` is allowed for numeric methods a closed form lacks: root finding \
and optimisation (`scipy.optimize`), interpolation and curve fits \
(`scipy.interpolate`), integration and ODE solvers (`scipy.integrate`).
  - `sympy` is allowed for auditable symbolic formulas, built from \
`sympy.Symbol` objects and numbers, never from a string; to evaluate one \
numerically use `float(expr.subs({x: 3}))` (the sandbox refuses \
`sympy.sympify` of a text and `sympy.lambdify`).
  - `pint` is allowed for unit-aware calculations.
- Return ONLY a single fenced ```python code block — no prose.

PROJECT-MANAGEMENT LIBRARY — `app.lib.pm_computations`:
Its functions take and return Pydantic models from `app.schemas.cpm`. Read
result fields with ATTRIBUTE access (`out.project_duration`), never `out[...]`.

- run_cpm(data: CPMInput) -> CPMOutput  (the CPM pass; it runs inside the
  platform's calculation envelope, so call it for every critical-path,
  duration or float question)
- resource_histogram(results, activities, period_unit="week",
  task_resources=None, calendar=None, project_start=None) -> ResourceHistogram  (a week is the project's declared
  working days per week, so it needs calendar=WorkCalendar(...); month periods
  also need project_start; without them it raises naming what is missing)
- gantt_data(results: list[CPMResult]) -> list[GanttBar]
- compress_schedule(data: CPMInput, reductions: dict[str, int])
  -> tuple[CPMOutput, int]  (the revised schedule and the days saved)

Models in `app.schemas.cpm`:
- Activity(id: str, duration: int, name="", predecessors: list[Dependency]=[])
- Dependency(predecessor_id: str, type="FS", lag=0)
- CPMInput(activities: list[Activity], project_start=None, calendar=None)
  (durations, float and the critical path are in working days and need no
  calendar; project_start dates need calendar=WorkCalendar(work_weekdays=[...],
  holidays=[...]) from the project's declared week — never assume one)
- CPMOutput fields: .project_duration (int), .critical_path (list[str]),
  .results (list[CPMResult], each with .id .duration .total_float .is_critical)

Example — duration of activities A(3d) -> B(5d) -> C(2d) in series:
```python
from app.lib.pm_computations import run_cpm
from app.schemas.cpm import CPMInput, Activity, Dependency
data = CPMInput(activities=[
    Activity(id="A", duration=3),
    Activity(id="B", duration=5, predecessors=[Dependency(predecessor_id="A")]),
    Activity(id="C", duration=2, predecessors=[Dependency(predecessor_id="B")]),
])
result = run_cpm(data).project_duration
```
"""

# The import lines are rendered from the sandbox policy itself, so the prompt
# can never advertise a module the sandbox refuses, or hide one it allows.
_CONTRACT = _CONTRACT_TEMPLATE.replace(
    "{allowed_modules}",
    ", ".join(f"`{m}`" for m in sorted(ALLOWED_MODULES)),
).replace(
    "{scipy_subpackages}",
    ", ".join(f"`scipy.{m}`" for m in sorted(ALLOWED_SUBPACKAGES["scipy"])),
)


def build_codegen_prompt(
    task: str,
    variables: Dict[str, Any],
    *,
    prior_code: Optional[str] = None,
    prior_error: Optional[str] = None,
) -> str:
    """Assemble the system prompt for one code-generation attempt.

    `prior_code` / `prior_error` are supplied on a retry so the LLM can see
    what failed and why; they are omitted on the first attempt.
    """
    if variables:
        var_lines = "\n".join(
            f"  - {k} = {v!r}" for k, v in variables.items()
        )
        var_block = f"INPUT VARIABLES (already in scope):\n{var_lines}"
    else:
        var_block = "INPUT VARIABLES: none."

    parts = [_CONTRACT, f"TASK:\n{task}", var_block]

    if prior_code is not None and prior_error is not None:
        parts.append(
            "YOUR PREVIOUS ATTEMPT FAILED. Fix it.\n"
            f"Previous code:\n```python\n{prior_code}\n```\n"
            f"Error:\n{prior_error}"
        )

    return "\n\n".join(parts)
