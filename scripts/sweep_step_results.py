"""Sweep the formula registry: what kind is every result a step may be asked to keep?

A working-sheet step keeps one output of a formula as one value: a number, a
date, a text or a yes/no (``formula_registry.HELD_KINDS``). A table (a list or
an object) is a breakdown shown in the formula's own reply, never one value.

For every registered formula this runs it once on inputs built from its own
declarations (each numeric input a round figure inside its declared range, a
series of two such figures, a flag off) and reads the kind of every declared
output it returned. It prints:

* per kind, how many outputs were seen;
* formulas whose results come back under other names than the outputs they
  declare (a step keeps a result by the name it is returned under, so these
  are kept; the difference is listed for whoever owns the formula);
* UNHOLDABLE: a formula that ran and returned no output a step can keep
  (the count that must be zero);
* NOT RUN: formulas this sweep could not run on declared inputs alone (a
  required text option or table it cannot build) -- listed, never counted
  as swept.

Run:  python scripts/sweep_step_results.py
Exit code 1 when any formula that ran has no output a step can keep.
"""
from __future__ import annotations

import collections
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _inside(p: Any) -> float:
    lo = p.lo if p.lo is not None else 0.0
    hi = p.hi if p.hi is not None else 100.0
    floor = lo if lo > 0 else hi * 1e-3
    middle = math.sqrt(floor * hi) if floor > 0 and hi > 0 else (lo + hi) / 2
    middle = float(f"{middle:.2g}")
    if p.kind == "integer":
        return float(max(math.ceil(lo), round(middle)))
    return middle if lo <= middle <= hi else (lo + hi) / 2


def _options(label: str) -> List[str]:
    """The options an input's own label lists in brackets ("operator (add,
    subtract, multiply or divide)"), in the order written."""
    found = re.search(r"\(([^()]*)\)", label or "")
    if not found:
        return []
    return [w.strip() for w in re.split(r",|\bor\b", found.group(1)) if w.strip()]


def declared_inputs(spec: Any, every: bool = False) -> Tuple[Optional[Dict[str, Any]], str]:
    """Inputs for one run built from the formula's declarations -- the
    required ones, or with ``every`` the optional figures too (a formula
    that takes one of several groups of inputs) -- or None and the required
    input this sweep cannot build."""
    from app.lib import formula_registry

    values: Dict[str, Any] = {}
    for key, p in formula_registry.parameters(spec).items():
        if p.kind in ("number", "integer"):
            if p.required or every:
                values[key] = _inside(p)
        elif p.kind == "series":
            if p.required or every:
                values[key] = [_inside(p), _inside(p)]
        elif p.kind == "flag":
            continue
        elif p.required:
            options = _options(p.label) if p.kind == "text" else []
            if not options:
                return None, key
            values[key] = options[0]
    return values, ""


def sweep() -> Dict[str, Any]:
    from app.lib import formula_registry

    kinds: collections.Counter = collections.Counter()
    unholdable: List[str] = []
    not_run: List[str] = []
    tables: List[str] = []
    other_names: List[str] = []
    runs: Dict[str, Any] = {}
    ran = 0
    for spec in formula_registry.all_specs():
        result, why = None, ""
        for every in (False, True):
            values, blocker = declared_inputs(spec, every)
            if values is None:
                why = f"needs {blocker}"
                break
            read = formula_registry.normalise_inputs(spec.name, values)
            if read.refusals():
                why = "declared inputs refused"
                continue
            try:
                got = formula_registry.named_result(spec, spec.fn(**read.values()))
            except Exception as exc:  # noqa: BLE001 -- collected by name, not hidden
                why = type(exc).__name__
                continue
            if isinstance(got, dict) and not got.get("error"):
                result = got
                break
            why = "the formula asked for more"
        if result is None:
            not_run.append(f"{spec.name} ({why})")
            continue
        ran += 1
        runs[spec.name] = (values, result)
        seen = {k: formula_registry.result_kind(result.get(k)) for k in spec.outputs if k in result}
        kinds.update(seen.values())
        tables += [f"{spec.name}.{k}" for k, kind in seen.items() if kind == "table"]
        if any(kind in formula_registry.HELD_KINDS for kind in seen.values()):
            continue
        # None of the declared outputs came back as one value. A step keeps
        # an output by the name the formula returns it under, so a result
        # returned under another name is still kept; the declaration and the
        # return differ, and that is listed for whoever owns the formula.
        returned = [k for k, v in result.items() if k not in values
                    and formula_registry.result_kind(v) in formula_registry.HELD_KINDS]
        (other_names if returned else unholdable).append(spec.name)
    return {"formulas": len(formula_registry.all_specs()), "ran": ran, "kinds": dict(kinds),
            "unholdable": unholdable, "not_run": not_run, "tables": tables,
            "other_names": other_names, "runs": runs}


def main() -> int:
    found = sweep()
    print(f"formulas registered: {found['formulas']}; run on declared inputs: {found['ran']}")
    for kind, count in sorted(found["kinds"].items()):
        print(f"  outputs of kind {kind or 'empty'}: {count}")
    print(f"tables (a breakdown, not kept as one value): {len(found['tables'])}")
    for name in found["tables"]:
        print(f"  {name}")
    print(f"NOT RUN by this sweep: {len(found['not_run'])}")
    for name in found["not_run"]:
        print(f"  {name}")
    print("results returned under other names than the declared outputs "
          f"(kept by the returned name): {len(found['other_names'])}")
    for name in found["other_names"]:
        print(f"  {name}")
    print(f"UNHOLDABLE (ran, and no output a step can keep): {len(found['unholdable'])}")
    for name in found["unholdable"]:
        print(f"  {name}")
    return 1 if found["unholdable"] else 0


if __name__ == "__main__":
    sys.exit(main())
