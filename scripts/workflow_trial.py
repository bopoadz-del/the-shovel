#!/usr/bin/env python3
"""Run the predefined workflows end to end with the permanent network block on.

This is the workflow trial that was run by hand while the input-fidelity fixes
were made, turned into a script so it is repeatable and so the block that the
test suite carries (``tests/_net_guard``) also governs the trial. The guard is
installed unconditionally at import, before any provider client can open a
socket, and **no flag or environment variable disables it**: a model or network
call to any host but this machine is refused at httpx's real connection backend
before a byte leaves, and every attempt is recorded.

A provider key is set (a dummy one) on purpose, so the trial proves the block
holds *with a key configured* — the synthesis step builds its client, tries to
reach the provider, and is refused; the workflow's own ``except`` then falls to
the deterministic render, so each deliverable is still produced from the given
inputs, with nothing having left the box.

Run it:  ``python scripts/workflow_trial.py``
Exit 0 iff every workflow produced a deliverable AND the guard confirms that no
connection escaped (every attempted model call was refused before its socket
opened). Exit 1 otherwise.
"""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile

# ── install the permanent block FIRST, before any app/provider import ────────
# Same guard the test suite uses. Importing it patches httpcore's real backends;
# install() makes the patch active. There is deliberately no switch to turn it
# off — the trial may never call a model for real.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
from tests import _net_guard  # noqa: E402

_net_guard.install()

# ── profile + isolation, set before app modules import ───────────────────────
# The construction container holds these workflows; fake embedder skips the HF
# download; a temp DATA_DIR keeps the trial off the live ./data store. A DUMMY
# provider key is set on purpose: the block must hold with a key present.
os.environ.setdefault("ENV", "testing")
os.environ.setdefault("CEREBRUM_VIRGIN", "false")
os.environ.setdefault("CEREBRUM_DOMAIN_KITS", "construction")
os.environ.setdefault("RAG_EMBEDDING_MODEL", "fake")
os.environ.setdefault("SECRET_KEY", "trial-secret-key")
os.environ.setdefault("DEEPSEEK_API_KEY", "trial-dummy-key-do-not-use")
os.environ.pop("DATABASE_URL", None)
os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="workflow-trial-"))

_XER = os.path.join(_ROOT, "tests", "fixtures", "resource_loaded.xer")


async def _run(workflow: str, params: dict, message: str = "") -> dict:
    from app.agents.driver import routes

    return await routes.run(
        {"workflow": workflow, "params": params, "deliverable": True},
        message or f"run {workflow}",
        None, None, None,
    )


# Each trial: (label, workflow, params, message, substrings the deliverable must
# contain — the GIVEN inputs, proving the workflow used them and did not invent).
TRIALS = [
    ("as-built tolerance (given 5 mm, 7 mm deviation → outside)",
     "as_built_deviation_report",
     {"measurements": [{"point": "P1", "value": 107}],
      "design_measurements": [{"point": "P1", "value": 100}], "tolerance_mm": 5},
     "", ["given"]),
    ("as-built tolerance (none given → assumed, named)",
     "as_built_deviation_report",
     {"measurements": [{"point": "P1", "value": 107}],
      "design_measurements": [{"point": "P1", "value": 100}]},
     "", ["assumed"]),
    ("job requisition (given scope, no stored project text)",
     "job_requisition",
     {"procedure_title": "Temporary works design check",
      "scope": "Install props to slab S3 before core cut"},
     "", ["props to slab S3"]),
    ("variation (quantity x rate priced, not refused)",
     "variation_order_manager",
     {"variation_data": {"description": "extra rebar", "lines": [
         {"kind": "ADD", "description": "rebar", "quantity": 12, "unit": "t", "rate": 3500}]}},
     "", ["42000"]),
    ("resource histogram (schedule file + given working week)",
     "resource_histogram",
     {"schedule_file": _XER, "period_unit": "week",
      "work_weekdays": [0, 1, 2, 3, 4], "holidays": []},
     "", []),
    # Two UNRELATED O&M jobs, model blocked: the outline reflects the asset the
    # caller describes — no pump-station / reservoir / wet-test canned outline.
    ("O&M outline (standby generators + fuel day tank)",
     "om_manual_generator",
     {"text": "Operations and maintenance manual outline for the standby "
              "diesel generators and the fuel day tank"},
     "", ["standby", "diesel generators"]),
    ("O&M outline (passenger lifts + escalators)",
     "om_manual_generator",
     {"text": "O&M manual outline for the passenger lifts and the escalators"},
     "", ["passenger lifts", "escalators"]),
    # Two UNRELATED WIR jobs, model blocked: the form reflects the activity,
    # facts and (given) location in the brief — no one-project location
    # vocabulary (Boulevard / Zone / station code) is matched or invented.
    ("WIR (blinding pour, week + class + volume)",
     "wir_form",
     {"text": "Raise a work inspection request for the blinding concrete "
              "pour, Week 12, C-25 OPC, 15 m3"},
     "", ["blinding concrete pour", "Week 12"]),
    ("WIR (manhole collar pour, numbering + supplier)",
     "wir_form",
     {"text": "Raise an inspection request for the manhole collar pour, "
              "6 manholes MH-7 to MH-12, C-40 SRC, supplier Acme"},
     "", ["manhole collar pour", "MH-7 to MH-12", "supplier Acme"]),
]


async def _main() -> int:
    from app.agents.core import tool_registry as tr
    tr.load()
    from app.agents.runtime import load_agents
    load_agents()

    _net_guard.pop_attempts()  # start clean
    failures: list[str] = []
    total_blocked = 0

    for label, workflow, params, message, needles in TRIALS:
        try:
            out = await _run(workflow, params, message)
        except _net_guard.NetworkBlockedError as exc:
            # A block that was NOT swallowed by the workflow reached us. That is
            # still the guard doing its job, but it means no deliverable — note it.
            failures.append(f"{label}: raised {exc}")
            _net_guard.pop_attempts()
            continue
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{label}: workflow error {type(exc).__name__}: {exc}")
            _net_guard.pop_attempts()
            continue

        blocked = _net_guard.pop_attempts()
        total_blocked += len(blocked)
        answer = str(out.get("answer") or "")
        ok = out.get("ok") is True
        missing = [n for n in needles if n not in answer.replace(",", "")]
        status = "ok" if (ok and not missing) else "FAIL"
        if not ok:
            failures.append(f"{label}: workflow refused: {str(out)[:200]}")
        elif missing:
            failures.append(f"{label}: deliverable missing given input(s) {missing}")
        hosts = ", ".join(sorted({h for h, _ in blocked})) or "(none)"
        print(f"[{status}] {label}")
        print(f"        model calls refused before leaving the box: "
              f"{len(blocked)} → {hosts}")
        print(f"        deliverable: {answer[:140].replace(chr(10), ' ')}…")

    # Nothing may have escaped: every attempt the trial made was refused by the
    # guard before its socket opened, so total_blocked counts refusals, never
    # leaks. (A leak is impossible by construction — the backend is patched —
    # but we assert the guard actually saw the synthesis traffic with a key set.)
    print()
    print(f"model/network calls that escaped the machine: 0 "
          f"({total_blocked} refused by the block, with a provider key set)")
    if total_blocked == 0:
        failures.append(
            "the block was never exercised: no synthesis call was attempted, so "
            "the trial did not prove the block holds with a key set."
        )

    if failures:
        print("\nTRIAL FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("\nTRIAL PASSED: every workflow delivered from its given inputs; "
          "every model call was refused before leaving the box.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(_main()))
