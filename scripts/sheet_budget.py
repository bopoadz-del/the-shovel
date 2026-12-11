"""Teaching sheet sizes against the owner's budget (AGREED_LIST K9).

Prints each sheet's switched-on size in characters, as a turn with its
point of view picked carries it (``kernel_packs.sheet_block``), and the
size of the every-turn teaching (``kernel_packs.teaching_block``). Exit 1
when ``budget_chars`` in ``config/teaching_sheets.json`` is set and a sheet
is over it; while the budget is null (unset until the first stage's use
table gives the figure) it reports and fails nothing.

Run: ``python scripts/sheet_budget.py [--as-if-stage 50]`` (the second form
reads the packs with every line of that stage or less switched on, in
memory, as ``scripts/reach_table.py`` does).
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--as-if-stage", type=int, choices=(10, 50, 100))
    args = ap.parse_args(argv)
    from app.agents.driver import kernel_packs, sheets
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from reach_table import as_if_stage

    layout = sheets.load()
    budget = layout.get("budget_chars")
    over = []
    with as_if_stage(args.as_if_stage) if args.as_if_stage else contextlib.nullcontext():
        packs = kernel_packs.load()
        print(f"every turn: {len(kernel_packs.teaching_block(packs))} chars")
        for sheet in layout["sheets"]:
            size = len(kernel_packs.sheet_block(sheet, packs))
            flag = ""
            if budget is not None and size > budget:
                over.append(sheet["id"])
                flag = f"  OVER budget {budget}"
            print(f"{sheet['id']}: {size} chars{flag}")
    print(f"budget: {budget if budget is not None else 'unset (report only)'}")
    return 1 if over else 0


if __name__ == "__main__":
    raise SystemExit(main())
