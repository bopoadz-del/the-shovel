"""Teaching sheets by subject (AGREED_LIST K9): where a switched-on pack
line reaches the model once the stages past the first are on.

The layout is data, ``config/teaching_sheets.json``:

* ``every_turn_up_to_stage``: a line whose ``stage`` is this or lower, or
  that carries no stage (the first stage's lines, chains), reaches every
  turn whole, as before;
* ``sheets``: each sheet names the kernels whose later-stage lines it holds.
  A kernel in no sheet (the base kernel) keeps every line on every turn;
* ``budget_chars``: the size a sheet may not pass, the owner's policy
  figure. ``null`` until it is set from the first stage's use table; while
  unset, ``scripts/sheet_budget.py`` reports sizes and fails nothing.

A sheet's lines reach the model whole when the user's picked point of view
is one of its kernels (``kernel:<discipline>``), and whole from
``catalogue_lookup`` when the model names the sheet id. Every turn names
each sheet that holds switched-on lines, with its kernels and item count.
Nothing here reads a question, a wording or a project: the split is by the
line's stage and its kernel only.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

SCHEMA_NAME = "teaching-sheets/1"
PREFIX = "sheet:"


class SheetError(ValueError):
    """The sheet layout cannot be read or does not hold together."""


def path() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))), "config", "teaching_sheets.json")


def _problems(doc: Any) -> List[str]:
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_NAME:
        return [f"schema is not {SCHEMA_NAME}"]
    out: List[str] = []
    cut = doc.get("every_turn_up_to_stage")
    if not isinstance(cut, int) or isinstance(cut, bool):
        out.append("every_turn_up_to_stage is not a whole number")
    budget = doc.get("budget_chars")
    if budget is not None and (not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0):
        out.append("budget_chars is neither null nor a positive whole number")
    seen_ids, seen_kernels = set(), {}
    for i, sheet in enumerate(doc.get("sheets") or []):
        sid = sheet.get("id") if isinstance(sheet, dict) else None
        if not isinstance(sid, str) or not sid.startswith(PREFIX):
            out.append(f"sheet {i}: id must start with {PREFIX!r}")
            continue
        if sid in seen_ids:
            out.append(f"{sid}: listed twice")
        seen_ids.add(sid)
        if not isinstance(sheet.get("title"), str) or not sheet["title"].strip():
            out.append(f"{sid}: no title")
        chain = sheet.get("chain")
        if chain is not None and (not isinstance(chain, str) or not chain.strip()):
            out.append(f"{sid}: chain is not a chain id")
        kernels = sheet.get("kernels")
        if not isinstance(kernels, list) or not kernels:
            out.append(f"{sid}: no kernels")
            continue
        for k in kernels:
            if not isinstance(k, str) or not k.startswith("kernel:"):
                out.append(f"{sid}: {k!r} is not a kernel id")
            elif k in seen_kernels:
                out.append(f"{sid}: {k} is already on {seen_kernels[k]}")
            else:
                seen_kernels[k] = sid
    return out


def load(file: Optional[str] = None) -> Dict[str, Any]:
    """The layout, checked; raises ``SheetError`` naming every fault."""
    file = file or path()
    try:
        with open(file, encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:
        raise SheetError(f"{file}: unreadable: {exc}") from exc
    found = _problems(doc)
    if found:
        raise SheetError("\n".join(f"{os.path.basename(file)}: {p}" for p in found))
    return doc


def identity(file: Optional[str] = None) -> tuple:
    """The layout file's mtime and size, so a rewritten layout is a new
    teaching key; empty when there is no file."""
    file = file or path()
    if not os.path.isfile(file):
        return ()
    st = os.stat(file)
    return (st.st_mtime_ns, st.st_size)


def sheet_of(kernel_id: str, layout: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for sheet in layout.get("sheets") or []:
        if kernel_id in sheet["kernels"]:
            return sheet
    return None


def by_id(sheet_id: str, layout: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    for sheet in layout.get("sheets") or []:
        if sheet["id"] == sheet_id:
            return sheet
    return None


def every_turn(kernel_id: str, line: Dict[str, Any], layout: Dict[str, Any]) -> bool:
    """True when ``line`` of ``kernel_id``'s pack reaches every turn: it has
    no stage or one up to ``every_turn_up_to_stage``, or its kernel is on no
    sheet."""
    stage = line.get("stage")
    if stage is None or stage <= layout["every_turn_up_to_stage"]:
        return True
    return sheet_of(kernel_id, layout) is None


def chain_every_turn(kernel_id: str, chain_id: str, layout: Dict[str, Any]) -> bool:
    """True when a turn carries this worked chain whole: its kernel is on no
    sheet, or it is the one chain its sheet names (``chain``). Every other
    approved chain is listed in the table of contents by its steps and opens
    whole when looked up."""
    sheet = sheet_of(kernel_id, layout)
    return sheet is None or sheet.get("chain") == chain_id


def sheet_for_point_of_view(discipline: Optional[str], layout: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The sheet holding the kernel of the picked point of view
    (``kernel:<discipline>``, the id the catalogue gives a hat's kernel);
    None for no pick or a kernel on no sheet."""
    return sheet_of(f"kernel:{discipline}", layout) if discipline else None
