"""formulas package (F-DRIVER Phase A)."""
from __future__ import annotations

import importlib

# The design modules whose ``_norm_code`` reads a design code text: each takes
# the Eurocode in its own spellings and every other text as its default (US)
# family.
_CODE_READERS = (
    "construction_formulas_columns",
    "construction_formulas_loads",
    "construction_formulas_masonry",
    "construction_formulas_structural_rc",
    "construction_formulas_structural_steel",
)


def read_as_eurocode_by_a_design_reader(code) -> bool:
    """True when any design code reader, by its own spellings, reads the text as the Eurocode."""
    return any(importlib.import_module(f"{__name__}.{module}")._reads_eurocode(code)
               for module in _CODE_READERS)
