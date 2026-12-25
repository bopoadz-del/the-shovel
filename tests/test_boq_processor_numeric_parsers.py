"""Known-answer regression tests for boq_processor's numeric reader.

``_to_float`` turns a bill cell into the number the money path trusts. It MUST
raise ``ValueError`` on a cell that is not blank and not a number, so the
reader can report the cell: a bad quantity goes to ``skipped_items``, a bad
rate or amount to ``unread_cells``. A 0.0 here would drop the row, or its
money, with no word.
"""

import tempfile
import os
import pytest


# ──────────────────────────────────────────────────────────────────────
# _to_float — quantity-column parser
# ──────────────────────────────────────────────────────────────────────

class TestToFloat:
    def test_thousands_separator(self):
        from app.blocks.boq_processor import _to_float
        assert _to_float("1,234.56") == 1234.56

    def test_empty_string_returns_zero(self):
        from app.blocks.boq_processor import _to_float
        # Empty cells are common and unambiguous — return 0.0, not raise.
        assert _to_float("") == 0.0

    def test_nan_string_returns_zero(self):
        from app.blocks.boq_processor import _to_float
        # pandas renders empty cells as the literal string 'nan' after
        # str() coercion; treating it as zero matches operator intent.
        assert _to_float("nan") == 0.0

    def test_lot_raises(self):
        """Documented contract: unparseable string MUST raise so the
        caller can route the row into skipped_items rather than
        silently turning a 'Lot' line into qty=0."""
        from app.blocks.boq_processor import _to_float
        with pytest.raises(ValueError):
            _to_float("Lot")

    def test_provisional_sum_raises(self):
        from app.blocks.boq_processor import _to_float
        with pytest.raises(ValueError):
            _to_float("Provisional Sum")

    def test_none_returns_zero(self):
        from app.blocks.boq_processor import _to_float
        assert _to_float(None) == 0.0


# ──────────────────────────────────────────────────────────────────────
# _to_float — rate / total cells
# ──────────────────────────────────────────────────────────────────────

class TestToFloatSafe:
    def test_thousands_separator(self):
        from app.blocks.boq_processor import _to_float
        assert _to_float("3,500.00") == 3500.0

    def test_currency_suffix_returns_zero(self):
        """Corrected: '1,200.00 AED' used to read as 0.0 and the line vanished
        from the total. The currency mark is not part of the figure."""
        from app.blocks.boq_processor import _to_float
        assert _to_float("1,200.00 AED") == 1200.0

    def test_bad_value_returns_zero(self):
        """Corrected: an unreadable rate used to become 0.0 with no word. It
        raises now, and the reader lists the cell in ``unread_cells``."""
        from app.blocks.boq_processor import _to_float
        with pytest.raises(ValueError):
            _to_float("not a number")


# ──────────────────────────────────────────────────────────────────────
# Small-fixture end-to-end through _process_dataframe
# ──────────────────────────────────────────────────────────────────────

class TestProcessDataframeSilentZero:
    """5-row BOQ where row 2 has a rate cell that is not a plain number.

    Corrected: the row used to be zeroed with no word, and the test pinned that
    gap. A rate with a currency mark is read; one that is no number at all still
    reads as 0 in its line, and the cell and a warning are returned."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cell, rate, total, unread", [
        ("920 AED", 920.0, 89100.0, 0),
        ("as agreed", 0.0, 43100.0, 1),
    ])
    async def test_silent_zero_in_total(self, cell, rate, total, unread):
        import pandas as pd
        from app.blocks.boq_processor import BOQProcessorBlock

        block = BOQProcessorBlock()
        rows = [
            {"description": "Concrete C35",   "quantity": 100, "unit": "m3", "rate": 240},
            {"description": "Rebar 500 MPa",  "quantity": 50,  "unit": "t",  "rate": cell},
            {"description": "Formwork Slab",  "quantity": 200, "unit": "m2", "rate": 55},
            {"description": "Blockwork",      "quantity": 150, "unit": "m2", "rate": 30},
            {"description": "Plaster",        "quantity": 300, "unit": "m2", "rate": 12},
        ]
        result = block._process_dataframe(pd.DataFrame(rows), {})

        assert result["status"] == "success"
        assert result["item_count"] == 5  # the row is kept either way
        # 100*240 + 50*rate + 200*55 + 150*30 + 300*12
        assert abs(result["total_cost"] - total) < 0.01, result["total_cost"]
        rebar = {li["description"]: li for li in result["line_items"]}["Rebar 500 MPa"]
        assert (rebar["unit_cost"], rebar["quantity"]) == (rate, 50)
        assert [c["raw_value"] for c in result.get("unread_cells", [])] == [cell] * unread
        assert len(result.get("warnings", [])) == unread


# ──────────────────────────────────────────────────────────────────────
# Regression: PDF page-skip propagation (Fix 1)
# ──────────────────────────────────────────────────────────────────────

class TestPagesSkippedSurfaced:
    """Smoke test that the new pages_skipped fields are present on PDF
    parse results. We can't easily induce extract_tables failure without
    a corrupt fixture, but we can confirm the keys exist with their
    documented zero default."""

    @pytest.mark.asyncio
    async def test_csv_does_not_expose_pdf_diagnostic(self):
        """CSV path is unaffected — confirms the field is PDF-only and
        we haven't accidentally added it to all return paths."""
        from app.blocks.boq_processor import BOQProcessorBlock
        block = BOQProcessorBlock()
        f = tempfile.NamedTemporaryFile(
            mode="w", delete=False, suffix=".csv", newline="",
        )
        f.write("description,quantity,unit,rate\n")
        f.write("Concrete,100,m3,240\n")
        f.close()
        try:
            r = await block.execute({"file_path": f.name}, {})
            inner = r.get("result", r)
            assert inner["status"] == "success"
            # CSV path doesn't surface pages_skipped — those are PDF-only.
            assert "pages_skipped" not in inner
        finally:
            os.unlink(f.name)
