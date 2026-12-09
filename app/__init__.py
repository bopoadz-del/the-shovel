"""Cerebrum Blocks - Build AI Like Lego."""

from app.lib.xlsx_cell_text import install as _install_xlsx_cell_text

__version__ = "1.0.0"

# Every workbook the platform writes: a control character in a cell's text is
# dropped instead of aborting the export (see app/lib/xlsx_cell_text.py).
_install_xlsx_cell_text()
