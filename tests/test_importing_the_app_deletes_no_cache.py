"""Importing the app deletes nothing from disk.

It used to remove every ``__pycache__`` under ``app/``. On one machine a second
process may be reading those folders: on CI a test that imported the app made
another, walking ``app/`` at that moment, fail with FileNotFoundError. Python
already ignores a compiled file older than its source, and the image is built
without them (``.dockerignore``).
"""
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("package", ["app", "app/core"])
def test_a_cache_folder_is_still_there_after_the_app_is_imported(package):
    folder = REPO / package / "__pycache__"
    folder.mkdir(exist_ok=True)
    marker = folder / f"kept-{uuid.uuid4().hex}.txt"
    marker.write_text("kept", encoding="utf-8")
    try:
        done = subprocess.run([sys.executable, "-c", "import app.main"], cwd=REPO, env=dict(os.environ),
                              capture_output=True, text=True, timeout=110)
        assert done.returncode == 0, done.stderr[-2000:]
        assert marker.exists()
    finally:
        marker.unlink(missing_ok=True)


def test_the_image_is_built_without_them():
    assert "**/__pycache__" in (REPO / ".dockerignore").read_text(encoding="utf-8").split()
