"""The mechanical half of an adjudicated advisory.

CVE-2026-137940 is a crash in pillow's ``ImageMath`` (a whole-number divide or
modulo by -1). Every pillow version is affected and no fixed release exists,
so ``dependency-audit.yml`` carries ``--ignore-vuln CVE-2026-137940``. That
rests on one claim: nothing here uses ``ImageMath``. Use it, and this test
says the claim is false. Delete this file only together with the ignore.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _uses(source: str) -> bool:
    """True when ``source`` imports or names ``ImageMath``."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [getattr(node, "module", None) or ""] + [a.name for a in node.names]
            if any("ImageMath" in name.split(".") for name in names):
                return True
        elif (getattr(node, "attr", None) or getattr(node, "id", None)) == "ImageMath":
            return True
    return False


@pytest.mark.parametrize("top", ["app", "scripts"])
def test_nothing_uses_imagemath(top):
    users = [path.relative_to(ROOT).as_posix() for path in (ROOT / top).rglob("*.py")
             if "ImageMath" in (text := path.read_text(encoding="utf-8", errors="ignore")) and _uses(text)]
    assert not users, ("ImageMath is used, so CVE-2026-137940 is no longer adjudicated away: remove the "
                       "use or remove the ignore from dependency-audit.yml: " + ", ".join(users))


@pytest.mark.parametrize("source, used", [
    ("from PIL import Image, ImageMath", True), ("import PIL.ImageMath as m", True),
    ("import PIL\nPIL.ImageMath.eval('a')", True), ("from PIL import Image", False)])
def test_every_way_of_reaching_it_is_seen(source, used):
    assert _uses(source) is used


@pytest.mark.parametrize("half", ["CVE-2026-137940", "test_pillow_imagemath_is_unreachable"])
def test_the_ignore_names_the_advisory_and_this_twin(half):
    assert half in (ROOT / ".github/workflows/dependency-audit.yml").read_text(encoding="utf-8")
