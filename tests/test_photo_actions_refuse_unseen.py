"""A photograph nobody looked at is not a pass.

The quality inspection and the safety audit read a photograph through the
image block. When the detector did not run (not installed, failed, or no image
block at all) both used to answer "PASS" / "compliant". They now refuse and
say why; a photograph the detector did look at and found clean still passes.
"""
import asyncio
import os

import pytest

pytestmark = pytest.mark.skipif(
    "construction" not in os.environ.get("CEREBRUM_DOMAIN_KITS", ""),
    reason="construction kit not loaded",
)


class _Image:
    """Stands in for the image block: reports whether its detector ran."""

    def __init__(self, ran, raises=False):
        self.ran, self.raises = ran, raises

    async def execute(self, input_data, params):
        if self.raises:
            raise RuntimeError("decoder refused the file")
        return {"result": {"description": "", "safety_qaqc": [],
                           "safety_qaqc_ran": self.ran}}


def _container(image):
    from app.containers.construction import ConstructionContainer
    c = ConstructionContainer()
    if image is not None:
        c.wire("image", image)
    return c


def _run(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


@pytest.mark.parametrize("image, word", [
    (None, "no image analysis block"),
    (_Image(ran=False), "detector did not run"),
    (_Image(ran=False, raises=True), "decoder refused the file"),
])
def test_quality_inspection_refuses_a_photo_nobody_looked_at(image, word):
    out = _run(_container(image).qa_qc_inspection({"file_path": "slab_east.jpg"}, {}))
    assert out["status"] == "error"
    assert word in out["error"]
    assert "pass_fail" not in out and "compliance_status" not in out


def test_quality_inspection_passes_a_photo_the_detector_found_clean():
    out = _run(_container(_Image(ran=True)).qa_qc_inspection(
        {"file_path": "wall_north.jpg"}, {}))
    assert out["status"] == "success"
    assert out["defects_found"] == 0 and out["pass_fail"] == "PASS"


@pytest.mark.parametrize("image, word", [
    (None, "no image analysis block"),
    (_Image(ran=False), "detector did not run"),
    (_Image(ran=False, raises=True), "decoder refused the file"),
])
def test_safety_audit_refuses_when_no_photo_was_looked_at(image, word):
    out = _run(_container(image).safety_compliance_audit(
        {"photos": ["gate.jpg", "trench.jpg"]}, {}))
    assert out["status"] == "error"
    assert word in out["error"]
    assert "overall_compliance" not in out
    assert [n["photo"] for n in out["photos_not_analysed"]] == ["gate.jpg", "trench.jpg"]


def test_safety_audit_counts_only_the_photos_the_detector_looked_at():
    class _First(_Image):
        async def execute(self, input_data, params):
            self.ran = input_data["file_path"] == "gate.jpg"
            return await super().execute(input_data, params)

    out = _run(_container(_First(ran=False)).safety_compliance_audit(
        {"photos": ["gate.jpg", "trench.jpg"]}, {}))
    assert out["status"] == "success"
    assert out["photos_analyzed"] == 1
    assert [c["photo"] for c in out["compliant_items"]] == ["gate.jpg"]
    assert [n["photo"] for n in out["photos_not_analysed"]] == ["trench.jpg"]
