"""A photograph nobody looked at is not a pass.

The quality inspection and the safety audit read a photograph through the
image block. When the detector did not run (not installed, failed, or no image
block at all) both used to answer "PASS" / "compliant". They now refuse and
say why; a photograph the detector did look at and found clean still passes.
"""
import asyncio

import pytest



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


@pytest.mark.parametrize("photo", ["wall_north.jpg", "slab_edge.png"])
def test_quality_inspection_passes_a_photo_the_detector_found_clean(photo):
    out = _run(_container(_Image(ran=True)).qa_qc_inspection(
        {"file_path": photo}, {}))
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


@pytest.mark.parametrize("photos, seen", [
    (["gate.jpg", "trench.jpg"], ["gate.jpg"]),
    (["crane.jpg", "scaffold.jpg", "store.jpg"], ["scaffold.jpg", "store.jpg"]),
])
def test_safety_audit_counts_only_the_photos_the_detector_looked_at(photos, seen):
    class _Some(_Image):
        async def execute(self, input_data, params):
            self.ran = input_data["file_path"] in seen
            return await super().execute(input_data, params)

    out = _run(_container(_Some(ran=False)).safety_compliance_audit({"photos": photos}, {}))
    assert out["status"] == "success"
    assert out["photos_analyzed"] == len(seen)
    assert [c["photo"] for c in out["compliant_items"]] == seen
    assert [n["photo"] for n in out["photos_not_analysed"]] == [p for p in photos if p not in seen]


@pytest.mark.parametrize("action", ["qa_qc_inspection", "safety_compliance_audit"])
def test_both_photo_actions_are_the_documents_modules_own(action):
    """The actions tested above are the ones app.containers.construction.documents
    defines, reached through the container; _analyze_safety_photo reads each photo."""
    from app.containers.construction import ConstructionContainer, documents

    assert getattr(ConstructionContainer, action).__module__ == documents.__name__
    assert documents.__name__ == "app.containers.construction.documents"


@pytest.mark.parametrize("photo", ["gate.jpg", "trench.png"])
def test_one_photo_given_as_a_file_is_audited(photo):
    out = _run(_container(_Image(ran=True)).safety_compliance_audit({"file_path": photo}, {}))
    assert out["status"] == "success" and out["photos_analyzed"] == 1
    assert [c["photo"] for c in out["compliant_items"]] == [photo]


@pytest.mark.parametrize("args", [{}, {"file_path": ""}])
def test_an_inspection_with_no_image_says_so(args):
    out = _run(_container(_Image(ran=True)).qa_qc_inspection(args, {}))
    assert out == {"status": "error", "error": "No inspection image provided"}

