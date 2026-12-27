"""The specification analysis runs on the file or the text it was given: with
neither it says so and reads nothing, and an input of another kind is refused
by its name before a block is asked. The reader is a stand-in here, so this
holds in every profile."""
from __future__ import annotations

import asyncio

import pytest

from app.containers.construction import ConstructionContainer
from app.containers.construction.documents import ConstructionDocumentsMixin
from app.containers.construction.helpers import InputOfAnotherKind, texts_read


class _Container(ConstructionContainer):
    def __init__(self):
        super().__init__()
        self.asked = []

    def _get_spec_analyzer_block(self):
        asked = self.asked

        class _Reader:
            async def process(self, given, _params):
                asked.append(given)
                return {"status": "success", "grade_requirements": [{"grade": "C30/37"}],
                        "material_specs": [], "compliance_flags": []}
        return _Reader()


def _analyse(container, given):
    return asyncio.run(ConstructionDocumentsMixin.process_specification_full(container, given, {}))


@pytest.mark.parametrize("given", [{}, {"file_path": "", "extracted_text": ""}])
def test_with_no_specification_it_says_so_and_reads_nothing(given):
    container = _Container()
    out = _analyse(container, given)
    assert out["status"] == "error" and out["error"].startswith("No specification provided")
    assert container.asked == []


@pytest.mark.parametrize("text", ["SECTION 03 30 00 CONCRETE\nGrade C30/37.", "SECTION 05 12 00 STEEL\nGrade S355."])
def test_the_text_given_is_what_the_reader_reads(text):
    container = _Container()
    out = _analyse(container, {"extracted_text": text})
    assert out["status"] == "success"
    assert container.asked == [{"text": text}]


@pytest.mark.parametrize("key", ["file_path", "extracted_text"])
def test_a_list_given_for_the_specification_is_refused_by_its_name(key):
    container = _Container()
    with pytest.raises(InputOfAnotherKind) as refused:
        _analyse(container, {key: ["x", 1]})
    assert refused.value.name == key and container.asked == []


@pytest.mark.parametrize("given", [{"text": "grade C30/37"}, {"file_path": "spec.pdf", "other": [1]}])
def test_inputs_read_as_text_are_handed_on_as_given(given):
    assert texts_read(given, {}, "text", "file_path") is given


@pytest.mark.parametrize("data, params", [({"text": ["x"]}, {}), ("a message", {"text": {"a": 1}})])
def test_an_input_that_is_not_text_is_refused_from_either_place(data, params):
    with pytest.raises(InputOfAnotherKind) as refused:
        texts_read(data, params, "text")
    assert refused.value.name == "text"
