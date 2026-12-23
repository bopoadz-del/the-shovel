"""The exit check writes a machine name as its words and keeps the sentence:
the model decides what the answer says, the code never takes a line away
because it names a step, a field or an entry of the platform."""
import pytest

from app.agents import answer_exit
from app.core.project_identity import Redactor

_FACT = "The register lists 4 open risks."


@pytest.mark.parametrize("name", ["roads.tunnel_cross_section", "earthworks.haul_cycle", "wall_plaster_norms"])
@pytest.mark.parametrize("form", ["**Depth:** 500 mm is a general figure (entry `{n}`, a site reference; the drawings show 75 mm).",
                                  "The {n} entry gives 500 mm, against 75 mm on the drawings.",
                                  "500 mm comes from {n}: margin over the 75 mm on the drawings."])
def test_the_line_stays_and_the_name_reads_as_words(name, form):
    out = answer_exit.check_text(f"- {form.format(n=name)} {_FACT}")
    assert "500 mm" in out and "75 mm" in out and out.endswith(_FACT), out
    assert name.replace("_", " ").replace(".", " ") in out and "_" not in out and "`" not in out, out
    assert answer_exit.check_text(out) == out


@pytest.mark.parametrize("sentence", ["The maturity index is 2160 at 72 h.", "The vector sum of the two forces is 14.1 kN.",
                                      "The pipeline is laid at 1.2 m cover.", "Please provide the document id printed on the transmittal."])
def test_an_ordinary_engineering_word_is_not_a_machine_word(sentence):
    assert answer_exit.check_text(f"{sentence} {_FACT}") == f"{sentence} {_FACT}"


@pytest.mark.parametrize("name, kept", [("Method Statement", True), ("METHOD STATEMENT", True), ("QX-7741-ST-0009", False)])
def test_a_file_named_with_ordinary_words_does_not_take_them_out_of_the_answer(monkeypatch, name, kept):
    monkeypatch.setattr("app.core.project_identity.is_generic", lambda w: w.lower() in {"method", "statement"})
    rule = Redactor("p1", (), [{"id": "9fce8211", "original_name": name + ".pdf", "doc_type": "document"}])
    assert (name in rule.text(f"Read the {name} first.")) is kept
    assert name not in rule.text(f"Read {name}.pdf first.")
