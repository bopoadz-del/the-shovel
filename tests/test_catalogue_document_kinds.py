"""The catalogue's one entry for the project document index: every kind the
document-type table holds, with what the table says a document of that kind
holds, read from the table (built-in file plus runtime custom types)."""
import os

os.environ.setdefault("RAG_EMBEDDING_MODEL", "fake")

import pytest

from app.agents.driver import catalogue
from app.core import doc_types

ENTRY = "document_type:project_documents"


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    catalogue._CACHE.clear()
    yield tmp_path
    catalogue._CACHE.clear()


def _entry():
    found = [e for e in catalogue.entries() if e["id"] == ENTRY]
    return found[0] if found else None


def _kind(entry, name):
    return next((k for k in entry["kinds"] if k["kind"] == name), None)


@pytest.mark.parametrize("name,holds", [
    ("site_diary_x", ["gang hours by trade"]),
    ("valuation_x", ["certified amounts to date", "retention released"]),
])
def test_a_custom_kind_with_holds_reaches_the_entry_and_its_use_text(data_dir, name, holds):
    doc_types.add_type({"name": name, "description": f"{name} desc", "holds": holds})
    entry = _entry()
    assert _kind(entry, name) == {"kind": name, "is": f"{name} desc", "holds": holds, "fields": []}
    assert f"A {name} document ({name} desc) holds {'; '.join(holds)}." in entry["when_to_use"]
    assert name in entry["for"]
    assert "when_to_use" not in entry["gaps"]


@pytest.mark.parametrize("name", ["blank_kind_x", "other_blank_kind_y"])
def test_a_kind_without_holds_is_listed_but_says_nothing_it_holds(data_dir, name):
    doc_types.add_type({"name": name, "description": "no holds here"})
    entry = _entry()
    assert _kind(entry, name)["holds"] == []
    assert f"A {name} document" not in entry["when_to_use"]
    assert name not in entry["for"]


@pytest.mark.parametrize("holds", [["only this figure"], ["one figure", "another figure"]])
def test_a_custom_kind_replaces_the_built_in_of_the_same_name(data_dir, holds):
    builtin = sorted(doc_types.list_types(), key=lambda t: t["name"])[0]
    doc_types.add_type({"name": builtin["name"], "description": "replaced", "holds": holds})
    assert _kind(_entry(), builtin["name"])["holds"] == holds


@pytest.mark.parametrize("build", ["direct", "catalogue"])
def test_the_built_in_table_holds_reach_the_entry(data_dir, build):
    table = {t["name"]: t for t in doc_types.list_types()}
    entry = catalogue._document_kind_entries()[0] if build == "direct" else _entry()
    assert entry["id"] == ENTRY
    assert [k["kind"] for k in entry["kinds"]] == sorted(table)
    with_holds = [n for n, t in table.items() if t.get("holds")]
    assert len(with_holds) >= 2
    for name in with_holds:
        assert _kind(entry, name)["holds"] == table[name]["holds"]
        assert f"A {name} document" in entry["when_to_use"]
    assert entry["code"] == {"tool": "list_project_documents"}


@pytest.mark.parametrize("name,holds", [("late_kind_x", ["late figure"]),
                                        ("late_kind_y", ["a", "b"])])
def test_a_change_to_the_table_is_a_new_catalogue_state(data_dir, name, holds):
    before = doc_types.identity()
    assert _kind(_entry(), name) is None
    doc_types.add_type({"name": name, "description": "d", "holds": holds})
    assert doc_types.identity() != before
    assert _kind(_entry(), name)["holds"] == holds
    doc_types.remove_type(name)
    assert _kind(_entry(), name) is None


@pytest.mark.parametrize("rows", [[], [{"name": "", "description": "nameless"}],
                                  [{"name": "  ", "holds": ["x"]}]])
def test_no_named_kind_is_no_entry(data_dir, monkeypatch, rows):
    monkeypatch.setattr(doc_types, "list_types", lambda: list(rows))
    assert catalogue._document_kind_entries() == []
    catalogue._CACHE.clear()
    assert _entry() is None


@pytest.mark.parametrize("name", ["", "   "])
def test_add_type_refuses_a_blank_name(data_dir, name):
    with pytest.raises(ValueError):
        doc_types.add_type({"name": name, "holds": ["a"]})
    assert doc_types.identity()[1] is None


@pytest.mark.parametrize("definition,holds", [({"name": "k1_x", "holds": ["a"]}, ["a"]),
                                              ({"name": "k2_x"}, []),
                                              ({"name": "k3_x", "holds": None}, [])])
def test_add_type_keeps_holds_and_defaults_them_empty(data_dir, definition, holds):
    assert doc_types.add_type(definition)["holds"] == holds
    assert next(t for t in doc_types.list_types() if t["name"] == definition["name"])["holds"] == holds


def _table_with_reading(tmp_path, monkeypatch, reading):
    """A private copy of the built-in table with its ``reading`` set (key
    left out when ``reading`` is None) and its first kind given one thing it
    holds, so the entry has a use text for the lines to follow."""
    import yaml
    with open(doc_types._builtin_file(), encoding="utf-8") as f:
        table = yaml.safe_load(f)
    table.pop("reading", None)
    table["document_types"][0]["holds"] = ["a figure of that kind"]
    if reading is not None:
        table["reading"] = reading
    path = tmp_path / "document_types.yaml"
    path.write_text(yaml.safe_dump(table, allow_unicode=True), encoding="utf-8")
    monkeypatch.setattr(doc_types, "_builtin_file", lambda: str(path))


@pytest.mark.parametrize("reading", [
    ["Two differing figures: work both."],
    ["A rate stated twice: say which.", "An amount with tax: say the basis."],
])
def test_the_tables_reading_lines_follow_the_kinds_in_the_use_text(data_dir, monkeypatch, reading):
    _table_with_reading(data_dir, monkeypatch, reading)
    use = _entry()["when_to_use"]
    assert use.endswith(" ".join(reading))
    holds_at = use.index(" holds ")
    assert all(use.index(line) > holds_at for line in reading)


@pytest.mark.parametrize("reading", [None, [], ["  ", ""], "not a list"])
def test_no_reading_lines_add_nothing(data_dir, monkeypatch, reading):
    _table_with_reading(data_dir, monkeypatch, reading)
    use = _entry()["when_to_use"]
    assert doc_types.reading() == []
    assert use == use.strip() and use.endswith(".")
    assert "not a list" not in use


@pytest.mark.parametrize("reading,kept", [
    ([" one line ", ""], ["one line"]),
    (["first", "  ", "second"], ["first", "second"]),
])
def test_reading_keeps_each_non_blank_line_trimmed(data_dir, monkeypatch, reading, kept):
    _table_with_reading(data_dir, monkeypatch, reading)
    assert doc_types.reading() == kept


def test_the_shipped_table_has_reading_lines_and_the_entry_shows_them(data_dir):
    lines = doc_types.reading()
    assert len(lines) >= 2
    assert all(line in _entry()["when_to_use"] for line in lines)
