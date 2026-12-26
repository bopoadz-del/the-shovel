"""A development database made by an older release gains the columns added since,
and keeps its rows. Postgres is left to its migrations."""
import pytest
from sqlalchemy import create_engine, text

from app.core import projects as store


@pytest.mark.parametrize("has_column", [False, True])
def test_an_older_sqlite_database_gains_the_column_and_keeps_its_rows(
        monkeypatch, tmp_path, has_column):
    engine = create_engine(f"sqlite:///{tmp_path}/old.db")
    extra = ", cde_project_id TEXT" if has_column else ""
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE documents (id TEXT, project_id TEXT)"))
        conn.execute(text(f"CREATE TABLE projects (id TEXT, name TEXT{extra})"))
        conn.execute(text("INSERT INTO projects (id, name) VALUES ('p', 'Old')"))
    monkeypatch.setattr(store, "engine", engine)

    def columns():
        with engine.connect() as conn:
            return {row[1] for row in conn.execute(text("PRAGMA table_info(projects)"))}

    before = columns()
    monkeypatch.setattr(store, "get_database_url", lambda: "postgresql://nowhere")
    store._patch_legacy_columns()  # Alembic's to change
    assert columns() == before
    monkeypatch.setattr(store, "get_database_url", lambda: "sqlite://")
    store._patch_legacy_columns()
    assert {"is_approved", "origin", "identity", "cde_project_id"} <= columns()
    with engine.connect() as conn:
        assert conn.execute(text("SELECT id, cde_project_id FROM projects")).all() == [("p", None)]
