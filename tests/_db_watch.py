"""What a call sends to the database, for tests that ask that."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

from sqlalchemy import event

from app.core.db import get_engine


@contextmanager
def statements():
    """The statements run inside the block, in order."""
    seen: list = []

    def note(_conn, _cursor, statement, *_rest):
        seen.append(statement)

    engine = get_engine()
    event.listen(engine, "before_cursor_execute", note)
    try:
        yield seen
    finally:
        event.remove(engine, "before_cursor_execute", note)


class RecordedSession:
    """A session of the named dialect that keeps the names it was asked to lock."""

    def __init__(self, dialect: str) -> None:
        self.locks: list = []
        self._bind = SimpleNamespace(dialect=SimpleNamespace(name=dialect))

    def get_bind(self):
        return self._bind

    def execute(self, statement, values):
        assert "pg_advisory_xact_lock" in str(statement)
        self.locks.extend(values.values())
