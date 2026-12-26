"""messages.read_documents and an index for a user's own chats

``messages.read_documents`` (JSON text ``{"ids": [...], "complete": bool}``,
NULL = not known) records which documents an assistant answer was made from,
so an earlier chat can be handed over with the state of the documents behind
it (app/core/earlier_chats.py). ``idx_conversations_owner_updated`` serves the
read of one user's own chats, newest first.

Idempotent: a column or an index already there is left alone.

Revision ID: 0044
Revises: 0043
"""
from __future__ import annotations

from alembic import op
from sqlalchemy import inspect, text

revision = "0044"
down_revision = "0043"
branch_labels = None
depends_on = None

_INDEX = "idx_conversations_owner_updated"


def _has_column(conn, table: str, column: str) -> bool:
    return column in {c["name"] for c in inspect(conn).get_columns(table)}


def _has_index(conn, table: str, name: str) -> bool:
    return name in {i["name"] for i in inspect(conn).get_indexes(table)}


def upgrade() -> None:
    conn = op.get_bind()
    tables = inspect(conn).get_table_names()
    if "messages" in tables and not _has_column(conn, "messages", "read_documents"):
        conn.execute(text("ALTER TABLE messages ADD COLUMN read_documents TEXT"))
    if "conversations" in tables and not _has_index(conn, "conversations", _INDEX):
        op.create_index(_INDEX, "conversations", ["owner_id", "updated_at"])


def downgrade() -> None:
    conn = op.get_bind()
    tables = inspect(conn).get_table_names()
    if "conversations" in tables and _has_index(conn, "conversations", _INDEX):
        op.drop_index(_INDEX, table_name="conversations")
    if "messages" in tables and _has_column(conn, "messages", "read_documents"):
        conn.execute(text("ALTER TABLE messages DROP COLUMN read_documents"))
