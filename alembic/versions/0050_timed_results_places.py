"""``timed_actions.deliver_to``: where a result also goes. Every row there now
says nowhere.

Idempotent: a column already there is left alone.

Revision ID: 0050
Revises: 0049
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0050"
down_revision = "0049"
branch_labels = None
depends_on = None


def _columns() -> set:
    seen = inspect(op.get_bind())
    return {c["name"] for c in seen.get_columns("timed_actions")} if "timed_actions" in seen.get_table_names() else set()


def upgrade() -> None:
    have = _columns()
    if have and "deliver_to" not in have:
        op.add_column("timed_actions", sa.Column("deliver_to", sa.Text(), nullable=False, server_default="[]"))


def downgrade() -> None:
    if "deliver_to" in _columns():
        op.drop_column("timed_actions", "deliver_to")
