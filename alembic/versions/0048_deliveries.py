"""what was sent off the platform

``deliveries``: one record of what went out for a user, never its contents
(app/core/deliveries.py). Idempotent: a table already there is left alone.

Revision ID: 0048
Revises: 0047
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0048"
down_revision = "0047"
branch_labels = None
depends_on = None


def _maybe(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=True) for n in names]


def _must(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=False) for n in names]


def upgrade() -> None:
    conn = op.get_bind()
    if "deliveries" not in inspect(conn).get_table_names():
        op.create_table(
            "deliveries",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("key", sa.String(), nullable=False, unique=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            *_maybe("project_id", "conversation_id", "message_id"), *_must("kind", "target", "part", "state"),
            sa.Column("attempt", sa.Integer(), nullable=False, server_default="1"),
            *_maybe("worker", "beat_at", "outside_id", "error_code"),
            sa.Column("counts", sa.Text(), nullable=True),
            *_maybe("gone_at"), *_must("created_at", "updated_at"),
        )
        op.create_index("ix_deliveries_user_id", "deliveries", ["user_id"])
        op.create_index("idx_deliveries_state", "deliveries", ["state", "kind"])
        op.create_index("idx_deliveries_chat", "deliveries", ["conversation_id"])


def downgrade() -> None:
    if "deliveries" in inspect(op.get_bind()).get_table_names():
        op.drop_table("deliveries")
