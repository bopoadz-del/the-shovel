"""confirmations and deliveries

``confirmations``: something prepared for a user that is not done until they
press the button on its card (app/core/confirm.py). ``deliveries``: one row for
each thing sent off the platform, written before it leaves
(app/core/deliveries.py).

Idempotent: a table already there is left alone.

Revision ID: 0045
Revises: 0044
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0045"
down_revision = "0044"
branch_labels = None
depends_on = None


def _text(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=True) for n in names]


def upgrade() -> None:
    have = inspect(op.get_bind()).get_table_names()
    if "confirmations" not in have:
        op.create_table(
            "confirmations",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            *_text("project_id", "conversation_id"),
            sa.Column("kind", sa.String(), nullable=False),
            sa.Column("payload", sa.Text(), nullable=True),
            sa.Column("card", sa.Text(), nullable=True),
            sa.Column("version", sa.String(), nullable=False),
            sa.Column("state", sa.String(), nullable=False),
            sa.Column("result", sa.Text(), nullable=True),
            sa.Column("counts", sa.Text(), nullable=True),
            *_text("file", "worker", "started_at", "beat_at"),
            sa.Column("created_at", sa.String(), nullable=False),
            sa.Column("expires_at", sa.String(), nullable=False),
        )
        op.create_index("ix_confirmations_user_id", "confirmations", ["user_id"])
        op.create_index("idx_confirmations_chat", "confirmations", ["conversation_id"])
    if "deliveries" not in have:
        op.create_table(
            "deliveries",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("key", sa.String(), nullable=False, unique=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            *_text("project_id", "conversation_id", "message_id"),
            sa.Column("kind", sa.String(), nullable=False),
            sa.Column("target", sa.String(), nullable=False, server_default=""),
            sa.Column("part", sa.String(), nullable=False, server_default=""),
            sa.Column("state", sa.String(), nullable=False),
            sa.Column("attempt", sa.Integer(), nullable=False, server_default="1"),
            *_text("worker", "beat_at", "outside_id", "url", "error_code"),
            sa.Column("counts", sa.Text(), nullable=True),
            sa.Column("created_at", sa.String(), nullable=False),
            sa.Column("updated_at", sa.String(), nullable=False),
        )
        op.create_index("ix_deliveries_user_id", "deliveries", ["user_id"])
        op.create_index("idx_deliveries_chat", "deliveries", ["conversation_id"])


def downgrade() -> None:
    have = inspect(op.get_bind()).get_table_names()
    for table in ("deliveries", "confirmations"):
        if table in have:
            op.drop_table(table)
