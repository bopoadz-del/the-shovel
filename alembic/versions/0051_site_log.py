"""a project's site log

``site_logs``: the projects whose site log takes messages over WhatsApp, each
with the code of its link. ``site_senders``: the phones that write or wrote to
one; they have no account. ``site_entries``: what they sent, encrypted
(app/core/whatsapp/site_log.py).

Idempotent: a table already there is left alone.

Revision ID: 0051
Revises: 0050
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0051"
down_revision = "0050"
branch_labels = None
depends_on = None


def _project() -> sa.Column:
    return sa.Column("project_id", sa.String(), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)


def upgrade() -> None:
    have = inspect(op.get_bind()).get_table_names()
    if "site_logs" not in have:
        op.create_table(
            "site_logs",
            sa.Column("project_id", sa.String(), sa.ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True),
            sa.Column("code_hash", sa.String(), nullable=False, unique=True),
            sa.Column("code_enc", sa.Text(), nullable=False),
            sa.Column("opened_by", sa.String(), nullable=False),
            sa.Column("opened_at", sa.String(), nullable=False),
        )
    if "site_senders" not in have:
        op.create_table(
            "site_senders",
            sa.Column("id", sa.String(), primary_key=True), _project(),
            sa.Column("wa_user_id", sa.String(), nullable=False),
            sa.Column("name_enc", sa.Text(), nullable=True),
            sa.Column("phone_enc", sa.Text(), nullable=True),
            sa.Column("shown_tail", sa.String(), nullable=True),
            sa.Column("state", sa.String(), nullable=False),
            sa.Column("joined_at", sa.String(), nullable=False),
            sa.Column("left_at", sa.String(), nullable=True),
            sa.Column("told_full_on", sa.String(), nullable=True),
            sa.UniqueConstraint("project_id", "wa_user_id", name="uq_site_senders_project_person"),
        )
        op.create_index("ix_site_senders_project_id", "site_senders", ["project_id"])
        op.create_index("ix_site_senders_wa_user_id", "site_senders", ["wa_user_id"])
    if "site_entries" not in have:
        op.create_table(
            "site_entries",
            sa.Column("id", sa.String(), primary_key=True), _project(),
            sa.Column("sender_id", sa.String(), sa.ForeignKey("site_senders.id", ondelete="CASCADE"), nullable=False),
            sa.Column("message_id", sa.String(), nullable=False, unique=True),
            sa.Column("body_enc", sa.Text(), nullable=False),
            sa.Column("sent_at", sa.String(), nullable=False),
            sa.Column("received_at", sa.String(), nullable=False),
        )
        op.create_index("idx_site_entries_project", "site_entries", ["project_id", "received_at"])


def downgrade() -> None:
    have = inspect(op.get_bind()).get_table_names()
    for table in ("site_entries", "site_senders", "site_logs"):
        if table in have:
            op.drop_table(table)
