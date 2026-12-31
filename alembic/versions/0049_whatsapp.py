"""WhatsApp: connected phones and what came in

``whatsapp_links``, ``whatsapp_projects``, ``whatsapp_inbound``,
``whatsapp_strangers``: the phone a user connected, the projects whose content
may go there, and what came in (app/core/whatsapp/store.py).

Idempotent: a table already there is left alone.

Revision ID: 0049
Revises: 0048
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0049"
down_revision = "0048"
branch_labels = None
depends_on = None


def _maybe(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=True) for n in names]


def _must(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=False) for n in names]


def upgrade() -> None:
    have = inspect(op.get_bind()).get_table_names()
    if "whatsapp_links" not in have:
        op.create_table(
            "whatsapp_links",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"),
                      nullable=False, unique=True),
            *_must("state"), *_maybe("code_hash", "code_expires_at"),
            sa.Column("wa_user_id", sa.String(), nullable=True, unique=True),
            sa.Column("phone_enc", sa.Text(), nullable=True), *_maybe("shown_tail"),
            *_must("password_mark"),
            sa.Column("time_zone", sa.String(), nullable=False, server_default=""),
            *_maybe("project_id", "conversation_id"),
            sa.Column("colleagues_may_write", sa.Boolean(), nullable=False, server_default=sa.text("false")),
            *_maybe("last_inbound_at", "turn_owner", "turn_lease_until"), *_must("created_at"),
        )
        op.create_index("ix_whatsapp_links_code_hash", "whatsapp_links", ["code_hash"])
    if "whatsapp_projects" not in have:
        op.create_table(
            "whatsapp_projects",
            sa.Column("project_id", sa.String(), sa.ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True),
            *_must("allowed_by", "allowed_at"),
        )
    if "whatsapp_inbound" not in have:
        op.create_table(
            "whatsapp_inbound",
            sa.Column("message_id", sa.String(), primary_key=True),
            sa.Column("link_id", sa.String(), sa.ForeignKey("whatsapp_links.id", ondelete="CASCADE"), nullable=True),
            *_maybe("project_id", "conversation_id"), *_must("kind"),
            sa.Column("body_enc", sa.Text(), nullable=True),
            sa.Column("reply_to_enc", sa.Text(), nullable=True),
            *_must("received_at", "sent_at", "state"), *_maybe("said_id"),
        )
        op.create_index("ix_whatsapp_inbound_link_id", "whatsapp_inbound", ["link_id"])
        op.create_index("idx_whatsapp_inbound_open", "whatsapp_inbound", ["state", "received_at"])
    if "whatsapp_strangers" not in have:
        op.create_table("whatsapp_strangers", sa.Column("sender_hash", sa.String(), primary_key=True),
                        *_must("replied_on"))
        op.create_index("ix_whatsapp_strangers_replied_on", "whatsapp_strangers", ["replied_on"])


def downgrade() -> None:
    have = inspect(op.get_bind()).get_table_names()
    for table in ("whatsapp_strangers", "whatsapp_inbound", "whatsapp_projects", "whatsapp_links"):
        if table in have:
            op.drop_table(table)
