"""what was sent off the platform, and WhatsApp

``deliveries``: one record of what went out for a user, never its contents
(app/core/deliveries.py). ``whatsapp_links``, ``whatsapp_projects``,
``whatsapp_inbound``, ``whatsapp_strangers``: connected phones, the projects
whose content may go there, and what came in (app/core/whatsapp).
``timed_actions.deliver_to``: where a result also goes; every row there now
says nowhere.

Idempotent: a table or a column already there is left alone.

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
    have = inspect(conn).get_table_names()
    if "timed_actions" in have and "deliver_to" not in {c["name"] for c in inspect(conn).get_columns("timed_actions")}:
        op.add_column("timed_actions", sa.Column("deliver_to", sa.Text(), nullable=False, server_default="[]"))
    if "deliveries" not in have:
        op.create_table(
            "deliveries",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("key", sa.String(), nullable=False, unique=True),
            sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
            *_maybe("project_id", "conversation_id", "message_id"), *_must("kind", "target", "part", "state"),
            sa.Column("attempt", sa.Integer(), nullable=False, server_default="1"),
            *_maybe("worker", "beat_at", "outside_id", "url", "error_code"),
            sa.Column("counts", sa.Text(), nullable=True),
            *_must("created_at", "updated_at"),
        )
        op.create_index("ix_deliveries_user_id", "deliveries", ["user_id"])
        op.create_index("idx_deliveries_state", "deliveries", ["state", "kind"])
        op.create_index("idx_deliveries_chat", "deliveries", ["conversation_id"])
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
    conn = op.get_bind()
    have = inspect(conn).get_table_names()
    for table in ("whatsapp_strangers", "whatsapp_inbound", "whatsapp_projects", "whatsapp_links", "deliveries"):
        if table in have:
            op.drop_table(table)
    if "timed_actions" in have and "deliver_to" in {c["name"] for c in inspect(conn).get_columns("timed_actions")}:
        op.drop_column("timed_actions", "deliver_to")
