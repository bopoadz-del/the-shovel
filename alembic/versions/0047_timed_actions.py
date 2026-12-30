"""the confirm step, timed actions and how a turn ended

``confirmations``: something prepared for a user that is not done until they
press the button on its card (app/core/confirm.py). ``timed_actions`` and
``timed_action_runs``: questions put again at set times, and each time one was
due (app/core/timed_actions.py). ``messages.turn_end``: how the turn that made
an answer ended (JSON text); every row there now stays NULL, "not known".

Idempotent: a table or a column already there is left alone.

Revision ID: 0047
Revises: 0046
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0047"
down_revision = "0046"
branch_labels = None
depends_on = None


def _maybe(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=True) for n in names]


def _must(*names: str) -> list[sa.Column]:
    return [sa.Column(n, sa.String(), nullable=False) for n in names]


def _user() -> sa.Column:
    return sa.Column("user_id", sa.String(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False)


def upgrade() -> None:
    conn = op.get_bind()
    have = inspect(conn).get_table_names()
    if "messages" in have and "turn_end" not in {c["name"] for c in inspect(conn).get_columns("messages")}:
        op.add_column("messages", sa.Column("turn_end", sa.Text(), nullable=True))
    if "confirmations" not in have:
        op.create_table(
            "confirmations",
            sa.Column("id", sa.String(), primary_key=True), _user(),
            *_maybe("project_id", "conversation_id"), *_must("kind"),
            sa.Column("payload", sa.Text(), nullable=True),
            sa.Column("card", sa.Text(), nullable=True),
            *_must("version", "state"),
            sa.Column("result", sa.Text(), nullable=True),
            sa.Column("counts", sa.Text(), nullable=True),
            *_maybe("file", "worker", "started_at", "beat_at"), *_must("created_at", "expires_at"),
        )
        op.create_index("ix_confirmations_user_id", "confirmations", ["user_id"])
        op.create_index("idx_confirmations_chat", "confirmations", ["conversation_id"])
    if "timed_actions" not in have:
        op.create_table(
            "timed_actions",
            sa.Column("id", sa.String(), primary_key=True), _user(),
            *_must("project_id", "title"), sa.Column("question", sa.Text(), nullable=False),
            *_must("first_local"), sa.Column("repeat_rule", sa.String(), nullable=False, server_default=""),
            *_must("time_zone", "state"), *_maybe("reason", "next_run_at"),
            sa.Column("failures", sa.Integer(), nullable=False, server_default="0"),
            *_must("created_at", "updated_at"),
        )
        op.create_index("ix_timed_actions_user_id", "timed_actions", ["user_id"])
        op.create_index("idx_timed_actions_due", "timed_actions", ["state", "next_run_at"])
    if "timed_action_runs" not in have:
        op.create_table(
            "timed_action_runs",
            sa.Column("id", sa.String(), primary_key=True),
            sa.Column("action_id", sa.String(), sa.ForeignKey("timed_actions.id", ondelete="CASCADE"), nullable=False),
            *_must("user_id", "due_at"), *_maybe("not_before", "started_at", "ended_at"),
            *_must("state"), *_maybe("reason"),
            sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("failed_tries", sa.Integer(), nullable=False, server_default="0"),
            *_maybe("worker", "beat_at", "conversation_id", "message_id", "seen_at"),
            sa.UniqueConstraint("action_id", "due_at", name="uq_timed_action_runs_due"),
        )
        op.create_index("ix_timed_action_runs_user_id", "timed_action_runs", ["user_id"])
        op.create_index("idx_timed_action_runs_state", "timed_action_runs", ["state", "due_at"])
        op.create_index("idx_timed_action_runs_chat", "timed_action_runs", ["conversation_id"])


def downgrade() -> None:
    conn = op.get_bind()
    have = inspect(conn).get_table_names()
    for table in ("timed_action_runs", "timed_actions", "confirmations"):
        if table in have:
            op.drop_table(table)
    if "messages" in have and "turn_end" in {c["name"] for c in inspect(conn).get_columns("messages")}:
        op.drop_column("messages", "turn_end")
