"""users: ``pw_version``, the number a session token is issued under

A password change, a reset and a sign-out raise it, and a token issued under
an earlier number is refused. Every existing user starts at 0, which is also
how a token without the number is read, so no one is signed out by the
upgrade.

Revision ID: 0045
Revises: 0044
"""
from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0045"
down_revision = "0044"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        return
    op.execute(sa.text("ALTER TABLE users ADD COLUMN IF NOT EXISTS pw_version INTEGER NOT NULL DEFAULT 0"))


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        return
    op.execute(sa.text("ALTER TABLE users DROP COLUMN IF EXISTS pw_version"))
