"""projects: nullable ``cde_project_id`` (the Aconex project an admin connected)

The connector, the aconex block and the construction actions reach only the
CDE project stored here (app.core.cde.binding). Nullable: none is connected.

Idempotent and Postgres-only, like 0031: SQLite dev/test databases get the
column from the ORM or from projects.init_db's column patch.

Revision ID: 20261226_cde_project_id
Revises: 0045
"""
from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20261226_cde_project_id"
down_revision = "0045"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        return
    op.execute(sa.text("ALTER TABLE projects ADD COLUMN IF NOT EXISTS cde_project_id TEXT"))


def downgrade() -> None:
    if op.get_bind().dialect.name == "sqlite":
        return
    op.execute(sa.text("ALTER TABLE projects DROP COLUMN IF EXISTS cde_project_id"))
