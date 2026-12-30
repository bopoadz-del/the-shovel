"""llm_memory owner: a note is the project's or one user's own

``llm_memory`` gains ``owner`` ("" the project's, else a user id) and its key
becomes (project_id, name, owner); ``llm_memory_review`` gains ``note_owner``.
Every note already stored is the project's. No table holds a foreign key to
``llm_memory``.

Idempotent: a column or a key already in place is left alone. On Postgres
all of it is one transaction. (A SQLite database gets its key from
``llm_memory.init_db``, which rebuilds the table whole or not at all.)

Revision ID: 0046
Revises: 0045
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy import inspect

revision = "0046"
down_revision = "0045"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    insp = inspect(bind)
    have = {c["name"] for c in insp.get_columns("llm_memory")}
    if "owner" not in have:
        op.add_column("llm_memory", sa.Column("owner", sa.String(), nullable=False, server_default=""))
    pk = insp.get_pk_constraint("llm_memory")
    if "owner" not in (pk.get("constrained_columns") or []):
        # SQLite's key may be unnamed: batch mode recreates the table.
        with op.batch_alter_table("llm_memory") as t:
            if pk.get("name"):
                t.drop_constraint(pk["name"], type_="primary")
            t.create_primary_key("llm_memory_pkey", ["project_id", "name", "owner"])
    decided = {c["name"] for c in insp.get_columns("llm_memory_review")}
    if "note_owner" not in decided:
        op.add_column("llm_memory_review",
                      sa.Column("note_owner", sa.String(), nullable=False, server_default=""))


def downgrade() -> None:
    raise RuntimeError(
        "not reversible: a project note and a user's note can share "
        "a name; restore llm_memory from backup")
