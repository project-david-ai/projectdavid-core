"""Persist generated file associations with tool actions and messages."""

import sqlalchemy as sa
from alembic import op

revision = "c62e9b4f107a"
down_revision = "a73d9c2e518f"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "generated_artifacts",
        sa.Column("action_id", sa.String(64), nullable=False),
        sa.Column("file_id", sa.String(64), nullable=False),
        sa.Column("message_id", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("action_id", "file_id"),
        sa.ForeignKeyConstraint(
            ["action_id"],
            ["actions.id"],
            ondelete="CASCADE",
            name="fk_generated_artifacts_action",
        ),
        sa.ForeignKeyConstraint(
            ["file_id"],
            ["files.id"],
            ondelete="CASCADE",
            name="fk_generated_artifacts_file",
        ),
        sa.ForeignKeyConstraint(
            ["message_id"],
            ["messages.id"],
            ondelete="SET NULL",
            name="fk_generated_artifacts_message",
        ),
        mysql_engine="InnoDB",
    )
    op.create_index(
        "idx_generated_artifacts_file_id", "generated_artifacts", ["file_id"]
    )
    op.create_index(
        "idx_generated_artifacts_message_id", "generated_artifacts", ["message_id"]
    )


def downgrade():
    bind = op.get_bind()
    if bind is None or op.get_context().as_sql:
        raise RuntimeError(
            "Generated artifact downgrade requires a live database check."
        )
    count = bind.execute(sa.text("SELECT COUNT(*) FROM generated_artifacts")).scalar()
    if count != 0:
        raise RuntimeError("Cannot remove persisted generated artifact associations.")
    # Drop the table with its indexes; MySQL foreign keys rely on those indexes.
    op.drop_table("generated_artifacts")
