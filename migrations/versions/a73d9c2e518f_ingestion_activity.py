"""Track detached ingestion activities until positively acknowledged."""

import sqlalchemy as sa
from alembic import op

revision = "a73d9c2e518f"
down_revision = "f52c8a6e91b3"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ingestion_activities",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("user_id", sa.String(64), nullable=False),
        sa.Column("worker_id", sa.String(64), nullable=False),
        sa.Column("kind", sa.String(24), nullable=False),
        sa.Column("started_at", sa.BigInteger(), nullable=False),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            ondelete="RESTRICT",
            name="fk_ingestion_activity_user",
        ),
        mysql_engine="InnoDB",
    )
    op.create_index("idx_ingestion_activity_owner", "ingestion_activities", ["user_id"])


def downgrade():
    count = (
        op.get_bind()
        .execute(sa.text("SELECT COUNT(*) FROM ingestion_activities"))
        .scalar()
    )
    if count:
        raise RuntimeError("Cannot remove outstanding ingestion activity evidence.")
    op.drop_index("idx_ingestion_activity_owner", table_name="ingestion_activities")
    op.drop_table("ingestion_activities")
