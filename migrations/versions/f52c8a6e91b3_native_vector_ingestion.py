"""Durable platform-native vector ingestion."""

import sqlalchemy as sa
from alembic import op

revision = "f52c8a6e91b3"
down_revision = "ef183ba079a1"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "vector_stores",
        sa.Column(
            "embedding_model",
            sa.String(256),
            nullable=True,
        ),
    )

    op.add_column(
        "vector_store_files",
        sa.Column(
            "source_file_id",
            sa.String(64),
            nullable=True,
        ),
    )

    op.add_column(
        "vector_store_files",
        sa.Column(
            "attempt_count",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
    )

    op.add_column(
        "vector_store_files",
        sa.Column(
            "ingestion_generation",
            sa.String(64),
            nullable=True,
        ),
    )

    op.add_column(
        "vector_store_files",
        sa.Column(
            "lease_expires_at",
            sa.BigInteger(),
            nullable=True,
        ),
    )

    op.add_column(
        "vector_store_files",
        sa.Column(
            "next_attempt_at",
            sa.BigInteger(),
            nullable=True,
        ),
    )

    op.add_column(
        "vector_store_files",
        sa.Column(
            "indexed_chunk_count",
            sa.Integer(),
            nullable=True,
        ),
    )

    op.create_unique_constraint(
        "uq_vsf_store_source",
        "vector_store_files",
        ["vector_store_id", "source_file_id"],
    )

    op.create_index(
        "idx_vsf_ingestion_due",
        "vector_store_files",
        ["status", "next_attempt_at"],
    )

    op.create_index(
        "idx_vsf_ingestion_lease",
        "vector_store_files",
        ["status", "lease_expires_at"],
    )


def downgrade():
    bind = op.get_bind()

    managed_files = bind.execute(
        sa.text(
            """
            SELECT COUNT(*)
            FROM vector_store_files
            WHERE source_file_id IS NOT NULL
            """
        )
    ).scalar()

    managed_stores = bind.execute(
        sa.text(
            """
            SELECT COUNT(*)
            FROM vector_stores
            WHERE embedding_model IS NOT NULL
            """
        )
    ).scalar()

    if managed_files or managed_stores:
        raise RuntimeError("Cannot remove active managed ingestion state.")

    op.drop_index(
        "idx_vsf_ingestion_lease",
        table_name="vector_store_files",
    )

    op.drop_index(
        "idx_vsf_ingestion_due",
        table_name="vector_store_files",
    )

    op.drop_constraint(
        "uq_vsf_store_source",
        "vector_store_files",
        type_="unique",
    )

    for column in (
        "indexed_chunk_count",
        "next_attempt_at",
        "lease_expires_at",
        "ingestion_generation",
        "attempt_count",
        "source_file_id",
    ):
        op.drop_column("vector_store_files", column)

    op.drop_column(
        "vector_stores",
        "embedding_model",
    )
