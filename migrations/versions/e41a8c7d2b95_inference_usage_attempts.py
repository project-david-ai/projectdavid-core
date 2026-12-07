"""Create tenant-owned inference usage ledger.

Revision ID: e41a8c7d2b95
Revises: c62e9b4f107a
"""

import sqlalchemy as sa
from alembic import context, op

revision = "e41a8c7d2b95"
down_revision = "c62e9b4f107a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "inference_usage_attempts",
        sa.Column("attempt_id", sa.String(64), nullable=False),
        sa.Column("owner_user_id", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(64), nullable=False),
        sa.Column("requested_model", sa.String(256), nullable=False),
        sa.Column("upstream_model", sa.String(256), nullable=True),
        sa.Column("provider_key_id", sa.String(64), nullable=True),
        sa.Column("provider_response_id", sa.String(256), nullable=True),
        sa.Column("logical_request_id", sa.String(64), nullable=True),
        sa.Column("run_id", sa.String(64), nullable=True),
        sa.Column("root_run_id", sa.String(64), nullable=True),
        sa.Column("thread_id", sa.String(64), nullable=True),
        sa.Column("requested_assistant_id", sa.String(64), nullable=True),
        sa.Column("effective_assistant_id", sa.String(64), nullable=True),
        sa.Column("execution_epoch_id", sa.String(64), nullable=True),
        sa.Column("execution_actor_id", sa.String(64), nullable=True),
        sa.Column("created_at_us", sa.BigInteger(), nullable=False),
        sa.Column("started_at_us", sa.BigInteger(), nullable=True),
        sa.Column("finished_at_us", sa.BigInteger(), nullable=True),
        sa.Column(
            "transport_status",
            sa.String(32),
            nullable=False,
            server_default="pending",
        ),
        sa.Column(
            "authority",
            sa.String(32),
            nullable=False,
            server_default="unavailable",
        ),
        sa.Column("usage_is_final", sa.Boolean(), nullable=True),
        sa.Column("estimator", sa.String(128), nullable=True),
        sa.Column("input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("output_tokens", sa.BigInteger(), nullable=True),
        sa.Column("total_tokens", sa.BigInteger(), nullable=True),
        sa.Column("cached_input_tokens", sa.BigInteger(), nullable=True),
        sa.Column("reasoning_output_tokens", sa.BigInteger(), nullable=True),
        sa.Column(
            "invalid_usage_frames",
            sa.BigInteger(),
            nullable=False,
            server_default="0",
        ),
        sa.Column(
            "conflicting_response_ids",
            sa.Boolean(),
            nullable=False,
            server_default="0",
        ),
        sa.PrimaryKeyConstraint("attempt_id"),
        sa.ForeignKeyConstraint(["owner_user_id"], ["users.id"], ondelete="CASCADE"),
        sa.CheckConstraint(
            "execution_actor_id IS NULL OR execution_epoch_id IS NOT NULL",
            name="ck_iua_actor_epoch",
        ),
        sa.CheckConstraint(
            "authority IN ('provider_reported', 'estimated', 'unavailable')",
            name="ck_iua_authority",
        ),
        sa.CheckConstraint(
            "(authority = 'unavailable' AND input_tokens IS NULL AND "
            "output_tokens IS NULL AND total_tokens IS NULL AND "
            "cached_input_tokens IS NULL AND reasoning_output_tokens IS NULL) OR "
            "(authority <> 'unavailable' AND (input_tokens IS NOT NULL OR "
            "output_tokens IS NOT NULL OR total_tokens IS NOT NULL OR "
            "cached_input_tokens IS NOT NULL OR reasoning_output_tokens IS NOT "
            "NULL))",
            name="ck_iua_authority_counts",
        ),
        sa.CheckConstraint(
            "cached_input_tokens >= 0",
            name="ck_iua_cached_input_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "cached_input_tokens IS NULL OR input_tokens IS NULL OR "
            "cached_input_tokens <= input_tokens",
            name="ck_iua_cached_subset",
        ),
        sa.CheckConstraint(
            "(authority = 'estimated' AND estimator IS NOT NULL AND estimator <> "
            "'') OR (authority <> 'estimated' AND estimator IS NULL)",
            name="ck_iua_estimator",
        ),
        sa.CheckConstraint(
            "usage_is_final IS NULL OR NOT usage_is_final OR authority <> "
            "'unavailable'",
            name="ck_iua_finality",
        ),
        sa.CheckConstraint(
            "input_tokens >= 0",
            name="ck_iua_input_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "invalid_usage_frames >= 0",
            name="ck_iua_invalid_usage_frames_nonnegative",
        ),
        sa.CheckConstraint(
            "output_tokens >= 0",
            name="ck_iua_output_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "reasoning_output_tokens >= 0",
            name="ck_iua_reasoning_output_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "reasoning_output_tokens IS NULL OR output_tokens IS NULL OR "
            "reasoning_output_tokens <= output_tokens",
            name="ck_iua_reasoning_subset",
        ),
        sa.CheckConstraint(
            "(transport_status IN ('pending', 'streaming') AND finished_at_us IS "
            "NULL) OR (transport_status NOT IN ('pending', 'streaming') AND "
            "finished_at_us IS NOT NULL)",
            name="ck_iua_terminal_time",
        ),
        sa.CheckConstraint(
            "created_at_us >= 0 AND (started_at_us IS NULL OR started_at_us >= "
            "created_at_us) AND (finished_at_us IS NULL OR finished_at_us >= "
            "created_at_us) AND (started_at_us IS NULL OR finished_at_us IS NULL "
            "OR finished_at_us >= started_at_us)",
            name="ck_iua_timestamp_order",
        ),
        sa.CheckConstraint(
            "total_tokens IS NULL OR ((input_tokens IS NULL OR input_tokens <= "
            "total_tokens) AND (output_tokens IS NULL OR output_tokens <= "
            "total_tokens))",
            name="ck_iua_total_bounds",
        ),
        sa.CheckConstraint(
            "input_tokens IS NULL OR output_tokens IS NULL OR (total_tokens IS "
            "NOT NULL AND total_tokens = input_tokens + output_tokens)",
            name="ck_iua_total_sum",
        ),
        sa.CheckConstraint(
            "total_tokens >= 0",
            name="ck_iua_total_tokens_nonnegative",
        ),
        sa.CheckConstraint(
            "transport_status IN ('pending', 'streaming', 'completed', 'failed', "
            "'incomplete', 'cancelled', 'closed')",
            name="ck_iua_transport_status",
        ),
        mysql_engine="InnoDB",
    )
    op.create_index(
        "ix_iua_owner_provider_time",
        "inference_usage_attempts",
        ["owner_user_id", "provider", "created_at_us"],
    )
    op.create_index(
        "ix_iua_owner_response",
        "inference_usage_attempts",
        ["owner_user_id", "provider", "provider_response_id"],
    )
    op.create_index(
        "ix_iua_owner_root",
        "inference_usage_attempts",
        ["owner_user_id", "root_run_id"],
    )
    op.create_index(
        "ix_iua_owner_run",
        "inference_usage_attempts",
        ["owner_user_id", "run_id"],
    )
    op.create_index(
        "ix_iua_owner_time",
        "inference_usage_attempts",
        ["owner_user_id", "created_at_us", "attempt_id"],
    )
    op.create_index(
        "ix_iua_status_time",
        "inference_usage_attempts",
        ["transport_status", "created_at_us"],
    )


def downgrade() -> None:
    # Run only with inference writers quiesced. Never discard recorded usage.
    if context.is_offline_mode():
        raise RuntimeError("Offline downgrade cannot verify an empty usage ledger")
    connection = op.get_bind()
    if (
        connection.execute(
            sa.text("SELECT 1 FROM inference_usage_attempts LIMIT 1")
        ).first()
        is not None
    ):
        raise RuntimeError("Refusing to drop a nonempty inference usage ledger")
    op.drop_table("inference_usage_attempts")
