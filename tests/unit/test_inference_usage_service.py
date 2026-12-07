"""Persistence contract against the released ORM schema (SQLite unit tests).

The admission gate is injected here: these are writer tests, not a substitute
for the existing erasure-state or MySQL concurrency tests.
"""

from dataclasses import replace
from datetime import datetime, timezone

import pytest
from fastapi import HTTPException
from projectdavid_orm import Base, InferenceUsageAttempt, ProviderKey, Run, User
from projectdavid_orm.projectdavid_orm.execution_ledger import (
    ExecutionActor,
    RunExecutionEpoch,
)
from projectdavid_orm.projectdavid_orm.models import Credential
from sqlalchemy import event, func, select
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.services import inference_usage_service as ledger


@pytest.fixture
def db_factory(monkeypatch):
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def foreign_keys(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(
        engine,
        tables=[
            User.__table__,
            Run.__table__,
            Credential.__table__,
            ProviderKey.__table__,
            RunExecutionEpoch.__table__,
            ExecutionActor.__table__,
            InferenceUsageAttempt.__table__,
        ],
    )
    with engine.begin() as conn:
        conn.execute(User.__table__.insert(), [{"id": "user_a"}, {"id": "user_b"}])
        conn.execute(
            Run.__table__.insert(),
            [
                {
                    "id": rid,
                    "user_id": owner,
                    "thread_id": "thread_a",
                    "assistant_id": "assistant_a",
                    "object": "thread.run",
                    "status": "queued",
                }
                for rid, owner in [
                    ("run_a", "user_a"),
                    ("root_a", "user_a"),
                    ("run_b", "user_b"),
                ]
            ],
        )
        conn.execute(
            Credential.__table__.insert(),
            [
                {
                    "id": f"cred_{suffix}",
                    "owner_id": f"user_{suffix}",
                    "kind": "inference_provider",
                    "encrypted_payload": "test-ciphertext",
                }
                for suffix in ("a", "b")
            ],
        )
        conn.execute(
            ProviderKey.__table__.insert(),
            [
                {
                    "id": f"key_{suffix}",
                    "owner_id": f"user_{suffix}",
                    "credential_id": f"cred_{suffix}",
                    "provider": "hyperbolic",
                    "fingerprint": suffix * 64,
                    "name": "Unit test",
                }
                for suffix in ("a", "b")
            ],
        )
        conn.execute(
            RunExecutionEpoch.__table__.insert(),
            [
                {
                    "id": f"epoch_{suffix}",
                    "run_id": f"run_{suffix}",
                    "root_run_id": "root_a" if suffix == "a" else "run_b",
                    "owner_user_id": f"user_{suffix}",
                    "epoch_number": 1,
                    "state": "running",
                }
                for suffix in ("a", "b")
            ],
        )
        conn.execute(
            ExecutionActor.__table__.insert(),
            [
                {
                    "id": f"actor_{suffix}",
                    "epoch_id": f"epoch_{suffix}",
                    "slot": "worker",
                    "execution_role": "worker",
                    "assistant_id_snapshot": f"effective_{suffix}",
                    "state": "active",
                }
                for suffix in ("a", "b")
            ],
        )

    def admit(db, owner):
        if (
            db.execute(select(User.id).where(User.id == owner)).scalar_one_or_none()
            is None
        ):
            raise HTTPException(status_code=404, detail="Missing user")

    monkeypatch.setattr(ledger, "require_mutable_user", admit)
    try:
        yield sessionmaker(bind=engine)
    finally:
        engine.dispose()


def reservation(**changes):
    return replace(
        ledger.AttemptReservation(
            attempt_id="attempt_a",
            owner_user_id="user_a",
            provider="hyperbolic",
            requested_model="hyperbolic/model",
            upstream_model="model",
            provider_key_id="key_a",
            logical_request_id="request_a",
            run_id="run_a",
            thread_id="thread_a",
            requested_assistant_id="assistant_a",
        ),
        **changes,
    )


def outcome(**changes):
    return replace(
        ledger.AttemptOutcome(
            transport_status="completed",
            authority="provider_reported",
            provider_response_id="response_a",
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            cached_input_tokens=0,
            reasoning_output_tokens=2,
        ),
        **changes,
    )


def read(db_factory, attempt_id="attempt_a", owner="user_a"):
    with db_factory() as db:
        row = ledger.InferenceUsageService().get_attempt(
            db, owner_user_id=owner, attempt_id=attempt_id
        )
        return {
            column.name: getattr(row, column.name) for column in row.__table__.columns
        }


def reserve_and_claim(db_factory, identity=None):
    identity = identity or reservation()
    service = ledger.InferenceUsageService()
    with db_factory.begin() as db:
        service.reserve_attempt(db, identity=identity)
        assert service.claim_attempt(
            db, owner_user_id=identity.owner_user_id, attempt_id=identity.attempt_id
        )


def test_reservation_is_pending_and_durable_only_after_commit(db_factory):
    service = ledger.InferenceUsageService()
    with db_factory() as db:
        service.reserve_attempt(db, identity=reservation())
        db.rollback()
    with pytest.raises(ledger.UsageNotFound):
        read(db_factory)
    with db_factory.begin() as db:
        row = service.reserve_attempt(db, identity=reservation())
        assert row.transport_status == "pending"
        assert row.started_at_us is None
    first = read(db_factory)
    with db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation())
    assert read(db_factory) == first
    assert first["authority"] == "unavailable"
    assert first["total_tokens"] is None


def test_claim_once_and_rollback_is_not_a_claim(db_factory):
    service = ledger.InferenceUsageService()
    with db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation())
    with db_factory() as db:
        assert service.claim_attempt(db, owner_user_id="user_a", attempt_id="attempt_a")
        db.rollback()
    assert read(db_factory)["transport_status"] == "pending"
    with db_factory.begin() as db:
        assert service.claim_attempt(db, owner_user_id="user_a", attempt_id="attempt_a")
    first = read(db_factory)
    with db_factory.begin() as db:
        assert not service.claim_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a"
        )
    assert read(db_factory) == first
    assert first["started_at_us"] >= first["created_at_us"]


def test_terminal_replay_is_idempotent_and_conflicts_fail(db_factory):
    service = ledger.InferenceUsageService()
    reserve_and_claim(db_factory)
    with db_factory.begin() as db:
        assert service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=outcome()
        )
    first = read(db_factory)
    with db_factory.begin() as db:
        assert not service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=outcome()
        )
        assert not service.claim_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a"
        )
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.finalize_attempt(
            db,
            owner_user_id="user_a",
            attempt_id="attempt_a",
            outcome=outcome(output_tokens=6, total_tokens=16),
        )
    assert read(db_factory) == first
    assert first["usage_is_final"] is None
    assert first["finished_at_us"] >= first["started_at_us"]


def test_identity_conflict_and_cross_tenant_access(db_factory):
    service = ledger.InferenceUsageService()
    reserve_and_claim(db_factory)
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation(upstream_model="another"))
    with pytest.raises(ledger.UsageNotFound), db_factory.begin() as db:
        service.get_attempt(db, owner_user_id="user_b", attempt_id="attempt_a")
    with pytest.raises(ledger.UsageNotFound), db_factory.begin() as db:
        service.finalize_attempt(
            db, owner_user_id="user_b", attempt_id="attempt_a", outcome=outcome()
        )
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.reserve_attempt(
            db,
            identity=reservation(
                owner_user_id="user_b", run_id="run_b", provider_key_id="key_b"
            ),
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"run_id": "run_b"},
        {"thread_id": "other"},
        {"requested_assistant_id": "other"},
        {"provider_key_id": "key_b"},
        {"provider": "together-ai"},
        {"root_run_id": "root_a", "execution_epoch_id": "epoch_b"},
        {"root_run_id": "run_b", "execution_epoch_id": "epoch_a"},
        {
            "root_run_id": "root_a",
            "execution_epoch_id": "epoch_a",
            "execution_actor_id": "actor_b",
            "effective_assistant_id": "effective_b",
        },
        {
            "root_run_id": "root_a",
            "execution_epoch_id": "epoch_a",
            "execution_actor_id": "actor_a",
            "effective_assistant_id": "wrong",
        },
    ],
)
def test_mismatched_lineage_and_credentials_rejected(db_factory, changes):
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        ledger.InferenceUsageService().reserve_attempt(
            db, identity=reservation(**changes)
        )
    with pytest.raises(ledger.UsageNotFound):
        read(db_factory)


def test_valid_actor_snapshot_and_multiple_attempts(db_factory):
    identity = reservation(
        root_run_id="root_a",
        execution_epoch_id="epoch_a",
        execution_actor_id="actor_a",
        effective_assistant_id="effective_a",
    )
    service = ledger.InferenceUsageService()
    for attempt_id in ("attempt_a", "attempt_b"):
        reserve_and_claim(db_factory, replace(identity, attempt_id=attempt_id))
        with db_factory.begin() as db:
            service.finalize_attempt(
                db, owner_user_id="user_a", attempt_id=attempt_id, outcome=outcome()
            )
    with db_factory() as db:
        rows = (
            db.execute(
                select(InferenceUsageAttempt).where(
                    InferenceUsageAttempt.owner_user_id == "user_a"
                )
            )
            .scalars()
            .all()
        )
        assert len(rows) == 2
        assert {row.execution_actor_id for row in rows} == {"actor_a"}
        assert sum(row.total_tokens for row in rows) == 30


def test_stateless_attempt_has_no_invented_lineage(db_factory):
    reserve_and_claim(
        db_factory,
        reservation(
            run_id=None,
            thread_id=None,
            requested_assistant_id=None,
        ),
    )
    assert read(db_factory)["run_id"] is None
    with pytest.raises(ledger.UsageValidationError), db_factory.begin() as db:
        ledger.InferenceUsageService().reserve_attempt(
            db, identity=reservation(run_id=None)
        )


def test_claim_rechecks_revocation_but_finalization_preserves_history(db_factory):
    service = ledger.InferenceUsageService()
    reserve_and_claim(db_factory)
    with db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation(attempt_id="attempt_b"))
        db.execute(
            ProviderKey.__table__.update()
            .where(ProviderKey.id == "key_a")
            .values(
                revoked_at=datetime.now(timezone.utc).replace(tzinfo=None),
                fingerprint=None,
            )
        )
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.claim_attempt(db, owner_user_id="user_a", attempt_id="attempt_b")
    with db_factory.begin() as db:
        assert service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=outcome()
        )
    assert read(db_factory)["total_tokens"] == 15


def test_quarantine_blocks_writes(db_factory, monkeypatch):
    reserve_and_claim(db_factory)

    def quarantined(db, owner):
        raise HTTPException(status_code=409, detail="Quarantined")

    monkeypatch.setattr(ledger, "require_mutable_user", quarantined)
    service = ledger.InferenceUsageService()
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation(attempt_id="attempt_b"))
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=outcome()
        )
    assert read(db_factory)["transport_status"] == "streaming"


@pytest.mark.parametrize("claim", [False, True])
def test_recovery_requires_confirmed_inactivity(db_factory, claim):
    service = ledger.InferenceUsageService()
    with db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation())
        if claim:
            service.claim_attempt(db, owner_user_id="user_a", attempt_id="attempt_a")
    with pytest.raises(ledger.UsageValidationError), db_factory.begin() as db:
        service.recover_abandoned_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", confirmed_inactive=False
        )
    with db_factory.begin() as db:
        assert service.recover_abandoned_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", confirmed_inactive=True
        )
        assert not service.claim_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a"
        )
    first = read(db_factory)
    with db_factory.begin() as db:
        assert not service.recover_abandoned_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", confirmed_inactive=True
        )
    assert read(db_factory) == first
    assert first["transport_status"] == "incomplete"
    assert first["total_tokens"] is None
    assert first["authority"] == "unavailable"


@pytest.mark.parametrize(
    "invalid",
    [
        {"input_tokens": True},
        {"input_tokens": -1},
        {"total_tokens": 16},
        {"cached_input_tokens": 11},
        {"reasoning_output_tokens": 6},
        {"invalid_usage_frames": -1},
        {"authority": "unavailable"},
        {"authority": "estimated"},
        {"conflicting_response_ids": True},
        {"provider_response_id": "https://example.com/token"},
        {"transport_status": "streaming"},
    ],
)
def test_invalid_outcome_does_not_change_claim(db_factory, invalid):
    reserve_and_claim(db_factory)
    with pytest.raises(ledger.UsageValidationError), db_factory.begin() as db:
        ledger.InferenceUsageService().finalize_attempt(
            db,
            owner_user_id="user_a",
            attempt_id="attempt_a",
            outcome=outcome(**invalid),
        )
    assert read(db_factory)["transport_status"] == "streaming"


@pytest.mark.parametrize(
    "terminal",
    [
        ledger.AttemptOutcome(transport_status="cancelled"),
        ledger.AttemptOutcome(transport_status="failed", conflicting_response_ids=True),
        ledger.AttemptOutcome(
            transport_status="closed", authority="provider_reported", output_tokens=0
        ),
        ledger.AttemptOutcome(
            transport_status="completed",
            authority="estimated",
            estimator="test-v1",
            input_tokens=5,
        ),
    ],
)
def test_partial_unknown_zero_and_estimates_remain_distinct(db_factory, terminal):
    reserve_and_claim(db_factory)
    service = ledger.InferenceUsageService()
    with db_factory.begin() as db:
        service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=terminal
        )
    result = read(db_factory)
    assert result["authority"] == terminal.authority
    assert result["input_tokens"] == terminal.input_tokens
    assert result["output_tokens"] == terminal.output_tokens
    assert result["total_tokens"] is None


def test_finalize_cannot_resurrect_missing_or_pending_attempt(db_factory):
    service = ledger.InferenceUsageService()
    with pytest.raises(ledger.UsageNotFound), db_factory.begin() as db:
        service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=outcome()
        )
    with db_factory.begin() as db:
        service.reserve_attempt(db, identity=reservation())
    with pytest.raises(ledger.UsageConflict), db_factory.begin() as db:
        service.finalize_attempt(
            db, owner_user_id="user_a", attempt_id="attempt_a", outcome=outcome()
        )
    with db_factory() as db:
        assert db.scalar(select(func.count()).select_from(InferenceUsageAttempt)) == 1
    assert read(db_factory)["transport_status"] == "pending"
