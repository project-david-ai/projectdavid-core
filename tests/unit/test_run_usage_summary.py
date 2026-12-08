"""Aggregate actual ORM attempt rows without relying on the legacy Run JSON."""

import pytest
from fastapi import HTTPException
from projectdavid_orm import Base, InferenceUsageAttempt, Run, User
from sqlalchemy import delete, event
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.services.inference_usage_query_service import (
    TOKEN_FIELDS,
    summarize_run_usage,
)
from src.api.entities_api.services.inference_usage_service import UsageNotFound


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def foreign_keys(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(
        engine, tables=[User.__table__, Run.__table__, InferenceUsageAttempt.__table__]
    )
    with engine.begin() as conn:
        conn.execute(User.__table__.insert(), [{"id": "a"}, {"id": "b"}])
        conn.execute(
            Run.__table__.insert(),
            [
                {
                    "id": run_id,
                    "user_id": owner,
                    "thread_id": "thread",
                    "assistant_id": "assistant",
                    "object": "thread.run",
                    "status": "queued",
                    "usage": {"total_tokens": 999999},
                }
                for run_id, owner in (
                    ("root", "a"),
                    ("child", "a"),
                    ("sibling", "a"),
                    ("ordinary", "a"),
                    ("foreign", "b"),
                )
            ],
        )
    try:
        with sessionmaker(bind=engine)() as session:
            yield session
    finally:
        engine.dispose()


def record(db, attempt_id, **changes):
    values = dict(
        attempt_id=attempt_id,
        owner_user_id="a",
        provider="hyperbolic",
        requested_model="hyperbolic/model",
        upstream_model="model",
        run_id="root",
        root_run_id="root",
        created_at_us=1,
        started_at_us=2,
        finished_at_us=3,
        transport_status="completed",
        authority="provider_reported",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
        cached_input_tokens=2,
        reasoning_output_tokens=1,
    )
    values.update(changes)
    db.execute(InferenceUsageAttempt.__table__.insert().values(**values))


def unknown(db, attempt_id, **changes):
    values = dict.fromkeys(TOKEN_FIELDS)
    values["authority"] = "unavailable"
    values.update(changes)
    record(db, attempt_id, **values)


def summary(db, run_id="root", owner="a"):
    return summarize_run_usage(db, owner_user_id=owner, run_id=run_id)


def test_no_attempts_never_uses_legacy_json_or_fabricates_zero(db):
    usage = summary(db)
    assert usage["attempt_count"] == 0
    assert usage["total_tokens"] is None
    assert usage["coverage_scope"] == "recorded_attempts_only"
    assert usage["provider_reported"]["coverage"]["total_tokens"] == {
        "observed_attempts": 0,
        "final_attempts": 0,
        "unknown_attempts": 0,
    }


def test_root_includes_own_and_delegated_attempts_exactly_once(db):
    record(db, "first", provider_response_id="same-response")
    record(db, "second", run_id="child", provider_response_id="same-response")
    record(db, "third", run_id="sibling")
    usage = summary(db)
    assert usage["attempt_count"] == 3
    assert usage["input_tokens"] == 30
    assert usage["output_tokens"] == 15
    assert usage["total_tokens"] == 45
    assert usage["cached_input_tokens"] == 6
    assert usage["reasoning_output_tokens"] == 3
    assert usage["direct"]["total_tokens"] == 15
    assert usage["delegated"]["total_tokens"] == 30


def test_child_does_not_inherit_siblings_or_parent(db):
    record(db, "parent")
    record(db, "child", run_id="child")
    record(db, "sibling", run_id="sibling")
    usage = summary(db, "child")
    assert usage["attempt_count"] == 1
    assert usage["total_tokens"] == 15
    assert usage["delegated"]["total_tokens"] is None


def test_ordinary_run_without_epoch_is_counted(db):
    record(db, "ordinary", run_id="ordinary", root_run_id=None)
    assert summary(db, "ordinary")["total_tokens"] == 15
    assert summary(db)["total_tokens"] is None


def test_tenant_scope_and_ownership(db):
    record(db, "ours")
    # Even inconsistent historical foreign snapshots must not leak usage.
    record(db, "foreign", owner_user_id="b", run_id="foreign", root_run_id="root")
    assert summary(db)["attempt_count"] == 1
    with pytest.raises(UsageNotFound):
        summary(db, owner="b")
    with pytest.raises(UsageNotFound):
        summary(db, "missing")


def test_partial_zero_unknown_and_finality_are_field_specific(db):
    record(
        db,
        "zero",
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        cached_input_tokens=0,
        reasoning_output_tokens=0,
        usage_is_final=True,
    )
    record(
        db,
        "partial",
        output_tokens=None,
        total_tokens=None,
        cached_input_tokens=None,
        reasoning_output_tokens=None,
    )
    unknown(db, "unknown")
    usage = summary(db)
    assert usage["input_tokens"] == 10
    assert usage["total_tokens"] == 0
    assert usage["provider_reported"]["coverage"]["total_tokens"] == {
        "observed_attempts": 1,
        "final_attempts": 1,
        "unknown_attempts": 2,
    }
    assert usage["provider_reported"]["coverage"]["input_tokens"] == {
        "observed_attempts": 2,
        "final_attempts": 1,
        "unknown_attempts": 1,
    }


def test_estimates_are_separate_from_provider_observations(db):
    record(db, "reported")
    record(db, "estimate", authority="estimated", estimator="test-v1")
    usage = summary(db)
    assert usage["total_tokens"] == 15
    assert usage["estimated"]["total_tokens"] == 15
    assert usage["provider_reported"]["attempt_count"] == 1
    assert usage["estimated"]["attempt_count"] == 1
    coverage = usage["provider_reported"]["coverage"]["total_tokens"]
    assert coverage["unknown_attempts"] == 1


def test_estimate_only_does_not_become_provider_total(db):
    record(db, "estimate", authority="estimated", estimator="test-v1")
    usage = summary(db)
    assert usage["total_tokens"] is None
    assert usage["estimated"]["total_tokens"] == 15


def test_active_failed_cancelled_and_conflicting_attempts(db):
    unknown(db, "active", transport_status="streaming", finished_at_us=None)
    unknown(
        db,
        "pending",
        transport_status="pending",
        started_at_us=None,
        finished_at_us=None,
    )
    record(db, "failed", transport_status="failed")
    record(db, "cancelled", transport_status="cancelled")
    record(db, "conflict", conflicting_response_ids=True)
    usage = summary(db)
    assert usage["attempt_count"] == 5
    assert usage["in_flight_attempts"] == 2
    assert usage["unavailable_attempts"] == 3
    assert usage["total_tokens"] == 30
    assert usage["provider_reported"]["coverage"]["total_tokens"]["final_attempts"] == 0


def test_historical_child_deletion_keeps_root_usage(db):
    record(db, "child", run_id="child")
    db.execute(delete(Run.__table__).where(Run.id == "child"))
    assert summary(db)["delegated"]["total_tokens"] == 15
    with pytest.raises(UsageNotFound):
        summary(db, "child")


def test_stateless_usage_excluded(db):
    record(db, "stateless", run_id=None, root_run_id=None)
    assert summary(db)["attempt_count"] == 0


def test_generic_run_field_writer_rejects_usage(monkeypatch):
    from src.api.entities_api.services import runs_service

    def unexpected_session():
        pytest.fail("Usage mutation must be rejected before opening a session")

    monkeypatch.setattr(runs_service, "SessionLocal", unexpected_session)
    assert "usage" not in runs_service.MUTABLE_RUN_FIELDS
    for owner in ("a", None):
        with pytest.raises(HTTPException) as error:
            runs_service.RunService().update_run_fields(
                "root", user_id=owner, usage={"total_tokens": 1}
            )
        assert error.value.status_code == 422


@pytest.fixture
def run_service(db, monkeypatch):
    from contextlib import nullcontext

    from src.api.entities_api.services import runs_service

    monkeypatch.setattr(runs_service, "SessionLocal", lambda: nullcontext(db))
    monkeypatch.setenv("INFERENCE_USAGE_PERSISTENCE", "1")
    return runs_service.RunService()


def test_retrieve_run_exposes_typed_usage(db, run_service):
    record(db, "root-attempt")
    record(db, "worker-attempt", run_id="child")
    run = run_service.retrieve_run("root", user_id="a")
    assert run.usage.total_tokens == 30
    assert run.usage.direct.total_tokens == 15
    assert run.usage.delegated.total_tokens == 15
    assert run.usage.provider_reported.coverage.total_tokens.observed_attempts == 2
    assert run.model_dump(mode="json")["usage"]["total_tokens"] == 30


def test_retrieve_run_without_records_returns_null(run_service):
    assert run_service.retrieve_run("root", user_id="a").usage is None


def test_retrieve_run_unknown_tokens_returns_summary(db, run_service):
    unknown(db, "unknown")
    usage = run_service.retrieve_run("root", user_id="a").usage
    assert usage.total_tokens is None
    assert usage.attempt_count == 1
    assert usage.provider_reported.coverage.total_tokens.unknown_attempts == 1


def test_disabled_retrieval_does_not_query_ledger(run_service, monkeypatch):
    from src.api.entities_api.services import inference_usage_query_service

    def unexpected_query(*args, **kwargs):
        pytest.fail("Disabled accounting must not query the ledger")

    monkeypatch.setattr(
        inference_usage_query_service, "summarize_run_usage", unexpected_query
    )
    monkeypatch.setenv("INFERENCE_USAGE_PERSISTENCE", "0")
    assert run_service.retrieve_run("root", user_id="a").usage is None


def test_internal_poll_does_not_query_ledger(run_service, monkeypatch):
    from src.api.entities_api.services import inference_usage_query_service

    def unexpected_query(*args, **kwargs):
        pytest.fail("Internal Run polling must not query the ledger")

    monkeypatch.setattr(
        inference_usage_query_service, "summarize_run_usage", unexpected_query
    )
    assert run_service.retrieve_run("root").usage is None


def test_foreign_run_rejected_before_accounting_query(run_service, monkeypatch):
    from src.api.entities_api.services import inference_usage_query_service

    def unexpected_query(*args, **kwargs):
        pytest.fail("Foreign Run must not query the ledger")

    monkeypatch.setattr(
        inference_usage_query_service, "summarize_run_usage", unexpected_query
    )
    with pytest.raises(HTTPException) as error:
        run_service.retrieve_run("root", user_id="b")
    assert error.value.status_code == 403


def test_retrieve_run_ledger_failure_is_not_hidden(run_service, monkeypatch):
    from src.api.entities_api.services import inference_usage_query_service

    def failed_query(*args, **kwargs):
        raise RuntimeError("ledger unavailable")

    monkeypatch.setattr(
        inference_usage_query_service, "summarize_run_usage", failed_query
    )
    with pytest.raises(RuntimeError, match="ledger unavailable"):
        run_service.retrieve_run("root", user_id="a")
