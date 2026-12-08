"""Tenant-wide reads of actual accounting rows; no legacy Run usage JSON."""

import pytest
from projectdavid_orm import Base, InferenceUsageAttempt, User
from sqlalchemy import delete, event
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.services import inference_usage_query_service as query
from src.api.entities_api.services.inference_usage_service import (
    UsageNotFound,
    UsageValidationError,
)

DAY = 86_400_000_000


@pytest.fixture
def db():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def foreign_keys(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(
        engine, tables=[User.__table__, InferenceUsageAttempt.__table__]
    )
    with engine.begin() as conn:
        conn.execute(User.__table__.insert(), [{"id": "a"}, {"id": "b"}])
    try:
        with sessionmaker(bind=engine)() as session:
            yield session
    finally:
        engine.dispose()


def record(db, attempt_id, *, timestamp=10, **changes):
    values = dict(
        attempt_id=attempt_id,
        owner_user_id="a",
        provider="hyperbolic",
        requested_model="hyperbolic/model",
        upstream_model="upstream-model",
        provider_key_id="key-a",
        provider_response_id="opaque-response",
        run_id="root",
        root_run_id="root",
        thread_id="thread",
        requested_assistant_id="supervisor",
        effective_assistant_id="actor",
        created_at_us=timestamp,
        started_at_us=timestamp,
        finished_at_us=timestamp,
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


def summarize(db, **kwargs):
    return query.summarize_usage(db, owner_user_id="a", **kwargs)


def attempts(db, **kwargs):
    return query.list_usage_attempts(db, owner_user_id="a", **kwargs)


def test_empty_is_unknown_not_zero(db):
    result = summarize(db, group_by="provider")
    assert result["total_tokens"] is None
    assert result["attempt_count"] == 0
    assert result["groups"] == []
    assert attempts(db) == {
        "object": "list",
        "data": [],
        "has_more": False,
        "next_cursor": None,
    }


def test_includes_stateless_and_delegated_once_excludes_foreign(db):
    record(db, "root")
    record(db, "child", run_id="child")
    record(
        db,
        "stateless",
        run_id=None,
        root_run_id=None,
        thread_id=None,
        requested_assistant_id=None,
        effective_assistant_id=None,
    )
    record(db, "foreign", owner_user_id="b")
    result = summarize(db)
    assert result["attempt_count"] == 3
    assert result["total_tokens"] == 45
    assert result["cached_input_tokens"] == 6
    assert len(attempts(db)["data"]) == 3
    assert (
        summarize(db, filters=query.UsageFilters(run_id="root"))["total_tokens"] == 30
    )
    assert (
        summarize(db, filters=query.UsageFilters(run_id="child"))["total_tokens"] == 15
    )


@pytest.mark.parametrize(
    "name,matching,nonmatching",
    [
        ("provider", "hyperbolic", "together-ai"),
        ("model", "hyperbolic/model", "upstream-model"),
        ("assistant_id", "actor", "supervisor"),
        ("thread_id", "thread", "elsewhere"),
        ("run_id", "root", "elsewhere"),
        ("provider_key_id", "key-a", "key-b"),
    ],
)
def test_identity_filters_shared_by_summary_and_list(db, name, matching, nonmatching):
    record(db, "ours")
    record(db, "foreign", owner_user_id="b")
    for value, expected in ((matching, 1), (nonmatching, 0)):
        filters = query.UsageFilters(**{name: value})
        assert summarize(db, filters=filters)["attempt_count"] == expected
        assert len(attempts(db, filters=filters)["data"]) == expected


def test_half_open_time_bounds_and_combined_filters(db):
    for timestamp in (9, 10, 19, 20):
        record(db, str(timestamp), timestamp=timestamp)
    record(db, "other", timestamp=15, provider="other")
    filters = query.UsageFilters(start_us=10, end_us=20, provider="hyperbolic")
    assert summarize(db, filters=filters)["total_tokens"] == 30
    assert [r["attempt_id"] for r in attempts(db, filters=filters)["data"]] == [
        "19",
        "10",
    ]


def test_grouping_preserves_authority_coverage_and_zero(db):
    record(db, "reported", usage_is_final=True)
    record(db, "estimate", authority="estimated", estimator="test-v1")
    record(
        db,
        "unknown",
        provider="other",
        authority="unavailable",
        **dict.fromkeys(query.TOKEN_FIELDS),
    )
    record(db, "conflict", conflicting_response_ids=True)
    record(db, "zero", provider="other", **dict.fromkeys(query.TOKEN_FIELDS, 0))
    result = summarize(db, group_by="provider")
    assert result["attempt_count"] == 5
    assert result["total_tokens"] == 15
    assert result["estimated"]["total_tokens"] == 15
    assert result["unavailable_attempts"] == 2
    assert result["provider_reported"]["coverage"]["total_tokens"] == {
        "observed_attempts": 2,
        "final_attempts": 1,
        "unknown_attempts": 3,
    }
    a, b = result["groups"]
    assert a["key"] == "hyperbolic" and a["total_tokens"] == 15
    assert b["key"] == "other" and b["total_tokens"] == 0
    assert sum(g["attempt_count"] for g in result["groups"]) == result["attempt_count"]


@pytest.mark.parametrize(
    "dimension,expected",
    [
        ("model", ["hyperbolic/model"]),
        ("assistant", ["actor", None]),
        ("thread", ["thread", None]),
        ("day", [0, DAY]),
    ],
)
def test_group_dimensions_and_utc_boundary(db, dimension, expected):
    record(db, "before", timestamp=DAY - 1)
    record(
        db,
        "after",
        timestamp=DAY,
        run_id=None,
        root_run_id=None,
        effective_assistant_id=None,
        requested_assistant_id=None,
        thread_id=None,
    )
    result = summarize(db, group_by=dimension)
    assert [g["key"] for g in result["groups"]] == expected
    assert result["total_tokens"] == 30


def test_group_overflow_rejected_not_silently_truncated(db, monkeypatch):
    monkeypatch.setattr(query, "_MAX_GROUPS", 1)
    record(db, "a")
    record(db, "b", provider="other")
    with pytest.raises(UsageValidationError, match="Too many"):
        summarize(db, group_by="provider")


def test_cursor_pagination_ties_and_deleted_cursor(db):
    for name in ("a", "b", "c"):
        record(db, name, timestamp=20)
    record(db, "older", timestamp=10)
    record(db, "foreign", timestamp=30, owner_user_id="b")
    first = attempts(db, limit=2)
    assert [r["attempt_id"] for r in first["data"]] == ["c", "b"]
    assert first["has_more"] is True
    db.execute(
        delete(InferenceUsageAttempt).where(InferenceUsageAttempt.attempt_id == "b")
    )
    second = attempts(db, limit=2, after=first["next_cursor"])
    assert [r["attempt_id"] for r in second["data"]] == ["a", "older"]
    assert second["has_more"] is False
    assert second["next_cursor"] is None


def test_cursor_cannot_cross_owner_boundary(db):
    record(db, "a", timestamp=10)
    record(db, "b1", timestamp=20, owner_user_id="b")
    record(db, "b2", timestamp=30, owner_user_id="b")
    cursor = query.list_usage_attempts(db, owner_user_id="b", limit=1)["next_cursor"]
    assert [r["attempt_id"] for r in attempts(db, after=cursor)["data"]] == ["a"]


def test_detail_explicit_projection_and_quarantine(db):
    record(db, "ours", conflicting_response_ids=True, usage_is_final=True)
    result = query.retrieve_usage_attempt(db, owner_user_id="a", attempt_id="ours")
    assert result["authority"] == "unavailable"
    assert result["usage_is_final"] is None
    assert all(result[field] is None for field in query.TOKEN_FIELDS)
    assert result["provider_key_id"] == "key-a"
    assert "owner_user_id" not in result and "provider_response_id" not in result
    assert attempts(db)["data"] == [result]
    for attempt_id in ("ours", "missing"):
        with pytest.raises(UsageNotFound, match="Usage attempt not found"):
            query.retrieve_usage_attempt(db, owner_user_id="b", attempt_id=attempt_id)


def test_in_flight_unavailable_and_explicit_false_finality(db):
    record(
        db,
        "pending",
        started_at_us=None,
        finished_at_us=None,
        transport_status="pending",
        authority="unavailable",
        usage_is_final=False,
        **dict.fromkeys(query.TOKEN_FIELDS),
    )
    result = summarize(db)
    assert result["in_flight_attempts"] == 1
    assert result["unavailable_attempts"] == 1
    assert attempts(db)["data"][0]["usage_is_final"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_us": -1},
        {"end_us": True},
        {"start_us": 10, "end_us": 10},
        {"provider": ""},
        {"model": "x" * 257},
        {"end_us": 2**63},
    ],
)
def test_invalid_filters(kwargs):
    with pytest.raises(UsageValidationError):
        query.UsageFilters(**kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"limit": 0}, {"limit": 101}, {"after": "bad!"}, {"after": ""}]
)
def test_invalid_pagination(db, kwargs):
    with pytest.raises(UsageValidationError):
        attempts(db, **kwargs)


def test_unsupported_group_and_missing_owner(db):
    with pytest.raises(UsageValidationError):
        summarize(db, group_by="untrusted-column")
    with pytest.raises(UsageNotFound):
        query.summarize_usage(db, owner_user_id="")
