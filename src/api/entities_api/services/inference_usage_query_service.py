"""Read-only token accounting over the immutable attempt identities.

Run summaries cover the lifetime of a logical Run (all execution epochs),
including attempts which name it as their verified root. Child Runs do not
inherit their siblings' usage. Coverage is relative to recorded attempts only;
absence of evidence is not evidence of zero consumption.
"""

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Optional

from projectdavid_orm import InferenceUsageAttempt, Run
from sqlalchemy import and_, case, func, or_, select
from sqlalchemy.orm import Session

from src.api.entities_api.services.inference_usage_service import (
    UsageNotFound,
    UsageValidationError,
)

TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "reasoning_output_tokens",
)


def _measurement():
    return {
        "attempt_count": 0,
        **dict.fromkeys(TOKEN_FIELDS),
        "coverage": {
            field: {"observed_attempts": 0, "final_attempts": 0, "unknown_attempts": 0}
            for field in TOKEN_FIELDS
        },
    }


def _summary():
    return {
        "attempt_count": 0,
        "in_flight_attempts": 0,
        "unavailable_attempts": 0,
        "provider_reported": _measurement(),
        "estimated": _measurement(),
    }


def _add_group(summary, row):
    count = int(row["attempt_count"])
    summary["attempt_count"] += count
    summary["in_flight_attempts"] += int(row["in_flight_attempts"])
    authority = row["authority"]
    if authority not in ("provider_reported", "estimated"):
        summary["unavailable_attempts"] += count
        return
    measurement = summary[authority]
    measurement["attempt_count"] += count
    for field in TOKEN_FIELDS:
        value = row[field]
        if value is not None:
            previous = measurement[field]
            measurement[field] = int(value) + (previous if previous is not None else 0)
        coverage = measurement["coverage"][field]
        coverage["observed_attempts"] += int(row[f"{field}_observed"])
        coverage["final_attempts"] += int(row[f"{field}_final"])


def _finish(summary):
    # Coverage denominators include all recorded attempts, including those
    # measured by the other authority or with no measurement.
    for authority in ("provider_reported", "estimated"):
        for coverage in summary[authority]["coverage"].values():
            coverage["unknown_attempts"] = (
                summary["attempt_count"] - coverage["observed_attempts"]
            )
    # The convenient top-level counts are provider observations only. Estimates
    # are deliberately not mixed in. Subsets are never added to total_tokens.
    summary.update(
        {field: summary["provider_reported"][field] for field in TOKEN_FIELDS}
    )
    return summary


def _effective_authority(attempt):
    # Defense in depth: conflicted response IDs are never measurement evidence.
    return case(
        (attempt.conflicting_response_ids.is_(True), "unavailable"),
        else_=attempt.authority,
    )


def _aggregate_columns(attempt, authority):
    columns = [
        authority.label("authority"),
        func.count().label("attempt_count"),
        func.sum(
            case((attempt.transport_status.in_(("pending", "streaming")), 1), else_=0)
        ).label("in_flight_attempts"),
    ]
    for field in TOKEN_FIELDS:
        column = getattr(attempt, field)
        columns.extend(
            (
                func.sum(column).label(field),
                func.count(column).label(f"{field}_observed"),
                func.sum(
                    case(
                        (column.is_not(None) & attempt.usage_is_final.is_(True), 1),
                        else_=0,
                    )
                ).label(f"{field}_final"),
            )
        )
    return columns


def summarize_run_usage(db: Session, *, owner_user_id: str, run_id: str) -> dict:
    """Return a tenant-scoped, point-in-time summary; never mutate Run.usage.

    The single grouped aggregate statement counts each attempt once, even when
    both its direct Run and root Run match. All numeric sums are SQL aggregates,
    not an unbounded Python load of attempt rows. No live child joins: retained
    accounting evidence survives ordinary child/Assistant deletion.
    """
    if not owner_user_id or not run_id:
        raise UsageNotFound("Run not found")
    owned = db.execute(
        select(Run.id).where(Run.id == run_id, Run.user_id == owner_user_id)
    ).scalar_one_or_none()
    if owned is None:
        raise UsageNotFound("Run not found")

    attempt = InferenceUsageAttempt
    scope = case((attempt.run_id == run_id, "direct"), else_="delegated")
    authority = _effective_authority(attempt)
    columns = [scope.label("scope"), *_aggregate_columns(attempt, authority)]
    rows = db.execute(
        select(*columns)
        .where(
            attempt.owner_user_id == owner_user_id,
            attempt.run_id.is_not(None),
            or_(attempt.run_id == run_id, attempt.root_run_id == run_id),
        )
        .group_by(scope, authority)
    ).mappings()

    overall, direct, delegated = _summary(), _summary(), _summary()
    for row in rows:
        _add_group(overall, row)
        _add_group(direct if row["scope"] == "direct" else delegated, row)

    return {
        "scope": "run_and_root_descendants",
        "coverage_scope": "recorded_attempts_only",
        **_finish(overall),
        "direct": _finish(direct),
        "delegated": _finish(delegated),
    }


# Tenant-wide reads use reservation time, not completion time. A logical
# request may contain several attempts; each attempt is counted once.
_DAY_US = 86_400_000_000
_MAX_TIMESTAMP = 2**63 - 1
_MAX_GROUPS = 1000
_MAX_PAGE = 100
_FILTER_LENGTHS = {
    "provider": 64,
    "model": 256,
    "assistant_id": 64,
    "thread_id": 64,
    "run_id": 64,
    "provider_key_id": 64,
}


@dataclass(frozen=True)
class UsageFilters:
    """Half-open UTC microsecond interval and exact identity snapshots.

    Model means requested model; assistant means effective (executing)
    assistant. Run matches a direct Run or verified root, without live joins.
    """

    start_us: Optional[int] = None
    end_us: Optional[int] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    assistant_id: Optional[str] = None
    thread_id: Optional[str] = None
    run_id: Optional[str] = None
    provider_key_id: Optional[str] = None

    def __post_init__(self):
        for value in (self.start_us, self.end_us):
            if value is not None and (
                type(value) is not int or not 0 <= value <= _MAX_TIMESTAMP  # noqa: E721
            ):
                raise UsageValidationError("Invalid UTC microsecond timestamp")
        if (
            self.start_us is not None
            and self.end_us is not None
            and self.start_us >= self.end_us
        ):
            raise UsageValidationError("Start must precede end")
        for name, length in _FILTER_LENGTHS.items():
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, str) or not value.strip() or len(value) > length
            ):
                raise UsageValidationError(f"Invalid {name} filter")


def _tenant_conditions(owner_user_id, filters):
    if not owner_user_id:
        raise UsageNotFound("Usage not found")
    attempt = InferenceUsageAttempt
    conditions = [attempt.owner_user_id == owner_user_id]
    if filters.start_us is not None:
        conditions.append(attempt.created_at_us >= filters.start_us)
    if filters.end_us is not None:
        conditions.append(attempt.created_at_us < filters.end_us)
    for name, column in (
        ("provider", attempt.provider),
        ("model", attempt.requested_model),
        ("assistant_id", attempt.effective_assistant_id),
        ("thread_id", attempt.thread_id),
        ("provider_key_id", attempt.provider_key_id),
    ):
        value = getattr(filters, name)
        if value is not None:
            conditions.append(column == value)
    if filters.run_id is not None:
        conditions.append(
            or_(attempt.run_id == filters.run_id, attempt.root_run_id == filters.run_id)
        )
    return conditions


def summarize_usage(
    db: Session,
    *,
    owner_user_id: str,
    filters: UsageFilters = UsageFilters(),
    group_by: Optional[str] = None,
) -> dict:
    """Return one SQL snapshot of filtered totals and optional breakdowns.

    Groups are not silently truncated. Narrow the filter when cardinality
    exceeds the explicit bound. A null key denotes unattributed attempts.
    Day keys are UTC midnight Unix microseconds, using integer arithmetic.
    """
    attempt = InferenceUsageAttempt
    conditions = _tenant_conditions(owner_user_id, filters)
    authority = _effective_authority(attempt)
    columns = _aggregate_columns(attempt, authority)
    group = None
    if group_by is not None:
        group = {
            "provider": attempt.provider,
            "model": attempt.requested_model,
            "assistant": attempt.effective_assistant_id,
            "thread": attempt.thread_id,
            "day": attempt.created_at_us - attempt.created_at_us % _DAY_US,
        }.get(group_by)
        if group is None:
            raise UsageValidationError("Unsupported usage grouping")
        columns.insert(0, group.label("group_key"))
    statement = select(*columns).where(*conditions)
    if group is None:
        statement = statement.group_by(authority)
    else:
        # At most three accounting authorities per group. Bound returned
        # rows as well as the number of distinct group keys.
        statement = statement.group_by(group, authority).limit(3 * _MAX_GROUPS + 1)
    overall = _summary()
    groups = {}
    for row in db.execute(statement).mappings():
        _add_group(overall, row)
        if group is not None:
            key = row["group_key"]
            if key not in groups:
                if len(groups) >= _MAX_GROUPS:
                    raise UsageValidationError("Too many usage groups; narrow filters")
                groups[key] = _summary()
            _add_group(groups[key], row)
    return {
        "scope": "tenant",
        "coverage_scope": "recorded_attempts_only",
        **_finish(overall),
        "group_by": group_by,
        "groups": [
            {"key": key, **_finish(groups[key])}
            for key in sorted(groups, key=lambda key: (key is None, key))
        ],
    }


# Explicit public projection: never serialize the ORM object or credential
# material. Conflicted identities cannot expose quarantined measurements.
_ATTEMPT_FIELDS = (
    "attempt_id",
    "provider",
    "requested_model",
    "upstream_model",
    "provider_key_id",
    "logical_request_id",
    "run_id",
    "root_run_id",
    "thread_id",
    "requested_assistant_id",
    "effective_assistant_id",
    "execution_epoch_id",
    "execution_actor_id",
    "created_at_us",
    "started_at_us",
    "finished_at_us",
    "transport_status",
    "authority",
    "usage_is_final",
    "estimator",
    *TOKEN_FIELDS,
    "invalid_usage_frames",
    "conflicting_response_ids",
)


def _attempt_columns():
    return [getattr(InferenceUsageAttempt, field) for field in _ATTEMPT_FIELDS]


def _project_attempt(row):
    result = dict(row)
    if result["conflicting_response_ids"]:
        result.update(dict.fromkeys(TOKEN_FIELDS))
        result.update(authority="unavailable", usage_is_final=None, estimator=None)
    return result


def _encode_cursor(row):
    value = json.dumps([row["created_at_us"], row["attempt_id"]], separators=(",", ":"))
    return base64.urlsafe_b64encode(value.encode("utf-8")).decode("ascii")


def _decode_cursor(after):
    try:
        if not isinstance(after, str) or not 1 <= len(after) <= 2048:
            raise ValueError
        value = json.loads(base64.b64decode(after, altchars=b"-_", validate=True))
        if not isinstance(value, list) or len(value) != 2:
            raise ValueError
        timestamp, attempt_id = value
        if type(timestamp) is not int:  # noqa: E721
            raise ValueError
        if not 0 <= timestamp <= _MAX_TIMESTAMP:
            raise ValueError
        if (
            not isinstance(attempt_id, str)
            or not attempt_id.strip()
            or len(attempt_id) > 64
        ):
            raise ValueError
        return timestamp, attempt_id
    except (ValueError, TypeError, UnicodeError, binascii.Error, RecursionError) as exc:
        raise UsageValidationError("Invalid usage cursor") from exc


def list_usage_attempts(
    db: Session,
    *,
    owner_user_id: str,
    filters: UsageFilters = UsageFilters(),
    limit: int = 50,
    after: Optional[str] = None,
) -> dict:
    """Descending keyset pagination over immutable reservation identity."""
    conditions = _tenant_conditions(owner_user_id, filters)
    if type(limit) is not int or not 1 <= limit <= _MAX_PAGE:  # noqa: E721
        raise UsageValidationError("Usage page limit must be between 1 and 100")
    attempt = InferenceUsageAttempt
    if after is not None:
        timestamp, attempt_id = _decode_cursor(after)
        conditions.append(
            or_(
                attempt.created_at_us < timestamp,
                and_(
                    attempt.created_at_us == timestamp, attempt.attempt_id < attempt_id
                ),
            )
        )
    rows = (
        db.execute(
            select(*_attempt_columns())
            .where(*conditions)
            .order_by(attempt.created_at_us.desc(), attempt.attempt_id.desc())
            .limit(limit + 1)
        )
        .mappings()
        .all()
    )
    has_more = len(rows) > limit
    page = [_project_attempt(row) for row in rows[:limit]]
    return {
        "object": "list",
        "data": page,
        "has_more": has_more,
        "next_cursor": _encode_cursor(page[-1]) if has_more else None,
    }


def retrieve_usage_attempt(db: Session, *, owner_user_id: str, attempt_id: str) -> dict:
    """Return the same not-found result for a foreign or nonexistent attempt."""
    conditions = _tenant_conditions(owner_user_id, UsageFilters())
    if not isinstance(attempt_id, str) or not attempt_id or len(attempt_id) > 64:
        raise UsageNotFound("Usage attempt not found")
    row = (
        db.execute(
            select(*_attempt_columns()).where(
                *conditions, InferenceUsageAttempt.attempt_id == attempt_id
            )
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise UsageNotFound("Usage attempt not found")
    return _project_attempt(row)
