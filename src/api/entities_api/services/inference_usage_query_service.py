"""Read-only token accounting over the immutable attempt identities.

Run summaries cover the lifetime of a logical Run (all execution epochs),
including attempts which name it as their verified root. Child Runs do not
inherit their siblings' usage. Coverage is relative to recorded attempts only;
absence of evidence is not evidence of zero consumption.
"""

from projectdavid_orm import InferenceUsageAttempt, Run
from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session

from src.api.entities_api.services.inference_usage_service import UsageNotFound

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
    # Defense in depth: conflicted response IDs are never measurement evidence.
    authority = case(
        (attempt.conflicting_response_ids.is_(True), "unavailable"),
        else_=attempt.authority,
    )
    columns = [
        scope.label("scope"),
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
