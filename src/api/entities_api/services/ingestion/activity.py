"""Detached activity admission and positive drain acknowledgement.

The worker must register before touching source bytes or starting embedding.
It may acknowledge only after its execution and temporary-file cleanup have
actually finished. A lease, timeout, exception, or process heartbeat is not
an acknowledgement. No automatic expiry or forced clearance is provided.
"""

import time
from dataclasses import dataclass
from uuid import uuid4

from fastapi import HTTPException
from projectdavid_orm import IngestionActivity
from sqlalchemy import select

from src.api.entities_api.services.erasure_state import lock_user, require_mutable_user


@dataclass(frozen=True)
class Activity:
    id: str
    user_id: str
    worker_id: str


def register_activity(sessions, *, user_id, worker_id, kind, clock=time.time):
    """Commit admission before returning authority to start detached work."""
    if kind not in {"document", "query"}:
        raise ValueError("Invalid ingestion activity kind.")
    for value in (user_id, worker_id):
        if not isinstance(value, str) or not value.strip() or len(value) > 64:
            raise ValueError("Invalid activity identity.")
    token = Activity(uuid4().hex, user_id, worker_id)
    with sessions.begin() as db:
        require_mutable_user(db, user_id)
        db.add(
            IngestionActivity(
                id=token.id,
                user_id=user_id,
                worker_id=worker_id,
                kind=kind,
                started_at=int(clock()),
            )
        )
    return token


def acknowledge_activity(sessions, activity):
    """Internal worker-only acknowledgement after verified local drain.

    Pending erasure must not prevent the worker from acknowledging. Never
    call this merely because a lease expired or a task raised an exception.
    An absent matching record is a harmless no-op (including retry after an
    uncertain acknowledgement commit).
    """
    with sessions.begin() as db:
        if lock_user(db, activity.user_id) is None:
            return False
        row = db.execute(
            select(IngestionActivity)
            .where(
                IngestionActivity.id == activity.id,
                IngestionActivity.user_id == activity.user_id,
                IngestionActivity.worker_id == activity.worker_id,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if row is None:
            return False
        db.delete(row)
        return True


def require_ingestion_drain(db, user_id):
    """Called while holding the quarantined user's canonical row lock."""
    active = db.execute(
        select(IngestionActivity.id)
        .where(IngestionActivity.user_id == user_id)
        .limit(1)
        .with_for_update()
    ).scalar_one_or_none()
    if active is not None:
        raise HTTPException(
            status_code=409,
            detail="Account deletion is pending ingestion worker reconciliation.",
        )
