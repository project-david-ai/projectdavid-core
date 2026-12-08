"""Authenticated read-only access to the inference attempt ledger."""

import os
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from projectdavid_common.schemas.usage_schema import (
    UsageAttempt,
    UsageAttemptPage,
    UsageGroupBy,
    UsageSummary,
)
from sqlalchemy.orm import Session

from src.api.entities_api.dependencies import get_api_key, get_db
from src.api.entities_api.models.models import ApiKey as ApiKeyModel
from src.api.entities_api.services import inference_usage_query_service as usage_query
from src.api.entities_api.services.inference_usage_service import (
    UsageNotFound,
    UsageValidationError,
)

router = APIRouter(
    prefix="/usage",
    tags=["Usage"],
    responses={503: {"description": "Inference accounting is disabled"}},
)
_MAX_TIMESTAMP = 2**63 - 1


def _require_accounting_owner(auth_key: ApiKeyModel = Depends(get_api_key)) -> str:
    # The same deployment gate as authenticated Run usage retrieval. Never
    # return a misleading empty ledger before the accounting migration is ready.
    if os.getenv("INFERENCE_USAGE_PERSISTENCE", "0") != "1":
        raise HTTPException(status_code=503, detail="Inference accounting is disabled")
    return auth_key.user_id


def _filters(
    start_us: Optional[int] = Query(
        None, ge=0, le=_MAX_TIMESTAMP, description="Inclusive UTC Unix microseconds"
    ),
    end_us: Optional[int] = Query(
        None, ge=0, le=_MAX_TIMESTAMP, description="Exclusive UTC Unix microseconds"
    ),
    provider: Optional[str] = Query(None, min_length=1, max_length=64),
    model: Optional[str] = Query(
        None, min_length=1, max_length=256, description="Requested model"
    ),
    assistant_id: Optional[str] = Query(
        None, min_length=1, max_length=64, description="Effective executing Assistant"
    ),
    thread_id: Optional[str] = Query(None, min_length=1, max_length=64),
    run_id: Optional[str] = Query(
        None, min_length=1, max_length=64, description="Direct or verified root Run"
    ),
    provider_key_id: Optional[str] = Query(None, min_length=1, max_length=64),
) -> usage_query.UsageFilters:
    try:
        return usage_query.UsageFilters(
            start_us=start_us,
            end_us=end_us,
            provider=provider,
            model=model,
            assistant_id=assistant_id,
            thread_id=thread_id,
            run_id=run_id,
            provider_key_id=provider_key_id,
        )
    except UsageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("", response_model=UsageSummary)
def summarize_usage(
    owner_user_id: str = Depends(_require_accounting_owner),
    filters: usage_query.UsageFilters = Depends(_filters),
    group_by: Optional[UsageGroupBy] = Query(None),
    db: Session = Depends(get_db),
):
    """Aggregate recorded attempts, separating provider counts and estimates."""
    try:
        return usage_query.summarize_usage(
            db, owner_user_id=owner_user_id, filters=filters, group_by=group_by
        )
    except UsageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except UsageNotFound as exc:
        raise HTTPException(status_code=404, detail="Usage not found") from exc


@router.get("/attempts", response_model=UsageAttemptPage)
def list_usage_attempts(
    owner_user_id: str = Depends(_require_accounting_owner),
    filters: usage_query.UsageFilters = Depends(_filters),
    limit: int = Query(50, ge=1, le=100),
    after: Optional[str] = Query(None, min_length=1, max_length=2048),
    db: Session = Depends(get_db),
):
    """List recorded attempts in descending reservation order; use next_cursor."""
    try:
        return usage_query.list_usage_attempts(
            db, owner_user_id=owner_user_id, filters=filters, limit=limit, after=after
        )
    except UsageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except UsageNotFound as exc:
        raise HTTPException(status_code=404, detail="Usage not found") from exc


@router.get("/attempts/{attempt_id}", response_model=UsageAttempt)
def retrieve_usage_attempt(
    attempt_id: str,
    owner_user_id: str = Depends(_require_accounting_owner),
    db: Session = Depends(get_db),
):
    """Read one owned attempt; foreign and nonexistent IDs are indistinguishable."""
    try:
        return usage_query.retrieve_usage_attempt(
            db, owner_user_id=owner_user_id, attempt_id=attempt_id
        )
    except UsageNotFound as exc:
        raise HTTPException(status_code=404, detail="Usage attempt not found") from exc
