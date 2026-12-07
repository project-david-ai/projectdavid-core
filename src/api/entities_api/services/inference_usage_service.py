"""Transactional writer for tenant-owned upstream inference attempts.

Internal trusted service. All identifiers must originate from authenticated
server state, never caller metadata. The caller owns commit/rollback and must
use short, independent sessions: commit the dispatch claim before any upstream
I/O, then finalize in a new transaction. Never hold a DB lock across inference.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, replace

from fastapi import HTTPException
from projectdavid_orm import Action, InferenceUsageAttempt, ProviderKey, Run
from projectdavid_orm.projectdavid_orm.execution_ledger import (
    ExecutionActor,
    RunDelegation,
    RunExecutionEpoch,
)
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.api.entities_api.services.erasure_state import require_mutable_user


class UsageLedgerError(RuntimeError):
    """Base error for the inference usage persistence contract."""


class UsageNotFound(UsageLedgerError):
    """No attempt visible to the authenticated owner."""


class UsageConflict(UsageLedgerError):
    """A write conflicts with admission, provenance or existing evidence."""


class UsageValidationError(UsageLedgerError):
    """Invalid accounting data."""


@dataclass(frozen=True)
class AttemptReservation:
    attempt_id: str
    owner_user_id: str
    provider: str
    requested_model: str
    upstream_model: str
    provider_key_id: str | None = None
    logical_request_id: str | None = None
    run_id: str | None = None
    root_run_id: str | None = None
    thread_id: str | None = None
    requested_assistant_id: str | None = None
    effective_assistant_id: str | None = None
    execution_epoch_id: str | None = None
    execution_actor_id: str | None = None


@dataclass(frozen=True)
class AttemptOutcome:
    transport_status: str
    authority: str = "unavailable"
    provider_response_id: str | None = None
    usage_is_final: bool | None = None
    estimator: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    reasoning_output_tokens: int | None = None
    invalid_usage_frames: int = 0
    conflicting_response_ids: bool = False


_TERMINAL = frozenset({"completed", "failed", "incomplete", "cancelled", "closed"})
_COUNTS = (
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cached_input_tokens",
    "reasoning_output_tokens",
)
_MAX_BIGINT = (1 << 63) - 1


def _now_us() -> int:
    return time.time_ns() // 1_000


def _identifier(value: str | None, field: str, limit: int = 64) -> None:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > limit
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise UsageValidationError(f"Invalid {field}")


def _validate_reservation(identity: AttemptReservation) -> None:
    required = {
        "attempt_id",
        "owner_user_id",
        "provider",
        "requested_model",
        "upstream_model",
    }
    for field, value in asdict(identity).items():
        if value is not None or field in required:
            _identifier(value, field, 256 if field.endswith("model") else 64)
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", identity.provider):
        raise UsageValidationError("Invalid provider code")
    lineage = (
        identity.root_run_id,
        identity.thread_id,
        identity.requested_assistant_id,
        identity.effective_assistant_id,
        identity.execution_epoch_id,
        identity.execution_actor_id,
    )
    if identity.run_id is None:
        if any(value is not None for value in lineage):
            raise UsageValidationError("Stateless attempt cannot contain Run lineage")
    elif identity.thread_id is None or identity.requested_assistant_id is None:
        raise UsageValidationError("Stateful attempt requires Thread and Assistant")
    if identity.execution_epoch_id is None and (
        identity.execution_actor_id is not None or identity.root_run_id is not None
    ):
        raise UsageValidationError("Actor and root Run require verified epoch lineage")
    if identity.execution_epoch_id is not None and identity.root_run_id is None:
        raise UsageValidationError("Epoch requires its verified root Run")
    if (
        identity.effective_assistant_id is not None
        and identity.effective_assistant_id != identity.requested_assistant_id
        and identity.execution_actor_id is None
    ):
        raise UsageValidationError("Different effective Assistant requires an actor")


def _validate_outcome(outcome: AttemptOutcome) -> None:
    if outcome.transport_status not in _TERMINAL:
        raise UsageValidationError("Expected terminal transport status")
    if outcome.authority not in {"provider_reported", "estimated", "unavailable"}:
        raise UsageValidationError("Invalid measurement authority")
    if outcome.provider_response_id is not None:
        _identifier(outcome.provider_response_id, "provider_response_id", 256)
        if not re.fullmatch(r"[A-Za-z0-9_.:-]+", outcome.provider_response_id):
            raise UsageValidationError("Provider response ID must be opaque")
    if (
        outcome.usage_is_final is not None
        and type(outcome.usage_is_final) is not bool  # noqa: E721
    ):
        raise UsageValidationError("Invalid usage finality")
    if type(outcome.conflicting_response_ids) is not bool:  # noqa: E721
        raise UsageValidationError("Invalid response ID conflict flag")
    counts = [getattr(outcome, field) for field in _COUNTS]
    for value in [*counts, outcome.invalid_usage_frames]:
        if value is not None and (
            type(value) is not int or not 0 <= value <= _MAX_BIGINT  # noqa: E721
        ):
            raise UsageValidationError("Invalid token count or diagnostic counter")
    if outcome.invalid_usage_frames is None:
        raise UsageValidationError("Invalid usage frame count must be known")
    has_counts = any(value is not None for value in counts)
    if has_counts != (outcome.authority != "unavailable"):
        raise UsageValidationError("Measurement authority conflicts with counts")
    if outcome.authority == "estimated":
        _identifier(outcome.estimator, "estimator", 128)
    elif outcome.estimator is not None:
        raise UsageValidationError("Estimator is only valid for estimated usage")
    if outcome.usage_is_final is True and outcome.authority == "unavailable":
        raise UsageValidationError("Unavailable usage cannot be final")
    if outcome.conflicting_response_ids and (
        has_counts or outcome.usage_is_final is True
    ):
        raise UsageValidationError("Conflicting response IDs require quarantined usage")
    inp, out, total, cached, reasoning = counts
    if inp is not None and out is not None and total != inp + out:
        raise UsageValidationError("Inconsistent total token count")
    if total is not None and any(
        value is not None and value > total for value in (inp, out)
    ):
        raise UsageValidationError("Token component exceeds total")
    if cached is not None and inp is not None and cached > inp:
        raise UsageValidationError("Cached tokens exceed input tokens")
    if reasoning is not None and out is not None and reasoning > out:
        raise UsageValidationError("Reasoning tokens exceed output tokens")


class InferenceUsageService:
    """Persist attempts without owning the caller's transaction.

    Admission follows the existing User -> erasure receipt lock prefix.
    These methods must be called in a fresh transaction, without pre-held Run,
    actor or credential locks. Admission serializes writes for the same owner.
    A claimed attempt is never eligible for another dispatch, even on replay.
    """

    @staticmethod
    def _admit(db: Session, owner_user_id: str) -> None:
        _identifier(owner_user_id, "owner_user_id")
        try:
            require_mutable_user(db, owner_user_id)
        except HTTPException as exc:
            if exc.status_code in (404, 409):
                raise UsageConflict("Accounting owner unavailable") from None
            raise

    @staticmethod
    def _lookup(
        db: Session, owner_user_id: str, attempt_id: str, *, lock: bool = False
    ):
        _identifier(owner_user_id, "owner_user_id")
        _identifier(attempt_id, "attempt_id")
        stmt = select(InferenceUsageAttempt).where(
            InferenceUsageAttempt.owner_user_id == owner_user_id,
            InferenceUsageAttempt.attempt_id == attempt_id,
        )
        if lock:
            stmt = stmt.with_for_update().execution_options(populate_existing=True)
        return db.execute(stmt).scalar_one_or_none()

    def get_attempt(self, db: Session, *, owner_user_id: str, attempt_id: str):
        row = self._lookup(db, owner_user_id, attempt_id)
        if row is None:
            raise UsageNotFound("Inference attempt not found")
        return row

    def _locked(self, db: Session, owner_user_id: str, attempt_id: str):
        row = self._lookup(db, owner_user_id, attempt_id, lock=True)
        if row is None:
            raise UsageNotFound("Inference attempt not found")
        return row

    @staticmethod
    def _validate_lineage(db: Session, identity: AttemptReservation) -> None:
        """Validate snapshot ownership and associations against live server rows."""
        if identity.run_id is not None:
            run = db.execute(
                select(Run)
                .where(
                    Run.id == identity.run_id,
                    Run.user_id == identity.owner_user_id,
                    Run.thread_id == identity.thread_id,
                    Run.assistant_id == identity.requested_assistant_id,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if run is None:
                raise UsageConflict("Run identity does not match authenticated lineage")
        if identity.root_run_id is not None and identity.root_run_id != identity.run_id:
            root = db.execute(
                select(Run)
                .where(
                    Run.id == identity.root_run_id,
                    Run.user_id == identity.owner_user_id,
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if root is None:
                raise UsageConflict("Root Run does not match authenticated lineage")
        if identity.execution_epoch_id is not None:
            epoch = db.execute(
                select(RunExecutionEpoch)
                .where(
                    RunExecutionEpoch.id == identity.execution_epoch_id,
                    RunExecutionEpoch.owner_user_id == identity.owner_user_id,
                    RunExecutionEpoch.run_id == identity.run_id,
                    RunExecutionEpoch.root_run_id == identity.root_run_id,
                    RunExecutionEpoch.state.in_(("reserved", "running")),
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if epoch is None:
                raise UsageConflict("Execution epoch does not match active lineage")
        if identity.execution_actor_id is not None:
            if identity.effective_assistant_id is None:
                raise UsageValidationError(
                    "Actor requires its effective Assistant snapshot"
                )
            actor = db.execute(
                select(ExecutionActor)
                .where(
                    ExecutionActor.id == identity.execution_actor_id,
                    ExecutionActor.epoch_id == identity.execution_epoch_id,
                    ExecutionActor.assistant_id_snapshot
                    == identity.effective_assistant_id,
                    ExecutionActor.state == "active",
                )
                .with_for_update()
                .execution_options(populate_existing=True)
            ).scalar_one_or_none()
            if actor is None:
                raise UsageConflict("Execution actor does not match active lineage")
        if identity.provider_key_id is not None:
            key = db.execute(
                select(ProviderKey.id)
                .where(
                    ProviderKey.id == identity.provider_key_id,
                    ProviderKey.owner_id == identity.owner_user_id,
                    ProviderKey.provider == identity.provider,
                    ProviderKey.revoked_at.is_(None),
                )
                .with_for_update()
            ).scalar_one_or_none()
            if key is None:
                raise UsageConflict("Provider key does not match active owner/provider")

    def resolve_execution_lineage(
        self, db: Session, *, identity: AttemptReservation
    ) -> AttemptReservation:
        """Resolve identity in the same transaction as dispatch admission.

        Supervisors bind their activated identity in the turn. Research workers
        enter via an authenticated child Run; recover their identity only from
        the durable delegation graph, never from Run or Assistant metadata.
        """
        _validate_reservation(identity)
        if identity.run_id is None:
            return identity

        self._admit(db, identity.owner_user_id)
        run = db.execute(
            select(Run.id)
            .where(
                Run.id == identity.run_id,
                Run.user_id == identity.owner_user_id,
                Run.thread_id == identity.thread_id,
                Run.assistant_id == identity.requested_assistant_id,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if run is None:
            raise UsageConflict("Run identity does not match authenticated lineage")

        # Owner admission serializes epoch creation/activation. Lock the Run
        # first, then its root (if any), then the latest epoch. Reject a changed
        # snapshot rather than silently selecting stale lineage.
        latest = (
            select(RunExecutionEpoch)
            .where(RunExecutionEpoch.run_id == identity.run_id)
            .order_by(RunExecutionEpoch.epoch_number.desc())
            .limit(1)
        )
        hint = db.execute(latest).scalar_one_or_none()
        hint_key = (hint.id, hint.root_run_id) if hint is not None else None
        if hint is not None and hint.root_run_id != identity.run_id:
            root = db.execute(
                select(Run.id)
                .where(
                    Run.id == hint.root_run_id,
                    Run.user_id == identity.owner_user_id,
                )
                .with_for_update()
            ).scalar_one_or_none()
            if root is None:
                raise UsageConflict("Root Run does not match authenticated lineage")
        epoch = db.execute(
            latest.with_for_update().execution_options(populate_existing=True)
        ).scalar_one_or_none()
        epoch_key = (epoch.id, epoch.root_run_id) if epoch is not None else None
        if hint_key != epoch_key:
            raise UsageConflict("Execution epoch changed during accounting admission")

        if epoch is None:
            if identity.execution_epoch_id is not None:
                raise UsageConflict("Bound execution epoch not found")
            return replace(
                identity, effective_assistant_id=identity.requested_assistant_id
            )
        if epoch.owner_user_id != identity.owner_user_id or epoch.state not in (
            "reserved",
            "running",
        ):
            raise UsageConflict("Execution epoch is not active for this owner")

        if epoch.root_run_id == identity.run_id:
            # Never guess which root actor is executing from an active slot.
            if (
                identity.execution_epoch_id != epoch.id
                or identity.root_run_id != epoch.root_run_id
                or identity.execution_actor_id is None
            ):
                raise UsageConflict("Root execution requires its bound actor")
            actor = db.execute(
                select(ExecutionActor.id)
                .where(
                    ExecutionActor.id == identity.execution_actor_id,
                    ExecutionActor.epoch_id == epoch.id,
                    ExecutionActor.slot == "supervisor",
                    ExecutionActor.execution_role.in_(
                        ("research_supervisor", "senior_engineer")
                    ),
                    ExecutionActor.state == "active",
                    ExecutionActor.assistant_id_snapshot
                    == identity.effective_assistant_id,
                )
                .with_for_update()
            ).scalar_one_or_none()
            if actor is None:
                raise UsageConflict("Bound supervisor does not match active lineage")
            return identity

        if identity.execution_epoch_id is not None:
            raise UsageConflict("Child execution cannot use a root supervisor binding")

        # A child epoch alone is insufficient: require its actual parent
        # delegation, same tenant/root, and the parent Action's Run.
        edge = db.execute(
            select(RunDelegation.id)
            .join(
                RunExecutionEpoch,
                RunExecutionEpoch.id == RunDelegation.parent_epoch_id,
            )
            .join(Action, Action.id == RunDelegation.parent_action_id)
            .join(Run, Run.id == RunExecutionEpoch.run_id)
            .where(
                RunDelegation.child_epoch_id == epoch.id,
                RunExecutionEpoch.owner_user_id == identity.owner_user_id,
                RunExecutionEpoch.root_run_id == epoch.root_run_id,
                RunExecutionEpoch.run_id != identity.run_id,
                Run.user_id == identity.owner_user_id,
                Action.run_id == RunExecutionEpoch.run_id,
            )
        ).scalar_one_or_none()
        if edge is None:
            raise UsageConflict("Child execution lacks verified delegation ancestry")
        actor = db.execute(
            select(ExecutionActor)
            .where(
                ExecutionActor.epoch_id == epoch.id,
                ExecutionActor.slot == "research_worker",
                ExecutionActor.execution_role == "research_worker",
                ExecutionActor.assistant_id_snapshot == identity.requested_assistant_id,
                ExecutionActor.state == "active",
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if actor is None:
            raise UsageConflict("Child execution lacks an active matching worker actor")
        return replace(
            identity,
            root_run_id=epoch.root_run_id,
            execution_epoch_id=epoch.id,
            execution_actor_id=actor.id,
            effective_assistant_id=actor.assistant_id_snapshot,
        )

    def reserve_attempt(self, db: Session, *, identity: AttemptReservation):
        """Reserve a pending row; an exact replay returns the existing row.

        Reservation alone never authorizes dispatch. Claim and commit first.
        All failures require caller rollback before the session is reused.
        """
        _validate_reservation(identity)
        self._admit(db, identity.owner_user_id)
        values = asdict(identity)
        existing = self._lookup(
            db, identity.owner_user_id, identity.attempt_id, lock=True
        )
        if existing is not None:
            if any(getattr(existing, key) != value for key, value in values.items()):
                raise UsageConflict(
                    "Attempt identity conflicts with existing reservation"
                )
            return existing
        self._validate_lineage(db, identity)
        row = InferenceUsageAttempt(**values, created_at_us=_now_us())
        db.add(row)
        try:
            db.flush()
        except IntegrityError:
            # The globally unique PK also fences a collision across owners.
            # Do not reveal the other owner or raw DB exception parameters.
            raise UsageConflict("Attempt reservation conflicts with ledger") from None
        return row

    def claim_attempt(
        self, db: Session, *, owner_user_id: str, attempt_id: str
    ) -> bool:
        """Claim dispatch once. Only a True result followed by commit permits I/O."""
        self._admit(db, owner_user_id)
        row = self._locked(db, owner_user_id, attempt_id)
        if row.transport_status != "pending":
            return False
        identity = AttemptReservation(
            **{
                field: getattr(row, field)
                for field in AttemptReservation.__dataclass_fields__
            }
        )
        self._validate_lineage(db, identity)
        row.started_at_us = max(_now_us(), row.created_at_us)
        row.transport_status = "streaming"
        db.flush()
        return True

    def finalize_attempt(
        self,
        db: Session,
        *,
        owner_user_id: str,
        attempt_id: str,
        outcome: AttemptOutcome,
    ) -> bool:
        """Write the terminal observation once; exact replay returns False.

        Finalization uses the stored identity, not live Run/credential rows:
        deletion/revocation after dispatch must not erase its historical use.
        Account erasure admission still applies. No missing row is recreated.
        """
        _validate_outcome(outcome)
        self._admit(db, owner_user_id)
        row = self._locked(db, owner_user_id, attempt_id)
        values = asdict(outcome)
        if row.transport_status in _TERMINAL:
            if any(getattr(row, key) != value for key, value in values.items()):
                raise UsageConflict(
                    "Terminal observation conflicts with existing evidence"
                )
            return False
        if row.transport_status != "streaming":
            raise UsageConflict("Only a claimed attempt may be finalized")
        for key, value in values.items():
            setattr(row, key, value)
        row.finished_at_us = max(_now_us(), row.created_at_us, row.started_at_us or 0)
        db.flush()
        return True

    def recover_abandoned_attempt(
        self,
        db: Session,
        *,
        owner_user_id: str,
        attempt_id: str,
        confirmed_inactive: bool,
    ) -> bool:
        """Close a reservation after external proof that dispatch cannot continue.

        Age alone is NOT proof. The trusted caller must have fenced the worker
        or otherwise proved it cannot dispatch/finalize this attempt. Never
        replace a terminal observation or manufacture token counts.
        """
        if confirmed_inactive is not True:
            raise UsageValidationError("Recovery requires confirmed worker inactivity")
        self._admit(db, owner_user_id)
        row = self._locked(db, owner_user_id, attempt_id)
        if row.transport_status in _TERMINAL:
            return False
        row.transport_status = "incomplete"
        row.finished_at_us = max(_now_us(), row.created_at_us, row.started_at_us or 0)
        db.flush()
        return True
