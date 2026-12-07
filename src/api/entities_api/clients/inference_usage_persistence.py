"""Async transport adapter for the transactional usage writer.

Each write owns a fresh session in a worker thread. Never retry a dispatch
claim after an ambiguous commit; terminal observations can be retried exactly.
"""

import asyncio
import logging
import re
from dataclasses import asdict

from anyio import CancelScope
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from src.api.entities_api.services.inference_usage_service import (
    AttemptOutcome,
    AttemptReservation,
    InferenceUsageService,
    UsageConflict,
)

_LOG = logging.getLogger("projectdavid.inference_usage")
_MAX_BIGINT = (1 << 63) - 1


def _outcome(meter):
    counts = asdict(meter.usage) if meter.usage is not None else {}
    invalid = meter.invalid_usage_frames
    if any(value is not None and value > _MAX_BIGINT for value in counts.values()):
        counts = {}
        invalid += 1
    if meter.conflicting_response_ids:
        counts = {}
    response_id = meter.provider_response_id
    if response_id is not None and (
        len(response_id) > 256
        or re.fullmatch(r"[A-Za-z0-9_.:-]+", response_id) is None
        or meter.conflicting_response_ids
    ):
        response_id = None
    return AttemptOutcome(
        transport_status=meter.status,
        authority="provider_reported" if counts else "unavailable",
        provider_response_id=response_id,
        usage_is_final=None,
        invalid_usage_frames=min(invalid, _MAX_BIGINT),
        conflicting_response_ids=meter.conflicting_response_ids,
        **counts,
    )


async def _complete_transaction(operation):
    """Return whether direct asyncio cancellation arrived while writing.

    AnyIO cancellation is shielded; a direct Task.cancel must also not abandon
    a running synchronous transaction. The caller records the committed claim
    before propagating cancellation, so a claimed attempt can be finalized.
    """
    interrupted = False
    with CancelScope(shield=True):
        task = asyncio.create_task(asyncio.to_thread(operation))
        while True:
            try:
                await asyncio.shield(task)
                return interrupted
            except asyncio.CancelledError:
                if task.cancelled():
                    raise
                interrupted = True


class DurableInferenceAccounting:
    def __init__(self, session_factory=None, service=None):
        if session_factory is None:
            # Lazy import: diagnostic-only processes need no accounting schema.
            from src.api.entities_api.db.database import SessionLocal

            session_factory = SessionLocal
        self._session_factory = session_factory
        self._service = service if service is not None else InferenceUsageService()

    def _claim(self, reservation):
        with self._session_factory() as db, db.begin():
            reservation = self._service.resolve_execution_lineage(
                db, identity=reservation
            )
            self._service.reserve_attempt(db, identity=reservation)
            if not self._service.claim_attempt(
                db,
                owner_user_id=reservation.owner_user_id,
                attempt_id=reservation.attempt_id,
            ):
                raise UsageConflict("Inference attempt was already claimed")

    async def claim(self, identity, meter, logical_request_id):
        reservation = AttemptReservation(
            attempt_id=meter.attempt_id,
            owner_user_id=identity.owner_user_id,
            provider=identity.provider,
            requested_model=identity.requested_model,
            upstream_model=meter.model,
            provider_key_id=identity.provider_key_id,
            logical_request_id=logical_request_id,
            run_id=identity.run_id,
            thread_id=identity.thread_id,
            requested_assistant_id=identity.requested_assistant_id,
            root_run_id=identity.root_run_id,
            effective_assistant_id=identity.effective_assistant_id,
            execution_epoch_id=identity.execution_epoch_id,
            execution_actor_id=identity.execution_actor_id,
        )
        return await _complete_transaction(lambda: self._claim(reservation))

    def _finalize(self, identity, attempt_id, outcome):
        with self._session_factory() as db, db.begin():
            self._service.finalize_attempt(
                db,
                owner_user_id=identity.owner_user_id,
                attempt_id=attempt_id,
                outcome=outcome,
            )

    async def finalize(self, identity, meter):
        outcome = _outcome(meter)

        def write():
            # A commit acknowledgement can be lost. The exact same immutable
            # outcome is safe to replay; no provider request is ever retried here.
            for attempt in range(3):
                try:
                    self._finalize(identity, meter.attempt_id, outcome)
                    return
                except DBAPIError as exc:
                    if attempt == 2 or not (
                        exc.connection_invalidated
                        or isinstance(exc, (OperationalError, InterfaceError))
                    ):
                        raise
                    _LOG.warning("INFERENCE_USAGE finalization retry")

        return await _complete_transaction(write)
