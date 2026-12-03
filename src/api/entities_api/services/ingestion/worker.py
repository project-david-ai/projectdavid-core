"""Single-process CPU ingestion runner. MySQL owns the queue and leases.

Run as a dedicated process, not as an API or Celery task. No public listener
or model defaults are introduced here. Never clear a crashed worker's activity
based on lease expiry. Deployment and query serving are separate checkpoints.
"""

import logging
import os
import signal
from threading import Event
from uuid import uuid4

from fastapi import HTTPException

from .activity import acknowledge_activity, register_activity
from .association_reconciliation import AssociationReconciler
from .embeddings import EmbeddingRuntime
from .execution import ExecutionDrain, execute_claim
from .lifecycle import IngestionConflict, IngestionLifecycle
from .source_reconciliation import SourceReconciler
from .vector_writer import GenerationWriter

logger = logging.getLogger(__name__)


def _expected_conflict(error):
    return isinstance(error, IngestionConflict) or (
        isinstance(error, HTTPException) and error.status_code in (404, 409)
    )


def _report(operation, error):
    # Exceptions can contain document text, storage paths or credentials.
    logger.warning("Ingestion %s failed (%s).", operation, type(error).__name__)


class IngestionWorker:
    def __init__(
        self,
        lifecycle,
        runtime,
        writer,
        sources,
        associations,
        *,
        worker_id=None,
        executor=execute_claim,
    ):
        self.lifecycle = lifecycle
        self.runtime = runtime
        self.writer = writer
        self.sources = sources
        self.associations = associations
        self.worker_id = worker_id or uuid4().hex
        self.executor = executor
        self.cursors = {"document": "", "source": "", "association": ""}

    def _execute(self, claim, drain):
        # Keep exception handling in this frame so the worker does not retain
        # a traceback containing extracted document data during acknowledgement.
        try:
            self.executor(self.lifecycle, claim, self.runtime, self.writer, drain=drain)
        except Exception as error:
            if not _expected_conflict(error):
                _report("execution", error)
            try:
                self.lifecycle.fail(claim, retryable=not isinstance(error, ValueError))
            except Exception as failure:
                if not _expected_conflict(failure):
                    _report("failure transition", failure)

    def run_candidate(self, owner_id, association_id):
        """Only begin source access after the durable activity commit succeeds."""
        try:
            claim = self.lifecycle.claim(owner_id, association_id)
            if claim is None:
                return False
            activity = register_activity(
                self.lifecycle.sessions,
                user_id=claim.user_id,
                worker_id=self.worker_id,
                kind="document",
            )
        except Exception as error:
            if not _expected_conflict(error):
                _report("admission", error)
            return False

        drain = ExecutionDrain()
        # No finally-based acknowledgement: interrupted execution and uncertain
        # external operations must leave a durable blocker for erasure.
        self._execute(claim, drain)
        if drain.confirmed:
            try:
                acknowledge_activity(self.lifecycle.sessions, activity)
            except Exception as error:
                _report("acknowledgement", error)
        else:
            logger.warning("Ingestion activity retained: drain not confirmed.")
        return True

    def _scan(self, name, discover, process):
        """One candidate per pass, advance even on conflicts; wrap at end."""
        try:
            rows = discover(after_id=self.cursors[name], limit=1)
            if not rows:
                self.cursors[name] = ""
                return False
            row = rows[0]
            self.cursors[name] = row[-1]
            return bool(process(*row))
        except Exception as error:
            if not _expected_conflict(error):
                _report(name + " scan", error)
            return False

    def tick(self, stop):
        if stop.is_set():
            return
        self._scan("document", self.lifecycle.due_candidates, self.run_candidate)
        if stop.is_set():
            return
        # Tombstone only. All physical generation cleanup uses the ID-scoped
        # reconciler, never the older broad missing-source delete predicate.
        self._scan("source", self.sources.candidates, self.sources.tombstone)
        if not stop.is_set():
            self._scan(
                "association", self.associations.candidates, self.associations.reclaim
            )

    def run(self, stop, *, poll_seconds=1.0):
        if not 0 < poll_seconds <= 60:
            raise ValueError("Invalid ingestion poll interval.")
        while not stop.is_set():
            self.tick(stop)
            stop.wait(poll_seconds)


def main():
    from qdrant_client import QdrantClient

    from src.api.entities_api.db.database import SessionLocal, wait_for_databases

    logging.basicConfig(level=logging.INFO)
    # Explicit immutable model revision, no mutable Hugging Face tag fallback.
    runtime = EmbeddingRuntime(os.environ["INGESTION_EMBEDDING_MODEL"])
    stop = Event()

    def request_stop(signum, frame):
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    wait_for_databases()
    client = QdrantClient(url=os.environ["QDRANT_URL"], timeout=30)
    try:
        IngestionWorker(
            IngestionLifecycle(SessionLocal),
            runtime,
            GenerationWriter(client),
            SourceReconciler(client, SessionLocal),
            AssociationReconciler(client, SessionLocal),
        ).run(stop)
    finally:
        client.close()


if __name__ == "__main__":
    main()
