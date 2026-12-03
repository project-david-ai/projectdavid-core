"""Durable association claims. No HTTP or embedding model dependencies.

All mutations use the existing tenant lock, followed by store, source and
association locks. Callers must not perform external writes outside the fence.
This module is intentionally not registered with any router or running worker.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import and_, or_, select

from src.api.entities_api.db.database import SessionLocal
from src.api.entities_api.models.models import File, VectorStore, VectorStoreFile
from src.api.entities_api.services.erasure_state import require_mutable_user

from .embeddings import MODEL_IDENTITY, VECTOR_SIZE

Status = VectorStoreFile.__table__.c.status.type.enum_class
StoreStatus = VectorStore.__table__.c.status.type.enum_class
MAX_SOURCE_BYTES = 100 * 1024 * 1024


class IngestionConflict(RuntimeError):
    """Resource is not eligible or the worker no longer owns the claim."""


@dataclass(frozen=True)
class Claim:
    user_id: str
    association_id: str
    store_id: str
    source_file_id: str
    generation: str
    attempt: int
    collection_name: str
    embedding_model: str
    filename: str


def _now():
    return int(datetime.now(timezone.utc).timestamp())


def _locked(db, model, identifier):
    return db.execute(
        select(model)
        .where(model.id == identifier)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()


def _eligible(store, source, user_id, now):
    if (
        store is None
        or store.user_id != user_id
        or store.deleted_at is not None
        or store.status != StoreStatus.active
        or store.embedding_model != MODEL_IDENTITY
        or store.vector_size != VECTOR_SIZE
        or store.distance_metric.upper() != "COSINE"
        or source is None
        or source.user_id != user_id
        or source.deleted_at is not None
        or not 0 < source.bytes <= MAX_SOURCE_BYTES
        or (
            source.expires_at is not None
            and source.expires_at
            <= datetime.fromtimestamp(now, timezone.utc).replace(tzinfo=None)
        )
    ):
        raise IngestionConflict("Source or managed vector store unavailable.")


def _due(now):
    return or_(
        and_(
            VectorStoreFile.status == Status.queued,
            or_(
                VectorStoreFile.next_attempt_at.is_(None),
                VectorStoreFile.next_attempt_at <= now,
            ),
        ),
        and_(
            VectorStoreFile.status == Status.processing,
            VectorStoreFile.lease_expires_at.is_not(None),
            VectorStoreFile.lease_expires_at <= now,
        ),
    )


class IngestionLifecycle:
    def __init__(
        self,
        session_factory=SessionLocal,
        clock=_now,
        lease_seconds=300,
        max_attempts=3,
    ):
        if lease_seconds <= 0 or max_attempts <= 0:
            raise ValueError("Lease and attempt limits must be positive.")
        self.sessions = session_factory
        self.clock = clock
        self.lease_seconds = lease_seconds
        self.max_attempts = max_attempts

    def admit(self, user_id, store_id, source_file_id, metadata=None):
        """Idempotent attachment of an uploaded file to a configured store."""
        with self.sessions.begin() as db:
            return self.admit_in_session(
                db, user_id, store_id, source_file_id, metadata
            )

    def admit_in_session(self, db, user_id, store_id, source_file_id, metadata=None):
        """Admit under the caller's transaction; caller owns commit/rollback."""
        require_mutable_user(db, user_id)
        store = _locked(db, VectorStore, store_id)
        source = _locked(db, File, source_file_id)
        now = self.clock()
        _eligible(store, source, user_id, now)
        existing = db.execute(
            select(VectorStoreFile)
            .where(
                VectorStoreFile.vector_store_id == store_id,
                VectorStoreFile.source_file_id == source_file_id,
            )
            .with_for_update()
        ).scalar_one_or_none()
        if existing is not None:
            if existing.status == Status.deleted:
                # Keep the durable locator, but never reuse an execution generation.
                existing.status = Status.queued
                existing.attempt_count = 0
                existing.ingestion_generation = None
                existing.lease_expires_at = None
                existing.next_attempt_at = now
                existing.indexed_chunk_count = None
                existing.processed_at = None
                existing.error_message = None
                existing.file_name = source.filename
                existing.meta_data = dict(metadata or {})
                store.file_count += 1
                store.updated_at = now
            return existing.id
        identifier = f"vsf_{uuid4().hex}"
        db.add(
            VectorStoreFile(
                id=identifier,
                vector_store_id=store_id,
                source_file_id=source_file_id,
                file_name=source.filename,
                file_path=source_file_id,
                status=Status.queued,
                attempt_count=0,
                next_attempt_at=now,
                meta_data=dict(metadata or {}),
            )
        )
        store.file_count += 1
        store.updated_at = now
        return identifier

    def due_candidates(self, *, after_id="", limit=100):
        """Discovery only. Every candidate must be revalidated under locks.

        Scan in ID order with a cursor; reset after the end of each pass so
        quarantined or otherwise ineligible rows cannot starve later jobs.
        """
        if not 1 <= limit <= 1000:
            raise ValueError("Invalid discovery limit.")
        with self.sessions() as db:
            return list(
                db.execute(
                    select(VectorStore.user_id, VectorStoreFile.id)
                    .join(
                        VectorStore, VectorStore.id == VectorStoreFile.vector_store_id
                    )
                    .where(
                        VectorStoreFile.id > after_id,
                        VectorStoreFile.source_file_id.is_not(None),
                        VectorStore.deleted_at.is_(None),
                        VectorStore.status == StoreStatus.active,
                        _due(self.clock()),
                    )
                    .order_by(VectorStoreFile.id)
                    .limit(limit)
                ).tuples()
            )

    def _resources(self, db, user_id, association_id):
        require_mutable_user(db, user_id)
        # Discover IDs without taking the association lock out of order.
        locator = db.execute(
            select(VectorStoreFile.vector_store_id, VectorStoreFile.source_file_id)
            .join(VectorStore, VectorStore.id == VectorStoreFile.vector_store_id)
            .where(VectorStoreFile.id == association_id, VectorStore.user_id == user_id)
        ).one_or_none()
        if locator is None or locator.source_file_id is None:
            raise IngestionConflict("Managed association unavailable.")
        store = _locked(db, VectorStore, locator.vector_store_id)
        source = _locked(db, File, locator.source_file_id)
        row = _locked(db, VectorStoreFile, association_id)
        now = self.clock()
        _eligible(store, source, user_id, now)
        if (
            row is None
            or row.vector_store_id != store.id
            or row.source_file_id != source.id
        ):
            raise IngestionConflict("Association changed.")
        return store, source, row, now

    def claim(self, user_id, association_id):
        with self.sessions.begin() as db:
            store, source, row, now = self._resources(db, user_id, association_id)
            queued = row.status == Status.queued and (
                row.next_attempt_at is None or row.next_attempt_at <= now
            )
            expired = row.status == Status.processing and (
                row.lease_expires_at is not None and row.lease_expires_at <= now
            )
            if not (queued or expired):
                return None
            if row.attempt_count >= self.max_attempts:
                row.status = Status.failed
                row.error_message = "Ingestion attempt limit reached."
                row.lease_expires_at = None
                row.next_attempt_at = None
                return None
            row.attempt_count += 1
            row.ingestion_generation = uuid4().hex
            row.lease_expires_at = now + self.lease_seconds
            row.next_attempt_at = None
            row.status = Status.processing
            row.error_message = None
            row.indexed_chunk_count = None
            row.processed_at = None
            return Claim(
                user_id,
                row.id,
                store.id,
                source.id,
                row.ingestion_generation,
                row.attempt_count,
                store.collection_name,
                store.embedding_model,
                source.filename,
            )

    @contextmanager
    def fence(self, claim):
        """Hold tenant and resource locks during one bounded synchronous action.

        All deletion/mutation paths must share this lock order before activation.
        A failed/ambiguous external write still needs generation reconciliation.
        """
        with self.sessions.begin() as db:
            store, source, row, now = self._resources(
                db, claim.user_id, claim.association_id
            )
            if (
                row.status != Status.processing
                or row.ingestion_generation != claim.generation
                or row.lease_expires_at is None
                or row.lease_expires_at <= now
                or store.id != claim.store_id
                or store.collection_name != claim.collection_name
                or source.id != claim.source_file_id
                or store.embedding_model != claim.embedding_model
            ):
                raise IngestionConflict("Ingestion claim lost.")
            yield row
            if row.status == Status.processing:
                row.lease_expires_at = self.clock() + self.lease_seconds

    def heartbeat(self, claim):
        with self.fence(claim):
            pass

    def complete(self, claim, expected_count, verify_count):
        """Publish only after the caller verifies the exact generation count."""
        if expected_count <= 0:
            raise ValueError("Cannot publish an empty document.")
        with self.fence(claim) as row:
            if verify_count(claim) != expected_count:
                raise IngestionConflict("Indexed chunk count mismatch.")
            row.indexed_chunk_count = expected_count
            row.status = Status.completed
            row.processed_at = self.clock()
            row.lease_expires_at = None
            row.next_attempt_at = None
            row.error_message = None

    def fail(self, claim, *, retryable):
        """Use a fixed public error; never persist raw storage/credential errors."""
        with self.fence(claim) as row:
            row.lease_expires_at = None
            row.error_message = "Document ingestion failed."
            if retryable and row.attempt_count < self.max_attempts:
                row.status = Status.queued
                row.next_attempt_at = self.clock() + min(
                    300, 30 * 2 ** (row.attempt_count - 1)
                )
            else:
                row.status = Status.failed
                row.next_attempt_at = None
