"""SQL-authoritative publication boundary for native vector ingestion.

Callers must authorize the store owner before calling query_visible_store.
All destructive paths must share the tenant lock before worker activation.
"""

from datetime import datetime, timezone

from sqlalchemy import or_, select

from src.api.entities_api.db.database import SessionLocal
from src.api.entities_api.models.models import File, VectorStore, VectorStoreFile
from src.api.entities_api.services.erasure_state import require_mutable_user
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    Status,
    StoreStatus,
)
from src.api.entities_api.services.ingestion.payload_contract import MANAGED_MARKER


def _match(key, value):
    return {"key": key, "match": {"value": value}}


def published_generations(db, store_id, owner_id, now):
    """Current locking read; do not rely on a stale ORM identity-map snapshot."""
    statement = (
        select(
            VectorStoreFile.id,
            VectorStoreFile.ingestion_generation,
            VectorStoreFile.source_file_id,
        )
        .join(File, File.id == VectorStoreFile.source_file_id)
        .where(
            VectorStoreFile.vector_store_id == store_id,
            VectorStoreFile.status == Status.completed,
            VectorStoreFile.ingestion_generation.is_not(None),
            VectorStoreFile.indexed_chunk_count > 0,
            File.user_id == owner_id,
            File.deleted_at.is_(None),
            or_(File.expires_at.is_(None), File.expires_at > now),
        )
        .order_by(VectorStoreFile.id)
        .with_for_update()
    )
    return list(db.execute(statement).tuples())


def visibility_filter(generations, caller_filters=None):
    """Preserve unmarked vectors; expose only exact published native identities.

    Nest caller conditions under AND so a caller's should/must_not cannot
    replace the publication boundary. Never fall back to an unfiltered query.
    """
    alternatives = [{"is_empty": {"key": MANAGED_MARKER}}]
    for association_id, generation, source_id in generations:
        alternatives.append(
            {
                "must": [
                    _match(MANAGED_MARKER, True),
                    _match("file_id", association_id),
                    _match("ingestion_generation", generation),
                    _match("source_file_id", source_id),
                ]
            }
        )
    required = [{"should": alternatives}]
    if caller_filters:
        required.append(caller_filters)
    return {"must": required}


def store_identity(store):
    """Immutable physical and embedding identity for a two-phase text search."""
    return (
        store.collection_name,
        store.embedding_model,
        store.vector_size,
        store.distance_metric,
    )


def query_visible_store(
    manager,
    *,
    owner_id,
    store_id,
    query_vector,
    filters=None,
    session_factory=SessionLocal,
    expected_identity=None,
    **query_options,
):
    """Hold the owner/store transaction through the synchronous Qdrant read.

    owner_id is the previously authorized store owner, not untrusted input.
    This does not replace authorization at the HTTP or agent boundary.
    """
    with session_factory.begin() as db:
        require_mutable_user(db, owner_id)
        store = db.execute(
            select(VectorStore)
            .where(VectorStore.id == store_id, VectorStore.user_id == owner_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        ).scalar_one_or_none()
        if (
            store is None
            or store.deleted_at is not None
            or store.status != StoreStatus.active
        ):
            raise IngestionConflict("Vector store unavailable.")
        if expected_identity is not None and store_identity(store) != expected_identity:
            raise IngestionConflict("Vector store identity changed during encoding.")
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        generations = published_generations(db, store.id, owner_id, now)
        return manager.query_store(
            store_name=store.collection_name,
            query_vector=query_vector,
            filters=visibility_filter(generations, filters),
            **query_options,
        )
