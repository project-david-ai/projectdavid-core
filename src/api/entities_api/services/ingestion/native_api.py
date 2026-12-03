"""Native attachment contracts. No embedding model is loaded by the API."""

import os
from datetime import datetime, timezone

from fastapi import HTTPException
from projectdavid_common import ValidationInterface
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, select

from src.api.entities_api.models.models import File, VectorStoreFile

from .association_reconciliation import lock_active_store
from .embeddings import VECTOR_SIZE, EmbeddingRuntime
from .lifecycle import IngestionConflict, IngestionLifecycle, Status
from .processor import source_suffix


class StoreCreate(ValidationInterface.VectorStoreCreateWithSharedId):
    embedding_model: str | None = Field(default=None, max_length=256)


class StoreRead(ValidationInterface.VectorStoreRead):
    embedding_model: str | None = None


class NativeAttachmentCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source_file_id: str = Field(min_length=1, max_length=64)


class RawAttachmentCreate(ValidationInterface.VectorStoreFileCreate):
    model_config = ConfigDict(extra="forbid")


class AttachmentRead(ValidationInterface.VectorStoreFileRead):
    source_file_id: str | None = None
    indexed_chunk_count: int | None = None
    attempt_count: int = 0
    source_available: bool | None = None


def validate_embedding_model(identity, size, distance):
    """An explicit, immutable, deployment-supported model; raw stores are unchanged."""
    if identity is None:
        return
    EmbeddingRuntime(identity)  # Constructor validates identity; never loads model.
    if size != VECTOR_SIZE or distance.upper() != "COSINE":
        raise ValueError(
            f"Native stores require {VECTOR_SIZE} dimensions and cosine distance."
        )
    configured = os.environ.get("INGESTION_EMBEDDING_MODEL")
    if not configured or configured != identity:
        raise HTTPException(
            status_code=503, detail="Requested embedding model is not configured."
        )


def _available(source, owner_id):
    return bool(
        source is not None
        and source.user_id == owner_id
        and source.deleted_at is None
        and (
            source.expires_at is None
            or source.expires_at > datetime.now(timezone.utc).replace(tzinfo=None)
        )
    )


def _read(row, source, owner_id):
    data = AttachmentRead.model_validate(row)
    if row.source_file_id is not None:
        data = data.model_copy(
            update={"source_available": _available(source, owner_id)}
        )
    return data


def read_attachments(
    db, owner_id, store_id, *, association_id=None, collection_name=None
):
    store = lock_active_store(db, owner_id, store_id)
    if collection_name is not None and store.collection_name != collection_name:
        raise IngestionConflict("Vector store changed.")
    statement = (
        select(VectorStoreFile, File)
        .outerjoin(
            File,
            and_(File.id == VectorStoreFile.source_file_id, File.user_id == owner_id),
        )
        .where(
            VectorStoreFile.vector_store_id == store_id,
            VectorStoreFile.status != Status.deleted,
        )
        .order_by(VectorStoreFile.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if association_id is not None:
        statement = statement.where(VectorStoreFile.id == association_id)
    rows = [_read(row, source, owner_id) for row, source in db.execute(statement)]
    if association_id is not None:
        if not rows:
            raise HTTPException(status_code=404, detail="Vector store file not found.")
        return rows[0]
    return rows


def admit_attachment(db, owner_id, store_id, source_file_id, *, collection_name):
    store = lock_active_store(db, owner_id, store_id)
    if store.collection_name != collection_name:
        raise IngestionConflict("Vector store changed.")
    if store.embedding_model is None:
        raise HTTPException(
            status_code=409, detail="Store has no native embedding model."
        )
    validate_embedding_model(
        store.embedding_model, store.vector_size, store.distance_metric
    )
    # Lifecycle validates source ownership, expiry, size and state under locks.
    identifier = IngestionLifecycle().admit_in_session(
        db, owner_id, store_id, source_file_id
    )
    source = db.get(File, source_file_id)
    source_suffix(source.filename)  # Reject unsupported formats before queue commit.
    db.flush()
    return read_attachments(
        db,
        owner_id,
        store_id,
        association_id=identifier,
        collection_name=collection_name,
    )
