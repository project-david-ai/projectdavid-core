"""Shared public and agent text-search boundary; no local embedding model."""

import json
from typing import Any

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from src.api.entities_api.db.database import SessionLocal

from .association_reconciliation import lock_active_store
from .embeddings import VECTOR_SIZE, EmbeddingRuntime
from .lifecycle import IngestionConflict
from .query_client import MAX_QUERY_LENGTH, encode_query
from .visibility import query_visible_store, store_identity


class TextSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query_text: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)
    top_k: int = Field(default=5, ge=1, le=100)
    filters: dict[str, Any] | None = None
    score_threshold: FiniteFloat = 0.0
    offset: int = Field(default=0, ge=0, le=10000)

    @model_validator(mode="after")
    def validate_search(self):
        if not self.query_text.strip():
            raise ValueError("Query text must not be blank.")
        if len(json.dumps(self.filters).encode()) > 65536:
            raise ValueError("Search filters exceed 64 KiB.")
        return self


def query_text_store(
    manager,
    *,
    owner_id,
    store_id,
    data: TextSearch,
    expected_collection=None,
    session_factory=SessionLocal,
):
    """Authorize before encoding, release locks, then reauthorize before read.

    expected_collection is internal: supplied by the HTTP authorization layer,
    never by the request body. Agent calls are scoped to the persisted run owner.
    """
    with session_factory.begin() as db:
        store = lock_active_store(db, owner_id, store_id)
        identity = store_identity(store)
        collection_name, model, size, distance = identity
        if expected_collection is not None and collection_name != expected_collection:
            raise IngestionConflict("Vector store identity changed before encoding.")
        if not model:
            raise HTTPException(
                status_code=422,
                detail="Text search requires a verified embedding model.",
            )
        if size != VECTOR_SIZE or distance.upper() != "COSINE":
            raise HTTPException(
                status_code=409, detail="Incompatible store embedding configuration."
            )
        try:
            EmbeddingRuntime(model)  # Validate model identity only; no model load.
        except ValueError:
            raise HTTPException(
                status_code=503, detail="Unsupported store embedding model."
            ) from None

    vector = encode_query(
        owner_id=owner_id, embedding_model=model, text=data.query_text
    )
    return query_visible_store(
        manager,
        owner_id=owner_id,
        store_id=store_id,
        expected_identity=identity,
        session_factory=session_factory,
        query_vector=vector,
        **data.model_dump(exclude={"query_text"}),
    )
