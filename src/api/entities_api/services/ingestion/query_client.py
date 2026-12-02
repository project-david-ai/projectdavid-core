"""Internal text-embedding transport; API callers never load the model."""

import os
import re
from urllib.parse import urlsplit

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from .embeddings import VECTOR_SIZE

QUERY_PATH = "/internal/v1/embeddings/query"
MAX_QUERY_LENGTH = 4096
MAX_QUERY_BYTES = 32768


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    user_id: str = Field(min_length=1, max_length=64)
    embedding_model: str = Field(min_length=1, max_length=256)
    text: str = Field(min_length=1, max_length=MAX_QUERY_LENGTH)


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    embedding_model: str
    vector: list[FiniteFloat] = Field(min_length=VECTOR_SIZE, max_length=VECTOR_SIZE)


def validate_token(token):
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{64}", token):
        raise ValueError("Expected a 256-bit internal query token in hex format.")
    return token


def configured_transport():
    url = os.environ.get("INGESTION_QUERY_URL", "")
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Invalid internal query URL.")
        return url.rstrip("/"), validate_token(os.environ.get("INGESTION_QUERY_TOKEN"))
    except ValueError:
        raise HTTPException(
            status_code=503, detail="Native query service is not configured."
        ) from None


def encode_query(*, owner_id, embedding_model, text, transport=None):
    """One bounded request; no retries or local-model fallback.

    owner_id and model must come from an already authorized store, not from a
    public request. The caller must revalidate store identity after encoding.
    """
    url, token = configured_transport()
    try:
        request = QueryRequest(
            user_id=owner_id, embedding_model=embedding_model, text=text
        )
        if not request.text.strip():
            raise ValueError("Empty query.")
    except (ValidationError, ValueError):
        raise HTTPException(status_code=422, detail="Invalid query text.") from None
    try:
        with httpx.Client(
            timeout=httpx.Timeout(30.0, connect=3.0),
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        ) as client:
            with client.stream(
                "POST",
                url + QUERY_PATH,
                headers={"Authorization": "Bearer " + token},
                json=request.model_dump(),
            ) as response:
                if response.status_code in (404, 409, 422):
                    details = {
                        404: "Query owner unavailable.",
                        409: "Query unavailable for this account.",
                        422: "Query exceeds the embedding input limit.",
                    }
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=details[response.status_code],
                    )
                if response.status_code != 200:
                    raise ValueError("Query service unavailable.")
                body = bytearray()
                for part in response.iter_bytes():
                    body.extend(part)
                    if len(body) > MAX_QUERY_BYTES:
                        raise ValueError("Oversized embedding response.")
                result = QueryResponse.model_validate_json(body)
                if result.embedding_model != embedding_model:
                    raise ValueError("Embedding identity mismatch.")
                return result.vector
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError):
        raise HTTPException(
            status_code=503, detail="Native query service unavailable."
        ) from None
