"""Generation-scoped writes; no collection creation or raw-vector API changes."""

import json
import math
from uuid import NAMESPACE_URL, uuid5

from .embeddings import BATCH_SIZE, VECTOR_SIZE
from .payload_contract import MANAGED_MARKER


def point_id(claim, index):
    return str(
        uuid5(
            NAMESPACE_URL,
            f"projectdavid:ingestion:{claim.association_id}:{claim.generation}:{index}",
        )
    )


def build_points(claim, start, chunks, vectors):
    if start < 0 or not 1 <= len(chunks) == len(vectors) <= BATCH_SIZE:
        raise ValueError("Invalid vector batch.")

    points = []

    for index, (chunk, vector) in enumerate(zip(chunks, vectors), start=start):
        if len(vector) != VECTOR_SIZE or not all(
            math.isfinite(value) for value in vector
        ):
            raise ValueError("Invalid embedding.")

        payload = {
            **chunk.metadata,
            MANAGED_MARKER: True,
            "text": chunk.text,
            "source": claim.source_file_id,
            "source_file_id": claim.source_file_id,
            "file_path": claim.source_file_id,
            "file_name": claim.filename,
            "file_id": claim.association_id,
            "ingestion_generation": claim.generation,
            "chunk_index": index,
        }

        points.append(
            {"id": point_id(claim, index), "vector": vector, "payload": payload}
        )

    if (
        len(json.dumps(points, ensure_ascii=True, allow_nan=False).encode("utf-8"))
        > 7 * 1024 * 1024
    ):
        raise ValueError("Vector batch exceeds size limit.")

    return points


def generation_filter(claim):
    from qdrant_client import models

    return models.Filter(
        must=[
            models.FieldCondition(
                key=MANAGED_MARKER,
                match=models.MatchValue(value=True),
            ),
            models.FieldCondition(
                key="file_id",
                match=models.MatchValue(value=claim.association_id),
            ),
            models.FieldCondition(
                key="ingestion_generation",
                match=models.MatchValue(value=claim.generation),
            ),
        ]
    )


class GenerationWriter:
    def __init__(self, client):
        self.client = client

    def write(self, claim, start, chunks, vectors):
        from qdrant_client import models

        points = build_points(claim, start, chunks, vectors)

        result = self.client.upsert(
            collection_name=claim.collection_name,
            points=[models.PointStruct(**point) for point in points],
            wait=True,
        )

        if result.status != models.UpdateStatus.COMPLETED:
            raise RuntimeError("Vector write was not confirmed.")

    def count(self, claim):
        return self.client.count(
            collection_name=claim.collection_name,
            count_filter=generation_filter(claim),
            exact=True,
        ).count
