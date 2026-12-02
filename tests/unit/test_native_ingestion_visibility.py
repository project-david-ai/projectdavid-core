"""Exercise the publication predicate against real SQL and local Qdrant."""

from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from qdrant_client import QdrantClient, models
from sqlalchemy.engine import create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import (
    AccountErasure,
    File,
    User,
    VectorStore,
    VectorStoreFile,
)
from src.api.entities_api.services.ingestion.lifecycle import (
    IngestionConflict,
    Status,
    StoreStatus,
)
from src.api.entities_api.services.ingestion.payload_contract import (
    MANAGED_MARKER,
    validate_raw_metadata,
)
from src.api.entities_api.services.ingestion.visibility import (
    published_generations,
    query_visible_store,
    visibility_filter,
)


def test_reserved_raw_marker():
    validate_raw_metadata([{"source": "legacy", "ingestion_generation": "custom"}])
    with pytest.raises(ValueError):
        validate_raw_metadata([{MANAGED_MARKER: False}])
    with pytest.raises(ValueError):
        validate_raw_metadata([{MANAGED_MARKER: None}])


def test_filter_with_local_qdrant():
    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            "test",
            vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE),
        )

        def native(association, generation, source, category="yes"):
            return {
                MANAGED_MARKER: True,
                "file_id": association,
                "ingestion_generation": generation,
                "source_file_id": source,
                "category": category,
            }

        payloads = [
            {"category": "yes", "ingestion_generation": "legacy-custom"},
            native("a", "current", "source"),
            native("a", "old", "source"),
            native("b", "current", "source"),
            native("a", "current", "other"),
            native("c", "unpublished", "source"),
            native("d", "published", "second", "no"),
        ]
        client.upsert(
            "test",
            [
                models.PointStruct(id=i, vector=[1.0, 0.0], payload=p)
                for i, p in enumerate(payloads)
            ],
            wait=True,
        )

        def visible(generations, filters=None):
            points, _ = client.scroll(
                "test",
                scroll_filter=models.Filter.model_validate(
                    visibility_filter(generations, filters)
                ),
                limit=20,
            )
            return {p.id for p in points}

        published = [("a", "current", "source"), ("d", "published", "second")]
        assert visible([]) == {0}
        assert visible(published) == {0, 1, 6}
        assert visible(
            published, {"should": [{"key": "category", "match": {"value": "yes"}}]}
        ) == {0, 1}
        assert (
            visible(
                published,
                {"must": [{"key": "ingestion_generation", "match": {"value": "old"}}]},
            )
            == set()
        )
    finally:
        client.close()


@pytest.fixture
def state():
    engine = create_engine("sqlite://")
    try:
        for model in (User, File, VectorStore, VectorStoreFile, AccountErasure):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        now = datetime.utcnow()
        with sessions.begin() as db:
            db.add_all([User(id="owner"), User(id="other")])
            db.flush()
            db.add(
                VectorStore(
                    id="store",
                    name="store",
                    user_id="owner",
                    collection_name="collection",
                    vector_size=384,
                    distance_metric="COSINE",
                    status=StoreStatus.active,
                    file_count=7,
                    embedding_model="test@revision",
                )
            )
            for index, (owner, deleted, expiry) in enumerate(
                [
                    ("owner", None, None),
                    ("owner", None, None),
                    ("owner", None, None),
                    ("owner", 1, None),
                    ("owner", None, now - timedelta(days=1)),
                    ("other", None, None),
                ]
            ):
                db.add(
                    File(
                        id=f"source_{index}",
                        user_id=owner,
                        filename="a.txt",
                        bytes=10,
                        purpose="assistants",
                        created_at=now,
                        deleted_at=deleted,
                        expires_at=expiry,
                    )
                )
            db.flush()
            for index in range(7):
                status = {1: Status.processing, 2: Status.failed}.get(
                    index, Status.completed
                )
                db.add(
                    VectorStoreFile(
                        id=f"assoc_{index}",
                        vector_store_id="store",
                        source_file_id=f"source_{index}",
                        file_name="a.txt",
                        file_path=f"source_{index}",
                        status=status,
                        ingestion_generation=f"gen_{index}",
                        indexed_chunk_count=1,
                    )
                )
        yield sessions, now
    finally:
        engine.dispose()


def test_publication_from_sql(state):
    sessions, now = state
    with sessions.begin() as db:
        assert published_generations(db, "store", "owner", now) == [
            ("assoc_0", "gen_0", "source_0")
        ]
        db.get(VectorStoreFile, "assoc_0").status = Status.deleted
        assert published_generations(db, "store", "owner", now) == []


def test_query_scope(state):
    sessions, _ = state
    calls = []

    def search(**kwargs):
        calls.append(kwargs)
        return ["hit"]

    manager = SimpleNamespace(query_store=search)

    def query(owner):
        return query_visible_store(
            manager,
            owner_id=owner,
            store_id="store",
            query_vector=[1.0],
            session_factory=sessions,
        )

    assert query("owner") == ["hit"]
    assert calls[0]["store_name"] == "collection"
    assert calls[0]["filters"] == visibility_filter([("assoc_0", "gen_0", "source_0")])
    with pytest.raises(IngestionConflict):
        query("other")
    with sessions.begin() as db:
        db.get(VectorStore, "store").status = StoreStatus.deleted
    with pytest.raises(IngestionConflict):
        query("owner")
    assert len(calls) == 1
