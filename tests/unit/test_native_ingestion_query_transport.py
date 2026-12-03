"""Private query transport and positive CPU-worker drain."""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from projectdavid_orm import IngestionActivity
from sqlalchemy.engine import Engine, create_engine
from sqlalchemy.orm import sessionmaker

from src.api.entities_api.models.models import AccountErasure, User
from src.api.entities_api.services.erasure_state import subject_hash
from src.api.entities_api.services.ingestion import query_runtime
from src.api.entities_api.services.ingestion.activity import require_ingestion_drain
from src.api.entities_api.services.ingestion.embeddings import (
    MODEL_IDENTITY,
    VECTOR_SIZE,
)
from src.api.entities_api.services.ingestion.query_client import (
    MAX_QUERY_BYTES,
    QUERY_PATH,
    QueryRequest,
    encode_query,
)
from src.api.entities_api.services.ingestion.query_runtime import (
    QueryEncoder,
    create_query_app,
)

IDENTITY = MODEL_IDENTITY
TOKEN = "b" * 64
VECTOR = [1.0] + [0.0] * (VECTOR_SIZE - 1)


@pytest.fixture
def state(tmp_path):
    engine = create_engine("sqlite:///" + str(tmp_path / "query.db"))
    assert isinstance(engine, Engine)
    try:
        for model in (User, AccountErasure, IngestionActivity):
            model.__table__.create(engine)
        sessions = sessionmaker(bind=engine)
        with sessions.begin() as db:
            db.add(User(id="owner"))
        runtime = Mock(identity=IDENTITY)
        runtime.fits_query.return_value = True
        runtime.encode_query.return_value = VECTOR
        encoder = QueryEncoder(sessions, runtime, worker_id="worker")
        yield SimpleNamespace(
            sessions=sessions,
            runtime=runtime,
            encoder=encoder,
            client=TestClient(create_query_app(encoder, TOKEN)),
        )
    finally:
        engine.dispose()


def payload(**kwargs):
    return {"user_id": "owner", "embedding_model": IDENTITY, "text": "query", **kwargs}


def count(state):
    with state.sessions() as db:
        return db.query(IngestionActivity).count()


def post(state, data=None, token=TOKEN):
    return state.client.post(
        QUERY_PATH,
        json=data if data is not None else payload(),
        headers={"Authorization": "Bearer " + token},
    )


def test_query_registers_before_encode_and_drains_after(state):
    def encode(text):
        assert text == "query"
        assert count(state) == 1
        with state.sessions() as db, pytest.raises(HTTPException) as error:
            require_ingestion_drain(db, "owner")
        assert error.value.status_code == 409
        return VECTOR

    state.runtime.encode_query.side_effect = encode
    result = post(state)
    assert result.status_code == 200
    assert result.json() == {"embedding_model": IDENTITY, "vector": VECTOR}
    assert count(state) == 0


def test_query_unauthorized_never_registers_or_encodes(state):
    assert post(state, token="c" * 64).status_code == 401
    assert count(state) == 0
    state.runtime.fits_query.assert_not_called()


@pytest.mark.parametrize(
    "data,code",
    [
        (payload(user_id="missing"), 404),
        (payload(embedding_model="wrong"), 503),
        (payload(text=" "), 422),
        (payload(extra="invalid"), 422),
    ],
)
def test_query_rejects_invalid_admission(state, data, code):
    assert post(state, data).status_code == code
    assert count(state) == 0
    state.runtime.encode_query.assert_not_called()


def test_query_rejects_quarantined_owner(state):
    with state.sessions.begin() as db:
        db.add(
            AccountErasure(
                subject_hash=subject_hash("owner"), state="pending", created_at=1
            )
        )
    assert post(state).status_code == 409
    assert count(state) == 0
    state.runtime.encode_query.assert_not_called()


def test_query_quarantine_during_encoding_still_drains(state):
    def encode(text):
        with state.sessions.begin() as db:
            db.add(
                AccountErasure(
                    subject_hash=subject_hash("owner"), state="pending", created_at=1
                )
            )
        return VECTOR

    state.runtime.encode_query.side_effect = encode
    assert post(state).status_code == 200  # Core revalidates before Qdrant retrieval.
    assert count(state) == 0
    assert post(state).status_code == 409


def test_query_overlong_token_input_drains_without_encoding(state):
    state.runtime.fits_query.return_value = False
    assert post(state).status_code == 422
    assert count(state) == 0
    state.runtime.encode_query.assert_not_called()


def test_query_local_error_is_sanitized_and_drains(state):
    state.runtime.encode_query.side_effect = RuntimeError("secret document text")
    result = post(state)
    assert result.status_code == 503
    assert "secret document text" not in result.text
    assert count(state) == 0


def test_query_interruption_retains_activity(state):
    state.runtime.encode_query.side_effect = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        state.encoder.encode(QueryRequest(**payload()))
    assert count(state) == 1


def test_query_ack_failure_retains_activity(state, monkeypatch):
    monkeypatch.setattr(
        query_runtime, "acknowledge_activity", Mock(side_effect=RuntimeError("db"))
    )
    assert post(state).status_code == 503
    assert count(state) == 1


def test_query_busy_rejects_without_activity(state):
    with state.encoder._busy:
        assert post(state).status_code == 503
    assert count(state) == 0
    state.runtime.encode_query.assert_not_called()


def test_query_body_limit(state):
    response = state.client.post(
        QUERY_PATH,
        content=b"x" * (MAX_QUERY_BYTES + 1),
        headers={"Authorization": "Bearer " + TOKEN},
    )
    assert response.status_code == 413
    assert count(state) == 0


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setenv("INGESTION_QUERY_URL", "http://ingestion:9011")
    monkeypatch.setenv("INGESTION_QUERY_TOKEN", TOKEN)


def call(transport):
    return encode_query(
        owner_id="owner", embedding_model=IDENTITY, text="query", transport=transport
    )


def test_client_uses_private_identity_and_validates_result(config):
    def handle(request):
        assert request.url == "http://ingestion:9011" + QUERY_PATH
        assert request.headers["authorization"] == "Bearer " + TOKEN
        assert (
            QueryRequest.model_validate_json(request.content).model_dump() == payload()
        )
        return httpx.Response(200, json={"embedding_model": IDENTITY, "vector": VECTOR})

    assert call(httpx.MockTransport(handle)) == VECTOR


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, json={"embedding_model": "wrong", "vector": VECTOR}),
        httpx.Response(200, json={"embedding_model": IDENTITY, "vector": [1]}),
        httpx.Response(302, headers={"Location": "http://other"}),
        httpx.Response(200, content=b"x" * (MAX_QUERY_BYTES + 1)),
    ],
)
def test_client_rejects_invalid_or_redirected_response(config, response):
    handle = Mock(return_value=response)
    with pytest.raises(HTTPException) as error:
        call(httpx.MockTransport(handle))
    assert error.value.status_code == 503
    assert handle.call_count == 1


def test_client_timeout_never_retries(config):
    handle = Mock(side_effect=httpx.ReadTimeout("timeout"))
    with pytest.raises(HTTPException) as error:
        call(httpx.MockTransport(handle))
    assert error.value.status_code == 503
    assert handle.call_count == 1
