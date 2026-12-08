"""HTTP contract and tenant scoping with real query SQL and overridden auth."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from projectdavid_common.schemas.usage_schema import UsageAttempt, UsageSummary
from projectdavid_orm import Base, InferenceUsageAttempt, User
from sqlalchemy.engine.create import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from src.api.entities_api.dependencies import get_api_key, get_db
from src.api.entities_api.routers import api_router
from src.api.entities_api.services import inference_usage_query_service as query


def _record(db, attempt_id, **changes):
    values = dict(
        attempt_id=attempt_id,
        owner_user_id="a",
        provider="hyperbolic",
        requested_model="hyperbolic/model",
        provider_response_id="private-upstream-id",
        created_at_us=10,
        started_at_us=10,
        finished_at_us=10,
        transport_status="completed",
        authority="provider_reported",
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
    )
    values.update(changes)
    db.execute(InferenceUsageAttempt.__table__.insert().values(**values))


@pytest.fixture
def http(monkeypatch):
    monkeypatch.setenv("INFERENCE_USAGE_PERSISTENCE", "1")
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    Base.metadata.create_all(
        engine, tables=[User.__table__, InferenceUsageAttempt.__table__]
    )
    sessions = sessionmaker(bind=engine)
    with sessions.begin() as db:
        db.execute(User.__table__.insert(), [{"id": "a"}, {"id": "b"}])
        _record(db, "reported", usage_is_final=True)
        _record(db, "estimated", authority="estimated", estimator="test-v1")
        _record(db, "foreign", owner_user_id="b")
        _record(
            db,
            "zero",
            provider="other",
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )

    state = SimpleNamespace(owner="a")

    def auth():
        if state.owner is None:
            raise HTTPException(status_code=401, detail="Authentication required")
        return SimpleNamespace(user_id=state.owner)

    def get_session():
        with sessions() as db:
            yield db

    app = FastAPI()
    app.include_router(api_router, prefix="/v1")
    app.dependency_overrides[get_api_key] = auth
    app.dependency_overrides[get_db] = get_session
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            yield client, state
    finally:
        engine.dispose()


def test_summary_is_typed_and_tenant_scoped(http):
    client, state = http
    response = client.get(
        "/v1/usage", params={"group_by": "provider", "owner_user_id": "b"}
    )
    assert response.status_code == 200, response.text
    result = UsageSummary.model_validate(response.json())
    assert result.attempt_count == 3
    assert result.total_tokens == 15
    assert result.estimated.total_tokens == 15
    assert result.groups[1].total_tokens == 0
    assert result.provider_reported.coverage.total_tokens.final_attempts == 1
    state.owner = "b"
    assert client.get("/v1/usage").json()["attempt_count"] == 1


def test_filters_and_pagination(http):
    client, _ = http
    params = {"provider": "hyperbolic", "start_us": 10, "end_us": 11, "limit": 1}
    first = client.get("/v1/usage/attempts", params=params)
    assert first.status_code == 200, first.text
    page = first.json()
    assert page["has_more"] is True
    assert page["data"][0]["attempt_id"] == "reported"
    second = client.get(
        "/v1/usage/attempts", params={**params, "after": page["next_cursor"]}
    ).json()
    assert second["data"][0]["attempt_id"] == "estimated"
    assert second["has_more"] is False and second["next_cursor"] is None
    summary = client.get(
        "/v1/usage", params={k: v for k, v in params.items() if k != "limit"}
    ).json()
    assert summary["attempt_count"] == 2


@pytest.mark.parametrize("group_by,key", [("day", 0), ("assistant", None)])
def test_group_key_preserves_numeric_and_null(http, group_by, key):
    client, _ = http
    response = client.get("/v1/usage", params={"group_by": group_by})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["groups"][0]["key"] == key
    assert type(result["groups"][0]["key"]) is type(key)


def test_attempt_projection_and_foreign_not_found(http):
    client, _ = http
    response = client.get("/v1/usage/attempts/reported")
    assert response.status_code == 200, response.text
    result = response.json()
    assert UsageAttempt.model_validate(result).total_tokens == 15
    assert "owner_user_id" not in result
    assert "provider_response_id" not in result
    foreign = client.get("/v1/usage/attempts/foreign")
    missing = client.get("/v1/usage/attempts/missing")
    assert foreign.status_code == missing.status_code == 404
    assert foreign.json() == missing.json()


def test_empty_is_not_zero(http):
    client, _ = http
    response = client.get("/v1/usage", params={"provider": "missing"})
    assert response.status_code == 200
    assert response.json()["total_tokens"] is None
    assert response.json()["attempt_count"] == 0


@pytest.mark.parametrize(
    "path", ["/v1/usage", "/v1/usage/attempts", "/v1/usage/attempts/reported"]
)
def test_authentication_dependency_required(http, path):
    client, state = http
    state.owner = None
    assert client.get(path).status_code == 401


@pytest.mark.parametrize(
    "path", ["/v1/usage", "/v1/usage/attempts", "/v1/usage/attempts/reported"]
)
def test_disabled_gate_before_query(http, path, monkeypatch):
    client, _ = http
    monkeypatch.delenv("INFERENCE_USAGE_PERSISTENCE", raising=False)

    def unexpected(*args, **kwargs):
        raise AssertionError("Disabled accounting must not query ledger")

    for name in ("summarize_usage", "list_usage_attempts", "retrieve_usage_attempt"):
        monkeypatch.setattr(query, name, unexpected)
    assert client.get(path).status_code == 503


@pytest.mark.parametrize(
    "path,params",
    [
        ("/v1/usage", {"start_us": -1}),
        ("/v1/usage", {"start_us": 20, "end_us": 10}),
        ("/v1/usage", {"group_by": "invalid"}),
        ("/v1/usage", {"provider": " "}),
        ("/v1/usage/attempts", {"limit": 101}),
        ("/v1/usage/attempts", {"after": "invalid"}),
    ],
)
def test_invalid_query_returns_422(http, path, params):
    client, _ = http
    assert client.get(path, params=params).status_code == 422


def test_group_overflow_returns_422(http, monkeypatch):
    client, _ = http
    monkeypatch.setattr(query, "_MAX_GROUPS", 1)
    assert client.get("/v1/usage", params={"group_by": "provider"}).status_code == 422


def test_database_failure_is_not_empty_usage(http, monkeypatch):
    client, _ = http

    def fail(*args, **kwargs):
        raise RuntimeError("private database diagnostic")

    monkeypatch.setattr(query, "summarize_usage", fail)
    response = client.get("/v1/usage")
    assert response.status_code == 500
    assert "private database diagnostic" not in response.text


def test_registry_openapi_and_read_only_routes(http):
    client, _ = http
    response = client.get("/openapi.json")
    assert response.status_code == 200, response.text
    paths = response.json()["paths"]
    for path in ("/v1/usage", "/v1/usage/attempts", "/v1/usage/attempts/{attempt_id}"):
        assert set(paths[path]) == {"get"}
        assert (
            "$ref"
            in paths[path]["get"]["responses"]["200"]["content"]["application/json"][
                "schema"
            ]
        )
        assert all(
            p["name"] != "owner_user_id"
            for p in paths[path]["get"].get("parameters", [])
        )
    assert client.post("/v1/usage").status_code == 405
