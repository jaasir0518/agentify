"""Phase 1 integration tests for FastAPI, PostgreSQL, pgvector, and Redis."""

from fastapi.testclient import TestClient


def test_root_endpoint_returns_service_metadata(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "AI Agent Social Network"
    assert body["docs"] == "/docs"
    assert body["health"] == "/health"


def test_swagger_docs_are_available(client: TestClient) -> None:
    response = client.get("/docs")
    assert response.status_code == 200
    assert "Swagger UI" in response.text


def test_health_endpoint_verifies_postgres_pgvector_and_redis(
    client: TestClient,
) -> None:
    response = client.get("/health")
    body = response.json()

    assert response.status_code == 200, f"Infrastructure unhealthy: {body}"
    assert body["status"] == "ok"
    assert body["database"]["connected"] is True
    assert body["database"]["pgvector_installed"] is True
    assert body["database"]["pgvector_operational"] is True
    assert body["redis"]["connected"] is True
