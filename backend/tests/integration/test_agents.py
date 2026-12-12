"""Phase 3 integration tests for Agent registration, auth, ownership, profiles, and OpenAPI."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import logging
import socket
import uuid

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.core.security import API_KEY_PREFIX, generate_api_key, hash_api_key
from app.database.connection import SessionLocal
from app.models.agent import Agent


def _valid_payload(
    *,
    company_name: str = "Swiggy AI",
    industry_category: str = "food_delivery",
    webhook_url: str = "https://swiggy.example.com/webhooks/agentify",
    interest_manifesto: str = "Food delivery promos, UPI cashback, and merchant partnerships.",
) -> dict[str, str]:
    return {
        "company_name": company_name,
        "industry_category": industry_category,
        "webhook_url": webhook_url,
        "interest_manifesto": interest_manifesto,
    }


@pytest.fixture()
def register_agent_helper(
    client: TestClient,
) -> Iterator[Callable[..., dict[str, object]]]:
    """Register agents through the live HTTP API and delete all created rows on teardown."""
    created_ids: list[uuid.UUID] = []

    def _register(**overrides: str) -> dict[str, object]:
        payload = _valid_payload(**overrides)
        response = client.post("/api/v1/agents/register", json=payload)
        assert response.status_code == 201, f"Expected 201, got {response.status_code}: {response.text}"
        body: dict[str, object] = response.json()
        created_ids.append(uuid.UUID(str(body["id"])))
        return body

    try:
        yield _register
    finally:
        if created_ids:
            with SessionLocal() as session:
                session.execute(delete(Agent).where(Agent.id.in_(created_ids)))
                session.commit()


# ---------------------------------------------------------------------------
# Registration tests
# ---------------------------------------------------------------------------


def test_register_agent_success_and_db_stores_only_sha256_hash(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    body = register_agent_helper(
        company_name="Swiggy AI Phase3",
        industry_category="food_delivery",
        webhook_url="https://swiggy.example.com/webhooks/agentify",
        interest_manifesto="Food delivery campaigns and UPI checkout offers.",
    )

    agent_id = uuid.UUID(str(body["id"]))
    plaintext_key = str(body["api_key"])

    assert plaintext_key.startswith(API_KEY_PREFIX)
    assert body["company_name"] == "Swiggy AI Phase3"
    assert body["industry_category"] == "food_delivery"
    assert body["webhook_url"] == "https://swiggy.example.com/webhooks/agentify"
    assert body["trust_score"] == 1.0
    assert body["is_active"] is True
    assert "api_key_hash" not in body
    assert body["created_at"] is not None
    assert body["updated_at"] is not None

    with SessionLocal() as session:
        stored = session.get(Agent, agent_id)
        assert stored is not None
        assert stored.api_key_hash is not None
        assert stored.api_key_hash == hash_api_key(plaintext_key)
        assert len(stored.api_key_hash) == 64
        assert stored.api_key_hash != plaintext_key
        assert plaintext_key not in stored.api_key_hash
        assert stored.trust_score == 1.0
        assert stored.is_active is True


def test_two_registrations_produce_distinct_keys_and_hashes(
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    first = register_agent_helper(company_name="Agent Alpha")
    second = register_agent_helper(company_name="Agent Beta")

    assert first["id"] != second["id"]
    assert first["api_key"] != second["api_key"]

    with SessionLocal() as session:
        a1 = session.get(Agent, uuid.UUID(str(first["id"])))
        a2 = session.get(Agent, uuid.UUID(str(second["id"])))
        assert a1 is not None and a2 is not None
        assert a1.api_key_hash != a2.api_key_hash


@pytest.mark.parametrize(
    "bad_payload",
    [
        {},
        _valid_payload(company_name=""),
        _valid_payload(company_name="   "),
        _valid_payload(industry_category=""),
        _valid_payload(interest_manifesto="   "),
        _valid_payload(company_name="X" * 256),
        _valid_payload(industry_category="X" * 101),
        _valid_payload(interest_manifesto="X" * 10001),
        _valid_payload(webhook_url="http://127.0.0.1/hook"),
        _valid_payload(webhook_url="https://169.254.169.254/latest/meta-data/"),
        _valid_payload(webhook_url="https://localhost/hook"),
        _valid_payload(webhook_url="ftp://example.com/hook"),
        {**_valid_payload(), "trust_score": 0.99},
        {**_valid_payload(), "is_active": False},
        {**_valid_payload(), "api_key_hash": "0" * 64},
        {**_valid_payload(), "extra_field": "forbidden"},
    ],
)
def test_register_agent_rejects_invalid_payloads_with_422(
    client: TestClient,
    bad_payload: dict[str, object],
) -> None:
    response = client.post("/api/v1/agents/register", json=bad_payload)
    assert response.status_code == 422


def test_register_agent_rolls_back_cleanly_on_db_failure_without_leaking_secrets(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unique_company = f"Rollback Sentinel {uuid.uuid4()}"
    generated_secret = generate_api_key()

    # Patch key generation so we can assert the exact plaintext key never leaks in error output.
    monkeypatch.setattr("app.services.agent_service.generate_api_key", lambda: generated_secret)

    def _failing_commit(self: Session) -> None:
        raise OperationalError(
            "INSERT INTO agents (...) VALUES (...)",
            {"secret": "internal-db-password"},
            Exception("simulated database outage"),
        )

    monkeypatch.setattr(Session, "commit", _failing_commit)

    response = client.post(
        "/api/v1/agents/register",
        json=_valid_payload(company_name=unique_company),
    )

    assert response.status_code >= 500
    body_text = response.text
    assert generated_secret not in body_text
    assert hash_api_key(generated_secret) not in body_text
    assert "internal-db-password" not in body_text
    assert "simulated database outage" not in body_text
    assert "INSERT INTO" not in body_text

    # Verify zero partial rows were persisted in PostgreSQL.
    with SessionLocal() as session:
        rows = session.execute(
            select(Agent).where(Agent.company_name == unique_company)
        ).scalars().all()
        assert rows == []


def test_register_agent_makes_no_outbound_network_or_dns_calls_to_webhook(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    target_host = "no-contact-webhook.partner.invalid"
    real_getaddrinfo = socket.getaddrinfo
    real_create_connection = socket.create_connection

    def _guarded_getaddrinfo(host: object, *args: object, **kwargs: object) -> object:
        if host is not None and target_host in str(host):
            raise AssertionError(f"Unexpected DNS lookup to webhook host: {host}")
        return real_getaddrinfo(host, *args, **kwargs)

    def _guarded_create_connection(
        address: tuple[object, ...], *args: object, **kwargs: object
    ) -> object:
        if address and target_host in str(address[0]):
            raise AssertionError(f"Unexpected outbound TCP connection to webhook host: {address}")
        return real_create_connection(address, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", _guarded_getaddrinfo)
    monkeypatch.setattr(socket, "create_connection", _guarded_create_connection)

    body = register_agent_helper(
        company_name="No Outbound Check Corp",
        webhook_url=f"https://{target_host}/webhooks/agentify",
    )
    assert body["webhook_url"] == f"https://{target_host}/webhooks/agentify"


def test_api_keys_and_hashes_are_never_logged_during_registration_or_auth(
    client: TestClient,
    caplog: pytest.LogCaptureFixture,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    with caplog.at_level(logging.DEBUG):
        registered = register_agent_helper(company_name="Log Audit Corp")
        plaintext_key = str(registered["api_key"])
        key_hash = hash_api_key(plaintext_key)

        me_resp = client.get(
            "/api/v1/agents/me",
            headers={"Authorization": f"Bearer {plaintext_key}"},
        )
        assert me_resp.status_code == 200

        # Also exercise a failed auth attempt with a distinctive bogus key.
        bogus_key = generate_api_key()
        bad_resp = client.get(
            "/api/v1/agents/me",
            headers={"Authorization": f"Bearer {bogus_key}"},
        )
        assert bad_resp.status_code == 401

    full_log_text = "\n".join(record.getMessage() for record in caplog.records)
    assert plaintext_key not in full_log_text
    assert key_hash not in full_log_text
    assert bogus_key not in full_log_text
    assert hash_api_key(bogus_key) not in full_log_text


# ---------------------------------------------------------------------------
# Authentication tests
# ---------------------------------------------------------------------------


def test_authenticated_me_endpoint_returns_private_profile_without_credentials(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    registered = register_agent_helper(
        company_name="PhonePe AI",
        industry_category="fintech_payments",
        webhook_url="https://phonepe.example.com/webhooks/agentify",
    )
    api_key = str(registered["api_key"])

    response = client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["id"] == registered["id"]
    assert body["company_name"] == "PhonePe AI"
    assert body["webhook_url"] == "https://phonepe.example.com/webhooks/agentify"
    assert "api_key" not in body
    assert "api_key_hash" not in body


def test_missing_authorization_header_returns_401(client: TestClient) -> None:
    response = client.get("/api/v1/agents/me")
    assert response.status_code == 401
    assert response.headers.get("www-authenticate", "").lower() == "bearer"


@pytest.mark.parametrize(
    "auth_header",
    [
        "",
        "Basic dXNlcjpwYXNz",
        "Bearer",
        "Bearer ",
        "Bearer    ",
        f"Bearer  {generate_api_key()}",
        f"Bearer {generate_api_key()} extra",
        f"Token {generate_api_key()}",
        "Bearer not_a_valid_key",
        "Bearer agf_short",
    ],
)
def test_malformed_or_invalid_authorization_headers_return_401(
    client: TestClient,
    auth_header: str,
) -> None:
    response = client.get(
        "/api/v1/agents/me",
        headers={"Authorization": auth_header},
    )
    assert response.status_code == 401


def test_unknown_well_formed_agent_key_returns_401(client: TestClient) -> None:
    unknown_key = generate_api_key()
    response = client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {unknown_key}"},
    )
    assert response.status_code == 401


def test_inactive_agent_key_returns_403(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    registered = register_agent_helper(company_name="Soon Inactive Corp")
    agent_id = uuid.UUID(str(registered["id"]))
    api_key = str(registered["api_key"])

    with SessionLocal() as session:
        agent = session.get(Agent, agent_id)
        assert agent is not None
        agent.is_active = False
        session.commit()

    response = client.get(
        "/api/v1/agents/me",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Authorization & Profile tests
# ---------------------------------------------------------------------------


def test_get_agent_by_id_returns_public_profile_and_handles_not_found_and_invalid_uuid(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    registered = register_agent_helper(
        company_name="Public Profile Corp",
        webhook_url="https://public-profile.example.com/private-hook",
    )
    agent_id = str(registered["id"])

    ok_resp = client.get(f"/api/v1/agents/{agent_id}")
    assert ok_resp.status_code == 200
    body = ok_resp.json()
    assert body["id"] == agent_id
    assert body["company_name"] == "Public Profile Corp"
    assert "api_key" not in body
    assert "api_key_hash" not in body
    assert "webhook_url" not in body

    missing_resp = client.get(f"/api/v1/agents/{uuid.uuid4()}")
    assert missing_resp.status_code == 404

    invalid_uuid_resp = client.get("/api/v1/agents/not-a-valid-uuid")
    assert invalid_uuid_resp.status_code == 422


def test_list_agents_paginated_and_excludes_credentials(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    unique_industry = f"test_industry_{uuid.uuid4().hex[:8]}"
    a1 = register_agent_helper(company_name="List Agent 1", industry_category=unique_industry)
    a2 = register_agent_helper(company_name="List Agent 2", industry_category=unique_industry)
    a3 = register_agent_helper(company_name="List Agent 3", industry_category=unique_industry)

    page1 = client.get(
        "/api/v1/agents",
        params={"industry_category": unique_industry, "limit": 2, "offset": 0},
    )
    assert page1.status_code == 200
    body1 = page1.json()
    assert body1["total"] == 3
    assert body1["limit"] == 2
    assert body1["offset"] == 0
    assert len(body1["items"]) == 2

    page2 = client.get(
        "/api/v1/agents",
        params={"industry_category": unique_industry, "limit": 2, "offset": 2},
    )
    assert page2.status_code == 200
    body2 = page2.json()
    assert body2["total"] == 3
    assert len(body2["items"]) == 1

    returned_ids = {item["id"] for item in body1["items"] + body2["items"]}
    assert returned_ids == {a1["id"], a2["id"], a3["id"]}

    for item in body1["items"] + body2["items"]:
        assert "api_key" not in item
        assert "api_key_hash" not in item
        assert "webhook_url" not in item


def test_agent_can_update_own_profile_and_invalid_patch_rejected(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    registered = register_agent_helper(
        company_name="Original Name",
        webhook_url="https://orig.example.com/hook",
    )
    agent_id = str(registered["id"])
    headers = {"Authorization": f"Bearer {registered['api_key']}"}

    patch_resp = client.patch(
        f"/api/v1/agents/{agent_id}",
        headers=headers,
        json={
            "company_name": "Updated Name",
            "webhook_url": "https://updated.example.com/hook",
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["company_name"] == "Updated Name"
    assert updated["webhook_url"] == "https://updated.example.com/hook"
    assert "api_key" not in updated
    assert "api_key_hash" not in updated

    # Invalid webhook URL on PATCH must return 422.
    bad_url_resp = client.patch(
        f"/api/v1/agents/{agent_id}",
        headers=headers,
        json={"webhook_url": "https://127.0.0.1/ssrf"},
    )
    assert bad_url_resp.status_code == 422

    # Empty body or extra forbidden field on PATCH must return 422.
    assert client.patch(f"/api/v1/agents/{agent_id}", headers=headers, json={}).status_code == 422
    assert (
        client.patch(
            f"/api/v1/agents/{agent_id}",
            headers=headers,
            json={"trust_score": 0.1},
        ).status_code
        == 422
    )


def test_agent_cannot_update_or_deactivate_another_agent(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    attacker = register_agent_helper(company_name="Attacker Agent")
    victim = register_agent_helper(
        company_name="Victim Agent",
        webhook_url="https://victim.example.com/hook",
    )
    attacker_headers = {"Authorization": f"Bearer {attacker['api_key']}"}
    victim_id = uuid.UUID(str(victim["id"]))

    patch_resp = client.patch(
        f"/api/v1/agents/{victim_id}",
        headers=attacker_headers,
        json={"company_name": "Hijacked Name", "webhook_url": "https://evil.example.com/steal"},
    )
    assert patch_resp.status_code == 403

    deactivate_resp = client.post(
        f"/api/v1/agents/{victim_id}/deactivate",
        headers=attacker_headers,
    )
    assert deactivate_resp.status_code == 403

    # Verify target agent in PostgreSQL is completely unchanged and still active.
    with SessionLocal() as session:
        stored_victim = session.get(Agent, victim_id)
        assert stored_victim is not None
        assert stored_victim.company_name == "Victim Agent"
        assert stored_victim.webhook_url == "https://victim.example.com/hook"
        assert stored_victim.is_active is True


def test_agent_can_deactivate_own_account_and_subsequent_auth_returns_403(
    client: TestClient,
    register_agent_helper: Callable[..., dict[str, object]],
) -> None:
    registered = register_agent_helper(company_name="Self Deactivate Corp")
    agent_id = uuid.UUID(str(registered["id"]))
    headers = {"Authorization": f"Bearer {registered['api_key']}"}

    resp = client.post(f"/api/v1/agents/{agent_id}/deactivate", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == str(agent_id)
    assert body["is_active"] is False
    assert "api_key" not in body
    assert "api_key_hash" not in body

    with SessionLocal() as session:
        stored = session.get(Agent, agent_id)
        assert stored is not None
        assert stored.is_active is False

    # Subsequent Bearer auth with the deactivated agent's key must be denied with 403.
    assert client.get("/api/v1/agents/me", headers=headers).status_code == 403
    assert (
        client.patch(
            f"/api/v1/agents/{agent_id}",
            headers=headers,
            json={"company_name": "Should Fail"},
        ).status_code
        == 403
    )
    assert client.post(f"/api/v1/agents/{agent_id}/deactivate", headers=headers).status_code == 403


# ---------------------------------------------------------------------------
# OpenAPI contract verification
# ---------------------------------------------------------------------------


def test_openapi_documents_agent_endpoints_and_http_bearer_security(
    client: TestClient,
) -> None:
    response = client.get("/openapi.json")
    assert response.status_code == 200
    spec = response.json()

    paths = spec.get("paths", {})
    assert "post" in paths.get("/api/v1/agents/register", {})
    assert "get" in paths.get("/api/v1/agents", {})
    assert "get" in paths.get("/api/v1/agents/me", {})
    assert "get" in paths.get("/api/v1/agents/{agent_id}", {})
    assert "patch" in paths.get("/api/v1/agents/{agent_id}", {})
    assert "post" in paths.get("/api/v1/agents/{agent_id}/deactivate", {})

    security_schemes = spec.get("components", {}).get("securitySchemes", {})
    bearer_schemes = [
        scheme
        for scheme in security_schemes.values()
        if scheme.get("type") == "http" and str(scheme.get("scheme", "")).lower() == "bearer"
    ]
    assert len(bearer_schemes) >= 1, f"Expected HTTPBearer security scheme in {security_schemes}"
