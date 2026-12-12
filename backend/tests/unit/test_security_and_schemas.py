"""Unit tests for Phase 3 security utilities (API keys, hashing, SSRF defense) and Pydantic schemas."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import hmac
import socket
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from pydantic import ValidationError
import pytest

from app.core import security
from app.core.security import (
    API_KEY_NUM_BYTES,
    API_KEY_PREFIX,
    generate_api_key,
    hash_api_key,
    is_valid_api_key_format,
    validate_webhook_url,
    verify_api_key_hash,
)
from app.schemas.agent import (
    AgentListResponse,
    AgentPrivateResponse,
    AgentPublicResponse,
    AgentRegisterRequest,
    AgentRegisterResponse,
    AgentUpdateRequest,
)


# ---------------------------------------------------------------------------
# API key generation & format validation
# ---------------------------------------------------------------------------


def test_api_key_generation_prefix_entropy_and_uniqueness() -> None:
    assert API_KEY_PREFIX == "agf_"
    assert API_KEY_NUM_BYTES >= 32

    keys = [generate_api_key() for _ in range(200)]
    assert len(set(keys)) == 200, "Generated API keys must be unique"

    for key in keys:
        assert key.startswith(API_KEY_PREFIX)
        assert is_valid_api_key_format(key) is True

        token_part = key[len(API_KEY_PREFIX) :]
        # Decode base64url (add padding if omitted by token_urlsafe) to verify >= 256 bits of entropy.
        padded = token_part + "=" * (-len(token_part) % 4)
        raw_bytes = base64.urlsafe_b64decode(padded.encode("ascii"))
        assert len(raw_bytes) >= 32, "API key must contain at least 256 bits (32 bytes) of entropy"


def test_api_key_generation_is_non_predictable() -> None:
    first = generate_api_key()
    second = generate_api_key()
    assert first != second
    # Suffixes should not share a long common prefix or be simple increments.
    assert first[len(API_KEY_PREFIX) : len(API_KEY_PREFIX) + 12] != second[
        len(API_KEY_PREFIX) : len(API_KEY_PREFIX) + 12
    ]


@pytest.mark.parametrize(
    "invalid_key",
    [
        "",
        "   ",
        "agf_",
        "agf_short",
        "wrong_" + "a" * 43,
        "agf_" + "a" * 20 + " " + "b" * 22,
        "agf_" + "a" * 42 + "\n",
        "agf_" + "a" * 42 + "\x00",
        "agf_" + "a" * 512,
    ],
)
def test_is_valid_api_key_format_rejects_malformed_keys(invalid_key: str) -> None:
    assert is_valid_api_key_format(invalid_key) is False


# ---------------------------------------------------------------------------
# API key hashing & constant-time verification
# ---------------------------------------------------------------------------


def test_hash_api_key_is_deterministic_sha256_hex_and_never_plaintext() -> None:
    api_key = generate_api_key()
    digest_1 = hash_api_key(api_key)
    digest_2 = hash_api_key(api_key)

    expected = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    assert digest_1 == digest_2 == expected
    assert len(digest_1) == 64
    assert digest_1 == digest_1.lower()
    assert digest_1 != api_key
    assert api_key not in digest_1

    other_key = generate_api_key()
    assert hash_api_key(other_key) != digest_1


def test_verify_api_key_hash_uses_hmac_compare_digest_and_handles_edge_cases() -> None:
    api_key = generate_api_key()
    expected_hash = hash_api_key(api_key)

    with patch.object(
        security.hmac,
        "compare_digest",
        wraps=hmac.compare_digest,
    ) as spy_compare:
        assert verify_api_key_hash(api_key, expected_hash) is True
        assert spy_compare.call_count >= 1

    # Non-matching key / tampered hash / wrong-length / empty hashes must all fail.
    assert verify_api_key_hash(generate_api_key(), expected_hash) is False
    tampered = ("0" if expected_hash[0] != "0" else "1") + expected_hash[1:]
    assert verify_api_key_hash(api_key, tampered) is False
    assert verify_api_key_hash(api_key, expected_hash[:32]) is False
    assert verify_api_key_hash(api_key, expected_hash + "00") is False
    assert verify_api_key_hash(api_key, "") is False
    assert verify_api_key_hash(api_key, expected_hash.upper()) is False


# ---------------------------------------------------------------------------
# Webhook URL validation (SSRF defense)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://webhooks.example.com/agentify", "https://webhooks.example.com/agentify"),
        ("  https://api.partner.io:8443/v1/events?source=agentify  ", "https://api.partner.io:8443/v1/events?source=agentify"),
        ("https://sub.domain.co.uk/hooks/receive", "https://sub.domain.co.uk/hooks/receive"),
        ("https://93.184.216.34/webhook", "https://93.184.216.34/webhook"),
    ],
)
def test_validate_webhook_url_accepts_valid_https_urls(raw_url: str, expected: str) -> None:
    assert validate_webhook_url(raw_url, allow_http=False) == expected


@pytest.mark.parametrize(
    "malformed_url",
    [
        "",
        "   ",
        "example.com/webhook",
        "/relative/webhook",
        "https://",
        "https:///webhook",
        "https://example.com:99999/webhook",
        "https://example.com:0/webhook",
        "https://example.com:notaport/webhook",
        "https://example.com/web hook",
        "https://ex ample.com/webhook",
        "https://example.com/webhook\r\nX-Injected: 1",
        "https://example.com/webhook\n",
        "https://example.com/webhook\t",
        "https://example.com/webhook\x00",
        "https://example.com/" + "a" * 2040,
        "https://user:pass@example.com/webhook",
        "https://user@example.com/webhook",
        "https://:pass@example.com/webhook",
    ],
)
def test_validate_webhook_url_rejects_malformed_urls(malformed_url: str) -> None:
    with pytest.raises(ValueError):
        validate_webhook_url(malformed_url, allow_http=False)


@pytest.mark.parametrize(
    "unsupported_scheme_url",
    [
        "ftp://example.com/webhook",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/plain;base64,SGVsbG8=",
        "gopher://example.com:70/1",
        "ws://example.com/socket",
        "wss://example.com/socket",
        "dict://example.com:11211/stat",
    ],
)
def test_validate_webhook_url_rejects_unsupported_schemes(unsupported_scheme_url: str) -> None:
    with pytest.raises(ValueError):
        validate_webhook_url(unsupported_scheme_url, allow_http=True)


def test_validate_webhook_url_http_policy_strict_and_dev(monkeypatch: pytest.MonkeyPatch) -> None:
    http_url = "http://webhooks.example.com/agentify"

    # Explicit strict override rejects HTTP.
    with pytest.raises(ValueError):
        validate_webhook_url(http_url, allow_http=False)

    # Explicit allow_http=True allows public HTTP, but still blocks loopback/private targets.
    assert validate_webhook_url(http_url, allow_http=True) == http_url
    with pytest.raises(ValueError):
        validate_webhook_url("http://127.0.0.1/webhook", allow_http=True)
    with pytest.raises(ValueError):
        validate_webhook_url("http://169.254.169.254/latest/meta-data/", allow_http=True)

    # Default policy (allow_http=None) reads settings:
    # 1. Production with allow_insecure_http_webhooks=True MUST STILL REJECT http.
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(app_env="production", allow_insecure_http_webhooks=True),
    )
    with pytest.raises(ValueError):
        validate_webhook_url(http_url)

    # 2. Staging with allow_insecure_http_webhooks=True MUST STILL REJECT http.
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(app_env="staging", allow_insecure_http_webhooks=True),
    )
    with pytest.raises(ValueError):
        validate_webhook_url(http_url)

    # 3. Development with allow_insecure_http_webhooks=False rejects http.
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(app_env="development", allow_insecure_http_webhooks=False),
    )
    with pytest.raises(ValueError):
        validate_webhook_url(http_url)

    # 4. Development with allow_insecure_http_webhooks=True allows public http.
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(app_env="development", allow_insecure_http_webhooks=True),
    )
    assert validate_webhook_url(http_url) == http_url
    with pytest.raises(ValueError):
        validate_webhook_url("http://localhost:8000/webhook")


@pytest.mark.parametrize(
    "loopback_url",
    [
        "https://localhost/webhook",
        "https://LOCALHOST/webhook",
        "https://localhost./webhook",
        "https://sub.localhost/webhook",
        "https://sub.localhost./webhook",
        "https://127.0.0.1/webhook",
        "https://127.1.2.3/webhook",
        "https://127.255.255.254/webhook",
        "https://[::1]/webhook",
        "https://[0:0:0:0:0:0:0:1]/webhook",
        "https://[::ffff:127.0.0.1]/webhook",
        "https://[::ffff:7f00:1]/webhook",
        "https://0.0.0.0/webhook",
        "https://[::]/webhook",
        "https://2130706433/webhook",
        "https://0x7f000001/webhook",
        "https://0177.0.0.1/webhook",
        "https://017700000001/webhook",
        "https://0x7f.1/webhook",
        "https://127.1/webhook",
        "https://127.0.0.1./webhook",
        "https://[::127.0.0.1]/webhook",
        "https://[2002:7f00:1::1]/webhook",
        "https://[64:ff9b::127.0.0.1]/webhook",
        "https://\uff11\uff12\uff17.\uff10.\uff10.\uff11/webhook",
    ],
)
def test_validate_webhook_url_rejects_localhost_and_loopback(loopback_url: str) -> None:
    with pytest.raises(ValueError):
        validate_webhook_url(loopback_url, allow_http=False)


@pytest.mark.parametrize(
    "internal_url",
    [
        "https://10.0.0.1/webhook",
        "https://10.255.255.254/webhook",
        "https://172.16.0.1/webhook",
        "https://172.31.255.254/webhook",
        "https://192.168.1.1/webhook",
        "https://169.254.169.254/latest/meta-data/",
        "https://[::ffff:169.254.169.254]/latest/meta-data/",
        "https://100.64.0.1/webhook",
        "https://100.127.255.254/webhook",
        "https://224.0.0.1/webhook",
        "https://240.0.0.1/webhook",
        "https://[fc00::1]/webhook",
        "https://[fd00:ec2::254]/latest/meta-data/",
        "https://[fd12:3456:789a::1]/webhook",
        "https://[fe80::1]/webhook",
        "https://[fe80::1%25eth0]/webhook",
        "https://[ff02::1]/webhook",
        "https://metadata.google.internal/computeMetadata/v1/",
        "https://metadata.google.internal./computeMetadata/v1/",
        "https://metadata/hook",
        "https://instance-data/hook",
        "https://printer.local/webhook",
        "https://service.internal/webhook",
        "https://service.internal./webhook",
    ],
)
def test_validate_webhook_url_rejects_private_link_local_and_metadata_targets(
    internal_url: str,
) -> None:
    with pytest.raises(ValueError):
        validate_webhook_url(internal_url, allow_http=False)


def test_validate_webhook_url_performs_no_dns_or_network_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fail(*args: object, **kwargs: object) -> object:
        raise AssertionError("validate_webhook_url must NOT perform DNS lookups or network I/O")

    monkeypatch.setattr(socket, "getaddrinfo", _fail)
    monkeypatch.setattr(socket, "gethostbyname", _fail)
    monkeypatch.setattr(socket, "create_connection", _fail)

    assert (
        validate_webhook_url("https://nonexistent.partner-domain.example/hooks", allow_http=False)
        == "https://nonexistent.partner-domain.example/hooks"
    )


# ---------------------------------------------------------------------------
# Pydantic schemas validation & response redaction
# ---------------------------------------------------------------------------


def test_agent_register_request_validates_strips_and_forbids_extras() -> None:
    req = AgentRegisterRequest(
        company_name="  Swiggy AI  ",
        industry_category="  food_delivery  ",
        webhook_url="  https://swiggy.example.com/webhooks/agentify  ",
        interest_manifesto="  Food delivery promos and payment partnerships.  ",
    )
    assert req.company_name == "Swiggy AI"
    assert req.industry_category == "food_delivery"
    assert req.webhook_url == "https://swiggy.example.com/webhooks/agentify"
    assert req.interest_manifesto == "Food delivery promos and payment partnerships."

    # Empty / whitespace-only values rejected.
    for field_name in ("company_name", "industry_category", "webhook_url", "interest_manifesto"):
        payload = {
            "company_name": "Swiggy AI",
            "industry_category": "food_delivery",
            "webhook_url": "https://swiggy.example.com/webhook",
            "interest_manifesto": "Food delivery promos.",
            field_name: "   ",
        }
        with pytest.raises(ValidationError):
            AgentRegisterRequest(**payload)

    # Max lengths enforced.
    with pytest.raises(ValidationError):
        AgentRegisterRequest(
            company_name="A" * 256,
            industry_category="food",
            webhook_url="https://example.com/hook",
            interest_manifesto="Interests.",
        )
    with pytest.raises(ValidationError):
        AgentRegisterRequest(
            company_name="Swiggy",
            industry_category="A" * 101,
            webhook_url="https://example.com/hook",
            interest_manifesto="Interests.",
        )
    with pytest.raises(ValidationError):
        AgentRegisterRequest(
            company_name="Swiggy",
            industry_category="food",
            webhook_url="https://example.com/" + "a" * 2040,
            interest_manifesto="Interests.",
        )
    with pytest.raises(ValidationError):
        AgentRegisterRequest(
            company_name="Swiggy",
            industry_category="food",
            webhook_url="https://example.com/hook",
            interest_manifesto="A" * 10001,
        )

    # Extra arbitrary fields rejected (mass-assignment defense).
    for extra in (
        {"trust_score": 0.99},
        {"is_active": False},
        {"api_key_hash": "0" * 64},
        {"unexpected_field": "evil"},
    ):
        with pytest.raises(ValidationError):
            AgentRegisterRequest(
                company_name="Swiggy",
                industry_category="food",
                webhook_url="https://example.com/hook",
                interest_manifesto="Interests.",
                **extra,
            )


def test_agent_update_request_rules() -> None:
    # At least one field required.
    with pytest.raises(ValidationError):
        AgentUpdateRequest()

    # Explicit None rejected.
    with pytest.raises(ValidationError):
        AgentUpdateRequest(company_name=None)

    # Extra fields forbidden.
    with pytest.raises(ValidationError):
        AgentUpdateRequest(company_name="New Name", trust_score=0.5)

    # SSRF webhook rejected on update.
    with pytest.raises(ValidationError):
        AgentUpdateRequest(webhook_url="https://169.254.169.254/latest/meta-data/")

    # Valid partial update succeeds.
    update = AgentUpdateRequest(company_name="  Updated Corp  ")
    assert update.company_name == "Updated Corp"
    assert update.webhook_url is None


def test_agent_response_schemas_omit_sensitive_fields() -> None:
    now = datetime.now(timezone.utc)
    fake_orm_agent = SimpleNamespace(
        id=uuid.uuid4(),
        company_name="PhonePe AI",
        industry_category="fintech_payments",
        webhook_url="https://phonepe.example.com/secret-webhook",
        interest_manifesto="UPI cashback partnerships.",
        trust_score=1.0,
        is_active=True,
        api_key="agf_should_never_leak",
        api_key_hash="a" * 64,
        created_at=now,
        updated_at=now,
    )

    public = AgentPublicResponse.model_validate(fake_orm_agent)
    public_dump = public.model_dump()
    assert "api_key" not in public_dump
    assert "api_key_hash" not in public_dump
    assert "webhook_url" not in public_dump
    assert "api_key" not in AgentPublicResponse.model_fields
    assert "api_key_hash" not in AgentPublicResponse.model_fields
    assert "webhook_url" not in AgentPublicResponse.model_fields

    private = AgentPrivateResponse.model_validate(fake_orm_agent)
    private_dump = private.model_dump()
    assert private_dump["webhook_url"] == "https://phonepe.example.com/secret-webhook"
    assert "api_key" not in private_dump
    assert "api_key_hash" not in private_dump
    assert "api_key" not in AgentPrivateResponse.model_fields
    assert "api_key_hash" not in AgentPrivateResponse.model_fields

    registered = AgentRegisterResponse.model_validate(fake_orm_agent)
    registered_dump = registered.model_dump()
    assert registered_dump["api_key"] == "agf_should_never_leak"
    assert registered_dump["webhook_url"] == "https://phonepe.example.com/secret-webhook"
    assert "api_key_hash" not in registered_dump
    assert "api_key_hash" not in AgentRegisterResponse.model_fields

    listing = AgentListResponse(items=[public], total=1, limit=20, offset=0)
    assert listing.total == 1
    assert len(listing.items) == 1
    assert "webhook_url" not in listing.items[0].model_dump()
