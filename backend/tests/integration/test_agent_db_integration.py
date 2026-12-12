"""PostgreSQL integration tests for Phase 3 Agent schema, auth hash uniqueness, defaults, and rollbacks."""

from collections.abc import Iterator
from datetime import timedelta
import hashlib
import hmac
import math
import uuid

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.core.security import hash_api_key, verify_api_key_hash
from app.database.base import utc_now
from app.database.connection import SessionLocal, engine
from app.models import Agent
from app.schemas.agent import AgentRegisterRequest
from app.services import agent_service
from app.services.agent_service import (
    AgentConflictError,
    AgentPersistenceError,
    deactivate_agent,
    register_agent,
)


def _sha256_hex(raw_value: str) -> str:
    """Compute a lowercase 64-character SHA-256 hex digest matching Phase 3 key storage."""
    return hashlib.sha256(raw_value.encode("utf-8")).hexdigest()


@pytest.fixture()
def db_session() -> Iterator[Session]:
    """Run each DB test inside an isolated transaction + savepoint that rolls back cleanly."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(
        bind=connection,
        join_transaction_mode="create_savepoint",
    )
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


def test_agents_schema_metadata_and_unique_api_key_hash_index(
    db_session: Session,
) -> None:
    """Audit live PostgreSQL agents columns, defaults, unique index, and pgvector HNSW index."""
    columns = {
        row.column_name: row
        for row in db_session.execute(
            text(
                """
                SELECT column_name, data_type, character_maximum_length, is_nullable, column_default
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'agents'
                """
            )
        ).all()
    }

    api_key_col = columns["api_key_hash"]
    assert api_key_col.data_type == "character varying"
    assert api_key_col.character_maximum_length == 255
    assert api_key_col.is_nullable == "YES"

    trust_col = columns["trust_score"]
    assert trust_col.data_type == "double precision"
    assert trust_col.is_nullable == "NO"
    assert str(trust_col.column_default) == "1.0"

    active_col = columns["is_active"]
    assert active_col.data_type == "boolean"
    assert active_col.is_nullable == "NO"
    assert str(active_col.column_default) == "true"

    # Verify interest_embedding remains vector(384) and nullable.
    embedding_type = db_session.execute(
        text(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            JOIN pg_namespace n ON c.relnamespace = n.oid
            WHERE n.nspname = 'public'
              AND c.relname = 'agents'
              AND a.attname = 'interest_embedding'
              AND NOT a.attisdropped
            """
        )
    ).scalar_one()
    assert embedding_type == "vector(384)"
    assert columns["interest_embedding"].is_nullable == "YES"

    # Verify UNIQUE constraint uq_agents_api_key_hash exists on agents(api_key_hash).
    unique_constraint_def = db_session.execute(
        text(
            """
            SELECT pg_get_constraintdef(c.oid)
            FROM pg_constraint c
            JOIN pg_class t ON c.conrelid = t.oid
            JOIN pg_namespace n ON t.relnamespace = n.oid
            WHERE n.nspname = 'public'
              AND t.relname = 'agents'
              AND c.conname = 'uq_agents_api_key_hash'
              AND c.contype = 'u'
            """
        )
    ).scalar_one()
    assert unique_constraint_def == "UNIQUE (api_key_hash)"

    # Verify PostgreSQL unique B-tree index backs uq_agents_api_key_hash and HNSW index is intact.
    indexes = dict(
        db_session.execute(
            text(
                """
                SELECT indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND tablename = 'agents'
                  AND indexname IN (
                      'uq_agents_api_key_hash',
                      'ix_agents_interest_embedding_hnsw'
                  )
                """
            )
        ).all()
    )
    assert "uq_agents_api_key_hash" in indexes
    assert "CREATE UNIQUE INDEX" in indexes["uq_agents_api_key_hash"]
    assert "(api_key_hash)" in indexes["uq_agents_api_key_hash"]

    assert "ix_agents_interest_embedding_hnsw" in indexes
    assert "USING hnsw" in indexes["ix_agents_interest_embedding_hnsw"]
    assert "vector_cosine_ops" in indexes["ix_agents_interest_embedding_hnsw"]


def test_agent_persistence_with_sha256_api_key_hash(db_session: Session) -> None:
    """Verify SHA-256 api_key_hash persists verbatim and supports indexed equality lookup."""
    plaintext_key = f"agf_{uuid.uuid4().hex}{uuid.uuid4().hex}"
    expected_hash = _sha256_hex(plaintext_key)
    assert len(expected_hash) == 64

    agent = Agent(
        company_name="Swiggy AI",
        industry_category="food_delivery",
        webhook_url="https://swiggy.example.com/webhooks/agentify",
        interest_manifesto="Diwali food delivery and UPI payment cashback partnerships.",
        api_key_hash=expected_hash,
    )
    db_session.add(agent)
    db_session.flush()
    agent_id = agent.id

    # Clear identity map to force a fresh PostgreSQL lookup by api_key_hash.
    db_session.expunge_all()

    fetched = db_session.execute(
        select(Agent).where(Agent.api_key_hash == expected_hash)
    ).scalar_one()

    assert fetched.id == agent_id
    assert fetched.api_key_hash is not None
    assert len(fetched.api_key_hash) == 64
    assert fetched.api_key_hash != plaintext_key
    assert hmac.compare_digest(fetched.api_key_hash, expected_hash)


def test_api_key_hash_unique_constraint_rejects_duplicates_and_allows_nulls(
    db_session: Session,
) -> None:
    """Verify uq_agents_api_key_hash blocks duplicate non-null hashes while allowing multiple NULLs."""
    null_agent_1 = Agent(
        company_name="Legacy Agent One",
        industry_category="logistics",
        webhook_url="https://legacy-1.example.com/hook",
        interest_manifesto="Legacy Phase 2 agent without API key hash.",
        api_key_hash=None,
    )
    null_agent_2 = Agent(
        company_name="Legacy Agent Two",
        industry_category="logistics",
        webhook_url="https://legacy-2.example.com/hook",
        interest_manifesto="Second legacy Phase 2 agent without API key hash.",
        api_key_hash=None,
    )
    db_session.add_all([null_agent_1, null_agent_2])
    db_session.flush()
    assert null_agent_1.id != null_agent_2.id

    shared_hash = _sha256_hex("agf_duplicate_collision_probe_token")
    first_keyed = Agent(
        company_name="PhonePe AI",
        industry_category="fintech_payments",
        webhook_url="https://phonepe.example.com/hook",
        interest_manifesto="UPI merchant cashback partnerships.",
        api_key_hash=shared_hash,
    )
    db_session.add(first_keyed)
    db_session.flush()

    duplicate_keyed = Agent(
        company_name="Duplicate Key Corp",
        industry_category="fintech_payments",
        webhook_url="https://dup.example.com/hook",
        interest_manifesto="Should fail on duplicate api_key_hash.",
        api_key_hash=shared_hash,
    )
    with pytest.raises(IntegrityError) as exc_info:
        with db_session.begin_nested():
            db_session.add(duplicate_keyed)
            db_session.flush()

    assert "uq_agents_api_key_hash" in str(exc_info.value)

    # Confirm the original row remains intact after the failed savepoint rolled back.
    count = db_session.execute(
        select(func.count()).select_from(Agent).where(Agent.api_key_hash == shared_hash)
    ).scalar_one()
    assert count == 1


def test_registration_shaped_insert_defaults_trust_score_and_is_active(
    db_session: Session,
) -> None:
    """Verify registration-shaped inserts default trust_score=1.0 and is_active=True in ORM and SQL."""
    key_hash = _sha256_hex("agf_default_check_token")
    orm_agent = Agent(
        company_name="Bajaj Auto AI",
        industry_category="automotive",
        webhook_url="https://bajaj.example.com/webhooks/agentify",
        interest_manifesto="Two-wheeler EV supply chain and dealership partnerships.",
        api_key_hash=key_hash,
    )
    db_session.add(orm_agent)
    db_session.flush()
    db_session.refresh(orm_agent)

    assert isinstance(orm_agent.id, uuid.UUID)
    assert math.isclose(orm_agent.trust_score, 1.0, abs_tol=1e-9)
    assert orm_agent.is_active is True
    assert orm_agent.interest_embedding is None
    assert orm_agent.created_at.tzinfo is not None
    assert orm_agent.updated_at.tzinfo is not None

    # Verify PostgreSQL server defaults when omitting trust_score and is_active in raw SQL.
    raw_hash = _sha256_hex("agf_raw_sql_default_check_token")
    raw_row = db_session.execute(
        text(
            """
            INSERT INTO agents (
                company_name,
                industry_category,
                webhook_url,
                interest_manifesto,
                api_key_hash
            )
            VALUES (
                'Raw Registration Corp',
                'retail',
                'https://raw-reg.example.com/hook',
                'Testing PostgreSQL server defaults for Phase 3.',
                :api_key_hash
            )
            RETURNING trust_score, is_active
            """
        ),
        {"api_key_hash": raw_hash},
    ).one()

    assert math.isclose(float(raw_row.trust_score), 1.0, abs_tol=1e-9)
    assert raw_row.is_active is True


def test_transaction_rollback_leaves_zero_rows_persisted_on_db_failure() -> None:
    """Verify a failed multi-statement DB transaction rolls back cleanly with zero persisted rows."""
    marker = f"rollback-probe-{uuid.uuid4().hex}"
    session = SessionLocal()
    try:
        valid_agent = Agent(
            company_name=marker,
            industry_category="fintech",
            webhook_url="https://rollback-valid.example.com/hook",
            interest_manifesto="Valid row in a transaction that later fails.",
            api_key_hash=_sha256_hex(f"agf_{marker}_valid"),
        )
        invalid_agent = Agent(
            company_name=marker,
            industry_category="fintech",
            webhook_url="https://rollback-invalid.example.com/hook",
            interest_manifesto="Violates trust_score CHECK constraint.",
            trust_score=2.5,
            api_key_hash=_sha256_hex(f"agf_{marker}_invalid"),
        )
        session.add(valid_agent)
        session.flush()
        session.add(invalid_agent)

        with pytest.raises(IntegrityError):
            session.commit()

        session.rollback()
    finally:
        session.close()

    # Verify from a fresh database connection that zero rows were persisted.
    verify_session = SessionLocal()
    try:
        persisted_count = verify_session.execute(
            select(func.count()).select_from(Agent).where(Agent.company_name == marker)
        ).scalar_one()
        assert persisted_count == 0
    finally:
        verify_session.close()


def test_agent_deactivation_persists_and_updates_updated_at(
    db_session: Session,
) -> None:
    """Verify setting is_active=False persists in PostgreSQL and advances updated_at."""
    initial_timestamp = utc_now() - timedelta(minutes=5)
    agent = Agent(
        company_name="Deactivation Test Corp",
        industry_category="saas",
        webhook_url="https://deactivate.example.com/hook",
        interest_manifesto="Enterprise SaaS integrations.",
        api_key_hash=_sha256_hex("agf_deactivate_token"),
        created_at=initial_timestamp,
        updated_at=initial_timestamp,
    )
    db_session.add(agent)
    db_session.flush()
    agent_id = agent.id
    created_before = agent.created_at
    updated_before = agent.updated_at

    # Deactivate and flush so SQLAlchemy onupdate=utc_now writes the new updated_at to PostgreSQL.
    agent.is_active = False
    db_session.flush()
    db_session.expunge_all()

    reloaded = db_session.get(Agent, agent_id)
    assert reloaded is not None
    assert reloaded.is_active is False
    assert reloaded.created_at == created_before
    assert reloaded.updated_at.tzinfo is not None
    assert reloaded.updated_at > updated_before


def test_register_agent_service_persists_hash_and_defaults_in_postgres(
    db_session: Session,
) -> None:
    """Verify register_agent() persists only the SHA-256 hash and Phase 3 defaults in PostgreSQL."""
    payload = AgentRegisterRequest(
        company_name="Swiggy AI Registration",
        industry_category="food_delivery",
        webhook_url="https://swiggy-reg.example.com/webhooks/agentify",
        interest_manifesto="Food delivery promotions and UPI payment cashback partnerships.",
    )

    agent, plaintext_key = register_agent(db_session, payload)
    agent_id = agent.id
    expected_hash = hash_api_key(plaintext_key)

    assert plaintext_key.startswith("agf_")
    assert agent.api_key_hash == expected_hash
    assert agent.api_key_hash != plaintext_key
    assert verify_api_key_hash(plaintext_key, agent.api_key_hash) is True
    assert math.isclose(agent.trust_score, 1.0, abs_tol=1e-9)
    assert agent.is_active is True
    assert agent.interest_embedding is None

    db_session.expunge_all()
    persisted = db_session.get(Agent, agent_id)
    assert persisted is not None
    assert persisted.api_key_hash == expected_hash
    assert persisted.api_key_hash != plaintext_key


def test_register_agent_rolls_back_on_unique_hash_collision_in_postgres(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify register_agent() rolls back and raises AgentConflictError on api_key_hash collision."""
    colliding_key = f"agf_collision_{uuid.uuid4().hex}"
    monkeypatch.setattr(agent_service, "generate_api_key", lambda: colliding_key)

    first_marker = f"first-collision-{uuid.uuid4().hex}"
    second_marker = f"second-collision-{uuid.uuid4().hex}"

    first_agent, _ = register_agent(
        db_session,
        AgentRegisterRequest(
            company_name=first_marker,
            industry_category="fintech",
            webhook_url="https://first-collision.example.com/hook",
            interest_manifesto="First registration claiming the key hash.",
        ),
    )
    assert first_agent.id is not None

    with pytest.raises(AgentConflictError):
        register_agent(
            db_session,
            AgentRegisterRequest(
                company_name=second_marker,
                industry_category="fintech",
                webhook_url="https://second-collision.example.com/hook",
                interest_manifesto="Second registration colliding on uq_agents_api_key_hash.",
            ),
        )

    # Confirm the conflicting registration left zero rows and the session recovered cleanly.
    second_count = db_session.execute(
        select(func.count()).select_from(Agent).where(Agent.company_name == second_marker)
    ).scalar_one()
    first_count = db_session.execute(
        select(func.count()).select_from(Agent).where(Agent.company_name == first_marker)
    ).scalar_one()
    assert second_count == 0
    assert first_count == 1


def test_register_agent_rolls_back_cleanly_on_commit_error_in_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify register_agent() rolls back a real PostgreSQL transaction on SQLAlchemyError."""
    marker = f"service-rollback-{uuid.uuid4().hex}"
    payload = AgentRegisterRequest(
        company_name=marker,
        industry_category="retail",
        webhook_url="https://service-rollback.example.com/hook",
        interest_manifesto="Must not persist when PostgreSQL commit fails.",
    )

    session = SessionLocal()
    try:

        def _fail_commit_after_flush() -> None:
            # Flush writes the INSERT into PostgreSQL inside the open transaction before failing.
            session.flush()
            raise OperationalError(
                "COMMIT",
                params=None,
                orig=RuntimeError("simulated commit failure"),
            )

        monkeypatch.setattr(session, "commit", _fail_commit_after_flush)

        with pytest.raises(AgentPersistenceError):
            register_agent(session, payload)
    finally:
        session.close()

    # Fresh session must observe zero persisted rows after register_agent()'s rollback.
    verify_session = SessionLocal()
    try:
        persisted_count = verify_session.execute(
            select(func.count()).select_from(Agent).where(Agent.company_name == marker)
        ).scalar_one()
        assert persisted_count == 0
    finally:
        verify_session.close()


def test_deactivate_agent_service_persists_inactive_and_updates_updated_at(
    db_session: Session,
) -> None:
    """Verify deactivate_agent() persists is_active=False and advances updated_at in PostgreSQL."""
    payload = AgentRegisterRequest(
        company_name="Service Deactivate Corp",
        industry_category="cloud",
        webhook_url="https://service-deactivate.example.com/hook",
        interest_manifesto="Cloud partnership webhooks.",
    )
    agent, _ = register_agent(db_session, payload)
    earlier = utc_now() - timedelta(minutes=5)
    agent.updated_at = earlier
    db_session.flush()

    updated = deactivate_agent(db_session, agent)
    assert updated.is_active is False
    assert updated.updated_at > earlier

    db_session.expunge_all()
    reloaded = db_session.get(Agent, agent.id)
    assert reloaded is not None
    assert reloaded.is_active is False
    assert reloaded.updated_at > earlier

