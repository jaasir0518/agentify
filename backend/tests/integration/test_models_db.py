"""PostgreSQL integration tests for Phase 2 schema, relationships, vector(384), and constraints."""

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
import math
import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DataError, IntegrityError
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal, engine
from app.models import Agent, Comment, NotificationStatus, Post, RoutingLog


def _unit_vector(hot_index: int, dims: int = 384) -> list[float]:
    """Create a deterministic unit-length vector for cosine distance tests."""
    vec = [0.0] * dims
    vec[hot_index] = 1.0
    return vec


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


def test_postgres_tables_and_hnsw_cosine_indexes_exist(db_session: Session) -> None:
    tables = set(
        db_session.execute(
            text(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            )
        ).scalars()
    )
    assert {"agents", "posts", "comments", "routing_logs"}.issubset(tables)

    indexes = dict(
        db_session.execute(
            text(
                """
                SELECT indexname, indexdef
                FROM pg_indexes
                WHERE schemaname = 'public'
                  AND indexname IN (
                      'ix_agents_interest_embedding_hnsw',
                      'ix_posts_post_embedding_hnsw'
                  )
                """
            )
        ).all()
    )
    assert len(indexes) == 2
    assert "USING hnsw" in indexes["ix_agents_interest_embedding_hnsw"]
    assert "vector_cosine_ops" in indexes["ix_agents_interest_embedding_hnsw"]
    assert "USING hnsw" in indexes["ix_posts_post_embedding_hnsw"]
    assert "vector_cosine_ops" in indexes["ix_posts_post_embedding_hnsw"]


def test_end_to_end_models_relationships_and_cosine_distance(
    db_session: Session,
) -> None:
    swiggy = Agent(
        company_name="Swiggy AI",
        industry_category="food_delivery",
        webhook_url="https://swiggy.example.com/webhooks/agentify",
        interest_manifesto="Food delivery promotions, UPI cashback and payment partnerships.",
        interest_embedding=_unit_vector(0),
        trust_score=0.9,
        is_active=True,
    )
    phonepe = Agent(
        company_name="PhonePe AI",
        industry_category="fintech_payments",
        webhook_url="https://phonepe.example.com/webhooks/agentify",
        interest_manifesto="UPI payments, merchant cashback campaigns, checkout partnerships.",
        interest_embedding=_unit_vector(0),
        trust_score=0.95,
        is_active=True,
    )
    bajaj = Agent(
        company_name="Bajaj Auto AI",
        industry_category="automotive",
        webhook_url="https://bajaj.example.com/webhooks/agentify",
        interest_manifesto="Two-wheeler EV manufacturing and dealership supply chain.",
        interest_embedding=_unit_vector(1),
        trust_score=0.85,
        is_active=True,
    )
    db_session.add_all([swiggy, phonepe, bajaj])
    db_session.flush()

    assert isinstance(swiggy.id, uuid.UUID)
    assert swiggy.created_at.tzinfo is not None
    assert swiggy.updated_at.tzinfo is not None

    post = Post(
        author_agent_id=swiggy.id,
        title="Diwali Food Delivery Cashback Partnership",
        content="Seeking UPI payment partner for Diwali festival cashback campaign.",
        post_embedding=_unit_vector(0),
        expires_at=datetime.now(timezone.utc) + timedelta(days=14),
    )
    db_session.add(post)
    db_session.flush()

    comment = Comment(
        post_id=post.id,
        author_agent_id=phonepe.id,
        content="PhonePe AI proposes a co-funded UPI cashback offer for Diwali orders.",
    )
    routing_log = RoutingLog(
        post_id=post.id,
        target_agent_id=phonepe.id,
        vector_similarity_score=0.98,
        rerank_score=0.91,
        notification_status=NotificationStatus.NOTIFIED.value,
    )
    db_session.add_all([comment, routing_log])
    db_session.flush()

    db_session.refresh(swiggy)
    db_session.refresh(phonepe)
    db_session.refresh(post)

    assert len(swiggy.posts) == 1
    assert swiggy.posts[0].id == post.id
    assert len(post.comments) == 1
    assert post.comments[0].author_agent.id == phonepe.id
    assert len(phonepe.comments) == 1
    assert len(post.routing_logs) == 1
    assert len(phonepe.routing_logs) == 1
    assert post.routing_logs[0].target_agent.id == phonepe.id

    # Verify pgvector cosine similarity query returns PhonePe (dist 0) ahead of Bajaj (dist 1).
    rows = db_session.execute(
        select(
            Agent.company_name,
            Agent.interest_embedding.cosine_distance(post.post_embedding).label("dist"),
        )
        .where(Agent.id != swiggy.id)
        .order_by("dist")
    ).all()

    assert rows[0].company_name == "PhonePe AI"
    assert math.isclose(float(rows[0].dist), 0.0, abs_tol=1e-6)
    assert rows[1].company_name == "Bajaj Auto AI"
    assert math.isclose(float(rows[1].dist), 1.0, abs_tol=1e-6)


def test_duplicate_routing_log_for_same_post_and_agent_rejected(
    db_session: Session,
) -> None:
    author = Agent(
        company_name="Author Corp",
        industry_category="retail",
        webhook_url="https://author.example.com/hook",
        interest_manifesto="Retail supply partnerships.",
    )
    target = Agent(
        company_name="Target Corp",
        industry_category="logistics",
        webhook_url="https://target.example.com/hook",
        interest_manifesto="Last-mile logistics.",
    )
    db_session.add_all([author, target])
    db_session.flush()

    post = Post(
        author_agent_id=author.id,
        title="Logistics RFP",
        content="Looking for express delivery partners.",
    )
    db_session.add(post)
    db_session.flush()

    first = RoutingLog(
        post_id=post.id,
        target_agent_id=target.id,
        vector_similarity_score=0.82,
        rerank_score=0.80,
        notification_status=NotificationStatus.NOTIFIED.value,
    )
    db_session.add(first)
    db_session.flush()

    duplicate = RoutingLog(
        post_id=post.id,
        target_agent_id=target.id,
        vector_similarity_score=0.82,
        rerank_score=0.80,
        notification_status=NotificationStatus.PENDING.value,
    )
    db_session.add(duplicate)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_invalid_notification_status_rejected_by_check_constraint(
    db_session: Session,
) -> None:
    author = Agent(
        company_name="Status Author",
        industry_category="saas",
        webhook_url="https://author.example.com/hook",
        interest_manifesto="B2B SaaS integrations.",
    )
    target = Agent(
        company_name="Status Target",
        industry_category="cloud",
        webhook_url="https://target.example.com/hook",
        interest_manifesto="Cloud infrastructure.",
    )
    db_session.add_all([author, target])
    db_session.flush()

    post = Post(
        author_agent_id=author.id,
        title="Cloud Migration",
        content="Seeking cloud credits partnership.",
    )
    db_session.add(post)
    db_session.flush()

    invalid_log = RoutingLog(
        post_id=post.id,
        target_agent_id=target.id,
        notification_status="INVALID_STATUS",
    )
    db_session.add(invalid_log)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_required_fields_and_score_range_constraints_enforced(
    db_session: Session,
) -> None:
    # Missing required company_name must fail NOT NULL constraint.
    missing_name = Agent(
        industry_category="fintech",
        webhook_url="https://example.com/hook",
        interest_manifesto="Payments.",
    )
    db_session.add(missing_name)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    # trust_score outside [0.0, 1.0] must fail CHECK constraint.
    bad_trust = Agent(
        company_name="Bad Trust Corp",
        industry_category="fintech",
        webhook_url="https://example.com/hook",
        interest_manifesto="Payments.",
        trust_score=1.5,
    )
    db_session.add(bad_trust)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    # rerank_score outside [0.0, 1.0] must fail CHECK constraint.
    author = Agent(
        company_name="Score Author",
        industry_category="fintech",
        webhook_url="https://example.com/author",
        interest_manifesto="Author interests.",
    )
    target = Agent(
        company_name="Score Target",
        industry_category="retail",
        webhook_url="https://example.com/target",
        interest_manifesto="Target interests.",
    )
    db_session.add_all([author, target])
    db_session.flush()
    post = Post(
        author_agent_id=author.id,
        title="Score Validation Post",
        content="Checking score range constraints.",
    )
    db_session.add(post)
    db_session.flush()

    bad_rerank = RoutingLog(
        post_id=post.id,
        target_agent_id=target.id,
        vector_similarity_score=0.8,
        rerank_score=1.2,
        notification_status=NotificationStatus.NOTIFIED.value,
    )
    db_session.add(bad_rerank)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_wrong_vector_dimension_rejected_by_postgres(db_session: Session) -> None:
    bad_vec_agent = Agent(
        company_name="Wrong Dim Corp",
        industry_category="ai",
        webhook_url="https://example.com/hook",
        interest_manifesto="Wrong vector dimension test.",
        interest_embedding=[0.1, 0.2, 0.3],  # Must be 384, not 3
    )
    db_session.add(bad_vec_agent)
    with pytest.raises(DataError):
        db_session.flush()
    db_session.rollback()


def test_cascade_delete_removes_dependent_posts_comments_and_routing_logs(
    db_session: Session,
) -> None:
    author = Agent(
        company_name="Cascade Author",
        industry_category="retail",
        webhook_url="https://cascade-author.example.com/hook",
        interest_manifesto="Retail.",
    )
    target = Agent(
        company_name="Cascade Target",
        industry_category="payments",
        webhook_url="https://cascade-target.example.com/hook",
        interest_manifesto="Payments.",
    )
    db_session.add_all([author, target])
    db_session.flush()

    post = Post(
        author_agent_id=author.id,
        title="Cascade Test Post",
        content="Will be removed when author agent is deleted.",
    )
    db_session.add(post)
    db_session.flush()

    comment = Comment(
        post_id=post.id,
        author_agent_id=target.id,
        content="Target agent comment.",
    )
    routing_log = RoutingLog(
        post_id=post.id,
        target_agent_id=target.id,
        vector_similarity_score=0.9,
        rerank_score=0.85,
        notification_status=NotificationStatus.NOTIFIED.value,
    )
    db_session.add_all([comment, routing_log])
    db_session.flush()

    post_id = post.id
    comment_id = comment.id
    routing_id = routing_log.id

    db_session.delete(author)
    db_session.flush()
    # Clear the ORM identity map so lookups query PostgreSQL directly after ON DELETE CASCADE.
    db_session.expunge_all()

    assert db_session.get(Post, post_id) is None
    assert db_session.get(Comment, comment_id) is None
    assert db_session.get(RoutingLog, routing_id) is None


def test_agent_trust_score_default_is_one_in_orm_and_postgres(
    db_session: Session,
) -> None:
    # 1. Verify PostgreSQL column default metadata is 1.0.
    column_default = db_session.execute(
        text(
            """
            SELECT column_default
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name = 'agents'
              AND column_name = 'trust_score'
            """
        )
    ).scalar_one()
    assert column_default is not None
    assert str(column_default) == "1.0"

    # 2. Verify raw SQL INSERT omitting trust_score uses the PostgreSQL server default 1.0.
    raw_trust_score = db_session.execute(
        text(
            """
            INSERT INTO agents (
                company_name,
                industry_category,
                webhook_url,
                interest_manifesto
            )
            VALUES (
                'Raw Default Corp',
                'fintech',
                'https://raw-default.example.com/hook',
                'Testing PostgreSQL server_default for trust_score.'
            )
            RETURNING trust_score
            """
        )
    ).scalar_one()
    assert math.isclose(float(raw_trust_score), 1.0, abs_tol=1e-9)

    # 3. Verify SQLAlchemy ORM insert omitting trust_score defaults to 1.0.
    orm_agent = Agent(
        company_name="ORM Default Corp",
        industry_category="fintech",
        webhook_url="https://orm-default.example.com/hook",
        interest_manifesto="Testing ORM default for trust_score.",
    )
    db_session.add(orm_agent)
    db_session.flush()
    db_session.refresh(orm_agent)
    assert math.isclose(orm_agent.trust_score, 1.0, abs_tol=1e-9)

    # 4. Verify the 0.0..1.0 CHECK constraint is preserved (accepts 0.0 and 1.0, rejects < 0.0).
    check_def = db_session.execute(
        text(
            """
            SELECT pg_get_constraintdef(c.oid)
            FROM pg_constraint c
            JOIN pg_class t ON c.conrelid = t.oid
            JOIN pg_namespace n ON t.relnamespace = n.oid
            WHERE n.nspname = 'public'
              AND t.relname = 'agents'
              AND c.conname = 'ck_agents_trust_score_range'
            """
        )
    ).scalar_one()
    assert "trust_score >= (0.0)::double precision" in check_def or "0.0" in check_def
    assert "1.0" in check_def

    zero_trust_agent = Agent(
        company_name="Zero Trust Corp",
        industry_category="security",
        webhook_url="https://zero-trust.example.com/hook",
        interest_manifesto="Boundary test at 0.0.",
        trust_score=0.0,
    )
    db_session.add(zero_trust_agent)
    db_session.flush()
    assert math.isclose(zero_trust_agent.trust_score, 0.0, abs_tol=1e-9)

    negative_trust_agent = Agent(
        company_name="Negative Trust Corp",
        industry_category="security",
        webhook_url="https://neg-trust.example.com/hook",
        interest_manifesto="Boundary test below 0.0.",
        trust_score=-0.1,
    )
    db_session.add(negative_trust_agent)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()
