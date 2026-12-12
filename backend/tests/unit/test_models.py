"""Unit tests verifying Phase 2 SQLAlchemy ORM models, metadata, constraints, and indexes."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import inspect
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from app.database.base import Base
from app.models import Agent, Comment, NotificationStatus, Post, RoutingLog


def test_all_four_tables_registered_in_metadata() -> None:
    expected_tables = {"agents", "posts", "comments", "routing_logs"}
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))


def test_uuid_primary_keys_on_all_models() -> None:
    for model in (Agent, Post, Comment, RoutingLog):
        mapper = inspect(model)
        pk_cols = mapper.primary_key
        assert len(pk_cols) == 1
        assert pk_cols[0].name == "id"
        assert isinstance(pk_cols[0].type, PG_UUID)
        assert pk_cols[0].type.as_uuid is True


def test_foreign_keys_configured_with_cascade_delete() -> None:
    posts_fks = list(Post.__table__.foreign_keys)
    assert len(posts_fks) == 1
    assert posts_fks[0].target_fullname == "agents.id"
    assert posts_fks[0].ondelete == "CASCADE"

    comments_fks = {fk.column.table.name: fk for fk in Comment.__table__.foreign_keys}
    assert set(comments_fks.keys()) == {"posts", "agents"}
    assert comments_fks["posts"].ondelete == "CASCADE"
    assert comments_fks["agents"].ondelete == "CASCADE"

    routing_fks = {fk.column.table.name: fk for fk in RoutingLog.__table__.foreign_keys}
    assert set(routing_fks.keys()) == {"posts", "agents"}
    assert routing_fks["posts"].ondelete == "CASCADE"
    assert routing_fks["agents"].ondelete == "CASCADE"


def test_relationships_configured_bidirectionally() -> None:
    agent_rels = inspect(Agent).relationships
    assert set(agent_rels.keys()) >= {"posts", "comments", "routing_logs"}
    assert agent_rels["posts"].back_populates == "author_agent"
    assert agent_rels["comments"].back_populates == "author_agent"
    assert agent_rels["routing_logs"].back_populates == "target_agent"

    post_rels = inspect(Post).relationships
    assert set(post_rels.keys()) >= {"author_agent", "comments", "routing_logs"}
    assert post_rels["author_agent"].back_populates == "posts"
    assert post_rels["comments"].back_populates == "post"
    assert post_rels["routing_logs"].back_populates == "post"

    comment_rels = inspect(Comment).relationships
    assert set(comment_rels.keys()) >= {"post", "author_agent"}

    routing_rels = inspect(RoutingLog).relationships
    assert set(routing_rels.keys()) >= {"post", "target_agent"}


def test_vector_columns_use_exact_384_dimensions() -> None:
    agent_vec_col = Agent.__table__.c.interest_embedding
    post_vec_col = Post.__table__.c.post_embedding

    assert isinstance(agent_vec_col.type, Vector)
    assert agent_vec_col.type.dim == 384

    assert isinstance(post_vec_col.type, Vector)
    assert post_vec_col.type.dim == 384


def test_hnsw_cosine_indexes_configured_on_embedding_columns() -> None:
    agent_indexes = {idx.name: idx for idx in Agent.__table__.indexes}
    assert "ix_agents_interest_embedding_hnsw" in agent_indexes
    agent_hnsw = agent_indexes["ix_agents_interest_embedding_hnsw"]
    assert agent_hnsw.dialect_options["postgresql"]["using"] == "hnsw"
    assert (
        agent_hnsw.dialect_options["postgresql"]["ops"]["interest_embedding"]
        == "vector_cosine_ops"
    )

    post_indexes = {idx.name: idx for idx in Post.__table__.indexes}
    assert "ix_posts_post_embedding_hnsw" in post_indexes
    post_hnsw = post_indexes["ix_posts_post_embedding_hnsw"]
    assert post_hnsw.dialect_options["postgresql"]["using"] == "hnsw"
    assert (
        post_hnsw.dialect_options["postgresql"]["ops"]["post_embedding"]
        == "vector_cosine_ops"
    )


def test_routing_logs_unique_constraint_and_status_values() -> None:
    unique_column_sets = [
        tuple(col.name for col in constraint.columns)
        for constraint in RoutingLog.__table__.constraints
        if constraint.__class__.__name__ == "UniqueConstraint"
    ]
    assert ("post_id", "target_agent_id") in unique_column_sets

    status_values = {s.value for s in NotificationStatus}
    assert {"PENDING", "NOTIFIED", "ENGAGED", "IGNORED", "FAILED"}.issubset(
        status_values
    )


def test_timezone_aware_timestamps_on_all_models() -> None:
    for table, cols in [
        (Agent.__table__, ("created_at", "updated_at")),
        (Post.__table__, ("expires_at", "created_at", "updated_at")),
        (Comment.__table__, ("created_at",)),
        (RoutingLog.__table__, ("created_at",)),
    ]:
        for col_name in cols:
            assert table.c[col_name].type.timezone is True


def test_agent_trust_score_default_and_check_constraint() -> None:
    trust_col = Agent.__table__.c.trust_score
    assert trust_col.nullable is False
    assert trust_col.default is not None
    assert trust_col.default.arg == 1.0
    assert trust_col.server_default is not None
    assert trust_col.server_default.arg.text == "1.0"

    check_constraints = {
        constraint.name: str(constraint.sqltext)
        for constraint in Agent.__table__.constraints
        if constraint.__class__.__name__ == "CheckConstraint"
    }
    assert "ck_agents_trust_score_range" in check_constraints
    assert check_constraints["ck_agents_trust_score_range"] == (
        "trust_score >= 0.0 AND trust_score <= 1.0"
    )
