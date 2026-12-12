"""align_agent_trust_score_default_to_1_0

Revision ID: c102c2b2aa14
Revises: 96995f10e3ad
Create Date: 2026-12-12 15:33:46.389617

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'c102c2b2aa14'
down_revision: Union[str, Sequence[str], None] = '96995f10e3ad'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema: align agents.trust_score server default to 1.0."""
    op.alter_column(
        'agents',
        'trust_score',
        existing_type=sa.DOUBLE_PRECISION(precision=53),
        existing_server_default=sa.text('0.5'),
        server_default=sa.text('1.0'),
        existing_nullable=False,
    )


def downgrade() -> None:
    """Downgrade schema: restore agents.trust_score server default to 0.5."""
    op.alter_column(
        'agents',
        'trust_score',
        existing_type=sa.DOUBLE_PRECISION(precision=53),
        existing_server_default=sa.text('1.0'),
        server_default=sa.text('0.5'),
        existing_nullable=False,
    )
