"""app users: one row per account the API has seen (self-serve sign-up limits)

Backfills every user that already has data, with the time of their first row, so existing
accounts (owner, demo) don't start in the new-account tier.

Revision ID: 7d2e5c1a9b40
Revises: 0a9bb895cb52
Create Date: 2026-11-26 10:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "7d2e5c1a9b40"
down_revision: str | Sequence[str] | None = "0a9bb895cb52"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "app_users",
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("user_id", name=op.f("pk_app_users")),
    )
    op.create_index(op.f("ix_app_users_created_at"), "app_users", ["created_at"], unique=False)
    op.execute(
        """
        INSERT INTO app_users (user_id, created_at)
        SELECT user_id, min(created_at) FROM (
            SELECT user_id, created_at FROM documents
            UNION ALL SELECT user_id, created_at FROM jobs
            UNION ALL SELECT user_id, created_at FROM llm_calls WHERE user_id IS NOT NULL
        ) seen
        GROUP BY user_id
        """
    )
    # Same as 0001: block Supabase's Data API; the backend owns the table and bypasses RLS.
    op.execute("ALTER TABLE app_users ENABLE ROW LEVEL SECURITY")


def downgrade() -> None:
    op.drop_index(op.f("ix_app_users_created_at"), table_name="app_users")
    op.drop_table("app_users")
