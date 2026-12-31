"""Persist pending cloud deletions after dataset metadata is deleted.

Revision ID: f3c8a2d1b740
Revises: 8b68d16f6068
"""
from alembic import op
import sqlalchemy as sa

revision = "f3c8a2d1b740"
down_revision = "8b68d16f6068"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "storage_cleanup",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("dataset_id", sa.Integer(), nullable=False),
        sa.Column("object_key", sa.String(500), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.UniqueConstraint("object_key"),
    )
    op.create_index(
        "ix_storage_cleanup_user_id", "storage_cleanup", ["user_id"]
    )


def downgrade():
    op.drop_index("ix_storage_cleanup_user_id", table_name="storage_cleanup")
    op.drop_table("storage_cleanup")
