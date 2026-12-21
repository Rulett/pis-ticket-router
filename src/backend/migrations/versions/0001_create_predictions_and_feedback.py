"""Create predictions and feedback tables.

Revision ID: 0001
Revises:
Create Date: 2026-12-21 17:32:11.896670
"""
import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table("predictions",
    sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
    sa.Column("request_id", sa.String(length=64), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("subject", sa.String(length=300), nullable=False),
    sa.Column("body", sa.Text(), nullable=False),
    sa.Column("category", sa.String(length=64), nullable=False),
    sa.Column("confidence", sa.Float(), nullable=False),
    sa.Column("queue_id", sa.String(length=64), nullable=False),
    sa.Column("manual_review", sa.Boolean(), nullable=False),
    sa.Column("model", sa.String(length=128), nullable=False),
    sa.Column("latency_ms", sa.Float(), nullable=False),
    sa.PrimaryKeyConstraint("id"),
    sa.UniqueConstraint("request_id")
    )
    op.create_index(op.f("ix_predictions_category"), "predictions", ["category"], unique=False)
    op.create_index(op.f("ix_predictions_created_at"), "predictions", ["created_at"], unique=False)
    op.create_table("feedback",
    sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
    sa.Column("request_id", sa.String(length=64), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    sa.Column("correct_category", sa.String(length=64), nullable=False),
    sa.Column("comment", sa.Text(), nullable=False),
    sa.ForeignKeyConstraint(["request_id"], ["predictions.request_id"], ondelete="CASCADE"),
    sa.PrimaryKeyConstraint("id")
    )
    op.create_index(op.f("ix_feedback_request_id"), "feedback", ["request_id"], unique=False)


def downgrade() -> None:
    op.drop_index(op.f("ix_feedback_request_id"), table_name="feedback")
    op.drop_table("feedback")
    op.drop_index(op.f("ix_predictions_created_at"), table_name="predictions")
    op.drop_index(op.f("ix_predictions_category"), table_name="predictions")
    op.drop_table("predictions")
