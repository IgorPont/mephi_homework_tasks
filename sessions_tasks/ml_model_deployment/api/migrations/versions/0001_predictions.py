"""Начальная схема журнала прогнозов и отложенных меток."""

import sqlalchemy as sa
from alembic import op

revision = "0001_predictions"
down_revision = None


def upgrade() -> None:
    """
    Создает таблицу и индекс для выдачи последних прогнозов.

    Возвращает:
        - None
    """

    op.create_table(
        "predictions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("request_id", sa.String(36), nullable=False),
        sa.Column("position", sa.Integer, nullable=False),
        sa.Column("digest", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("model", sa.String(32), nullable=False),
        sa.Column("onnx_sha256", sa.String(64), nullable=False),
        sa.Column("probability", sa.Float, nullable=False),
        sa.Column("threshold", sa.Float, nullable=False),
        sa.Column("predicted_default", sa.Boolean, nullable=False),
        sa.Column("batch_ms", sa.Float, nullable=False),
        sa.Column("actual_default", sa.Boolean),
        sa.Column("features", sa.JSON),
        sa.UniqueConstraint("request_id", "position", name="uq_prediction_position"),
        sa.CheckConstraint("probability BETWEEN 0 AND 1", name="ck_probability"),
    )
    # Изменять разрешено только отложенный результат
    op.execute(
        "GRANT SELECT, INSERT, UPDATE (actual_default) ON predictions TO scoring_api"
    )
    op.create_index("ix_predictions_created_at", "predictions", ["created_at"])


def downgrade() -> None:
    """
    Откатывает начальную схему с удалением истории.

    Возвращает:
        - None
    """

    op.drop_table("predictions")
