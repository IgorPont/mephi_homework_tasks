"""Журнал пакетных и одиночных прогнозов с защитой от повторной записи."""

import os
from datetime import UTC, datetime
from uuid import uuid4

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

metadata = sa.MetaData()
predictions = sa.Table(
    "predictions",
    metadata,
    sa.Column("id", sa.String(36), primary_key=True),
    sa.Column("request_id", sa.String(36), nullable=False),
    sa.Column("position", sa.Integer, nullable=False),
    sa.Column("digest", sa.String(64), nullable=False),
    sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, index=True),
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
PUBLIC = [col for col in predictions.c if col.name not in {"features", "digest"}]


def connect(url: str | None = None) -> sa.Engine:
    """
    Создает пул подключений без вывода пароля в журнал.

    Аргументы:
        - url: явный адрес тестовой БД или None для настроек окружения

    Возвращает:
        - Движок SQLAlchemy
    """

    if url is None:
        url = sa.URL.create(
            "postgresql+psycopg2",
            username=os.environ.get("POSTGRES_USER", "scoring_api"),
            password=os.environ["POSTGRES_PASSWORD"],
            host="postgres",
            database="scoring",
            query={"connect_timeout": "5"},
        )

    # Встроенная БД используется только в тестах
    if str(url) == "sqlite://":
        return sa.create_engine(
            url, poolclass=StaticPool, connect_args={"check_same_thread": False}
        )
    return sa.create_engine(url, pool_pre_ping=True, pool_timeout=5)


class Conflict(Exception):
    """Конфликт ключа повторной заявки или уже зарегистрированной метки."""


def lookup(engine: sa.Engine, request_id: str, digest: str) -> list[dict]:
    """
    Восстанавливает ранее сохраненный ответ.

    Аргументы:
        - engine: подключение к хранилищу
        - request_id: ключ идемпотентности
        - digest: контрольная сумма нормализованного пакета

    Возвращает:
        - Список результатов или пустой список при первом обращении
    """

    query = (
        sa.select(*PUBLIC, predictions.c.digest)
        .where(predictions.c.request_id == request_id)
        .order_by(predictions.c.position)
    )
    with engine.connect() as conn:
        rows = [dict(row) for row in conn.execute(query).mappings()]

    # Один и тот же идентификатор не допускает подмену содержимого
    for row in rows:
        if row.pop("digest") != digest:
            raise Conflict
    return rows


def save(
    engine: sa.Engine,
    request_id: str,
    digest: str,
    items: list[dict],
    scores: list[float],
    info: dict,
    elapsed: float,
) -> list[dict]:
    """
    Сохраняет пакет целиком в одной транзакции.

    Аргументы:
        - engine: движок базы
        - request_id, digest: идентификатор и контрольная сумма
        - items, scores: признаки и соответствующие вероятности
        - info: параметры модели
        - elapsed: длительность инференса пакета в миллисекундах

    Возвращает:
        - Сохраненные прогнозы в порядке входных строк
    """

    # Хранение признаков включается только для учебных данных
    keep = os.getenv("STORE_FEATURES", "false").lower() == "true"
    now = datetime.now(UTC)
    rows = [
        {
            "id": str(uuid4()),
            "request_id": request_id,
            "position": i,
            "digest": digest,
            "created_at": now,
            "model": info["model"],
            "onnx_sha256": info["onnx_sha256"],
            "probability": value,
            "threshold": info["threshold"],
            "predicted_default": value >= info["threshold"],
            "batch_ms": elapsed,
            "features": features if keep else None,
        }
        for i, (features, value) in enumerate(zip(items, scores, strict=True))
    ]

    try:
        with engine.begin() as conn:
            conn.execute(predictions.insert(), rows)
    except IntegrityError:
        # Параллельный запрос мог завершиться между чтением и вставкой
        existing = lookup(engine, request_id, digest)
        if not existing:
            raise
        return existing

    return lookup(engine, request_id, digest)


def label(engine: sa.Engine, identifier: str, value: bool) -> dict:
    """
    Добавляет фактический исход с защитой от перезаписи.

    Аргументы:
        - engine: движок базы
        - identifier: идентификатор отдельного прогноза
        - value: наблюдаемый факт дефолта

    Возвращает:
        - Обновленная запись без признаков
    """

    # Условное обновление предотвращает потерю конкурирующей метки
    key = predictions.c.id == identifier
    with engine.begin() as conn:
        conn.execute(
            predictions.update()
            .where(key, predictions.c.actual_default.is_(None))
            .values(actual_default=value)
        )
        row = conn.execute(sa.select(*PUBLIC).where(key)).mappings().one_or_none()
        if row is None:
            raise LookupError
        if row["actual_default"] != value:
            raise Conflict
        return dict(row)
