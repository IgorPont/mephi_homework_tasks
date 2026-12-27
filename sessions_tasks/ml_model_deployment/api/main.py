"""REST API учебного кредитного скоринга с инференсом ONNX FP32."""

import hashlib
import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from time import perf_counter
from typing import Annotated
from uuid import UUID, uuid4

import sqlalchemy as sa
from fastapi import Body, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    ProcessCollector,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict

from . import storage
from .scoring import ARTIFACTS, EXAMPLE, MAX_BATCH, Application, Scorer

logger = logging.getLogger("uvicorn.error.scoring")
registry = CollectorRegistry()
ProcessCollector(registry=registry)
requests = Counter(
    "scoring_requests",
    "Количество HTTP-запросов",
    ["route", "status"],
    registry=registry,
)
latency = Histogram(
    "scoring_request_seconds", "Длительность HTTP-запроса", ["route"], registry=registry
)
inference = Histogram(
    "scoring_inference_seconds",
    "Время обработки пакета",
    ["model"],
    buckets=(0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 1),
    registry=registry,
)
Key = Annotated[UUID | None, Header(alias="Idempotency-Key")]


class Result(BaseModel):
    """
    Представление прогноза без исходной анкеты.

    Аргументы:
        - id, request_id, position, created_at: идентификаторы и время
        - model, onnx_sha256: версия модели
        - probability, threshold, predicted_default: результат классификации
        - batch_ms, actual_default: время пакета и отложенная метка

    Возвращает:
        - Сериализуемый результат скоринга
    """

    id: UUID
    request_id: UUID
    position: int
    created_at: datetime
    model: str
    onnx_sha256: str
    probability: float
    threshold: float
    predicted_default: bool
    batch_ms: float
    actual_default: bool | None


class Outcome(BaseModel):
    """
    Контракт фактического результата.

    Аргументы:
        - actual_default: подтвержденный факт дефолта

    Возвращает:
        - Проверенная метка
    """

    model_config = ConfigDict(strict=True, extra="forbid")
    actual_default: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Инициализирует одну сессию ONNX и пул соединений на процесс.

    Аргументы:
        - app: экземпляр сервиса

    Возвращает:
        - Контекст работы приложения
    """

    app.state.scorer = Scorer(Path(app.state.artifacts))
    app.state.engine = storage.connect(app.state.database_url)
    handler = None
    try:
        # В отдельный файл попадают только события скоринга, без логов Uvicorn
        if os.getenv("SCORING_EVENT_LOG"):
            handler = RotatingFileHandler(
                os.environ["SCORING_EVENT_LOG"],
                maxBytes=5 * 1024**2,
                backupCount=2,
                encoding="utf-8",
            )
            logger.addHandler(handler)

        yield
    finally:
        if handler is not None:
            logger.removeHandler(handler)
            handler.close()
        app.state.engine.dispose()


app = FastAPI(title="Кредитный скоринг", version="1.0", lifespan=lifespan)
app.state.artifacts = ARTIFACTS
app.state.database_url = None


@app.middleware("http")
async def observe(request: Request, call_next):
    """
    Регистрирует метрики и события без анкет и параметров URL.

    Аргументы:
        - request: входящий HTTP-запрос
        - call_next: следующий обработчик

    Возвращает:
        - HTTP-ответ с идентификатором трассировки
    """

    started = perf_counter()
    trace = str(uuid4())
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["X-Request-ID"] = trace
        return response
    finally:
        # Используем шаблон маршрута для ограничения числа серий Prometheus
        route = getattr(request.scope.get("route"), "path", "unknown")
        elapsed = perf_counter() - started
        requests.labels(route, str(status)).inc()
        latency.labels(route).observe(elapsed)
        if route.startswith("/api/") or status >= 400:
            logger.info(
                json.dumps(
                    {
                        "trace": trace,
                        "route": route,
                        "status": status,
                        "ms": round(elapsed * 1000, 3),
                    }
                )
            )


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    """
    Исключает входные значения из ответа при ошибке валидации.

    Аргументы:
        - request: запрос клиента
        - exc: ошибки контракта

    Возвращает:
        - Список полей и кодов ошибок
    """

    return JSONResponse(
        status_code=422,
        content={
            "detail": [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()[:20]]
        },
    )


@app.exception_handler(storage.Conflict)
async def conflict(request: Request, exc: storage.Conflict):
    """
    Сообщает о попытке изменения существующей записи.

    Аргументы:
        - request, exc: запрос и конфликт данных

    Возвращает:
        - Ответ HTTP 409
    """

    return JSONResponse(
        status_code=409, content={"detail": "Конфликт сохраненных данных"}
    )


@app.exception_handler(sa.exc.SQLAlchemyError)
async def unavailable(request: Request, exc: sa.exc.SQLAlchemyError):
    """
    Не раскрывает параметры SQL и подключения.

    Аргументы:
        - request, exc: запрос и ошибка хранилища

    Возвращает:
        - Ответ HTTP 503
    """

    logger.error(json.dumps({"database_error": type(exc).__name__}))
    return JSONResponse(status_code=503, content={"detail": "Хранилище недоступно"})


@app.get("/health")
def health() -> dict:
    """
    Проверяет доступность процесса.

    Возвращает:
        - Статус процесса
    """

    return {"status": "ok"}


@app.get("/ready")
def ready() -> dict:
    """
    Проверяет доступность модели и схемы журнала.

    Возвращает:
        - Статус готовности к обработке заявок
    """

    with app.state.engine.connect() as conn:
        conn.execute(sa.select(storage.predictions).limit(0))
    return {"status": "ready", "model": app.state.scorer.info["model"]}


@app.get("/metrics")
def metrics() -> Response:
    """
    Отдает счетчики и гистограммы текущего процесса.

    Возвращает:
        - Текст метрик Prometheus
    """

    return Response(
        content=generate_latest(registry), headers={"Content-Type": CONTENT_TYPE_LATEST}
    )


@app.get("/api/v1/model/info")
def model_info() -> dict:
    """
    Описывает активный граф и его входной контракт.

    Возвращает:
        - Метаданные проверенной модели
    """

    return app.state.scorer.info


def score(rows: list[Application], key: UUID | None) -> list[dict]:
    """
    Выполняет скоринг с защитой от повторной записи.

    Аргументы:
        - rows: анкеты в порядке поступления
        - key: необязательный ключ повторного запроса

    Возвращает:
        - Результаты всех строк пакета
    """

    items = [row.model_dump() for row in rows]
    request_id = str(key or uuid4())
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    engine = app.state.engine

    # Повторный запрос использует первоначальный прогноз даже при смене модели
    if key:
        previous = storage.lookup(engine, request_id, digest)
        if previous:
            return previous

    scorer = app.state.scorer
    started = perf_counter()
    values = scorer.predict(rows)
    elapsed = perf_counter() - started
    inference.labels(scorer.info["model"]).observe(elapsed)

    return storage.save(
        engine, request_id, digest, items, values, scorer.info, elapsed * 1000
    )


@app.post("/api/v1/predict", response_model=Result)
def predict(row: Annotated[Application, Body(examples=[EXAMPLE])], key: Key = None):
    """
    Рассчитывает вероятность дефолта.

    Аргументы:
        - row: заявка UCI
        - key: ключ идемпотентности

    Возвращает:
        - Прогноз для одной заявки
    """

    return score([row], key)[0]


@app.post("/api/v1/predict/batch", response_model=list[Result])
def batch(
    rows: Annotated[list[Application], Body(min_length=1, max_length=MAX_BATCH)],
    key: Key = None,
):
    """
    Обрабатывает до 256 заявок за один вызов модели.

    Аргументы:
        - rows: список заявок
        - key: общий ключ пакета

    Возвращает:
        - Список прогнозов в исходном порядке
    """

    return score(rows, key)


@app.get("/api/v1/history", response_model=list[Result])
def history(limit: Annotated[int, Query(ge=1, le=256)] = 50):
    """
    Показывает последние записи журнала.

    Аргументы:
        - limit: максимальное число результатов

    Возвращает:
        - Прогнозы от новых к старым
    """

    p = storage.predictions.c
    query = (
        sa.select(*storage.PUBLIC)
        .order_by(p.created_at.desc(), p.request_id, p.position)
        .limit(limit)
    )
    with app.state.engine.connect() as conn:
        return conn.execute(query).mappings().all()


@app.put("/api/v1/history/{identifier}/outcome", response_model=Result)
def outcome(identifier: UUID, body: Outcome):
    """
    Регистрирует фактический результат через месяц.

    Аргументы:
        - identifier: идентификатор прогноза
        - body: подтвержденная метка

    Возвращает:
        - Прогноз с фактическим результатом
    """

    try:
        return storage.label(app.state.engine, str(identifier), body.actual_default)
    except LookupError as exc:
        raise HTTPException(404, "Прогноз не найден") from exc
