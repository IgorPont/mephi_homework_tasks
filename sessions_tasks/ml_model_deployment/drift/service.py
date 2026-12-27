"""Локальный эксперимент и периодическая проверка качества прогнозов."""

import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event
from time import time
from uuid import UUID

import numpy as np
import pandas as pd
import sqlalchemy as sa
from fastapi import FastAPI, Response
from fastapi.responses import FileResponse
from prometheus_client import CollectorRegistry, Gauge, generate_latest

from ..api.scoring import Application
from ..api.storage import connect, predictions
from ..models.dataset import ARTIFACTS_DIR, TARGET_COLUMN, load_dataset
from .analysis import (
    FEATURES,
    MIN_ROWS,
    assign,
    compare,
    drift_report,
    predict,
    quality,
    registry,
)

REPORTS = Path("/tmp")
logger = logging.getLogger("uvicorn.error")


def experiment(frame: pd.DataFrame, versions: dict) -> dict:
    """
    Выполняет A/B-тест на независимых участниках UCI.

    Аргументы:
        - frame: отложенные анкеты с исходами и уникальным индексом
        - versions: сессии проверенных моделей

    Возвращает:
        - Метрики по назначенной группе и попарное сравнение с тенью
    """

    arms = frame.index.map(lambda key: assign(str(key)))
    scores = {}
    result = {}
    for arm, model in versions.items():
        scores[arm] = predict(model, frame)
        selected = frame.assign(score=scores[arm]).loc[arms == arm]
        result[arm] = quality(selected, model["threshold"])

    result["shadow"] = shadow(scores["A"], scores["B"], versions["A"]["threshold"])
    return result


def shadow(primary: np.ndarray, candidate: np.ndarray, threshold: float) -> dict:
    """
    Сопоставляет решения на одних и тех же заявках.

    Аргументы:
        - primary, candidate: парные прогнозы основной и теневой версий
        - threshold: общий порог

    Возвращает:
        - Число сравнений, среднее отклонение и доля смены решения
    """

    return {
        "pairs": len(primary),
        "mae": float(np.mean(abs(primary - candidate))),
        "disagreement": float(
            np.mean((primary >= threshold) != (candidate >= threshold))
        ),
    }


def history(engine: sa.Engine, checksum: str) -> pd.DataFrame:
    """
    Загружает последние прогнозы конкретного графа.

    Аргументы:
        - engine: пул соединений
        - checksum: SHA-256 основной версии

    Возвращает:
        - Не более 2000 прогнозов без идентификаторов клиентов
    """

    c = predictions.c
    query = (
        sa.select(
            c.probability.label("score"),
            c.actual_default.label(TARGET_COLUMN),
            c.features,
        )
        .where(c.onnx_sha256 == checksum)
        .order_by(c.created_at.desc(), c.request_id, c.position)
        .limit(2000)
    )
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def live(
    engine: sa.Engine,
    versions: dict,
    train: pd.DataFrame,
    reference: pd.DataFrame,
    path: Path,
) -> dict:
    """
    Повторяет расчет кандидатом вне процесса API.

    Аргументы:
        - engine, versions: подключение и версии моделей
        - train, reference: эталоны для признаков и качества
        - path: путь к отчету Evidently

    Возвращает:
        - Метрики доступной части текущего окна
    """

    model = versions["A"]
    rows = history(engine, model["sha256"])
    result = compare(reference, rows, model["threshold"])
    available = rows.dropna(subset=["features"])
    result.update(rows=len(rows), features=len(available))
    if available.empty:
        return result

    # Повторный расчет ограничен окном и ничего не записывает в PostgreSQL
    current = pd.DataFrame(available.features.tolist())[FEATURES]
    result.update(
        shadow(
            available.score.to_numpy(),
            predict(versions["B"], current),
            model["threshold"],
        )
    )
    if len(current) >= MIN_ROWS:
        result["data"] = drift_report(train, current, path)
    return result


def demo(
    train: pd.DataFrame,
    reference: pd.DataFrame,
    sample: pd.DataFrame,
    versions: dict,
    directory: Path,
) -> dict:
    """
    Воспроизводит изменение признаков и инверсию исходов раздельно.

    Аргументы:
        - train, reference, sample: обучение и две непересекающиеся части теста
        - versions: реестр моделей
        - directory: каталог отчетов

    Возвращает:
        - Метрики учебных сценариев без обращения к рабочей истории
    """

    threshold = versions["A"]["threshold"]
    stable = compare(reference, sample, threshold)
    stable["data"] = drift_report(train, sample, directory / "stable.html")

    # Для проверки качества сохраняем исходные прогнозы и меняем только факт
    inverted = sample.copy()
    inverted[TARGET_COLUMN] = 1 - inverted[TARGET_COLUMN]
    changed = compare(reference, inverted, threshold)

    # Сдвиг признаков оценивается независимо от синтетических исходов
    shifted = sample.copy()
    shifted.loc[:, FEATURES[5:11]] = 5 + sample[FEATURES[5:11]].clip(0, 2)
    shifted["AGE"] += 20
    shifted["LIMIT_BAL"] *= 3
    share = drift_report(train, shifted, directory / "shift.html")
    return {
        "reference": quality(reference, threshold),
        "stable": stable,
        "inverted": changed,
        "shift": {"data": share},
        **experiment(sample, versions),
    }


def log_failure(stage: str, error: Exception) -> None:
    """
    Показывает место ошибки без содержимого заявки или параметров SQL.

    Аргументы:
        - stage: вид расчета
        - error: перехваченное исключение

    Возвращает:
        - None
    """

    stack = traceback.extract_tb(error.__traceback__)
    logger.error(
        "%s | %s | %s",
        stage,
        type(error).__name__,
        " -> ".join(f"{Path(item.filename).name}:{item.lineno}" for item in stack),
    )


def collect(app: FastAPI, stop: Event) -> None:
    """
    Публикует только результаты завершенного цикла.

    Аргументы:
        - app: локальный сервис мониторинга
        - stop: сигнал завершения

    Возвращает:
        - None
    """

    state = app.state
    dataset = state.dataset
    versions = state.versions
    engine = connect()
    try:
        test = dataset.test.assign(score=predict(versions["A"], dataset.test))
        reference, sample = test.iloc[:3000], test.iloc[3000:]
        examples = {}
        while not stop.is_set():
            snapshot = {}
            try:
                current = live(
                    engine, versions, dataset.train, reference, REPORTS / "live.html"
                )
                snapshot["live"] = current
            except Exception as error:
                log_failure("live", error)

            # Ошибка демонстрации не должна скрывать метрики рабочего окна
            if not examples:
                try:
                    examples = demo(dataset.train, reference, sample, versions, REPORTS)
                except Exception as error:
                    log_failure("demo", error)

            system = {
                "ok": int("live" in snapshot and bool(examples)),
                "updated": time(),
            }
            state.snapshot = {**examples, **snapshot, "system": system}
            stop.wait(60)
    finally:
        engine.dispose()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Подготавливает проверенные графы и один фоновый поток.

    Аргументы:
        - app: приложение эксперимента

    Возвращает:
        - Контекст работы до остановки сервиса
    """

    app.state.dataset = load_dataset()
    app.state.versions = registry(ARTIFACTS_DIR, app.state.dataset.sha256)
    app.state.snapshot = {"system": {"ok": 0}}
    stop = Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(collect, app, stop)
        try:
            yield
        finally:
            stop.set()
            future.result()


app = FastAPI(lifespan=lifespan)


@app.get("/report")
def report():
    """
    Возвращает результаты последнего цикла.

    Аргументы:
        - Нет

    Возвращает:
        - Сводка и идентификаторы графов без признаков заявок
    """

    versions = {
        arm: {k: v for k, v in model.items() if k != "session"}
        for arm, model in app.state.versions.items()
    }
    return {"versions": versions, **app.state.snapshot}


@app.get("/html/{scenario}")
def html(scenario: str):
    """
    Предоставляет готовый отчет по разрешенному сценарию.

    Аргументы:
        - scenario: имя окна или демонстрации

    Возвращает:
        - HTML либо код 404 при отсутствии расчета
    """

    if "data" not in app.state.snapshot.get(scenario, {}):
        return Response(status_code=404)
    return FileResponse(REPORTS / f"{scenario}.html")


@app.post("/experiment/{participant}")
def route(participant: UUID, row: Application):
    """
    Выполняет эксперимент без записи в журнал основной модели.

    Аргументы:
        - participant: стабильный учебный UUID
        - row: проверенная анкета

    Возвращает:
        - Группа, версия и вероятность назначенного варианта
    """

    arm = assign(str(participant))
    model = app.state.versions[arm]
    score = predict(model, pd.DataFrame([row.model_dump()]))[0]
    return {
        "arm": arm,
        "version": model["version"],
        "probability": float(score),
        "predicted_default": bool(score >= model["threshold"]),
    }


@app.get("/metrics")
def metrics():
    """
    Экспортирует только доступные показатели без устаревших рядов.

    Аргументы:
        - Нет

    Возвращает:
        - Текст метрик Prometheus
    """

    store = CollectorRegistry()
    gauge = Gauge(
        "scoring_monitor", "Контроль качества", ["scenario", "measure"], registry=store
    )
    for scenario, values in app.state.snapshot.items():
        for key, value in values.items():
            gauge.labels(scenario, key).set(value)
    return Response(generate_latest(store), media_type="text/plain; version=0.0.4")
