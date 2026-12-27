"""Внутренний сервис задач Airflow и экспортер итогов переобучения."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from time import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CollectorRegistry, Gauge, generate_latest
from pydantic import BaseModel, Field

from .pipeline import Pipeline, write_json

ROOT = Path("/registry")
LOCK = Lock()


class Job(BaseModel):
    """
    Ограничивает параметры задачи без передачи произвольных путей или команд.

    Аргументы:
        - mode, weekly: контур и признак расписания
        - key: отпечаток снимка после планирования

    Возвращает:
        - Проверенное описание шага
    """

    mode: Literal["live", "demo"]
    weekly: bool = False
    key: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")


@asynccontextmanager
async def startup(app: FastAPI):
    """
    Открывает единственный экземпляр обработчика.

    Аргументы:
        - app: локальный сервис

    Возвращает:
        - Контекст приложения
    """

    app.state.pipeline = Pipeline(ROOT)
    yield


app = FastAPI(lifespan=startup, docs_url=None, redoc_url=None, openapi_url=None)


@app.post("/jobs/{step}")
def execute(step: Literal["plan", "train", "validate", "register"], job: Job) -> dict:
    """
    Повторяет только незавершенные операции, в том числе после таймаута.

    Аргументы:
        - step: шаг DAG
        - job: параметры снимка

    Возвращает:
        - Сводка без признаков и меток отдельных заявок
    """

    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "Другой расчет еще выполняется")
    try:
        pipeline = app.state.pipeline
        folder = pipeline.root / job.mode
        folder.mkdir(exist_ok=True, parents=True)
        try:
            if step == "plan":
                result = pipeline.plan(job.mode, job.weekly)
            else:
                if job.key is None:
                    raise HTTPException(422, "Не указан снимок")
                path = folder / job.key
                if not (path / "plan.json").is_file():
                    raise HTTPException(404, "Снимок не найден")
                filename, operation = {
                    "train": ("training.json", pipeline.train),
                    "validate": ("validation.json", pipeline.validate),
                    "register": ("result.json", pipeline.register),
                }[step]
                marker = path / filename
                if marker.exists():
                    result = json.loads(marker.read_text())
                else:
                    result = operation(path)
        except Exception:
            write_json(folder / "health.json", {"ok": 0, "time": time(), "step": step})
            raise
        write_json(folder / "health.json", {"ok": 1, "time": time(), "step": step})
        return result
    finally:
        LOCK.release()


@app.get("/summary/{mode}")
def summary(mode: Literal["demo", "live"]) -> dict:
    """
    Читает последние опубликованные итоги.

    Аргументы:
        - mode: изолированный контур

    Возвращает:
        - Решение планировщика, инцидент и итог без списка отпечатков
    """

    folder = app.state.pipeline.root / mode
    result = {}
    for name in ("decision", "last", "incident", "health"):
        path = folder / f"{name}.json"
        if path.is_file():
            value = json.loads(path.read_text())
            result[name] = value["result"] if name == "last" else value
    return result


@app.get("/metrics")
def metrics() -> Response:
    """
    Отдает сводные показатели с ограниченным набором меток.

    Аргументы:
        - Нет

    Возвращает:
        - Метрики планирования, качества и учебной проверки
    """

    store = CollectorRegistry()
    gauge = Gauge("scoring_training", "Итоги DAG", ["mode", "measure"], registry=store)
    for mode in ("demo", "live"):
        report = summary(mode)
        if "health" in report:
            gauge.labels(mode, "ok").set(report["health"]["ok"])
            gauge.labels(mode, "updated").set(report["health"]["time"])
        if "decision" in report:
            gauge.labels(mode, "new_rows").set(report["decision"]["new_rows"])
            gauge.labels(mode, "duplicate").set(
                int(report["decision"]["status"] == "duplicate")
            )
        if "last" in report:
            last = report["last"]
            gauge.labels(mode, "accepted").set(int(last["accepted"]))
            for model in ("primary", "candidate"):
                for key in ("roc_auc", "f1", "recall"):
                    gauge.labels(mode, f"{model}_{key}").set(last[model][key])
        if "incident" in report:
            incident = report["incident"]
            gauge.labels(mode, "replay_active").set(
                int(time() - incident["time"] < 180)
            )
            for key, value in incident["window"].items():
                gauge.labels(mode, key).set(value)
    return Response(generate_latest(store), media_type="text/plain; version=0.0.4")
