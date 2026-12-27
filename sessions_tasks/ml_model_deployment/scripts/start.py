"""Первый и повторный запуск локального стенда из общего окружения Poetry."""

import csv
import json
import os
import secrets
import subprocess
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import httpx

from ..api.scoring import ARTIFACTS, Scorer
from ..deployment.docker.packages import PACKAGES, requirements

BASE = Path(__file__).resolve().parents[1]
COMPOSE = [
    "docker",
    "compose",
    "--env-file",
    str(BASE / ".env"),
    "-f",
    str(BASE / "compose.yaml"),
]


def initialize(path: Path) -> None:
    """
    Создает два независимых пароля только при первом запуске.

    Аргументы:
        - path: путь к локальному файлу .env

    Возвращает:
        - None
    """

    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return

    # Повторный запуск должен использовать прежние пароли тома PostgreSQL
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        for key in ("POSTGRES_PASSWORD", "SCORING_PASSWORD"):
            file.write(f"{key}={secrets.token_hex(32)}\n")
        file.write("STORE_FEATURES=false\n")


def smoke(url: str = "http://127.0.0.1:8000") -> None:
    """
    Проверяет работающие контейнеры с синтетическими анкетами.

    Аргументы:
        - url: локальный адрес FastAPI

    Возвращает:
        - None при совпадении результатов и сохранении истории
    """

    with (BASE / "frontend/example.csv").open(encoding="utf-8") as file:
        data = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(file)]

    # Повторная проверка одной версии модели не создает новые записи

    with httpx.Client(base_url=url, timeout=10, trust_env=False) as client:
        for path in (
            "/health",
            "/ready",
            "/metrics",
            "/openapi.json",
            "http://127.0.0.1:8501/_stcore/health",
        ):
            client.get(path).raise_for_status()

        info = client.get("/api/v1/model/info").raise_for_status().json()
        local = json.loads(
            (ARTIFACTS / "validation_onnx.json").read_text(encoding="utf-8")
        )
        if info["onnx_sha256"] != local["onnx_sha256"]:
            raise RuntimeError("В контейнере другая версия модели")

        key = uuid5(
            NAMESPACE_URL, "scoring-demo-" + info["onnx_sha256"] + json.dumps(data)
        )
        headers = {"Idempotency-Key": str(key)}
        path = "/api/v1/predict/batch"
        first = client.post(path, json=data, headers=headers).raise_for_status().json()
        second = client.post(path, json=data, headers=headers).raise_for_status().json()
        if first != second or len(first) != len(data):
            raise RuntimeError("Нарушена идемпотентность обработки пакета")

        client.get("/api/v1/history").raise_for_status()
        print(f"API | PostgreSQL | Streamlit | OK | Заявок {len(first)}")
        print("Интерфейс | http://127.0.0.1:8501")
        print("Swagger | http://127.0.0.1:8000/docs")


def run(monitoring: bool = False) -> None:
    """
    Проверяет артефакты и запускает миграции и рабочие сервисы.

    Аргументы:
        - monitoring: подключить дополнительные сервисы наблюдения

    Возвращает:
        - None после проверки локальных адресов
    """

    for component in PACKAGES:
        requirements(BASE.parents[1] / "poetry.lock", component)

    # В чистом репозитории воссоздаем отсутствующий граф
    if not (ARTIFACTS / "v3.onnx").exists():
        from ..models.dataset import DATA_PATH
        from ..models.onnx_conversion import run as export
        from ..models.train_model import train_model

        if not (ARTIFACTS / "v3.pt").exists():
            train_model(DATA_PATH, ARTIFACTS)
        export(ARTIFACTS)
    Scorer()

    initialize(BASE / ".env")
    environment = dict(os.environ)
    for name in ("POSTGRES_PASSWORD", "SCORING_PASSWORD", "STORE_FEATURES"):
        environment.pop(name, None)

    # Используем тот же проект и том PostgreSQL в обоих режимах
    compose = COMPOSE.copy()
    if monitoring:
        compose.extend(["-f", str(BASE / "compose.monitoring.yaml")])

    # Общий образ миграций и API собираем до запуска сервисов
    for args in (
        ["config", "--quiet"],
        ["build", "api", "frontend"],
        ["up", "-d", "--wait", "--wait-timeout", "180"],
        ["ps", "-a"],
    ):
        subprocess.run([*compose, *args], check=True, cwd=BASE, env=environment)
    smoke()


if __name__ == "__main__":
    run()
