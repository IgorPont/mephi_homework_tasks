"""Проверка собранных образов с PostgreSQL и миграциями в изолированном Compose."""

import csv
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import httpx

BASE = Path(__file__).resolve().parents[1]


def smoke(report: Path) -> None:
    """
    Сверяет прогнозы и журнал временного стенда с версией из сборки.

    Аргументы:
        - report: отчет ONNX из архива CI

    Возвращает:
        - None при корректной обработке повторного запроса
    """

    project = f"scoring-ci-{secrets.token_hex(6)}"
    environment = dict(
        os.environ,
        POSTGRES_PASSWORD=secrets.token_hex(24),
        SCORING_PASSWORD=secrets.token_hex(24),
        STORE_FEATURES="false",
    )

    def compose(*args: str) -> str:
        """
        Выполняет команду только для временного проекта.

        Аргументы:
            - args: параметры Docker Compose

        Возвращает:
            - Стандартный вывод команды
        """

        return subprocess.check_output(
            [
                "docker",
                "compose",
                "-p",
                project,
                "--env-file",
                "/dev/null",
                "-f",
                "compose.yaml",
                "-f",
                "ci/compose.yaml",
                *args,
            ],
            cwd=BASE,
            env=environment,
            text=True,
        ).strip()

    expected = json.loads(report.read_text())["onnx_sha256"]
    try:
        # Используем образы из сборки, не пересобираем их на этапе тестов
        compose("up", "-d", "--no-build", "--wait", "--wait-timeout", "180")
        api = compose("port", "api", "8000")
        ui = compose("port", "frontend", "8501")
        with httpx.Client(
            base_url=f"http://{api}", trust_env=False, timeout=10
        ) as client:
            client.get("/ready").raise_for_status()
            client.get(f"http://{ui}/_stcore/health").raise_for_status()
            with (BASE / "frontend/example.csv").open(encoding="utf-8") as file:
                rows = [
                    {k: int(v) for k, v in row.items()} for row in csv.DictReader(file)
                ]

            # Проверяем идемпотентность и запись в PostgreSQL
            headers = {"Idempotency-Key": str(uuid4())}
            results = [
                client.post("/api/v1/predict/batch", json=rows, headers=headers)
                .raise_for_status()
                .json()
                for _ in range(2)
            ]
            history = client.get("/api/v1/history").raise_for_status().json()
            if (
                results[0] != results[1]
                or len(results[0]) != len(rows)
                or len(history) != len(rows)
                or any(row["onnx_sha256"] != expected for row in results[0])
            ):
                raise ValueError("Нарушен контракт пакетного скоринга")
            if (
                "scoring_inference_seconds_count"
                not in client.get("/metrics").raise_for_status().text
            ):
                raise ValueError("Отсутствуют метрики инференса")
            print(f"Compose | Проверено заявок {len(rows)} | SHA-256 {expected}")
    finally:
        # Удаляем исключительно одноразовый стенд со случайным именем
        compose("down", "--volumes")


if __name__ == "__main__":
    smoke(Path(sys.argv[1]))
