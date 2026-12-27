"""Локальная проверка доставки версии модели через MinIO и DVC."""

import argparse
import os
import secrets
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "-p", "mephi-scoring-storage", "-f", "compose.dvc.yaml"]


def release(restore: bool) -> None:
    """
    Проверяет восстановление и собирает образы для Kubernetes.

    Аргументы:
        - restore: пропустить публикацию и использовать существующий бакет

    Возвращает:
        - None после загрузки графа в ONNX Runtime внутри образа
    """

    # Сервер доступен только на время операции в отдельной сети Compose
    environment = dict(os.environ, DVC_PASSWORD=secrets.token_hex(32))
    (BASE / "artifacts/dvc-release").mkdir(parents=True, exist_ok=True)

    def run(*args: str) -> None:
        """
        Запускает команду с единым контекстом проекта.

        Аргументы:
            - args: команда и ее параметры

        Возвращает:
            - None при нулевом коде завершения
        """

        subprocess.run(args, cwd=BASE, env=environment, check=True)

    # Том сохраняется между запусками, рабочие кеши DVC удаляются
    run(*COMPOSE, "config", "--quiet")
    run(*COMPOSE, "build", "minio", "dvc")
    try:
        run(*COMPOSE, "up", "-d", "--wait", "--wait-timeout", "150", "minio")
        mode = "restore" if restore else "publish"
        run(
            *COMPOSE,
            "run",
            "--rm",
            "--no-deps",
            "dvc",
            "python",
            "/opt/transfer.py",
            mode,
        )
    finally:
        run(*COMPOSE, "down")

    # Не меняем образы работающего стенда Compose
    for target, tag in [
        ("backend-dvc", "mephi-scoring-api:dvc"),
        ("frontend", "mephi-scoring-frontend:local"),
    ]:
        run(
            "docker",
            "build",
            "-f",
            "deployment/docker/Dockerfile",
            "--target",
            target,
            "-t",
            tag,
            "../..",
        )

    run(
        "docker",
        "run",
        "--rm",
        "--network=none",
        "mephi-scoring-api:dvc",
        "python",
        "-c",
        "from sessions_tasks.ml_model_deployment.api.scoring import Scorer, ARTIFACTS; "
        "print('ONNX | OK |', Scorer(ARTIFACTS).info['onnx_sha256'])",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Только чтение из MinIO")
    release(parser.parse_args().restore)
