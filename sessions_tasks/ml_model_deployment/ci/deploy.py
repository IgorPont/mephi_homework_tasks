"""Доставка проверенных образов в подготовленный namespace Kubernetes."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

KUBE = Path(__file__).resolve().parents[1] / "deployment/kubernetes"
SERVICES = ("api", "frontend")
IMAGE = re.compile(r"ghcr\.io/[a-z0-9._/-]+@sha256:[0-9a-f]{64}")
HTTP = build_opener(ProxyHandler({}))


def prepare(folder: Path, images: dict[str, str], host: str, release: str) -> None:
    """
    Готовит временные конфигурации Kustomize без изменения локального стенда.

    Аргументы:
        - folder: рабочий каталог
        - images: ссылки GHCR с digest
        - host: адрес Ingress окружения
        - release: номер запуска и попытки

    Возвращает:
        - None
    """

    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*[a-z0-9]", host):
        raise ValueError("Проверьте адрес Ingress")
    if not re.fullmatch(r"[0-9]+-[0-9]+", release):
        raise ValueError("Некорректный номер релиза")
    if any(not IMAGE.fullmatch(images[name]) for name in SERVICES):
        raise ValueError("Требуется digest GHCR")

    # Миграция и приложение используют идентичный образ API
    for part in ("migration", "application"):
        target = folder / part
        shutil.copytree(KUBE / part, target)
        config = target / "kustomization.yaml"
        lines = ["images:"]
        for name in SERVICES if part == "application" else ("api",):
            repository, digest = images[name].split("@")
            lines.extend(
                [
                    f"  - name: mephi-scoring-{name}",
                    f"    newName: {repository}",
                    f"    digest: {digest}",
                ]
            )
        if part == "migration":
            lines.append(f"nameSuffix: -{release}")
        else:
            ingress = target / "ingress.yaml"
            ingress.write_text(ingress.read_text().replace("scoring.localhost", host))
        with config.open("a", encoding="utf-8") as file:
            file.write("\n" + "\n".join(lines) + "\n")


def kubectl(*args: str) -> str:
    """
    Ограничивает операции выбранным окружением.

    Аргументы:
        - args: параметры kubectl

    Возвращает:
        - Вывод команды
    """

    namespace = os.environ["NAMESPACE"]
    if namespace not in ("scoring-staging", "scoring-production"):
        raise ValueError("Недопустимый namespace")
    return subprocess.check_output(
        ["kubectl", "-n", namespace, *args], text=True, timeout=360
    ).strip()


def monitor(expected: str) -> None:
    """
    Проверяет оба сервиса без создания заявок в рабочем журнале.

    Аргументы:
        - expected: SHA-256 модели текущей сборки

    Возвращает:
        - None при трех успешных сериях запросов
    """

    # Туннели доступны только на loopback одноразового runner
    for name, local, port in (("api", 18000, 8000), ("frontend", 18501, 8501)):
        command = [
            "kubectl",
            "-n",
            os.environ["NAMESPACE"],
            "port-forward",
            f"service/{name}",
            f"{local}:{port}",
            "--address=127.0.0.1",
        ]
        with subprocess.Popen(command) as process:
            try:
                for _ in range(30):
                    if process.poll() is not None:
                        raise RuntimeError(f"Туннель закрыт | {name}")
                    try:
                        with HTTP.open(
                            f"http://127.0.0.1:{local}/"
                            + ("health" if name == "api" else "_stcore/health"),
                            timeout=2,
                        ):
                            break
                    except OSError:
                        time.sleep(1)
                else:
                    raise TimeoutError(name)

                for _ in range(3):
                    if name == "api":
                        with HTTP.open(
                            "http://127.0.0.1:18000/ready", timeout=5
                        ) as response:
                            if json.load(response)["status"] != "ready":
                                raise RuntimeError("API не готов")
                        with HTTP.open(
                            "http://127.0.0.1:18000/api/v1/model/info", timeout=5
                        ) as response:
                            if json.load(response)["onnx_sha256"] != expected:
                                raise RuntimeError("Не совпадает SHA-256 модели")
                        with HTTP.open(
                            "http://127.0.0.1:18000/metrics", timeout=5
                        ) as response:
                            if b"scoring_requests" not in response.read():
                                raise RuntimeError("Нет метрик API")
                    else:
                        with HTTP.open(
                            "http://127.0.0.1:18501/_stcore/health", timeout=5
                        ) as response:
                            if response.read().strip() != b"ok":
                                raise RuntimeError("Streamlit не готов")
                    time.sleep(2)
                print(f"Мониторинг | {name} | OK")
            finally:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()


def rollout(folder: Path, expected: str) -> None:
    """
    Восстанавливает предыдущие ревизии при ошибке обновления или мониторинга.

    Аргументы:
        - folder: подготовленный каталог приложения
        - expected: SHA-256 графа из отчета CI

    Возвращает:
        - None при успешном развертывании
    """

    # До изменения сохраняем номера рабочих ревизий обоих компонентов
    previous = {}
    for name in SERVICES:
        data = kubectl("get", f"deployment/{name}", "--ignore-not-found", "-o", "json")
        if data:
            kubectl("rollout", "status", f"deployment/{name}", "--timeout=90s")
            previous[name] = json.loads(data)["metadata"]["annotations"][
                "deployment.kubernetes.io/revision"
            ]

    try:
        kubectl("apply", "-k", str(folder))
        for name in SERVICES:
            kubectl("rollout", "status", f"deployment/{name}", "--timeout=300s")
        monitor(expected)
    except Exception:
        # Сбой отката одного компонента не должен мешать восстановлению второго
        for name in reversed(SERVICES):
            if name not in previous:
                print(f"Первая установка | Нет предыдущей ревизии | {name}")
                continue
            try:
                kubectl(
                    "rollout",
                    "undo",
                    f"deployment/{name}",
                    f"--to-revision={previous[name]}",
                )
                kubectl("rollout", "status", f"deployment/{name}", "--timeout=180s")
                print(f"Откат | {name} | {previous[name]}")
            except subprocess.SubprocessError as error:
                print(f"Ошибка отката | {name} | {error}")
        raise


def deploy() -> None:
    """
    Выполняет миграцию перед обновлением сервисов.

    Возвращает:
        - None после мониторинга
    """

    images = {name: os.environ[name.upper() + "_IMAGE"] for name in SERVICES}
    release = os.environ["RELEASE_ID"]
    expected = os.environ["MODEL_SHA"]
    if not re.fullmatch("[a-f0-9]{64}", expected):
        raise ValueError("Некорректная контрольная сумма")

    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        prepare(folder, images, os.environ["INGRESS_HOST"], release)

        # Каждой попытке соответствует собственный Job Alembic
        kubectl("apply", "-k", str(folder / "migration"))
        kubectl(
            "wait",
            "--for=condition=complete",
            f"job/migrate-{release}",
            "--timeout=200s",
        )
        rollout(folder / "application", expected)


if __name__ == "__main__":
    deploy()
