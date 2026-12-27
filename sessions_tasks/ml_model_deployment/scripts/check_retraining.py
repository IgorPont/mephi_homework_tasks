"""Два запуска DAG через планировщик и проверка доставки учебного сигнала."""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from time import monotonic, sleep
from uuid import uuid4

import httpx

from ..models.dataset import ARTIFACTS_DIR, BASE_DIR

DAG_ID = "credit_scoring_retraining"
COMPOSE = [
    "docker",
    "compose",
    "-f",
    "compose.yaml",
    "-f",
    "compose.monitoring.yaml",
    "-f",
    "compose.drift.yaml",
    "-f",
    "compose.retraining.yaml",
]


def compose(*args: str) -> str:
    """
    Выполняет команду только для локального стенда проекта.

    Аргументы:
        - args: аргументы после списка файлов Compose

    Возвращает:
        - Стандартный вывод без цветовой разметки
    """

    return subprocess.check_output(
        [*COMPOSE, *args], cwd=BASE_DIR, text=True, timeout=90
    )


def cli(*args: str) -> str:
    """
    Передает команду Airflow без установки CLI на хост.

    Аргументы:
        - args: аргументы клиента Airflow

    Возвращает:
        - Ответ CLI
    """

    return compose("exec", "-T", "airflow", "airflow", "dags", *args)


def trigger() -> dict:
    """
    Запускает только демонстрационную ветку через настоящий scheduler.

    Аргументы:
        - Нет

    Возвращает:
        - Проверенная карточка из постоянного тома
    """

    name = f"demo_{uuid4().hex}"
    cli("trigger", DAG_ID, "--run-id", name, "--conf", '{"mode":"demo"}')
    print(f"Airflow | {name}", flush=True)
    deadline = monotonic() + 1200
    while monotonic() < deadline:
        sleep(8)
        # В некоторых образах перед JSON выводятся сообщения загрузки плагинов
        raw = cli("list-runs", "-d", DAG_ID, "-o", "json")
        state = None
        for line in raw.splitlines(keepends=True):
            if line.lstrip().startswith("["):
                try:
                    runs, _ = json.JSONDecoder().raw_decode(
                        raw[raw.index(line) :].lstrip()
                    )
                except ValueError:
                    continue
                state = next(
                    (
                        x["state"]
                        for x in runs
                        if x.get("run_id", x.get("dag_run_id")) == name
                    ),
                    None,
                )
                break
        if state == "failed":
            raise RuntimeError(
                f"Ошибка DAG | {name} | проверьте журнал задачи в Airflow"
            )
        if state == "success":
            break
    else:
        raise TimeoutError(f"Нет подтверждения завершения | {name}")

    raw = compose(
        "exec",
        "-T",
        "trainer",
        "python",
        "-c",
        "from urllib.request import urlopen; print(urlopen('http://127.0.0.1:9103/summary/demo',timeout=5).read().decode())",
    )
    summary = json.loads(raw)
    print("Решение |", summary["decision"]["status"], flush=True)
    return summary


def verify(first: dict, second: dict) -> None:
    """
    Проверяет изоляцию, работу теневой версии и повторное использование результата.

    Аргументы:
        - first, second: сводки двух последовательных запусков

    Возвращает:
        - None при успешной проверке
    """

    window = second["incident"]["window"]
    if not (
        window["labels"] == window["features"] == window["pairs"] == 600
        and window["data"] >= 0.3
        and window["concept"] >= 0.1
        and window["decay"] >= 0.05
    ):
        raise ValueError(f"Ошибка учебного сценария | {window}")
    if not (
        first["last"] == second["last"]
        and second["decision"]["status"] == "duplicate"
        and first["decision"]["key"] == second["decision"]["key"]
        and second["last"]["version"] == "v4-" + second["decision"]["key"][:12]
        and second["last"]["conversion"]["class_mismatches"] == 0
    ):
        raise ValueError(
            "Повторный запуск изменил кандидата или проверка ONNX не пройдена"
        )


def start() -> None:
    """
    Готовит дополнение к работающему стенду без пересоздания API и PostgreSQL.

    Аргументы:
        - Нет

    Возвращает:
        - None при успешном старте
    """

    for name in (
        "v3.onnx",
        "v3_int8.onnx",
        "validation_onnx.json",
        "validation_int8.json",
    ):
        if not (ARTIFACTS_DIR / name).is_file():
            raise FileNotFoundError(name)
    with httpx.Client(timeout=10, trust_env=False) as client:
        report = client.get("http://127.0.0.1:19102/report").raise_for_status().json()
        if report["system"]["ok"] != 1:
            raise RuntimeError("Сначала проверьте стенд этапа 6")
    for args in (
        ["config", "-q"],
        ["build", "trainer"],
        ["pull", "airflow"],
        ["run", "--rm", "--no-deps", "training-init"],
        [
            "up",
            "-d",
            "--no-deps",
            "--wait",
            "--wait-timeout",
            "200",
            "trainer",
            "prometheus",
        ],
        ["restart", "observer", "grafana"],
        ["up", "-d", "--no-deps", "airflow"],
    ):
        print("Compose |", " ".join(args), flush=True)
        subprocess.run([*COMPOSE, *args], cwd=BASE_DIR, check=True, timeout=2400)


def main() -> None:
    """
    Дожидается регистрации DAG, выполняет проверку и сохраняет локальный отчет.

    Аргументы:
        - Нет

    Возвращает:
        - None при получении метрик и уведомления
    """

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        action="store_true",
        help="Собрать и запустить дополнение к стенду этапа 6",
    )
    if parser.parse_args().start:
        start()
    started = datetime.now(UTC).isoformat()
    with httpx.Client(timeout=8, trust_env=False) as client:
        deadline = monotonic() + 300
        while True:
            try:
                health = (
                    client.get("http://127.0.0.1:18080/health")
                    .raise_for_status()
                    .json()
                )
                if health["scheduler"]["status"] == "healthy" and DAG_ID in cli("list"):
                    break
            except (
                httpx.HTTPError,
                subprocess.CalledProcessError,
                ValueError,
                KeyError,
            ):
                pass
            if monotonic() > deadline:
                raise TimeoutError("Не запущен планировщик или не загружен DAG")
            sleep(6)
        cli("unpause", DAG_ID)
        first = trigger()
        second = trigger()
        verify(first, second)
        client.get(
            "http://127.0.0.1:13000/api/dashboards/uid/scoring-training"
        ).raise_for_status()

        # Подтверждаем прием webhook по журналу текущего прогона
        deadline = monotonic() + 150
        while True:
            data = (
                client.get(
                    "http://127.0.0.1:19090/api/v1/query",
                    params={
                        "query": 'scoring_training{mode="demo",measure="duplicate"} == 1'
                    },
                )
                .raise_for_status()
                .json()
            )
            logs = compose("logs", "--no-color", "--since", started, "observer")
            if data["data"]["result"] and any(
                "ScoringReplayDrift" in line and "firing" in line
                for line in logs.splitlines()
            ):
                break
            if monotonic() > deadline:
                raise TimeoutError(
                    "Проверьте метрики trainer и доставку ScoringReplayDrift"
                )
            sleep(5)
    result = json.dumps(second, ensure_ascii=False, indent=4, allow_nan=False)
    (ARTIFACTS_DIR / "retraining.json").write_text(result + "\n", encoding="utf-8")
    print(result)
    print("Airflow | ONNX | Shadow | Повторный запуск | Grafana | Alertmanager | OK")


if __name__ == "__main__":
    main()
