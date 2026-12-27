"""Запуск и сквозная проверка локального мониторинга кредитного скоринга."""

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx

from .start import BASE, COMPOSE, run

PROM = "http://127.0.0.1:19090"
GRAFANA = "http://127.0.0.1:13000"
LOKI = "http://127.0.0.1:13100"
ALERTS = "http://127.0.0.1:19093"


def query(client: httpx.Client, expression: str) -> list:
    """
    Выполняет мгновенный запрос PromQL.

    Аргументы:
        - client: клиент локального стенда
        - expression: запрос к Prometheus

    Возвращает:
        - Список временных рядов
    """

    response = client.get(f"{PROM}/api/v1/query", params={"query": expression})
    return response.raise_for_status().json()["data"]["result"]


def check_stack(client: httpx.Client) -> None:
    """
    Проверяет готовность сервисов, метрики и дашборды перед отправкой события.

    Аргументы:
        - client: клиент локального стенда

    Возвращает:
        - None при готовности всех компонентов
    """

    client.get(f"{ALERTS}/-/ready").raise_for_status()
    client.get(f"{LOKI}/ready").raise_for_status()

    # Отсутствие серии нельзя считать успешной проверкой
    targets = query(client, "up == 1")
    expected = {
        "api:8000",
        "observer:9101",
        "loki:3100",
        "alloy:12345",
        "prometheus:9090",
        "alertmanager:9093",
    }
    missing = expected - {row["metric"]["instance"] for row in targets}
    if missing:
        raise RuntimeError(f"Нет метрик | {sorted(missing)}")
    probes = query(client, "scoring_probe_success == 1")
    if {r["metric"]["service"] for r in probes} != {"api", "frontend", "postgres"}:
        raise RuntimeError("Ожидание API, PostgreSQL и Streamlit")
    if not query(client, "scoring_requests_total") or not query(
        client, "scoring_db_bytes > 0"
    ):
        raise RuntimeError("Нет метрик приложения или PostgreSQL")

    for uid in ("api", "infra", "logs"):
        client.get(f"{GRAFANA}/api/dashboards/uid/scoring-{uid}").raise_for_status()


def find_event(client: httpx.Client, traces: list[str]) -> str | None:
    """
    Ищет события только текущей проверки, включая задержавшиеся записи.

    Аргументы:
        - client: клиент локального стенда
        - traces: идентификаторы контрольных запросов

    Возвращает:
        - Найденный идентификатор или None
    """

    # Принимаем только UUID, чтобы не подставлять произвольный текст в LogQL
    pattern = "|".join(str(UUID(trace)) for trace in traces)
    logs = client.get(
        f"{LOKI}/loki/api/v1/query_range",
        params={"query": f'{{service="scoring-api"}} |~ "{pattern}"', "since": "10m"},
    )
    for stream in logs.raise_for_status().json()["data"]["result"]:
        for _, line in stream["values"]:
            if (trace := json.loads(line).get("trace")) in traces:
                return trace
    return None


def diagnostics(client: httpx.Client, traces: list[str]) -> None:
    """
    Разделяет проблемы записи, чтения и передачи без вывода содержимого журнала.

    Аргументы:
        - client: клиент локального стенда
        - traces: идентификаторы проверочных запросов

    Возвращает:
        - None
    """

    # Из контейнера возвращаем только размер файла и факт записи запроса
    probe = (
        "import sys; from pathlib import Path; "
        "p = Path('/events/api.log'); "
        "data = p.read_bytes() if p.is_file() else b''; "
        "print('API | Размер журнала', len(data), '| Контрольная запись', "
        "any(t.encode() in data for t in sys.argv[1:]))"
    )
    try:
        command = [
            *COMPOSE,
            "-f",
            str(BASE / "compose.monitoring.yaml"),
            "exec",
            "-T",
            "api",
            "python",
            "-c",
            probe,
            *traces,
        ]
        result = subprocess.run(
            command, cwd=BASE, capture_output=True, text=True, timeout=10, check=True
        )
        print(result.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        print("API | Не удалось проверить файл журнала")

    # Счетчики накопительные, поэтому отдельно сверяем trace в Loki
    for name in (
        "loki_source_file_read_lines_total",
        "loki_write_sent_entries_total",
        "loki_write_dropped_entries_total",
        "loki_distributor_lines_received_total",
    ):
        try:
            rows = query(client, f"sum({name})")
            value = rows[0]["value"][1] if rows else "нет серии"
            print(f"{name} | {value}")
        except (httpx.HTTPError, ValueError, KeyError):
            print(f"{name} | нет ответа")


def check_delivery(client: httpx.Client) -> str:
    """
    Проверяет путь API, Alloy и Loki после завершения запуска.

    Аргументы:
        - client: клиент локального стенда

    Возвращает:
        - Идентификатор доставленного запроса
    """

    traces = []
    error = None
    for attempt in range(12):
        try:
            # Повторный GET не создает заявку и не изменяет историю
            if attempt % 3 == 0 or not traces:
                response = client.get("http://127.0.0.1:8000/api/v1/model/info")
                trace = response.raise_for_status().headers["X-Request-ID"]
                traces.append(str(UUID(trace)))
                print(f"API | Контрольное событие {trace}", flush=True)

            time.sleep(5)
            if matched := find_event(client, traces):
                return matched
        except httpx.HTTPError as exc:
            error = exc
            print(f"Проверка доставки | {exc}", flush=True)
            time.sleep(2)

    diagnostics(client, traces)
    raise TimeoutError("Не подтверждена доставка событий API в Loki") from error


def check_alert(client: httpx.Client) -> None:
    """
    Отправляет синтетический алерт с ограниченным сроком действия.

    Аргументы:
        - client: клиент локального стенда

    Возвращает:
        - None после регистрации уведомления приемником
    """

    # Контрольный сигнал не изменяет состояние приложения и не создает заявку
    expression = 'scoring_notifications_total{state="firing",kind="test"}'
    before = query(client, expression)
    previous = float(before[0]["value"][1]) if before else 0
    now = datetime.now(UTC)
    payload = [
        {
            "labels": {
                "alertname": "ScoringDeliveryTest",
                "instance": str(uuid4()),
                "severity": "info",
            },
            "startsAt": now.isoformat(),
            "endsAt": (now + timedelta(seconds=60)).isoformat(),
        }
    ]
    client.post(f"{ALERTS}/api/v2/alerts", json=payload).raise_for_status()
    for _ in range(20):
        time.sleep(2)
        status = query(client, expression)
        if status and float(status[0]["value"][1]) > previous:
            print("Alertmanager | Тестовое уведомление получено")
            return
    raise TimeoutError("Не получено тестовое уведомление Alertmanager")


def verify(test_alert: bool) -> None:
    """
    Дожидается старта сервисов и выводит адреса дашбордов.

    Аргументы:
        - test_alert: дополнительно проверить локальную доставку уведомлений

    Возвращает:
        - None при успешной проверке
    """

    with httpx.Client(timeout=5, trust_env=False) as client:
        deadline = time.monotonic() + 180
        while True:
            try:
                check_stack(client)
                break
            except (httpx.HTTPError, RuntimeError) as error:
                if time.monotonic() >= deadline:
                    raise
                print(f"Ожидание | {error}", flush=True)
                time.sleep(5)

        trace = check_delivery(client)
        print(f"Prometheus | PostgreSQL | Alloy | Loki | Grafana | OK | {trace}")
        if test_alert:
            check_alert(client)
        for page in ("api", "infra", "logs"):
            print(f"Grafana | {GRAFANA}/d/scoring-{page}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Без пересборки")
    parser.add_argument("--test-alert", action="store_true", help="Проверить webhook")
    args = parser.parse_args()
    if not args.check_only:
        run(monitoring=True)
    verify(args.test_alert)
