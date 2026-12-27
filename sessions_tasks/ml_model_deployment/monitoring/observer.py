"""Проверки готовности стенда, статистика PostgreSQL и прием уведомлений."""

import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import urlopen

import psycopg2
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

CHECKS = {
    "api": "http://api:8000/ready",
    "frontend": "http://frontend:8501/_stcore/health",
}
READY = Gauge("scoring_probe_success", "Готовность компонента", ["service"])
CONNECTIONS = Gauge("scoring_db_connections", "Число подключений к базе")
SIZE = Gauge("scoring_db_bytes", "Размер базы в байтах")
NOTICES = Counter(
    "scoring_notifications", "Уведомления Alertmanager", ["state", "kind"]
)


def check_services() -> None:
    """
    Выполняет проверки независимо от частоты запросов Prometheus.

    Возвращает:
        - None после обновления показателей
    """

    for service, url in CHECKS.items():
        try:
            with urlopen(url, timeout=2) as response:
                READY.labels(service).set(int(response.status == 200))
        except OSError:
            READY.labels(service).set(0)

    # Учетной записи API достаточно для чтения агрегированной статистики
    try:
        connection = psycopg2.connect(
            host="postgres",
            dbname="scoring",
            user="scoring_api",
            password=os.environ["POSTGRES_PASSWORD"],
            connect_timeout=3,
            options="-c statement_timeout=2000",
        )
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT numbackends, pg_database_size(datname) "
                    "FROM pg_stat_database WHERE datname = current_database()"
                )
                connections, size = cursor.fetchone()
                CONNECTIONS.set(connections)
                SIZE.set(size)
                READY.labels("postgres").set(1)
        finally:
            connection.close()
    except psycopg2.Error:
        READY.labels("postgres").set(0)
        SIZE.set(float("nan"))
        CONNECTIONS.set(float("nan"))


class Handler(BaseHTTPRequestHandler):
    """
    Отдает метрики и принимает локальные уведомления.

    Аргументы:
        - request, client_address, server: соединение, адрес клиента и HTTP-сервер

    Возвращает:
        - Экземпляр обработчика запроса
    """

    def do_GET(self) -> None:
        """
        Отдает показатели в формате Prometheus.

        Возвращает:
            - None после отправки ответа
        """

        if self.path != "/metrics":
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", CONTENT_TYPE_LATEST)
        self.end_headers()
        self.wfile.write(generate_latest())

    def do_POST(self) -> None:
        """
        Сохраняет только состояние и имена алертов в журнале контейнера.

        Возвращает:
            - None после подтверждения приема
        """

        if self.path != "/alerts":
            self.send_error(404)
            return

        # Не записываем в журнал тело запроса и произвольные аннотации
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 262144:
                raise ValueError
            message = json.loads(self.rfile.read(length))
            state = message["status"]
            if state not in ("firing", "resolved"):
                raise ValueError
            names = [
                str(alert["labels"]["alertname"])[:80] for alert in message["alerts"]
            ]
            if not names:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return

        kind = "test" if names == ["ScoringDeliveryTest"] else "service"
        if names == ["ScoringReplayDrift"]:
            kind = "replay"
        NOTICES.labels(state, kind).inc()
        print(json.dumps({"state": state, "alerts": names}), flush=True)
        self.send_response(204)
        self.end_headers()


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 9101), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    while True:
        check_services()
        time.sleep(10)
