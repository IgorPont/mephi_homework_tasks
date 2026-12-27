"""Проверки локального мониторинга, дашбордов и маршрутизации событий."""

import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import yaml

from ..monitoring import observer
from ..scripts import monitoring

BASE = Path(__file__).resolve().parents[1]
CONFIG = BASE / "monitoring"


def test_ports() -> None:
    """
    Проверяет привязку портов и изоляцию журналов от Docker API.

    Возвращает:
        - None
    """

    raw = (BASE / "compose.monitoring.yaml").read_text(encoding="utf-8")
    services = yaml.safe_load(raw)["services"]
    assert "docker.sock" not in raw
    for service in services.values():
        for port in service.get("ports", []):
            assert port.startswith("127.0.0.1:")
    assert "scoring_events:/events:ro" in services["alloy"]["volumes"]
    assert "ports" not in services["observer"]


@pytest.mark.parametrize("uid", ["api", "infra", "logs"])
def test_dashboard(uid: str) -> None:
    """
    Сверяет источники данных панелей с настройками Grafana.

    Аргументы:
        - uid: идентификатор панели мониторинга

    Возвращает:
        - None
    """

    folder = CONFIG / "grafana"
    sources = yaml.safe_load((folder / "sources.yml").read_text())["datasources"]
    board = json.loads((folder / "dashboards" / f"{uid}.json").read_text())
    assert board["uid"] == f"scoring-{uid}"
    assert len(board["panels"]) >= 3
    for panel in board["panels"]:
        assert panel["datasource"]["uid"] in {item["uid"] for item in sources}
        assert panel["targets"][0]["expr"]


def test_alerts() -> None:
    """
    Проверяет маршрут уведомлений и наличие инструкции для каждого алерта.

    Возвращает:
        - None
    """

    runbook = (BASE / "docs/RUNBOOK.md").read_text()
    for path in ["prometheus/alerts.yml", "loki/rules/fake/scoring.yml"]:
        groups = yaml.safe_load((CONFIG / path).read_text())["groups"]
        for group in groups:
            for rule in group["rules"]:
                assert rule["alert"] in runbook
                assert rule["labels"]["severity"] in {"critical", "warning"}
    manager = yaml.safe_load((CONFIG / "alertmanager.yml").read_text())
    assert manager["route"]["receiver"] == manager["receivers"][0]["name"]
    assert (
        manager["receivers"][0]["webhook_configs"][0]["url"]
        == "http://observer:9101/alerts"
    )


def test_missing_targets() -> None:
    """
    Запрещает успешный результат при отсутствии серий Prometheus.

    Возвращает:
        - None
    """

    def empty(request: httpx.Request) -> httpx.Response:
        """
        Имитирует доступный мониторинг без данных.

        Аргументы:
            - request: запрос локальной проверки

        Возвращает:
            - Ответ с пустой выборкой
        """

        return httpx.Response(200, json={"data": {"result": []}})

    with (
        httpx.Client(transport=httpx.MockTransport(empty)) as client,
        pytest.raises(RuntimeError, match="Нет метрик"),
    ):
        monitoring.check_stack(client)


def test_failed_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Проверяет доступность метрик при отказе проверяемых компонентов.

    Аргументы:
        - monkeypatch: временное окружение

    Возвращает:
        - None
    """

    monkeypatch.setenv("POSTGRES_PASSWORD", "temporary")
    with (
        patch.object(observer, "urlopen", side_effect=TimeoutError),
        patch.object(
            observer.psycopg2, "connect", side_effect=observer.psycopg2.OperationalError
        ),
    ):
        observer.check_services()

    result = observer.generate_latest().decode()
    for service in ("api", "frontend", "postgres"):
        assert f'scoring_probe_success{{service="{service}"}} 0.0' in result


def test_alert_delivery() -> None:
    """
    Проверяет, что тестовое уведомление не засчитывается по старому счетчику.

    Возвращает:
        - None
    """

    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        ) as client,
        patch.object(
            monitoring,
            "query",
            side_effect=[
                [{"value": [1, "3"]}],
                [{"value": [2, "3"]}],
                [{"value": [3, "4"]}],
            ],
        ) as query,
        patch.object(monitoring.time, "sleep"),
    ):
        monitoring.check_alert(client)
    assert query.call_count == 3


def test_delayed_event() -> None:
    """
    Проверяет доставку первого события после повторного запроса.

    Возвращает:
        - None
    """

    first = "11111111-1111-4111-8111-111111111111"
    second = "22222222-2222-4222-8222-222222222222"
    sent = []

    def respond(request: httpx.Request) -> httpx.Response:
        """
        Задерживает выдачу Loki до появления второго идентификатора.

        Аргументы:
            - request: контрольный GET или поиск по журналу

        Возвращает:
            - Ответ API или Loki
        """

        if request.url.path == "/api/v1/model/info":
            sent.append(second if sent else first)
            return httpx.Response(200, headers={"X-Request-ID": sent[-1]})

        result = []
        if len(sent) == 2:
            assert first in request.url.params["query"]
            assert second in request.url.params["query"]
            result = [{"values": [["1", json.dumps({"trace": first})]]}]
        return httpx.Response(200, json={"data": {"result": result}})

    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
        patch.object(monitoring.time, "sleep"),
    ):
        assert monitoring.check_delivery(client) == first
    assert sent == [first, second]


def test_missing_event() -> None:
    """
    Проверяет отказ и запуск диагностики при недоставленном событии.

    Возвращает:
        - None
    """

    with (
        patch.object(monitoring, "diagnostics") as diagnose,
        patch.object(monitoring.time, "sleep"),
        patch.object(monitoring, "find_event", return_value=None),
        patch.object(
            httpx.Client,
            "get",
            return_value=httpx.Response(
                200,
                headers={"X-Request-ID": "33333333-3333-4333-8333-333333333333"},
                request=httpx.Request("GET", "http://test"),
            ),
        ) as get,
        httpx.Client() as client,
        pytest.raises(TimeoutError),
    ):
        monitoring.check_delivery(client)
    assert get.call_count == 4
    diagnose.assert_called_once()


def test_dashboard_events() -> None:
    """
    Проверяет учет ошибок и разделение уведомлений на дашбордах.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    folder = CONFIG / "grafana" / "dashboards"
    api = json.loads((folder / "api.json").read_text())
    infra = json.loads((folder / "infra.json").read_text())

    # Первая серия ошибок может целиком попасть между опросами Prometheus
    panel = next(item for item in api["panels"] if item["id"] == 5)
    target = panel["targets"][0]
    assert panel["datasource"] == target["datasource"]
    assert target["datasource"]["uid"] == "scoring-loki"
    assert "count_over_time" in target["expr"]
    assert 'status=~"[45][0-9]{2}"' in target["expr"]

    # Тест и рабочий алерт могут одновременно находиться в состоянии firing
    panel = next(item for item in infra["panels"] if item["id"] == 8)
    legend = panel["targets"][0]["legendFormat"]
    assert "{{kind}}" in legend and "{{state}}" in legend
