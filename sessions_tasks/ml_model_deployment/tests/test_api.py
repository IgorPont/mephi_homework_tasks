"""Проверки API с настоящим графом ONNX и временной базой SQLite."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx
import pandas as pd
import pytest
import sqlalchemy as sa

from ..api import storage
from ..api.main import app
from ..api.scoring import ARTIFACTS, EXAMPLE, Application, Scorer
from ..models.dataset import DATA_PATH, FEATURE_COLUMNS


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """
    Готовит модель при запуске тестов из чистого репозитория.

    Аргументы:
        - tmp_path_factory: фабрика временных каталогов

    Возвращает:
        - Каталог проверяемого графа и отчета
    """

    if (ARTIFACTS / "v3.onnx").exists():
        return ARTIFACTS

    # Тесты не должны перезаписывать результат основного эксперимента
    from ..models.onnx_conversion import run
    from ..models.train_model import train_model

    path = tmp_path_factory.mktemp("api")
    train_model(DATA_PATH, path)
    run(path)
    return path


@pytest.fixture
def client(artifacts: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Изолирует запросы каждого теста от PostgreSQL разработчика.

    Аргументы:
        - artifacts: проверенная модель
        - monkeypatch: временные параметры приложения

    Возвращает:
        - Функцию HTTP-запроса через транспорт ASGI
    """

    monkeypatch.setattr(app.state, "database_url", "sqlite://")
    monkeypatch.setattr(app.state, "artifacts", artifacts)
    monkeypatch.delenv("STORE_FEATURES", raising=False)

    async def send(method: str, path: str, **kwargs):
        """
        Передает запрос приложению без сетевого подключения.

        Аргументы:
            - method, path, kwargs: параметры HTTP

        Возвращает:
            - Ответ httpx
        """

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as session:
            return await session.request(method, path, **kwargs)

    # Жизненный цикл модели охватывает несколько связанных запросов
    with asyncio.Runner() as runner:
        context = app.router.lifespan_context(app)
        runner.run(context.__aenter__())
        try:
            storage.metadata.create_all(app.state.engine)
            yield lambda *args, **kwargs: runner.run(send(*args, **kwargs))
        finally:
            runner.run(context.__aexit__(None, None, None))


def test_dataset_contract() -> None:
    """
    Проверяет соответствие всех исходных анкет контракту API.

    Возвращает:
        - None
    """

    assert tuple(Application.model_fields) == FEATURE_COLUMNS
    rows = pd.read_csv(DATA_PATH)[list(FEATURE_COLUMNS)]
    for row in rows.to_dict("records"):
        Application.model_validate(row)


def test_service(client) -> None:
    """
    Различает доступность процесса и готовность базы.

    Аргументы:
        - client: тестовый HTTP-клиент

    Возвращает:
        - None
    """

    for path in (
        "/health",
        "/ready",
        "/metrics",
        "/openapi.json",
        "/api/v1/model/info",
    ):
        assert client("GET", path).status_code == 200
    storage.metadata.drop_all(app.state.engine)
    assert client("GET", "/health").status_code == 200
    assert client("GET", "/ready").status_code == 503


def test_results(client) -> None:
    """
    Проверяет совпадение одиночного и пакетного ответов и отсутствие анкеты в истории.

    Аргументы:
        - client: тестовый HTTP-клиент

    Возвращает:
        - None
    """

    rows = pd.read_csv(ARTIFACTS.parent / "frontend/example.csv").to_dict("records")
    results = client("POST", "/api/v1/predict/batch", json=rows).json()
    assert [r["position"] for r in results] == [0, 1]
    for row, result in zip(rows, results, strict=True):
        response = client(
            "POST", "/api/v1/predict", json=dict(reversed(row.items()))
        ).json()
        assert response["probability"] == pytest.approx(result["probability"], abs=1e-5)
        assert response["predicted_default"] == (
            response["probability"] >= response["threshold"]
        )

    history = client("GET", "/api/v1/history").json()
    assert len(history) == 4 and "features" not in history[0]
    with app.state.engine.connect() as conn:
        assert (
            conn.execute(sa.select(storage.predictions.c.features)).scalars().all()
            == [None] * 4
        )
    assert "scoring_inference_seconds_count" in client("GET", "/metrics").text


@pytest.mark.parametrize(
    "data",
    [
        {},
        {"AGE": 17},
        {"AGE": True},
        {"AGE": 30.5},
        {"PAY_AMT1": -1},
        {"ID": 123},
        {"SEX": 3},
    ],
)
def test_invalid_application(client, data: dict) -> None:
    """
    Проверяет отклонение неполных и некорректных анкет.

    Аргументы:
        - client: тестовый HTTP-клиент
        - data: изменения исходной анкеты

    Возвращает:
        - None
    """

    response = client("POST", "/api/v1/predict", json=EXAMPLE | data if data else {})
    assert response.status_code == 422
    assert "input" not in response.text
    assert not client("GET", "/api/v1/history").json()


@pytest.mark.parametrize("rows", [[], [EXAMPLE, {}], [EXAMPLE] * 257])
def test_batch_validation(client, rows: list) -> None:
    """
    Проверяет запрет частичной записи пакета.

    Аргументы:
        - client: тестовый HTTP-клиент
        - rows: ошибочный пакет

    Возвращает:
        - None
    """

    assert client("POST", "/api/v1/predict/batch", json=rows).status_code == 422
    assert not client("GET", "/api/v1/history").json()


def test_repeat(client) -> None:
    """
    Проверяет повтор запроса, смену данных и регистрацию результата.

    Аргументы:
        - client: тестовый HTTP-клиент

    Возвращает:
        - None
    """

    headers = {"Idempotency-Key": str(uuid4())}
    path = "/api/v1/predict"
    first = client("POST", path, headers=headers, json=EXAMPLE).json()
    assert first == client("POST", path, headers=headers, json=EXAMPLE).json()
    assert (
        client("POST", path, headers=headers, json=EXAMPLE | {"AGE": 44}).status_code
        == 409
    )
    assert len(client("GET", "/api/v1/history").json()) == 1

    # Допускаем только повтор той же самой метки
    path = f"/api/v1/history/{first['id']}/outcome"
    for value, code in [(False, 200), (False, 200), (True, 409)]:
        assert client("PUT", path, json={"actual_default": value}).status_code == code
    assert client("GET", "/api/v1/history").json()[0]["actual_default"] is False


def test_corrupt_model(artifacts: Path, tmp_path: Path) -> None:
    """
    Отклоняет подмену графа до инициализации ONNX Runtime.

    Аргументы:
        - artifacts: исходный отчет
        - tmp_path: каталог поврежденного графа

    Возвращает:
        - None
    """

    report = json.loads((artifacts / "validation_onnx.json").read_text())
    (tmp_path / "validation_onnx.json").write_text(json.dumps(report))
    (tmp_path / "v3.onnx").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="отчету"):
        Scorer(tmp_path)


def test_local_passwords(tmp_path: Path) -> None:
    """
    Проверяет сохранение паролей при повторном запуске.

    Аргументы:
        - tmp_path: каталог временного окружения

    Возвращает:
        - None
    """

    from ..scripts.start import initialize

    path = tmp_path / ".env"
    initialize(path)
    first = path.read_text()
    initialize(path)
    assert first == path.read_text()
    values = dict(line.split("=", 1) for line in first.splitlines())
    assert values["POSTGRES_PASSWORD"] != values["SCORING_PASSWORD"]
    assert values["STORE_FEATURES"] == "false"
    assert path.stat().st_mode & 0o077 == 0


def test_feature_opt_in(client, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Проверяет сохранение учебных признаков только по явной настройке.

    Аргументы:
        - client: тестовый HTTP-клиент
        - monkeypatch: временное переключение режима хранения

    Возвращает:
        - None
    """

    monkeypatch.setenv("STORE_FEATURES", "true")
    response = client("POST", "/api/v1/predict", json=EXAMPLE)
    assert response.status_code == 200
    assert "features" not in response.json()
    with app.state.engine.connect() as conn:
        assert conn.scalar(sa.select(storage.predictions.c.features)) == EXAMPLE


@pytest.fixture
def event_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> Path:
    """
    Подключает файловый журнал до запуска API.

    Аргументы:
        - monkeypatch: окружение теста
        - caplog: управление уровнем регистрации событий
        - tmp_path: временный каталог

    Возвращает:
        - Путь к изолированному журналу
    """

    path = tmp_path / "api.log"
    monkeypatch.setenv("SCORING_EVENT_LOG", str(path))
    caplog.set_level(20, logger="uvicorn.error.scoring")
    return path


def test_event_log(event_log: Path, client) -> None:
    """
    Сверяет идентификатор трассировки и состав события.

    Аргументы:
        - event_log: временный файл журнала
        - client: тестовый транспорт API

    Возвращает:
        - None
    """

    response = client("POST", "/api/v1/predict?token=private", json=EXAMPLE)
    event = json.loads(event_log.read_text(encoding="utf-8"))
    assert set(event) == {"trace", "status", "route", "ms"}
    assert event["trace"] == response.headers["X-Request-ID"]
    assert event["route"] == "/api/v1/predict"
    assert event["status"] == 200
