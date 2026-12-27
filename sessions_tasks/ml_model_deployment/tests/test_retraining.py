"""Проверки триггеров, снимков, проверки качества и регистрации кандидатов."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ..api import storage
from ..api.scoring import EXAMPLE
from ..drift import service
from ..models.dataset import ARTIFACTS_DIR, BASE_DIR, load_dataset
from ..retraining import pipeline, server
from ..scripts.check_retraining import verify


@pytest.mark.parametrize(
    ("window", "rows", "weekly", "expected"),
    [
        ({}, 199, False, []),
        ({}, 200, False, ["data_arrival"]),
        ({"concept": 0.1}, 0, False, ["concept"]),
        ({"data": 0.3, "decay": 0.05}, 1, True, ["data", "decay", "weekly"]),
    ],
)
def test_signals(window, rows, weekly, expected):
    """
    Проверяет граничные значения независимо от текущей даты.

    Аргументы:
        - window, rows, weekly: метрики, число новых строк и день запуска
        - expected: ожидаемые причины

    Возвращает:
        - None
    """

    assert pipeline.signals(window, rows, weekly) == expected


def test_model_gate():
    """
    Проверяет отказ при росте ROC-AUC за счет сильного снижения полноты.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    base = {"roc_auc": 0.77, "f1": 0.53, "recall": 0.56}
    assert pipeline.admit(base, base)
    assert not pipeline.admit(base, {**base, "roc_auc": 0.8, "recall": 0.49})
    assert not pipeline.admit(base, {**base, "f1": 0.48})
    assert not pipeline.admit(base, {**base, "roc_auc": 0.69})


def test_training_selection(monkeypatch):
    """
    Исключает повторы, строки теста, чужую модель и противоречивые метки.

    Аргументы:
        - monkeypatch: временное включение признаков для учебной базы

    Возвращает:
        - None
    """

    monkeypatch.setenv("STORE_FEATURES", "true")
    engine = storage.connect("sqlite://")
    storage.metadata.create_all(engine)
    original = load_dataset().test
    test_row = original.iloc[0][pipeline.FEATURES].astype(int).to_dict()
    changed = {**EXAMPLE, "AGE": 50}
    for i, features in enumerate(
        [EXAMPLE, EXAMPLE, changed, changed, test_row, {**EXAMPLE, "AGE": 55}]
    ):
        info = {"model": "v3", "onnx_sha256": "a" if i < 5 else "b", "threshold": 0.25}
        row = storage.save(engine, str(i), "test", [features], [0.2], info, 1)[0]
        storage.label(engine, row["id"], i == 3)
    result = pipeline.additions(engine, "a", original)
    assert result[pipeline.FEATURES].to_dict("records") == [EXAMPLE]
    engine.dispose()


def test_job_contract():
    """
    Проверяет защиту от произвольных путей.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    with pytest.raises(ValidationError):
        server.Job(mode="demo", key="../live")
    with pytest.raises(ValidationError):
        server.Job(mode="prod")


def test_isolation():
    """
    Проверяет изоляцию обучающего контейнера.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    raw = (BASE_DIR / "compose.retraining.yaml").read_text()
    services = yaml.safe_load(raw)["services"]
    assert "docker.sock" not in raw
    assert "ports" not in services["trainer"]
    assert all(
        v.endswith(":ro") for v in services["trainer"]["volumes"] if "artifacts" in v
    )
    assert "POSTGRES_PASSWORD" not in services["airflow"]["environment"]


def test_demo_cycle(monkeypatch, tmp_path: Path):
    """
    Выполняет обучение и экспорт без Airflow, заменяя только расчет Evidently.

    Аргументы:
        - monkeypatch: изоляция приложения и подмена доли сдвига
        - tmp_path: временный реестр

    Возвращает:
        - None
    """

    if not all((ARTIFACTS_DIR / name).exists() for name in ("v3.onnx", "v3_int8.onnx")):
        pytest.skip("Необходимо выполнить этап 1")
    monkeypatch.setattr(service, "drift_report", lambda *args: 0.5)
    trainer = pipeline.Pipeline(tmp_path)
    monkeypatch.setattr(server.app.state, "pipeline", trainer, raising=False)
    initial = server.Job(mode="demo")
    decision = server.execute("plan", initial)
    assert decision["status"] == "ready"
    job = server.Job(mode="demo", key=decision["key"])
    path = tmp_path / "demo" / job.key
    training = server.execute("train", job)
    assert training["rows"] == 19200
    assert server.execute("train", job) == training
    validation = server.execute("validate", job)
    assert validation["conversion"]["rows"] == 3000

    # Поврежденный артефакт не должен попасть в итоговый реестр
    graph = path / "candidate.onnx"
    original = graph.read_bytes()
    graph.write_bytes(b"bad")
    with pytest.raises(ValueError):
        server.execute("register", job)
    assert not (path / "result.json").exists()
    graph.write_bytes(original)
    server.execute("register", job)
    first = server.summary("demo")
    assert not (path / "rows.csv").exists()
    server.execute("plan", initial)
    verify(first, server.summary("demo"))
    assert not (tmp_path / "live").exists()
    assert b"candidate_roc_auc" in server.metrics().body


def test_live_triggers(monkeypatch, tmp_path: Path):
    """
    Проверяет ожидание меток и планирование без доступа к рабочему PostgreSQL.

    Аргументы:
        - monkeypatch: подмена БД и HTTP-ответа
        - tmp_path: каталог решения

    Возвращает:
        - None
    """

    import io
    import json
    from time import time

    from ..models.dataset import FEATURE_COLUMNS, TARGET_COLUMN

    trainer = object.__new__(pipeline.Pipeline)
    trainer.root = tmp_path
    trainer.dataset = load_dataset()
    trainer.active = {"sha256": "abc"}
    report = {
        "system": {"ok": 1, "updated": time()},
        "versions": {"A": trainer.active},
        "live": {"data": 0.4},
    }
    engine = storage.connect("sqlite://")
    empty = trainer.dataset.train.iloc[:0]
    monkeypatch.setattr(
        pipeline, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(report).encode())
    )
    monkeypatch.setattr(storage, "connect", lambda: engine)
    monkeypatch.setattr(pipeline, "additions", lambda *a: empty)
    assert trainer.plan("live", False)["status"] == "await_labels"
    assert trainer.plan("live", True)["status"] == "ready"

    # Для досрочного запуска достаточно дрейфа и новой размеченной анкеты
    row = trainer.dataset.train.iloc[:1].copy()
    row.loc[:, FEATURE_COLUMNS[0]] = 123456
    row.loc[:, TARGET_COLUMN] = 0
    monkeypatch.setattr(pipeline, "additions", lambda *a: row)
    assert trainer.plan("live", False)["status"] == "ready"
    report["live"] = {}
    assert trainer.plan("live", False)["status"] == "waiting"
    report["system"]["updated"] = 0
    with pytest.raises(ValueError, match="свежей"):
        trainer.plan("live", False)
