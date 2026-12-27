"""Проверки изоляции экспериментов и контроля качества."""

from uuid import UUID

import pandas as pd
import pytest
import yaml

from ..api import storage
from ..api.scoring import EXAMPLE, Application
from ..drift import service
from ..drift.analysis import LIMITS, assign, compare, quality, registry
from ..models.dataset import ARTIFACTS_DIR, BASE_DIR, TARGET_COLUMN, load_dataset


def test_missing_labels():
    """
    Исключает ложные выводы при недостатке фактических исходов.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    for labels in ([], [None] * 300, [0] * 300, [0, 1] * 99, [1] * 181 + [0] * 19):
        frame = pd.DataFrame({TARGET_COLUMN: labels})
        assert quality(frame, 0.5) == {"labels": frame[TARGET_COLUMN].count()}


def test_inverted():
    """
    Проверяет смену зависимости при неизменных признаках.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    frame = pd.DataFrame({"score": [0.05, 0.8] * 150, TARGET_COLUMN: [0, 1] * 150})
    assert compare(frame, frame, 0.5)["concept"] == 0
    changed = frame.copy()
    changed[TARGET_COLUMN] = 1 - frame[TARGET_COLUMN]
    result = compare(frame, changed, 0.5)
    assert result["concept"] == result["decay"] == 1


def test_routing():
    """
    Проверяет закрепление участника и доступность обеих групп.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    keys = [str(UUID(int=i)) for i in range(1000)]
    arms = list(map(assign, keys))
    assert 400 < arms.count("A") < 600
    assert list(map(assign, reversed(keys))) == arms[::-1]


def test_empty_window():
    """
    Проверяет отсутствие фиктивных замеров на пустой БД.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    engine = storage.connect("sqlite://")
    storage.metadata.create_all(engine)
    versions = {"A": {"sha256": "abc", "threshold": 0.5}}
    assert service.live(engine, versions, None, None, None) == {
        "labels": 0,
        "features": 0,
        "rows": 0,
    }
    engine.dispose()


def test_rules():
    """
    Запрещает отправку уведомлений из сценариев демонстрации.

    Аргументы:
        - Нет

    Возвращает:
        - None
    """

    rules = yaml.safe_load((BASE_DIR / "monitoring/prometheus/alerts.yml").read_text())
    group = next(g for g in rules["groups"] if g["name"] == "scoring_quality")
    for key, limit in LIMITS.items():
        expression = next(
            r["expr"] for r in group["rules"] if f'measure="{key}"' in r["expr"]
        )
        assert 'scenario="live"' in expression
        assert float(expression.split(">=")[1]) == limit


def test_versions(tmp_path, monkeypatch):
    """
    Проверяет реальные графы, изоляцию тени и защиту от подмены.

    Аргументы:
        - tmp_path: каталог временного реестра
        - monkeypatch: временное окружение и состояние сервиса

    Возвращает:
        - None
    """

    if not all((ARTIFACTS_DIR / name).exists() for name in ("v3.onnx", "v3_int8.onnx")):
        pytest.skip("Необходимо выполнить этап 1")
    dataset = load_dataset()
    versions = registry(ARTIFACTS_DIR, dataset.sha256)
    monkeypatch.setattr(service.app.state, "versions", versions, raising=False)
    sample = dataset.test.iloc[:1000]
    result = service.experiment(sample, versions)
    assert result["A"]["labels"] + result["B"]["labels"] == 1000
    assert result["shadow"]["pairs"] == 1000
    assert result["shadow"]["mae"] < 0.01
    row = Application(**EXAMPLE)
    user = UUID(int=42)
    assert service.route(user, row) == service.route(user, row)

    # Контрольный запрос сохраняется только основным API
    engine = storage.connect("sqlite://")
    storage.metadata.create_all(engine)
    monkeypatch.setenv("STORE_FEATURES", "true")
    info = {"model": "v3", "onnx_sha256": versions["A"]["sha256"], "threshold": 0.25}
    storage.save(engine, "x", "z", [EXAMPLE], [0.2], info, 1)
    window = service.live(engine, versions, None, None, None)
    assert window["pairs"] == 1 and window["labels"] == 0
    assert len(service.history(engine, info["onnx_sha256"])) == 1
    engine.dispose()

    # Отчет остается исходным, а байты кандидата меняются
    for name in ("validation_onnx.json", "validation_int8.json", "v3.onnx"):
        (tmp_path / name).write_bytes((ARTIFACTS_DIR / name).read_bytes())
    (tmp_path / "v3_int8.onnx").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Изменен граф"):
        registry(tmp_path, dataset.sha256)


def test_dashboard_and_demo(monkeypatch, tmp_path):
    """
    Проверяет сценарии с подменой контейнерного расчета Evidently.

    Аргументы:
        - monkeypatch: временная подмена метрик и расчета вероятностей
        - tmp_path: каталог тестовых отчетов

    Возвращает:
        - None
    """

    sample = load_dataset().test.copy()
    sample["score"] = 0.1 + 0.7 * sample[TARGET_COLUMN]
    reference = sample.iloc[:3000]
    sample = sample.iloc[3000:]
    versions = {"A": {"threshold": 0.5}, "B": {"threshold": 0.5}}
    monkeypatch.setattr(service, "predict", lambda model, frame: frame.score.to_numpy())
    monkeypatch.setattr(
        service,
        "drift_report",
        lambda train, frame, path: float((frame.PAY_0 >= 5).mean()),
    )
    example = service.demo(reference, reference, sample, versions, tmp_path)
    assert example["inverted"]["decay"] == 1
    assert example["shift"]["data"] == 1
    assert example["stable"]["data"] < 0.3
    assert example["shadow"]["disagreement"] == 0

    # Показатели демонстрации не должны создавать серии рабочего окна
    monkeypatch.setattr(service.app.state, "snapshot", example, raising=False)
    body = service.metrics().body.decode()
    assert 'scenario="live"' not in body
    assert 'scenario="inverted"' in body
