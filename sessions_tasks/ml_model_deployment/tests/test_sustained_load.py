"""
Проверки длительной нагрузки, расчета перцентилей и сохранения отчета.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ..models import sustained_load
from ..models.dataset import DATA_PATH
from ..models.onnx_conversion import run as export_fp32
from ..models.sustained_worker import OVERFLOW, measure_sustained, percentiles
from ..models.train_model import train_model


def test_percentiles() -> None:
    """
    Проверяет границы интервалов и выход за диапазон гистограммы.

    Возвращает:
        - None
    """

    # При отсутствии успешных прогнозов нулевая задержка ввела бы в заблуждение
    counts = np.zeros(OVERFLOW + 1, dtype=np.int64)
    assert all(value is None for value in percentiles(counts).values())

    # Ровно половина наблюдений попала в первый заполненный интервал
    counts[9] = 50
    counts[99] = 45
    counts[-1] = 5

    assert percentiles(counts) == {"p50_ms": 0.001, "p95_ms": 0.01, "p99_ms": None}


def test_variability() -> None:
    """
    Сверяет выборочное стандартное отклонение и коэффициент вариации.

    Возвращает:
        - None
    """

    # Для трех повторов с шагом 10 выборочное отклонение равно 10
    rows = [
        {
            "clients": 1,
            "rps": value,
            "p99_ms": 0.02,
            "rss_sampled_peak_mib": 65.0,
            "rss_delta_mib": 0.2,
            "cpu_cores": 1,
            "errors": 0,
        }
        for value in (90, 100, 110)
    ]
    summary = sustained_load.summarize(rows)

    assert summary["rps_median"] == 100
    assert summary["rps_sample_std"] == 10
    assert summary["rps_cv_percent"] == 10

    # Если все запросы завершились ошибкой, деление на среднее невозможно
    for row in rows:
        row.update(rps=0, p99_ms=None, errors=5)

    failed = sustained_load.summarize(rows)

    assert failed["errors"] == 15
    assert failed["rps_cv_percent"] is None
    assert failed["worst_p99_ms"] is None


def test_prediction_errors() -> None:
    """
    Проверяет учет ошибок при циклическом обходе выборки одним клиентом.

    Возвращает:
        - None
    """

    def predict(batch: np.ndarray) -> np.ndarray:
        """
        Имитирует три вида ошибок после прогрева.

        Аргументы:
            - batch: номер сценария

        Возвращает:
            - np.ndarray: тестовая вероятность
        """

        match int(batch[0, 0]):
            case 0:
                return np.array([0.499999])
            case 1:
                return np.array([np.nan])
            case _:
                raise RuntimeError("Тестовая ошибка")

    # Смена класса учитывается отдельно от недопустимой вероятности
    result = measure_sustained(
        predict, np.arange(3)[:, None], np.full(3, 0.5), 0.5, 1, 0.05
    )

    assert result["requests"] == result["errors"] > 0
    assert result["exceptions"] > 0
    assert result["invalid_scores"] > 0
    assert result["class_mismatches"] > 0
    assert result["exception_types"] == ["RuntimeError"]
    assert result["rps"] == 0
    assert result["p99_ms"] is None


def test_invalid_reference() -> None:
    """
    Исключает запуск с неполным эталоном.

    Возвращает:
        - None
    """

    with pytest.raises(ValueError, match="эталонные"):
        measure_sustained(np.ravel, np.zeros((2, 1)), np.zeros(1), 0.5, 1, 1)


def test_sustained_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Проверяет изолированные запуски на реальной модели с коротким интервалом.

    Аргументы:
        - tmp_path: каталог временных моделей и результатов
        - monkeypatch: локальная подмена параметров эксперимента

    Возвращает:
        - None
    """

    # Готовим данные независимо от пользовательского каталога artifacts
    train_model(DATA_PATH, tmp_path)
    export_fp32(tmp_path)
    monkeypatch.setattr(sustained_load, "SECONDS", 0.3)
    monkeypatch.setattr(sustained_load, "REPEATS", 2)
    monkeypatch.setattr(sustained_load, "CLIENTS", (1, 4))
    report = sustained_load.run(tmp_path)

    assert report["total_errors"] == 0
    assert report["total_requests"] > 0
    assert len(report["results"]) == 4
    assert len(report["summary"]) == 2

    for row in report["results"]:
        assert row["duration_s"] >= 0.3
        assert row["rps"] == pytest.approx(row["requests"] / row["duration_s"])
        assert 0 < row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]
        assert row["rss_sampled_peak_mib"] >= row["rss_start_mib"] > 0
        assert len(row["rss_time_s_mib"]) >= 2

    # При смене графа сохраняем предыдущий завершенный эксперимент
    result = tmp_path / "sustained_load.json"
    previous = result.read_bytes()
    assert json.loads(previous)["results"] == report["results"]

    (tmp_path / "v3.onnx").write_bytes(b"invalid")

    with pytest.raises(ValueError, match="Граф"):
        sustained_load.run(tmp_path)

    assert result.read_bytes() == previous
