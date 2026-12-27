"""
Проверки конкурентной обработки заявок и формирования отчета о нагрузке.
"""

from pathlib import Path

import numpy as np
import pytest

from ..models import load_test
from ..models.dataset import DATA_PATH
from ..models.load_worker import measure_load
from ..models.onnx_conversion import run as export_fp32
from ..models.quantization import run as export_int8
from ..models.train_model import train_model


@pytest.mark.parametrize("clients", [1, 4, 16])
def test_load_distribution(clients: int) -> None:
    """
    Проверяет распределение запросов с остатком между клиентами.

    Аргументы:
        - clients: число параллельных клиентов

    Возвращает:
        - None
    """

    # Разные вероятности позволяют обнаружить нарушение порядка ответов
    expected = np.linspace(0, 1, 37)
    report = measure_load(np.ravel, expected[:, None], expected, clients, 0.5)

    assert report["requests"] == 37
    assert report["errors"] == 0
    assert report["rps"] > 0
    assert report["rss_sampled_peak_mib"] >= report["rss_start_mib"] > 0
    assert 0 <= report["p50_ms"] <= report["p95_ms"] <= report["p99_ms"]


def test_invalid_responses() -> None:
    """
    Проверяет учет ошибок при отсутствии успешных прогнозов.

    Возвращает:
        - None
    """

    def predict(batch: np.ndarray) -> np.ndarray:
        """
        Имитирует ошибки модели после успешного прогрева.

        Аргументы:
            - batch: номер сценария

        Возвращает:
            - np.ndarray: тестовый ответ
        """

        match int(batch[0, 0]):
            case 0:
                return np.array([0.499999])
            case 1:
                return np.array([np.nan])
            case 2:
                return np.zeros((1, 1))
            case _:
                raise RuntimeError("Ошибка инференса")

    # Первое значение меняет класс при погрешности меньше допуска
    report = measure_load(predict, np.arange(4)[:, None], np.full(4, 0.5), 1, 0.5)

    assert report["errors"] == 4
    assert report["class_mismatches"] == 1
    assert report["exceptions"] == 2
    assert report["exception_types"] == ["RuntimeError", "ValueError"]
    assert report["rps"] == 0
    assert report["p99_ms"] is None


def test_load_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Запускает по одному изолированному процессу для каждой модели.

    Аргументы:
        - tmp_path: каталог временных артефактов
        - monkeypatch: временное ограничение матрицы тестирования

    Возвращает:
        - None
    """

    # Создаем все артефакты без обращения к результатам разработчика
    train_model(DATA_PATH, tmp_path)
    export_fp32(tmp_path)
    export_int8(tmp_path)

    monkeypatch.setattr(load_test, "THREADS", (1,))
    monkeypatch.setattr(load_test, "CLIENTS", (2,))
    report = load_test.run(tmp_path)

    assert report["total_errors"] == 0
    assert len(report["results"]) == 3
    assert all(row["requests"] == 12000 for row in report["results"])

    # Поврежденный артефакт не должен затереть последний полный отчет
    result = tmp_path / "load_test.json"
    previous = result.read_bytes()
    (tmp_path / "v3_int8.onnx").write_bytes(b"invalid")

    with pytest.raises(ValueError, match="соответствие"):
        load_test.run(tmp_path)

    assert result.read_bytes() == previous
