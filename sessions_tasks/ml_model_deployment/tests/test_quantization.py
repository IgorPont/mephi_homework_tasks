"""
Проверки качества, воспроизводимости и целостности артефактов INT8.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from ..models.dataset import DATA_PATH
from ..models.onnx_conversion import run as export_fp32
from ..models.quantization import compare, run
from ..models.train_model import train_model


@pytest.mark.parametrize(
    "scores", [[np.nan, 0.8], [-0.1, 0.9], [0.2, 1.1], [[0.1], [0.9]]]
)
def test_invalid_probabilities(scores: list) -> None:
    """
    Проверяет защиту от некорректного результата инференса.

    Аргументы:
        - scores: вероятности с ошибкой диапазона или размерности

    Возвращает:
        - None
    """

    with pytest.raises(ValueError, match="вероятность"):
        compare(np.array([0, 1]), np.array([0.1, 0.9]), np.asarray(scores), 0.5)


def test_decision_changes() -> None:
    """
    Выявляет смену решения около порога при малой средней ошибке.

    Возвращает:
        - None
    """

    # При равенстве порогу заявка относится к положительному классу
    target = np.array([0, 1, 0, 1])
    before = np.array([0.4999, 0.5, 0.1, 0.9])
    after = np.array([0.5, 0.4999, 0.1, 0.9])
    report = compare(target, before, after, 0.5)

    assert report["zero_to_one"] == report["one_to_zero"] == 1
    assert report["class_mismatches"] == 2
    assert "mismatch_rate" in report["violations"]
    assert "mean_abs_error" not in report["violations"]


def test_quantization(tmp_path: Path) -> None:
    """
    Проверяет полный цикл от обучения до повторной валидации INT8.

    Аргументы:
        - tmp_path: каталог временных моделей и отчетов

    Возвращает:
        - None
    """

    # Интеграционный тест не зависит от локальных артефактов
    train_model(DATA_PATH, tmp_path)
    export_fp32(tmp_path)
    source = tmp_path / "v3.onnx"
    original = source.read_bytes()
    report = run(tmp_path)

    assert report["quantized_layers"] == 3
    assert report["int8_bytes"] < report["fp32_bytes"]
    assert report["quality_passed"]
    assert [row["batch"] for row in report["batches"]] == [1, 32, 256]

    # Контролируем обработку остатка пакета и подсчет переходов
    for row in report["batches"]:
        assert row["validation"]["rows"] == 4800
        test = row["test"]
        assert test["rows"] == 6000
        assert test["class_mismatches"] == test["zero_to_one"] + test["one_to_zero"]

    assert report["batches"][0]["test"]["int8_vs_single"]["class_mismatches"] == 0

    # Повторный запуск может изменить время, но не метрики качества
    repeated = run(tmp_path, validate_only=True)

    assert repeated["int8_sha256"] == report["int8_sha256"]
    assert repeated["batches"][0]["test"] == report["batches"][0]["test"]
    assert source.read_bytes() == original

    # Ошибка проверки не должна перезаписать предыдущий отчет
    result = tmp_path / "validation_int8.json"
    candidate = tmp_path / "v3_int8.onnx"
    candidate.write_bytes(b"invalid")

    with pytest.raises(ValueError, match="INT8"):
        run(tmp_path, validate_only=True)

    assert json.loads(result.read_text(encoding="utf-8")) == repeated

    source.write_bytes(b"invalid")

    with pytest.raises(ValueError, match="FP32"):
        run(tmp_path)

    assert candidate.read_bytes() == b"invalid"
