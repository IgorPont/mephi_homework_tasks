"""
Проверки экспорта, допустимой погрешности и решений около порога.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from ..models.dataset import DATA_PATH, FEATURE_COLUMNS
from ..models.onnx_conversion import compare_scores, run
from ..models.train_model import CreditScoringModel, train_model


@pytest.mark.parametrize(
    "actual",
    [
        [0.2, 0.499999],
        [0.21, 0.5],
        [np.nan, 0.5],
        [np.inf, 0.5],
        [-0.1, 0.5],
        [0.2, 1.1],
        [[0.2], [0.5]],
        [],
    ],
)
def test_invalid_scores(actual: list) -> None:
    """
    Отклоняет неверные вероятности, форму и смену решения около порога.

    Аргументы:
        - actual: проверяемый результат инференса

    Возвращает:
        - None
    """

    # Значение ровно на пороге относится к положительному классу
    with pytest.raises(ValueError):
        compare_scores(np.array([0.2, 0.5]), np.asarray(actual), 0.5)


def test_close_scores() -> None:
    """
    Проверяет допустимое округление FP32 без изменения класса.

    Возвращает:
        - None
    """

    report = compare_scores(np.array([0.2, 0.5]), np.array([0.200001, 0.5]), 0.5)

    assert report["class_mismatches"] == 0
    assert report["max_abs_error"] == pytest.approx(1e-6)


def test_dynamic_batch() -> None:
    """
    Проверяет динамический размер пакета до преобразования графа в ONNX.

    Возвращает:
        - None
    """

    # Размер при экспорте отличается от проверяемых размеров
    model = CreditScoringModel().eval()
    features = torch.randn(256, len(FEATURE_COLUMNS))
    graph = torch.export.export(
        model, (features[:8],), dynamic_shapes=({0: torch.export.Dim("batch")},)
    ).module()

    for size in (1, 32, 256):
        batch = features[:size]
        torch.testing.assert_close(graph(batch), model(batch))


def test_onnx_roundtrip(tmp_path: Path) -> None:
    """
    Проверяет экспорт и повторное чтение графа на всем тесте.

    Аргументы:
        - tmp_path: изолированный каталог артефактов pytest

    Возвращает:
        - None
    """

    # Тест не использует локальные веса разработчика
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnxscript")
    train_model(DATA_PATH, tmp_path)
    report = run(tmp_path)

    assert report["comparison"]["rows"] == 6000
    assert report["comparison"]["class_mismatches"] == 0
    assert [row["comparison"]["rows"] for row in report["batches"]] == [1, 32, 256]

    # Повторная сверка не должна менять файл модели
    repeated = run(tmp_path, validate_only=True)

    assert report["onnx_sha256"] == repeated["onnx_sha256"]
    assert report["comparison"] == repeated["comparison"]
