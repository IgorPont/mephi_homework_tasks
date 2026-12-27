"""
Проверки подготовки выборок и воспроизводимости модели v3.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import train_test_split

from ..models.dataset import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN, load_dataset
from ..models.train_model import CreditScoringModel, features_tensor, train_model


def test_split_matches_previous_session() -> None:
    """
    Проверяет состав теста второй сессии и отсутствие общих клиентов.

    Возвращает:
        - None
    """

    frame = pd.read_csv(DATA_PATH)

    # Воспроизводим исходное разбиение из второй сессии
    _, expected = train_test_split(
        frame, test_size=0.2, random_state=42, stratify=frame[TARGET_COLUMN]
    )

    data = load_dataset()
    assert data.test.index.tolist() == expected["ID"].tolist()

    # Проверяем полноту выборок и отсутствие повторов ID
    combined = pd.concat([data.train, data.validation, data.test])
    assert combined.index.is_unique
    assert set(combined.index) == set(frame["ID"])


@pytest.mark.parametrize("column", ["AGE", "ID", TARGET_COLUMN, "PAY_0"])
def test_invalid_dataset(tmp_path: Path, column: str) -> None:
    """
    Отклоняет пропуски, дубли ID, неверную цель и отсутствие признака.

    Аргументы:
        - tmp_path: временный каталог pytest
        - column: столбец для имитации ошибки

    Возвращает:
        - None
    """

    frame = pd.read_csv(DATA_PATH, nrows=100)

    # Имитируем одно нарушение контракта данных за запуск
    if column == "PAY_0":
        frame = frame.drop(columns=column)
    else:
        frame.loc[0, column] = {
            "AGE": np.nan,
            "ID": frame.loc[1, "ID"],
            TARGET_COLUMN: 2,
        }[column]

    path = tmp_path / "invalid.csv"
    frame.to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_dataset(path)


def test_features_order() -> None:
    """
    Исключает попадание целевой переменной и ID в признаки.

    Возвращает:
        - None
    """

    frame = pd.read_csv(DATA_PATH, nrows=3)

    # Исключаем идентификатор клиента и целевую переменную
    expected = frame.drop(columns=["ID", TARGET_COLUMN])
    assert tuple(expected.columns) == FEATURE_COLUMNS
    np.testing.assert_array_equal(
        features_tensor(frame.iloc[:, ::-1]).numpy(), expected.values
    )


def test_reproducibility(tmp_path: Path) -> None:
    """
    Сверяет два обучения и прогнозы после восстановления весов.

    Аргументы:
        - tmp_path: каталог для двух независимых запусков

    Возвращает:
        - None
    """

    # Сравниваем два независимых запуска с одинаковым seed
    first = train_model(DATA_PATH, tmp_path / "first")
    second = train_model(DATA_PATH, tmp_path / "second")
    assert first == second

    data = load_dataset()
    model = CreditScoringModel().eval()

    # Восстанавливаем только веса и метаданные модели
    checkpoint = torch.load(tmp_path / "first/v3.pt", weights_only=True)
    model.load_state_dict(checkpoint["state"])
    assert checkpoint["report"] == first

    # Проверяем, что нормализация учитывает только обучающую выборку
    torch.testing.assert_close(model.mean, features_tensor(data.train).mean(0))

    with torch.inference_mode():
        # Сверяем прогноз одного клиента отдельно и в составе пакета
        batch = features_tensor(data.test.iloc[:32])
        scores = model(batch)

        assert scores.shape == (32,)
        assert ((scores >= 0) & (scores <= 1)).all()

        torch.testing.assert_close(model(batch[:1]), scores[:1])

    assert first["test"]["roc_auc"] > 0.70


def test_benchmark() -> None:
    """
    Проверяет порядок перцентилей и единицу пропускной способности.

    Возвращает:
        - None
    """

    from ..models.benchmark import measure

    # Проверяем расчет статистики независимо от скорости сети
    result = measure(np.copy, np.zeros((32, 23)))

    assert result["batch"] == 32
    assert 0 < result["p50_ms"] <= result["p95_ms"] <= result["p99_ms"]
    assert result["rows_per_second"] > 0
