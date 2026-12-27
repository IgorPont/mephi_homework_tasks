"""
Обучение нейронной сети v3 для прогнозирования дефолта по кредитной карте.

Запуск из директории ml_model_deployment:
    python -m models.train_model
"""

import json
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn

from .dataset import (
    ARTIFACTS_DIR,
    DATA_PATH,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    load_dataset,
)

# Параметры обучения и ранней остановки
BATCH_SIZE = 256
MAX_EPOCHS = 50
PATIENCE = 6


class CreditScoringModel(nn.Module):
    """
    Нейронная сеть с нормализацией внутри модели для одинакового инференса.
    """

    def __init__(self) -> None:
        """
        Создает слои сети и буферы для статистик обучающей выборки.

        Возвращает:
            - None
        """

        super().__init__()
        size = len(FEATURE_COLUMNS)

        # Сохраняем статистики вместе с весами без участия в оптимизации
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("scale", torch.ones(size))

        # Применяем Dropout только при обучении
        self.layers = nn.Sequential(
            nn.Linear(size, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def logits(self, features: torch.Tensor) -> torch.Tensor:
        """
        Возвращает логиты для численно устойчивого расчета функции потерь.

        Аргументы:
            - features: тензор исходных признаков клиентов

        Возвращает:
            - torch.Tensor: логиты до применения сигмоиды
        """

        return self.layers((features - self.mean) / self.scale).squeeze(1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Возвращает вероятность дефолта для каждого клиента в пакете.

        Аргументы:
            - features: тензор исходных признаков клиентов

        Возвращает:
            - torch.Tensor: вектор вероятностей дефолта
        """

        return self.logits(features).sigmoid()


def features_tensor(frame: pd.DataFrame) -> torch.Tensor:
    """
    Восстанавливает порядок признаков независимо от порядка столбцов CSV.

    Аргументы:
        - frame: таблица с признаками клиентов

    Возвращает:
        - torch.Tensor: матрица float32 в порядке признаков модели
    """

    return torch.from_numpy(frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32))


def evaluate(target: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    """
    Рассчитывает метрики при фиксированном пороге классификации.

    Аргументы:
        - target: фактические классы дефолта
        - scores: вероятности положительного класса
        - threshold: порог отнесения клиента к классу дефолта

    Возвращает:
        - dict: ROC-AUC, Average Precision, Precision, Recall и F1
    """

    # Вероятность на границе порога относим к классу дефолта
    labels = scores >= threshold

    return {
        "roc_auc": float(roc_auc_score(target, scores)),
        "average_precision": float(average_precision_score(target, scores)),
        "precision": float(precision_score(target, labels, zero_division=0)),
        "recall": float(recall_score(target, labels, zero_division=0)),
        "f1": float(f1_score(target, labels, zero_division=0)),
    }


def fit(train: pd.DataFrame, validation: pd.DataFrame) -> tuple:
    """
    Выбирает эпоху по ROC-AUC и порог по F1 только на валидации.

    Аргументы:
        - train: обучающая выборка
        - validation: данные для выбора эпохи и порога

    Возвращает:
        - tuple: обученная сеть, порог классификации и лучшая эпоха
    """

    # Фиксируем начальные веса и порядок перемешивания пакетов
    torch.manual_seed(RANDOM_STATE)
    model = CreditScoringModel()

    # Подготавливаем признаки и целевые значения двух выборок
    x_train = features_tensor(train)
    y_train = torch.tensor(train[TARGET_COLUMN].values, dtype=torch.float32)
    x_valid = features_tensor(validation)
    y_valid = validation[TARGET_COLUMN].values

    # Исключаем влияние валидации на нормализацию признаков
    model.mean.copy_(x_train.mean(0))
    scale = x_train.std(0, correction=0)
    model.scale.copy_(torch.where(scale == 0, 1.0, scale))

    # Передаем в функцию потерь логиты до применения сигмоиды
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()

    # Начинаем отсчет эпох без улучшения после первого сохранения весов
    best_auc = -1.0
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()

        # Перемешиваем клиентов заново в каждой эпохе
        for indices in torch.randperm(len(train)).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.logits(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()

        # Отключаем Dropout для сопоставимости оценок между эпохами
        model.eval()

        with torch.inference_mode():
            scores = model(x_valid).numpy()

        auc = roc_auc_score(y_valid, scores)

        # Копируем веса отдельно, чтобы следующие эпохи их не изменили
        if auc > best_auc:
            best_epoch = epoch
            best_auc = auc
            best_state = deepcopy(model.state_dict())

        elif epoch - best_epoch >= PATIENCE:
            break

    # Восстанавливаем лучшую эпоху перед выбором порога
    model.load_state_dict(best_state)

    with torch.inference_mode():
        scores = model(x_valid).numpy()

    # Для последней точки кривой порог не определен
    precision, recall, thresholds = precision_recall_curve(y_valid, scores)

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)

    return model, float(thresholds[f1[:-1].argmax()]), best_epoch


def train_model(path: Path, output: Path) -> dict:
    """
    Сохраняет веса, контракт признаков и результат независимой оценки.

    Аргументы:
        - path: путь к исходному CSV
        - output: каталог для сохранения весов и отчета

    Возвращает:
        - dict: параметры обучения и метрики на тестовой выборке
    """

    # Ограничиваем вычисления одним потоком для воспроизводимости замеров
    torch.set_num_threads(1)
    data = load_dataset(path)

    # Оставляем тестовую выборку только для итоговой оценки
    model, threshold, epoch = fit(data.train, data.validation)

    with torch.inference_mode():
        scores = model(features_tensor(data.test)).numpy()

    # Связываем метрики с версией данных и порядком признаков
    report = {
        "model": "v3",
        "torch": str(torch.__version__),
        "seed": RANDOM_STATE,
        "features": list(FEATURE_COLUMNS),
        "sha256": data.sha256,
        "rows": [len(data.train), len(data.validation), len(data.test)],
        "epoch": epoch,
        "threshold": threshold,
        "test": evaluate(data.test[TARGET_COLUMN].values, scores, threshold),
    }

    # Сохраняем веса и параметры инференса в одном файле
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"state": model.state_dict(), "report": report}, output / "v3.pt")
    (output / "training.json").write_text(
        json.dumps(report, indent=4), encoding="utf-8"
    )

    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    print(json.dumps(train_model(args.data, args.output), indent=4))
