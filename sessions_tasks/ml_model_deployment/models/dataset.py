"""
Подготовка данных UCI Credit Card для прогноза дефолта в следующем месяце.
"""

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "UCI_Credit_Card.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
TARGET_COLUMN = "default.payment.next.month"
RANDOM_STATE = 42

# В исходной таблице первый месяц обозначен PAY_0, столбца PAY_1 нет
FEATURE_COLUMNS = (
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    *(f"PAY_{month}" for month in range(2, 7)),
    *(f"BILL_AMT{month}" for month in range(1, 7)),
    *(f"PAY_AMT{month}" for month in range(1, 7)),
)


@dataclass(frozen=True)
class Dataset:
    """
    Выборки с исходными ID в индексе для контроля пересечений.

    Аргументы:
        - train: обучающая выборка
        - validation: выборка для выбора эпохи и порога
        - test: отложенная выборка
        - sha256: контрольная сумма исходного CSV
    """

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    sha256: str


def load_dataset(path: Path = DATA_PATH) -> Dataset:
    """
    Проверяет CSV и сохраняет разбиение тестовой выборки из второй сессии.

    Аргументы:
        - path: путь к файлу UCI Credit Card

    Возвращает:
        - Dataset: три выборки и контрольная сумма файла

    Исключения:
        - ValueError при нарушении схемы или целостности данных
    """

    # Читаем файл один раз для разбора CSV и расчета контрольной суммы
    raw = path.read_bytes()
    frame = pd.read_csv(BytesIO(raw))

    # Проверяем схему и уникальность клиентов до разделения данных
    if set(frame.columns) != {"ID", TARGET_COLUMN, *FEATURE_COLUMNS}:
        raise ValueError("Состав столбцов не соответствует UCI Credit Card")

    if frame["ID"].isna().any() or not frame["ID"].is_unique:
        raise ValueError("Каждый клиент должен иметь уникальный ID")

    if set(frame[TARGET_COLUMN]) != {0, 1}:
        raise ValueError("Ожидаются оба класса дефолта 0 и 1")

    # Оставляем ID для контроля пересечений, исключая его из признаков
    frame = frame.set_index("ID")
    values = frame.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    if not np.isfinite(values).all():
        raise ValueError("В признаках обнаружены пропуски или бесконечные значения")

    # Сохраняем состав теста для сравнения с моделями v1 и v2
    development, test = train_test_split(
        frame, test_size=0.2, random_state=RANDOM_STATE, stratify=frame[TARGET_COLUMN]
    )

    # Выделяем валидацию только из оставшихся клиентов
    train, validation = train_test_split(
        development,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=development[TARGET_COLUMN],
    )

    return Dataset(train, validation, test, hashlib.sha256(raw).hexdigest())
