"""Входной контракт UCI и выполнение проверенного графа ONNX FP32."""

import hashlib
import json
from pathlib import Path
from typing import Annotated

import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, ConfigDict, Field, field_validator

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
MAX_BATCH = 256
Delay = Annotated[int, Field(ge=-2, le=9)]
Balance = Annotated[int, Field(ge=-100000000, le=100000000)]
Payment = Annotated[int, Field(ge=0, le=100000000)]


class Application(BaseModel):
    """
    Проверяет 23 признака в исходной шкале UCI.

    Аргументы:
        - LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE: профиль и лимит
        - PAY_0, PAY_2 ... PAY_6: коды состояния платежей
        - BILL_AMT1 ... BILL_AMT6: суммы счетов, включая переплату
        - PAY_AMT1 ... PAY_AMT6: суммы платежей

    Возвращает:
        - Объект заявки без ID клиента и целевого признака
    """

    model_config = ConfigDict(extra="forbid", strict=True)
    LIMIT_BAL: int = Field(gt=0, le=100000000)
    SEX: int = Field(ge=1, le=2)
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=120)

    # В исходной схеме первый столбец обозначен PAY_0
    PAY_0: Delay
    PAY_2: Delay
    PAY_3: Delay
    PAY_4: Delay
    PAY_5: Delay
    PAY_6: Delay

    BILL_AMT1: Balance
    BILL_AMT2: Balance
    BILL_AMT3: Balance
    BILL_AMT4: Balance
    BILL_AMT5: Balance
    BILL_AMT6: Balance

    PAY_AMT1: Payment
    PAY_AMT2: Payment
    PAY_AMT3: Payment
    PAY_AMT4: Payment
    PAY_AMT5: Payment
    PAY_AMT6: Payment

    @field_validator("*", mode="before")
    @classmethod
    def normalize_integer(cls, value: object) -> object:
        """
        Принимает целые значения UCI, записанные как 20000.0.

        Аргументы:
            - value: значение поля до проверки типа

        Возвращает:
            - Целое число без округления или исходное значение для валидации
        """

        if isinstance(value, float) and value.is_integer() and abs(value) <= 100000000:
            return int(value)
        return value


class Scorer:
    """
    Хранит общую CPU-сессию и параметры проверенного экспорта v3.

    Аргументы:
        - directory: каталог файла модели и отчета конвертации

    Возвращает:
        - Готовый к одиночным и пакетным вызовам объект
    """

    def __init__(self, directory: Path = ARTIFACTS) -> None:
        """
        Загружает граф и проверяет соответствие контракту API.

        Аргументы:
            - directory: каталог артефактов

        Возвращает:
            - None
        """

        # Загружаем в сессию те же байты, для которых проверена сумма
        meta = json.loads(
            (directory / "validation_onnx.json").read_text(encoding="utf-8")
        )
        graph = (directory / "v3.onnx").read_bytes()
        digest = hashlib.sha256(graph).hexdigest()
        if (
            digest != meta["onnx_sha256"]
            or meta["features"] != list(Application.model_fields)
            or meta["model"] != "v3"
            or not 0 < meta["threshold"] < 1
        ):
            raise ValueError("Модель не соответствует отчету конвертации")

        # Нормализация и sigmoid уже включены в граф
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            graph, options, providers=["CPUExecutionProvider"]
        )
        self.info = {
            key: meta[key] for key in ("model", "features", "onnx_sha256", "threshold")
        }
        self.info.update(runtime=ort.__version__, precision="FP32", max_batch=MAX_BATCH)
        self.predict([Application.model_validate(EXAMPLE)])

    def predict(self, items: list[Application]) -> list[float]:
        """
        Обрабатывает весь пакет за один вызов ONNX Runtime.

        Аргументы:
            - items: проверенные заявки в порядке поступления

        Возвращает:
            - Вероятности дефолта в исходном порядке
        """

        # Порядок полей входного JSON может отличаться от порядка модели
        matrix = np.asarray(
            [[getattr(row, key) for key in self.info["features"]] for row in items],
            dtype=np.float32,
        )
        values = self.session.run(["probability"], {"features": matrix})[0]
        if values.shape != (len(items),) or not np.all((values >= 0) & (values <= 1)):
            raise ValueError("Некорректный выход модели")
        return values.tolist()


# Синтетическая заявка используется для прогрева и примера Swagger
EXAMPLE = dict(
    zip(
        Application.model_fields,
        [
            120000,
            2,
            2,
            1,
            36,
            0,
            0,
            0,
            0,
            0,
            0,
            42000,
            38000,
            33000,
            31000,
            29000,
            23000,
            5000,
            4500,
            4000,
            4000,
            3500,
            3500,
        ],
        strict=True,
    )
)
