"""
Замер времени инференса v3 на CPU и доступных GPU.

Запуск из директории ml_model_deployment:
    python -m models.benchmark
"""

import json
import platform
from collections.abc import Callable
from time import perf_counter_ns

import numpy as np
import torch

from .dataset import ARTIFACTS_DIR, FEATURE_COLUMNS, load_dataset
from .train_model import CreditScoringModel, features_tensor

# Единые параметры сравнения устройств и форматов модели
WARMUP = 30
REPEATS = 500
BATCH_SIZES = (1, 32, 256)


def measure(predict: Callable, batch: np.ndarray) -> dict:
    """
    Измеряет полную задержку от массива на CPU до получения ответа на CPU.

    Аргументы:
        - predict: функция получения вероятностей дефолта
        - batch: матрица входных данных для одного вызова

    Возвращает:
        - dict: размер пакета, перцентили задержки и число строк в секунду
    """

    # Исключаем из замеров накладные расходы первых вызовов
    for _ in range(WARMUP):
        predict(batch)

    # Измеряем задержку каждого вызова отдельно для расчета перцентилей
    timings = []

    for _ in range(REPEATS):
        start = perf_counter_ns()
        predict(batch)
        timings.append(perf_counter_ns() - start)

    return {
        "batch": len(batch),
        "p50_ms": float(np.percentile(timings, 50) / 1e6),
        "p95_ms": float(np.percentile(timings, 95) / 1e6),
        "p99_ms": float(np.percentile(timings, 99) / 1e6),
        "rows_per_second": len(batch) * REPEATS * 1e9 / sum(timings),
    }


@torch.inference_mode()
def benchmark() -> dict:
    """
    Сверяет прогнозы устройств и замеряет последовательные вызовы модели.

    Возвращает:
        - dict: параметры окружения и результаты по устройствам
    """

    # Ограничиваем вычисления одним потоком для воспроизводимости замеров
    torch.set_num_threads(1)
    data = load_dataset()

    # Восстанавливаем только веса и метаданные модели
    checkpoint = torch.load(ARTIFACTS_DIR / "v3.pt", weights_only=True)
    metadata = checkpoint["report"]

    # Исключаем сравнение результатов на другой версии данных
    if metadata["sha256"] != data.sha256 or metadata["features"] != list(
        FEATURE_COLUMNS
    ):
        raise ValueError("Данные или порядок признаков изменились после обучения")

    model = CreditScoringModel().eval()
    model.load_state_dict(checkpoint["state"])
    features = features_tensor(data.test).contiguous()

    # Используем прогнозы CPU как эталон для проверки ускорителей
    reference = model(features).numpy()

    # Отмечаем недоступные устройства отдельно от результатов замеров
    devices = {
        "cpu": True,
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
    }
    results = {}

    for device, available in devices.items():
        if not available:
            results[device] = {"status": "unavailable"}
            continue

        model.to(device)

        def predict(batch: np.ndarray, target: str = device) -> np.ndarray:
            """
            Копирование результата на CPU завершает вычисления на GPU.

            Аргументы:
                - batch: матрица признаков на CPU
                - target: устройство для выполнения инференса

            Возвращает:
                - np.ndarray: вероятности дефолта на CPU
            """

            return model(torch.from_numpy(batch).to(target)).cpu().numpy()

        # Проверяем эквивалентность прогнозов перед измерением скорости
        np.testing.assert_allclose(
            predict(features.numpy()), reference, atol=1e-5, rtol=1e-4
        )
        results[device] = [
            measure(predict, features[:size].numpy()) for size in BATCH_SIZES
        ]

    return {
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "warmup": WARMUP,
        "repeats": REPEATS,
        "results": results,
    }


if __name__ == "__main__":
    report = json.dumps(benchmark(), indent=4)
    (ARTIFACTS_DIR / "benchmark_torch.json").write_text(report, encoding="utf-8")
    print(report)
