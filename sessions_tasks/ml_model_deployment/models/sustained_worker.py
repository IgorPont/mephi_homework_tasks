"""
Изолированный замер продолжительной нагрузки на одну сессию ONNX Runtime.
"""

import json
import sys
from array import array
from concurrent.futures import ThreadPoolExecutor, wait
from math import ceil
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns, process_time_ns

import numpy as np
import psutil

from .load_worker import WARMUP, Predictor, create_predictor

# Фиксированный размер гистограммы исключает рост памяти с числом запросов
BIN_NS = 100
OVERFLOW = 100_000
RSS_INTERVAL = 0.25


def percentiles(histogram: np.ndarray) -> dict:
    """
    Определяет верхние границы интервалов задержки методом ближайшего ранга.

    Аргументы:
        - histogram: суммарные счетчики успешных вызовов всех клиентов

    Возвращает:
        - dict: перцентили в миллисекундах или None при выходе за шкалу
    """

    cumulative = histogram.cumsum()
    count = int(cumulative[-1])
    result = {}

    # Последняя ячейка объединяет все вызовы длительностью от 10 мс
    for level in (50, 95, 99):
        index = int(np.searchsorted(cumulative, ceil(count * level / 100)))
        result[f"p{level}_ms"] = (
            (index + 1) * BIN_NS / 1e6 if count and index < OVERFLOW else None
        )

    return result


def measure_sustained(
    predict: Predictor,
    features: np.ndarray,
    expected: np.ndarray,
    threshold: float,
    clients: int,
    seconds: float,
) -> dict:
    """
    Непрерывно отправляет одиночные заявки с проверкой каждого ответа.

    Аргументы:
        - predict: общая для клиентов функция инференса
        - features: матрица признаков тестовой выборки
        - expected: последовательные прогнозы для тех же строк
        - threshold: порог дефолта
        - clients: число параллельных клиентов
        - seconds: длительность нагрузки после прогрева

    Возвращает:
        - dict: задержки, ошибки, загрузка CPU и динамика RSS
    """

    if not 1 <= clients <= len(features) or not 0 < seconds <= 3600:
        raise ValueError("Недопустимое число клиентов или время нагрузки")

    if (
        expected.shape != (len(features),)
        or not ((expected >= 0) & (expected <= 1)).all()
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Некорректные эталонные вероятности или порог")

    # Все клиенты используют один интервал измерения и независимые счетчики
    process = psutil.Process()
    clock = {}
    bins = [array("Q", [0]) * (OVERFLOW + 1) for _ in range(clients)]
    reference = expected.tolist()

    def start() -> None:
        """
        Запускает общий таймер после прогрева.

        Возвращает:
            - None
        """

        clock["rss"] = process.memory_info().rss
        clock["cpu"] = process_time_ns()
        clock["start"] = perf_counter_ns()
        clock["stop"] = clock["start"] + int(seconds * 1e9)

    barrier = Barrier(clients + 1, action=start, timeout=30)

    def serve(index: int) -> tuple:
        """
        Циклически обрабатывает свою часть выборки без пауз между вызовами.

        Аргументы:
            - index: номер клиента

        Возвращает:
            - tuple: время завершения, счетчики ошибок и типы исключений
        """

        histogram = bins[index]
        exceptions = invalid = mismatches = 0
        types = set()
        row = index

        # Сбой прогрева прерывает запуск, чтобы другие потоки не ждали таймаута
        try:
            for _ in range(WARMUP):
                predict(features[index : index + 1])
        except Exception:
            barrier.abort()
            raise

        barrier.wait()
        stop = clock["stop"]

        while perf_counter_ns() < stop:
            batch = features[row : row + 1]
            score = reference[row]
            row += clients

            if row >= len(features):
                row = index

            # В задержку входит только вызов модели, в RPS входит и проверка
            try:
                begin = perf_counter_ns()
                result = predict(batch)
                elapsed = perf_counter_ns() - begin

                if result.shape != (1,):
                    raise ValueError("Ожидается одна вероятность")

                value = float(result[0])

            except Exception as error:
                exceptions += 1
                types.add(type(error).__name__)
                continue

            # Учитываем смену класса даже при малой разнице вероятностей
            if not 0 <= value <= 1:
                invalid += 1
            elif (score >= threshold) != (value >= threshold):
                mismatches += 1
            elif abs(value - score) > 1e-5:
                invalid += 1
            else:
                histogram[min(elapsed // BIN_NS, OVERFLOW)] += 1

        return (
            perf_counter_ns(),
            process_time_ns(),
            exceptions,
            invalid,
            mismatches,
            types,
        )

    with ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(serve, i) for i in range(clients)]
        barrier.wait()
        samples = [[0.0, clock["rss"] / 2**20]]

        # Храним временной ряд до вычисления статистик, пока все буферы выделены
        while True:
            pending = wait(futures, timeout=RSS_INTERVAL).not_done
            time_s = (perf_counter_ns() - clock["start"]) / 1e9
            samples.append([round(time_s, 4), process.memory_info().rss / 2**20])

            if not pending:
                break

        end, cpu, exceptions, invalid, mismatches, types = zip(
            *(future.result() for future in futures), strict=True
        )

    # Суммируем гистограммы вместо усреднения перцентилей отдельных клиентов
    histogram = np.sum(bins, axis=0)
    success = int(histogram.sum())
    errors = sum(exceptions) + sum(invalid) + sum(mismatches)
    duration = max(end) - clock["start"]
    rss = [sample[1] for sample in samples]

    return {
        "clients": clients,
        "duration_s": duration / 1e9,
        "requests": success + errors,
        "errors": errors,
        "exceptions": sum(exceptions),
        "exception_types": sorted(set().union(*types)),
        "invalid_scores": sum(invalid),
        "class_mismatches": sum(mismatches),
        "rps": success * 1e9 / duration,
        **percentiles(histogram),
        "latency_overflow": int(histogram[-1]),
        "cpu_cores": (max(cpu) - clock["cpu"]) / duration,
        "rss_start_mib": rss[0],
        "rss_end_mib": rss[-1],
        "rss_delta_mib": rss[-1] - rss[0],
        "rss_sampled_peak_mib": max(rss),
        "rss_time_s_mib": samples,
    }


if __name__ == "__main__":
    config = json.loads(sys.argv[1])
    predictor = create_predictor(Path(config["model"]), 1)

    with np.load(config["inputs"]) as arrays:
        result = measure_sustained(
            predictor,
            arrays["features"],
            arrays["expected"],
            config["threshold"],
            config["clients"],
            config["seconds"],
        )

    print(json.dumps(result, allow_nan=False))
