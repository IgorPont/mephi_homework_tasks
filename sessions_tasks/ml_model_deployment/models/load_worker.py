"""
Изолированный замер одиночного инференса с общим экземпляром модели.
"""

import json
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from threading import Barrier
from time import perf_counter_ns, process_time_ns

import numpy as np
import psutil

WARMUP = 30
SAMPLE_SECONDS = 0.01
Predictor = Callable[[np.ndarray], np.ndarray]


def create_predictor(path: Path, threads: int) -> Predictor:
    """
    Загружает только библиотеки выбранной модели для корректного учета RSS.

    Аргументы:
        - path: путь к весам PyTorch или графу ONNX
        - threads: число потоков для выполнения одной операции

    Возвращает:
        - Predictor: функция инференса на CPU
    """

    if path.suffix == ".pt":
        import torch

        from .train_model import CreditScoringModel

        # Запрещаем параллельный запуск независимых операций графа
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        model = CreditScoringModel().eval()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state"])

        @torch.inference_mode()
        def predict_torch(batch: np.ndarray) -> np.ndarray:
            """
            Включает режим инференса в каждом вызывающем потоке.

            Аргументы:
                - batch: матрица признаков

            Возвращает:
                - np.ndarray: вероятности дефолта
            """

            return model(torch.from_numpy(batch)).numpy()

        return predict_torch

    import onnxruntime as ort

    # Все клиенты используют одну сессию с общим пулом потоков
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    def predict_onnx(batch: np.ndarray) -> np.ndarray:
        """
        Выполняет один вызов ONNX Runtime.

        Аргументы:
            - batch: матрица признаков

        Возвращает:
            - np.ndarray: вероятности дефолта
        """

        return session.run(["probability"], {"features": batch})[0]

    return predict_onnx


def measure_load(
    predict: Predictor,
    features: np.ndarray,
    expected: np.ndarray,
    clients: int,
    threshold: float,
) -> dict:
    """
    Запускает клиентов без пауз и проверяет каждый ответ по индексу строки.

    Аргументы:
        - predict: общий экземпляр функции инференса
        - features: признаки в порядке запросов
        - expected: последовательные прогнозы для тех же строк
        - clients: число конкурентных клиентов
        - threshold: порог дефолта

    Возвращает:
        - dict: задержки успешных вызовов, ошибки и ресурсы процесса
    """

    count = len(features)

    if not 1 <= clients <= count or expected.shape != (count,):
        raise ValueError("Проверьте число клиентов и размер эталона")

    # Каждый клиент записывает результат в свою часть массивов
    timings = np.zeros(count, dtype=np.int64)
    scores = np.full(count, np.nan, dtype=np.float64)
    failures = np.zeros(count, dtype=bool)
    process = psutil.Process()
    started = {}

    def start_timer() -> None:
        """
        Фиксирует начало замера после прогрева всех клиентов.

        Возвращает:
            - None
        """

        started["rss"] = process.memory_info().rss
        started["cpu"] = process_time_ns()
        started["wall"] = perf_counter_ns()

    barrier = Barrier(clients + 1, action=start_timer, timeout=30)

    def serve(index: int) -> tuple[int, int, set[str]]:
        """
        Отправляет следующий запрос сразу после получения ответа.

        Аргументы:
            - index: номер клиента

        Возвращает:
            - tuple: время завершения, процессорное время и типы ошибок
        """

        error_types = set()

        # Подготовка потоков и прогрев не входят в измеряемый интервал
        for _ in range(WARMUP):
            predict(features[index : index + 1])

        barrier.wait()

        for i in range(index, count, clients):
            batch = features[i : i + 1]
            start = perf_counter_ns()

            try:
                result = predict(batch)
                timings[i] = perf_counter_ns() - start

                if result.shape != (1,):
                    raise ValueError("Ожидается одна вероятность")

                scores[i] = result[0]

            except Exception as error:
                # Учитываем сбой и продолжаем нагрузку без повторной отправки
                failures[i] = True
                error_types.add(type(error).__name__)

        return perf_counter_ns(), process_time_ns(), error_types

    with ThreadPoolExecutor(max_workers=clients) as pool:
        futures = [pool.submit(serve, i) for i in range(clients)]
        barrier.wait()
        peak = started["rss"]

        # RSS измеряется во время нагрузки до расчета статистики
        while True:
            pending = wait(futures, timeout=SAMPLE_SECONDS).not_done
            peak = max(peak, process.memory_info().rss)

            if not pending:
                break

        end, cpu, errors = zip(*(future.result() for future in futures), strict=True)

    # Отдельно выявляем смену класса около порога при малой погрешности
    valid = (scores >= 0) & (scores <= 1)
    close = np.isclose(scores, expected, rtol=0, atol=1e-5)
    same_class = (scores >= threshold) == (expected >= threshold)
    success = ~failures & valid & close & same_class
    completed = int(success.sum())
    elapsed = max(end) - started["wall"]
    cpu_cores = (max(cpu) - started["cpu"]) / elapsed

    # Без успешных ответов перцентили не определены
    latency = [None] * 3

    if completed:
        latency = (np.percentile(timings[success], [50, 95, 99]) / 1e6).tolist()

    return {
        "clients": clients,
        "requests": count,
        "errors": count - completed,
        "exceptions": int(failures.sum()),
        "exception_types": sorted(set().union(*errors)),
        "class_mismatches": int((~failures & valid & ~same_class).sum()),
        "duration_s": elapsed / 1e9,
        "rps": completed * 1e9 / elapsed,
        "p50_ms": latency[0],
        "p95_ms": latency[1],
        "p99_ms": latency[2],
        "cpu_cores": cpu_cores,
        "cpu_percent": cpu_cores * 100,
        "rss_start_mib": started["rss"] / 2**20,
        "rss_sampled_peak_mib": peak / 2**20,
    }


if __name__ == "__main__":
    # Эталон передается отдельно, чтобы не загружать другие модели в процесс
    config = json.loads(sys.argv[1])
    predictor = create_predictor(Path(config["path"]), config["threads"])

    with np.load(config["data"]) as arrays:
        result = measure_load(
            predictor,
            arrays["features"],
            arrays[config["model"]],
            config["clients"],
            config["threshold"],
        )

    print(json.dumps(result, allow_nan=False))
