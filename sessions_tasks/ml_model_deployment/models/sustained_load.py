"""
Продолжительное тестирование ONNX FP32 на CPU без HTTP.

Запуск из директории ml_model_deployment:
    python -m models.sustained_load
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import psutil

from .dataset import ARTIFACTS_DIR, FEATURE_COLUMNS, load_dataset
from .load_worker import WARMUP, create_predictor
from .sustained_worker import BIN_NS, OVERFLOW, RSS_INTERVAL

CLIENTS = (1, 4, 8, 16)
SECONDS = 30
REPEATS = 3


def summarize(rows: list[dict]) -> dict:
    """
    Оценивает разброс пропускной способности между повторами.

    Аргументы:
        - rows: результаты запусков с одинаковым числом клиентов

    Возвращает:
        - dict: статистика RPS, наибольшая задержка P99 и замеры памяти
    """

    rates = [row["rps"] for row in rows]
    average = mean(rates)
    deviation = stdev(rates)
    latency = [row["p99_ms"] for row in rows]

    # Если перцентиль вышел за шкалу хотя бы раз, максимум неизвестен
    return {
        "clients": rows[0]["clients"],
        "rps_min": min(rates),
        "rps_median": median(rates),
        "rps_max": max(rates),
        "rps_mean": average,
        "rps_sample_std": deviation,
        "rps_cv_percent": 100 * deviation / average if average else None,
        "worst_p99_ms": max(latency) if None not in latency else None,
        "rss_peak_mib": max(row["rss_sampled_peak_mib"] for row in rows),
        "rss_max_delta_mib": max(row["rss_delta_mib"] for row in rows),
        "cpu_mean_cores": mean(row["cpu_cores"] for row in rows),
        "errors": sum(row["errors"] for row in rows),
    }


def run(directory: Path = ARTIFACTS_DIR) -> dict:
    """
    Выполняет повторы в отдельных процессах с одной и той же копией модели.

    Аргументы:
        - directory: каталог модели, исходного отчета FP32 и результатов

    Возвращает:
        - dict: параметры нагрузки, все замеры и сводка по числу клиентов
    """

    # Проверяем происхождение графа и порядок признаков перед запуском
    data = load_dataset()
    graph = (directory / "v3.onnx").read_bytes()
    metadata = json.loads(
        (directory / "validation_onnx.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(graph).hexdigest()

    if (
        metadata["onnx_sha256"] != digest
        or metadata["dataset_sha256"] != data.sha256
        or metadata["features"] != list(FEATURE_COLUMNS)
        or metadata["model"] != "v3"
    ):
        raise ValueError("Граф или данные не совпадают с отчетом ONNX FP32")

    with TemporaryDirectory(dir=directory) as temporary:
        model = Path(temporary) / "v3.onnx"
        model.write_bytes(graph)
        inputs = Path(temporary) / "inputs.npz"

        # Эталон рассчитываем вне измеряемого процесса по одной заявке
        features = np.ascontiguousarray(
            data.test.loc[:, FEATURE_COLUMNS], dtype=np.float32
        )
        predict = create_predictor(model, 1)
        expected = np.concatenate([predict(row[None, :]) for row in features])
        np.savez(inputs, features=features, expected=expected)

        # Чередуем уровни нагрузки, чтобы разделить повторы одного сценария
        rows = []

        for repeat in range(1, REPEATS + 1):
            for clients in CLIENTS:
                config = {
                    "model": str(model),
                    "inputs": str(inputs),
                    "clients": clients,
                    "seconds": SECONDS,
                    "threshold": metadata["threshold"],
                }
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        f"{__package__}.sustained_worker",
                        json.dumps(config),
                    ],
                    env={
                        **os.environ,
                        "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    },
                    stdout=subprocess.PIPE,
                    text=True,
                    timeout=SECONDS + 60,
                    check=True,
                )
                row = json.loads(process.stdout)
                rows.append({"repeat": repeat, **row})

                print(
                    f"FP32 | повтор {repeat} из {REPEATS} | клиентов {clients} | "
                    f"RPS {row['rps']:.0f} | ошибок {row['errors']} | "
                    f"RSS {row['rss_sampled_peak_mib']:.2f} МиБ",
                    flush=True,
                )

        # Предыдущий отчет остается на месте до завершения всех процессов
        report = {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "psutil": psutil.__version__,
            "logical_cpus": psutil.cpu_count(),
            "provider": "CPUExecutionProvider",
            "model": "v3.onnx",
            "onnx_sha256": digest,
            "dataset_sha256": data.sha256,
            "threshold": metadata["threshold"],
            "test_rows": len(features),
            "batch": 1,
            "threads": 1,
            "clients": CLIENTS,
            "seconds": SECONDS,
            "repeats": REPEATS,
            "warmup_per_client": WARMUP,
            "latency_bin_ns": BIN_NS,
            "overflow_ms": BIN_NS * OVERFLOW / 1e6,
            "rss_interval_s": RSS_INTERVAL,
            "total_requests": sum(r["requests"] for r in rows),
            "total_errors": sum(r["errors"] for r in rows),
            "summary": [
                summarize([r for r in rows if r["clients"] == c]) for c in CLIENTS
            ],
            "results": rows,
        }
        result = Path(temporary) / "sustained_load.json"
        result.write_text(
            json.dumps(report, indent=4, allow_nan=False), encoding="utf-8"
        )
        result.replace(directory / result.name)

    return report


if __name__ == "__main__":
    if run()["total_errors"]:
        raise SystemExit("Обнаружены ошибки инференса. Проверьте sustained_load.json")
