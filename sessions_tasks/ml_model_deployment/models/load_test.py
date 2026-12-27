"""
Нагрузочное тестирование моделей на CPU без HTTP и сетевых задержек.

Запуск из директории ml_model_deployment:
    python -m models.load_test
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import psutil
import torch

from .dataset import ARTIFACTS_DIR, FEATURE_COLUMNS, load_dataset
from .load_worker import SAMPLE_SECONDS, WARMUP
from .quantization import cpu_predictor
from .train_model import CreditScoringModel, features_tensor

MODELS = {"torch": "v3.pt", "fp32": "v3.onnx", "int8": "v3_int8.onnx"}
THREADS = (1, 2, 4)
CLIENTS = (1, 2, 4, 8, 16)
PASSES = 2


def prepare(directory: Path, target: Path) -> dict:
    """
    Проверяет происхождение моделей и строит последовательные эталоны.

    Аргументы:
        - directory: каталог результатов предыдущих этапов
        - target: временный файл входов и ожидаемых вероятностей

    Возвращает:
        - dict: параметры эксперимента и контрольные суммы
    """

    data = load_dataset()
    checkpoint = torch.load(
        directory / MODELS["torch"], map_location="cpu", weights_only=True
    )
    metadata = checkpoint["report"]
    report = json.loads(
        (directory / "validation_int8.json").read_text(encoding="utf-8")
    )
    hashes = {
        key: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for key, name in MODELS.items()
    }

    # Отсекаем устаревшие отчеты после переобучения
    if (
        metadata["sha256"] != data.sha256
        or report["dataset_sha256"] != data.sha256
        or metadata["features"] != list(FEATURE_COLUMNS)
        or report["threshold"] != metadata["threshold"]
        or hashes["fp32"] != report["fp32_sha256"]
        or hashes["int8"] != report["int8_sha256"]
    ):
        raise ValueError(
            "Проверьте соответствие данных, весов и отчетов этапов 1.1-1.3"
        )

    # Для динамической квантизации важен одиночный режим и при расчете эталона
    torch.set_num_threads(1)
    model = CreditScoringModel().eval()
    model.load_state_dict(checkpoint["state"])
    features = features_tensor(data.test).contiguous()
    values = features.numpy()

    with torch.inference_mode():
        scores = {
            "torch": np.concatenate([model(x).numpy() for x in features.split(1)])
        }

    for key in ("fp32", "int8"):
        predict = cpu_predictor(directory / MODELS[key])
        scores[key] = np.concatenate([predict(x[None, :]) for x in values])

    np.testing.assert_allclose(scores["torch"], scores["fp32"], atol=1e-5, rtol=0)

    # Повторяем один порядок заявок для всех конфигураций
    np.savez(
        target,
        features=np.tile(values, (PASSES, 1)),
        **{k: np.tile(v, PASSES) for k, v in scores.items()},
    )

    return {
        "threshold": metadata["threshold"],
        "dataset_sha256": data.sha256,
        "model_sha256": hashes,
        "test_rows": len(values),
    }


def run(directory: Path = ARTIFACTS_DIR) -> dict:
    """
    Запускает отдельный процесс для каждой комбинации параметров.

    Аргументы:
        - directory: каталог исходных моделей и итогового отчета

    Возвращает:
        - dict: окружение, параметры и результаты всех запусков
    """

    with TemporaryDirectory(dir=directory) as temporary:
        inputs = Path(temporary) / "inputs.npz"
        metadata = prepare(directory, inputs)
        rows = []

        # Разделяем параллелизм запросов и внутренние потоки движка
        for key, name in MODELS.items():
            for threads in THREADS:
                for clients in CLIENTS:
                    config = {
                        "path": str(directory / name),
                        "data": str(inputs),
                        "model": key,
                        "threads": threads,
                        "clients": clients,
                        "threshold": metadata["threshold"],
                    }
                    process = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            f"{__package__}.load_worker",
                            json.dumps(config),
                        ],
                        env={
                            **os.environ,
                            "OMP_NUM_THREADS": str(threads),
                            "MKL_NUM_THREADS": str(threads),
                            "OPENBLAS_NUM_THREADS": "1",
                        },
                        stdout=subprocess.PIPE,
                        text=True,
                        timeout=120,
                        check=True,
                    )
                    row = json.loads(process.stdout)
                    rows.append({"model": key, "threads": threads, **row})
                    print(
                        f"{key} | потоков {threads} | клиентов {clients} | "
                        f"RPS {row['rps']:.0f} | ошибок {row['errors']}",
                        flush=True,
                    )

        # Публикуем только полностью выполненную матрицу замеров
        report = {
            **metadata,
            "platform": platform.platform(),
            "logical_cpus": psutil.cpu_count(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "onnxruntime": ort.__version__,
            "psutil": psutil.__version__,
            "batch": 1,
            "passes": PASSES,
            "warmup_per_client": WARMUP,
            "rss_interval_s": SAMPLE_SECONDS,
            "results": rows,
            "total_errors": sum(row["errors"] for row in rows),
        }
        result = Path(temporary) / "load_test.json"
        result.write_text(
            json.dumps(report, indent=4, allow_nan=False), encoding="utf-8"
        )
        result.replace(directory / result.name)

    return report


if __name__ == "__main__":
    if run()["total_errors"]:
        raise SystemExit("Обнаружены ошибки инференса. Проверьте load_test.json")
