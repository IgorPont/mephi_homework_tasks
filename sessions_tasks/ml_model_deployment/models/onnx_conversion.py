"""
Экспорт v3 в ONNX FP32 и сверка прогнозов на тестовой выборке.

Запуск из директории ml_model_deployment:
    python -m models.onnx_conversion
    python -m models.onnx_conversion --validate-only
"""

import hashlib
import json
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .benchmark import BATCH_SIZES, REPEATS, WARMUP, measure
from .dataset import ARTIFACTS_DIR, FEATURE_COLUMNS, TARGET_COLUMN, load_dataset
from .train_model import CreditScoringModel, evaluate, features_tensor

OPSET = 18
ABSOLUTE_TOLERANCE = 1e-5


def compare_scores(reference: np.ndarray, actual: np.ndarray, threshold: float) -> dict:
    """
    Проверяет вероятности и решения при пороге, выбранном на валидации.

    Аргументы:
        - reference: вероятности PyTorch
        - actual: вероятности ONNX Runtime
        - threshold: порог дефолта из сохраненной модели

    Возвращает:
        - dict: число строк, отклонения вероятностей и число расхождений классов
    """

    # Исключаем неявное расширение размерностей и некорректные вероятности
    if reference.ndim != 1 or not reference.size or actual.shape != reference.shape:
        raise ValueError("Ожидаются два непустых вектора одинаковой длины")

    if not 0 <= threshold <= 1:
        raise ValueError("Порог должен быть в диапазоне от 0 до 1")

    for scores in (reference, actual):
        if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
            raise ValueError("Некорректная вероятность дефолта")

    # Даже малая погрешность около порога может изменить итоговый класс
    errors = np.abs(reference - actual)
    mismatches = np.count_nonzero((reference >= threshold) != (actual >= threshold))

    if errors.max() > ABSOLUTE_TOLERANCE or mismatches:
        raise ValueError(
            f"Максимальная ошибка {errors.max():.8g}, расхождений классов {mismatches}"
        )

    return {
        "rows": len(actual),
        "max_abs_error": float(errors.max()),
        "mean_abs_error": float(errors.mean()),
        "class_mismatches": int(mismatches),
    }


def export_model(model: CreditScoringModel, sample: torch.Tensor, path: Path) -> None:
    """
    Сохраняет граф нормализации и нейронной сети в одном файле.

    Аргументы:
        - model: обученная сеть в режиме оценки
        - sample: пример входного пакета из нескольких клиентов
        - path: путь к временному файлу ONNX

    Возвращает:
        - None
    """

    # Меняться может только число клиентов, порядок и число признаков фиксированы
    torch.onnx.export(
        model,
        (sample,),
        path,
        dynamo=True,
        opset_version=OPSET,
        input_names=["features"],
        output_names=["probability"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        external_data=False,
        verbose=False,
    )


@torch.inference_mode()
def validate_model(
    model: CreditScoringModel,
    predict: Callable[[np.ndarray], np.ndarray],
    features: np.ndarray,
    target: np.ndarray,
    threshold: float,
) -> dict:
    """
    Сравнивает качество и задержки двух реализаций на одном потоке CPU.

    Аргументы:
        - model: исходная модель PyTorch
        - predict: функция инференса проверяемого графа
        - features: тестовые признаки в порядке обучения
        - target: фактические классы дефолта
        - threshold: фиксированный порог классификации

    Возвращает:
        - dict: результаты сверки, метрики качества и замеры по размерам пакета
    """

    def predict_torch(batch: np.ndarray) -> np.ndarray:
        """
        Выполняет инференс PyTorch с тем же форматом входа и выхода.

        Аргументы:
            - batch: матрица признаков

        Возвращает:
            - np.ndarray: вероятности дефолта
        """

        return model(torch.from_numpy(batch)).numpy()

    # Отдельно проверяем весь тест и динамическое измерение пакета
    reference = predict_torch(features)
    actual = predict(features)
    comparison = compare_scores(reference, actual, threshold)
    batches = []

    for size in BATCH_SIZES:
        batch = features[:size]
        check = compare_scores(predict_torch(batch), predict(batch), threshold)

        # Создание сессии и загрузка весов не входят в замеры
        native = measure(predict_torch, batch)
        runtime = measure(predict, batch)

        batches.append(
            {
                "comparison": check,
                "torch": native,
                "onnx": runtime,
                "speedup_p50": native["p50_ms"] / runtime["p50_ms"],
            }
        )

    return {
        "comparison": comparison,
        "torch_metrics": evaluate(target, reference, threshold),
        "onnx_metrics": evaluate(target, actual, threshold),
        "batches": batches,
    }


def run(directory: Path = ARTIFACTS_DIR, validate_only: bool = False) -> dict:
    """
    Проверяет соответствие весов данным и публикует модель после валидации.

    Аргументы:
        - directory: каталог весов, графа и отчета
        - validate_only: использовать ранее сохраненный граф без перезаписи

    Возвращает:
        - dict: отчет проверки ONNX FP32
    """

    # Зависимости экспорта не требуются для обычного обучения v3
    import onnx
    import onnxruntime as ort

    torch.set_num_threads(1)
    data = load_dataset()
    checkpoint = torch.load(directory / "v3.pt", map_location="cpu", weights_only=True)
    metadata = checkpoint["report"]

    if metadata["sha256"] != data.sha256 or metadata["features"] != list(
        FEATURE_COLUMNS
    ):
        raise ValueError("Данные или порядок признаков изменились после обучения")

    # Восстанавливаем статистики нормализации вместе с весами
    model = CreditScoringModel().eval()
    model.load_state_dict(checkpoint["state"])
    features = features_tensor(data.test).contiguous()
    destination = directory / "v3.onnx"

    with TemporaryDirectory(dir=directory) as temporary:
        path = destination if validate_only else Path(temporary) / "v3.onnx"

        if not validate_only:
            export_model(model, features[:32], path)

        # Проверяем структуру графа до создания сессии CPU
        graph = onnx.load(path)
        onnx.checker.check_model(graph, full_check=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

        def predict(batch: np.ndarray) -> np.ndarray:
            """
            Запускает сохраненный граф на CPU.

            Аргументы:
                - batch: входные данные типа float32

            Возвращает:
                - np.ndarray: вероятности дефолта по клиентам
            """

            return session.run(["probability"], {"features": batch})[0]

        # Порог и порядок признаков сохраняем для последующего внедрения
        report = {
            "model": metadata["model"],
            "features": metadata["features"],
            "threshold": metadata["threshold"],
            "dataset_sha256": data.sha256,
            "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "onnx_bytes": path.stat().st_size,
            "opset": next(
                item.version for item in graph.opset_import if not item.domain
            ),
            "versions": {
                "torch": str(torch.__version__),
                "onnx": onnx.__version__,
                "onnxruntime": ort.__version__,
            },
            "threads": 1,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "atol": ABSOLUTE_TOLERANCE,
            **validate_model(
                model,
                predict,
                features.numpy(),
                data.test[TARGET_COLUMN].values,
                metadata["threshold"],
            ),
        }

        # При ошибке сверки предыдущая рабочая модель остается на диске
        result = Path(temporary) / "validation_onnx.json"
        result.write_text(
            json.dumps(report, indent=4, allow_nan=False), encoding="utf-8"
        )

        if not validate_only:
            path.replace(destination)

        result.replace(directory / result.name)

    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    print(json.dumps(run(validate_only=args.validate_only), indent=4))
