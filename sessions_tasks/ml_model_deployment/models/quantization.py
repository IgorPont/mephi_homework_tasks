"""
Динамическая квантизация весов v3 и сравнение ONNX FP32 с INT8 на CPU.

Запуск из директории ml_model_deployment:
    python -m models.quantization
    python -m models.quantization --validate-only
"""

import hashlib
import json
import platform
from argparse import ArgumentParser
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process

from .benchmark import BATCH_SIZES, REPEATS, WARMUP, measure
from .dataset import (
    ARTIFACTS_DIR,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    Dataset,
    load_dataset,
)
from .train_model import evaluate, features_tensor

# Учебные ограничения в абсолютных единицах, без подбора по тестовой выборке
LIMITS = {
    "roc_auc_drop": 0.01,
    "f1_drop": 0.02,
    "mean_abs_error": 0.01,
    "mismatch_rate": 0.02,
}


def quantize(source: Path, destination: Path) -> None:
    """
    Квантует веса полносвязных слоев с отдельной шкалой для каждого канала.

    Аргументы:
        - source: исходный граф ONNX FP32
        - destination: путь к новому графу в рабочем каталоге

    Возвращает:
        - None
    """

    # Сохраняем исходную структуру слоев до преобразования Gemm в MatMul
    prepared = destination.with_name("prepared.onnx")
    quant_pre_process(source, prepared, skip_optimization=True)

    # Диапазоны активаций вычисляются при инференсе для каждого пакета
    quantize_dynamic(
        prepared, destination, weight_type=QuantType.QInt8, per_channel=True
    )


def cpu_predictor(path: Path) -> Callable[[np.ndarray], np.ndarray]:
    """
    Создает однопоточную сессию для сравнения моделей в одинаковых условиях.

    Аргументы:
        - path: путь к проверяемому графу

    Возвращает:
        - Callable: функция получения вероятностей дефолта
    """

    # Загрузка модели и оптимизация графа не входят в замеры задержки
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )

    def predict(batch: np.ndarray) -> np.ndarray:
        """
        Выполняет один вызов модели.

        Аргументы:
            - batch: матрица признаков float32

        Возвращает:
            - np.ndarray: вектор вероятностей по клиентам
        """

        return session.run(["probability"], {"features": batch})[0]

    return predict


def compare(
    target: np.ndarray, reference: np.ndarray, actual: np.ndarray, threshold: float
) -> dict:
    """
    Измеряет деградацию качества при неизменном пороге классификации.

    Аргументы:
        - target: фактические классы дефолта
        - reference: вероятности исходной модели FP32
        - actual: вероятности модели INT8
        - threshold: порог из отчета этапа 1.2

    Возвращает:
        - dict: метрики, изменения классов и превышенные ограничения
    """

    # Исключаем некорректные данные до вычисления метрик
    if not 0 <= threshold <= 1 or target.ndim != 1 or set(target) != {0, 1}:
        raise ValueError("Проверьте порог и наличие обоих классов")

    for scores in (reference, actual):
        if scores.shape != target.shape or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("Ожидается одна вероятность от 0 до 1 на клиента")

    # Сохраняем направление перехода между прогнозируемыми классами
    before = reference >= threshold
    after = actual >= threshold
    errors = np.abs(reference - actual)
    fp32 = evaluate(target, reference, threshold)
    int8 = evaluate(target, actual, threshold)

    # Положительная разница метрик означает ухудшение после квантизации
    observed = {
        "roc_auc_drop": fp32["roc_auc"] - int8["roc_auc"],
        "f1_drop": fp32["f1"] - int8["f1"],
        "mean_abs_error": float(errors.mean()),
        "mismatch_rate": float(np.mean(before != after)),
    }

    return {
        "rows": len(target),
        "fp32": fp32,
        "int8": int8,
        "max_abs_error": float(errors.max()),
        "p95_abs_error": float(np.percentile(errors, 95)),
        "class_mismatches": int(np.count_nonzero(before != after)),
        "zero_to_one": int(np.count_nonzero(~before & after)),
        "one_to_zero": int(np.count_nonzero(before & ~after)),
        "observed": observed,
        "violations": [key for key, limit in LIMITS.items() if observed[key] > limit],
    }


def experiment(
    source: Path, candidate: Path, data: Dataset, threshold: float
) -> list[dict]:
    """
    Сравнивает качество на всех строках и задержку на фиксированных пакетах.

    Аргументы:
        - source: модель FP32
        - candidate: модель INT8
        - data: выборки исходной модели
        - threshold: единый порог классификации

    Возвращает:
        - list[dict]: результаты для каждого размера пакета
    """

    fp32 = cpu_predictor(source)
    int8 = cpu_predictor(candidate)
    results = []
    single_scores = {}

    # Общие экстремумы пакета могут менять масштаб квантизации активаций
    for size in sorted({1, *BATCH_SIZES}):
        row = {"batch": size}
        sample = features_tensor(data.test.iloc[:size]).contiguous().numpy()

        for name, frame in (("validation", data.validation), ("test", data.test)):
            features = features_tensor(frame).contiguous().numpy()
            target = frame[TARGET_COLUMN].to_numpy()

            # Учитываем последний неполный пакет без дополнения нулями
            batches = [features[i : i + size] for i in range(0, len(frame), size)]
            reference = np.concatenate([fp32(batch) for batch in batches])
            actual = np.concatenate([int8(batch) for batch in batches])
            row[name] = compare(target, reference, actual, threshold)

            # Сверяем каждую заявку с ее же одиночным прогнозом INT8
            if size == 1:
                single_scores[name] = actual

            baseline = single_scores[name]
            row[name]["int8_vs_single"] = {
                "max_abs_error": float(np.max(np.abs(actual - baseline))),
                "class_mismatches": int(
                    np.count_nonzero((actual >= threshold) != (baseline >= threshold))
                ),
            }

        # Замеряем один и тот же пакет из тестовой выборки после прогрева
        native = measure(fp32, sample)
        optimized = measure(int8, sample)
        row["benchmark"] = {
            "fp32": native,
            "int8": optimized,
            "speedup_p50": native["p50_ms"] / optimized["p50_ms"],
        }
        results.append(row)

    return results


def run(directory: Path = ARTIFACTS_DIR, validate_only: bool = False) -> dict:
    """
    Формирует экспериментальный артефакт без замены исходной модели.

    Аргументы:
        - directory: каталог моделей и отчетов
        - validate_only: повторно проверить сохраненную модель INT8

    Возвращает:
        - dict: отчет о размере, качестве и производительности обеих моделей
    """

    # Сверяем источник с отчетом валидации FP32
    source = directory / "v3.onnx"
    destination = directory / "v3_int8.onnx"
    report_path = directory / "validation_int8.json"
    metadata = json.loads(
        (directory / "validation_onnx.json").read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    data = load_dataset()

    if (
        metadata["onnx_sha256"] != digest
        or metadata["dataset_sha256"] != data.sha256
        or metadata["features"] != list(FEATURE_COLUMNS)
        or metadata["model"] != "v3"
    ):
        raise ValueError("Граф, данные или признаки не совпадают с отчетом FP32")

    with TemporaryDirectory(dir=directory) as temporary:
        candidate = Path(temporary) / destination.name

        if validate_only:
            # Исключаем повторную проверку артефакта от другой версии FP32
            previous = json.loads(report_path.read_text(encoding="utf-8"))
            candidate = destination

            if (
                previous["fp32_sha256"] != digest
                or previous["int8_sha256"]
                != hashlib.sha256(candidate.read_bytes()).hexdigest()
                or previous["threshold"] != metadata["threshold"]
            ):
                raise ValueError("Модель или порог не совпадают с отчетом INT8")
        else:
            quantize(source, candidate)

        # Проверяем фактическое преобразование всех трех слоев v3
        graph = onnx.load(candidate)
        onnx.checker.check_model(graph, full_check=True)
        weights = {
            item.name
            for item in graph.graph.initializer
            if item.data_type == onnx.TensorProto.INT8
        }
        layers = sum(
            node.op_type == "MatMulInteger" and node.input[1] in weights
            for node in graph.graph.node
        )

        if layers != 3:
            raise ValueError("Не все три слоя v3 получили веса INT8")

        # Результат проверки качества не меняет модель, используемую для инференса
        rows = experiment(source, candidate, data, metadata["threshold"])
        original = source.stat().st_size
        compressed = candidate.stat().st_size
        report = {
            "model": "v3",
            "method": "dynamic_qint8_per_channel",
            "quantized_layers": layers,
            "platform": platform.platform(),
            "onnxruntime": ort.__version__,
            "threads": 1,
            "warmup": WARMUP,
            "repeats": REPEATS,
            "dataset_sha256": data.sha256,
            "threshold": metadata["threshold"],
            "fp32_sha256": digest,
            "int8_sha256": hashlib.sha256(candidate.read_bytes()).hexdigest(),
            "fp32_bytes": original,
            "int8_bytes": compressed,
            "reduction_percent": 100 * (1 - compressed / original),
            "limits": LIMITS,
            "quality_passed": all(
                not row[name]["violations"]
                for row in rows
                for name in ("validation", "test")
            ),
            "batches": rows,
        }

        # Сохраняем и отрицательный результат эксперимента для анализа
        result = Path(temporary) / report_path.name
        result.write_text(
            json.dumps(report, indent=4, allow_nan=False), encoding="utf-8"
        )

        if not validate_only:
            candidate.replace(destination)

        result.replace(report_path)

    return report


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    # Полные результаты остаются в JSON, в терминале выводим сводку
    summary = run(validate_only=args.validate_only)
    print(f"Уменьшение размера модели на {summary['reduction_percent']:.2f}%")

    for item in summary["batches"]:
        print(
            f"Пакет {item['batch']}, расхождений на тесте "
            f"{item['test']['class_mismatches']}, "
            f"ускорение P50 {item['benchmark']['speedup_p50']:.2f}x"
        )

    if not summary["quality_passed"]:
        raise SystemExit("Превышены ограничения качества. См. validation_int8.json")

    print("Проверка качества INT8 пройдена")
