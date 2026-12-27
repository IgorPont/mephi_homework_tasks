"""Сравнение текущего окна с обучающей и контрольной выборками."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from ..models.dataset import FEATURE_COLUMNS, TARGET_COLUMN

FEATURES = list(FEATURE_COLUMNS)
MIN_ROWS = 200
MIN_CLASS = 20
BINS = [0.1, 0.2, 0.3, 0.5]
LIMITS = {"data": 0.3, "concept": 0.1, "decay": 0.05}


def registry(directory: Path, dataset_hash: str) -> dict:
    """
    Связывает проверенные графы с версиями и исходной выборкой.

    Аргументы:
        - directory: каталог результатов этапа 1
        - dataset_hash: SHA-256 исходного CSV

    Возвращает:
        - Версии A и B с параметрами и сессиями ONNX
    """

    fp = json.loads((directory / "validation_onnx.json").read_text())
    quant = json.loads((directory / "validation_int8.json").read_text())

    # Не смешиваем результаты разных запусков обучения и квантизации
    if not (
        fp["features"] == FEATURES
        and fp["model"] == quant["model"] == "v3"
        and fp["dataset_sha256"] == quant["dataset_sha256"] == dataset_hash
        and fp["onnx_sha256"] == quant["fp32_sha256"]
        and fp["threshold"] == quant["threshold"]
        and 0 < fp["threshold"] < 1
        and quant["quality_passed"] is True
    ):
        raise ValueError("Несовместимые отчеты этапа 1")

    versions = {}
    for arm, name, checksum in (
        ("A", "v3", fp["onnx_sha256"]),
        ("B", "v3_int8", quant["int8_sha256"]),
    ):
        graph = (directory / f"{name}.onnx").read_bytes()
        if hashlib.sha256(graph).hexdigest() != checksum:
            raise ValueError(f"Изменен граф | {name}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        versions[arm] = {
            "version": name,
            "sha256": checksum,
            "threshold": fp["threshold"],
            "session": ort.InferenceSession(
                graph, options, providers=["CPUExecutionProvider"]
            ),
        }
    return versions


def predict(model: dict, frame: pd.DataFrame) -> np.ndarray:
    """
    Выполняет независимый расчет для каждого участника эксперимента.

    Аргументы:
        - model: запись реестра
        - frame: исходные анкеты

    Возвращает:
        - Массив вероятностей в порядке входных строк
    """

    # При динамической квантизации соседние строки могут повлиять на масштаб
    matrix = frame[FEATURES].to_numpy(dtype=np.float32)
    values = np.array(
        [
            model["session"].run(["probability"], {"features": row[None, :]})[0][0]
            for row in matrix
        ]
    )
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Недопустимый результат инференса")
    return values.astype(float)


def assign(key: str) -> str:
    """
    Закрепляет идентификатор за группой эксперимента v1.

    Аргументы:
        - key: стабильный обезличенный идентификатор участника

    Возвращает:
        - A или B с равной вероятностью назначения
    """

    digest = hashlib.sha256(f"scoring-v1|{key}".encode()).digest()
    return "A" if digest[0] < 128 else "B"


def quality(frame: pd.DataFrame, threshold: float) -> dict:
    """
    Оценивает качество на строках с известным исходом.

    Аргументы:
        - frame: прогнозы с вероятностью и фактом
        - threshold: порог версии модели

    Возвращает:
        - Число меток и доступные метрики классификации
    """

    known = frame.dropna(subset=[TARGET_COLUMN])
    result = {"labels": len(known)}
    target = known[TARGET_COLUMN].astype(int)
    if len(known) < MIN_ROWS or min((target == k).sum() for k in (0, 1)) < MIN_CLASS:
        return result

    # Порог фиксирован до анализа текущего окна
    scores = known["score"]
    precision, recall, f1, _ = precision_recall_fscore_support(
        target, scores >= threshold, average="binary", zero_division=0
    )
    result.update(
        roc_auc=float(roc_auc_score(target, scores)),
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
    )
    return result


def compare(reference: pd.DataFrame, current: pd.DataFrame, threshold: float) -> dict:
    """
    Ищет изменение частоты дефолта внутри диапазонов исходного риска.

    Аргументы:
        - reference: отложенная выборка с прогнозами A
        - current: окно прогнозов A с частично известными исходами
        - threshold: порог классификации

    Возвращает:
        - Качество, снижение ROC-AUC и индикатор возможного concept drift
    """

    result = quality(current, threshold)
    if "roc_auc" not in result:
        return result

    result["decay"] = quality(reference, threshold)["roc_auc"] - result["roc_auc"]

    # Сравниваем только заполненные интервалы, исключая неизвестные исходы
    groups = []
    for frame in (reference, current):
        known = frame.dropna(subset=[TARGET_COLUMN])
        groups.append(
            known.groupby(np.digitize(known.score, BINS))[TARGET_COLUMN].agg(
                ["mean", "size"]
            )
        )
    joined = groups[0].join(groups[1], lsuffix="_ref", how="inner")
    valid = joined[(joined["size_ref"] >= 30) & (joined["size"] >= 30)]
    coverage = float(valid["size"].sum() / result["labels"])
    result["coverage"] = coverage
    if len(valid) >= 2 and coverage >= 0.6:
        result["concept"] = float(
            np.average(abs(valid["mean_ref"] - valid["mean"]), weights=valid["size"])
        )
    return result


def drift_report(train: pd.DataFrame, current: pd.DataFrame, path: Path) -> float:
    """
    Формирует отчет Evidently только по входным признакам.

    Аргументы:
        - train: обучающая выборка
        - current: окно с сохраненными признаками
        - path: путь к автономному HTML

    Возвращает:
        - Доля признаков со статистическим сдвигом
    """

    # Зависимость изолирована в контейнере аналитики
    from evidently import ColumnMapping
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    mapping = ColumnMapping()
    mapping.categorical_features = FEATURES[1:4] + FEATURES[5:11]
    mapping.numerical_features = [
        name for name in FEATURES if name not in mapping.categorical_features
    ]
    report = Report(metrics=[DataDriftPreset(drift_share=LIMITS["data"])])
    report.run(
        reference_data=train[FEATURES].copy(),
        current_data=current[FEATURES].copy(),
        column_mapping=mapping,
    )
    summary = next(
        item["result"]
        for item in report.as_dict()["metrics"]
        if item["metric"] == "DatasetDriftMetric"
    )

    temporary = path.with_suffix(".tmp.html")
    report.save_html(str(temporary))
    temporary.replace(path)
    return float(summary["share_of_drifted_columns"])
