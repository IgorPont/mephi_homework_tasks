"""Идемпотентное переобучение в отдельном каталоге версий."""

import hashlib
import json
from pathlib import Path
from time import time
from urllib.request import urlopen

import onnx
import onnxruntime as ort
import pandas as pd
import sqlalchemy as sa
import torch

from ..api import storage
from ..api.scoring import Application
from ..drift.analysis import FEATURES, LIMITS, predict, registry
from ..drift.service import live
from ..models.dataset import ARTIFACTS_DIR, TARGET_COLUMN, load_dataset
from ..models.onnx_conversion import compare_scores, export_model
from ..models.train_model import evaluate, features_tensor, fit

POLICY = "credit-v4-1"
TARGET = TARGET_COLUMN


def write_json(path: Path, data: dict) -> None:
    """
    Атомарно публикует завершенный результат шага.

    Аргументы:
        - path: путь в каталоге версии
        - data: сводные показатели

    Возвращает:
        - None
    """

    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=4, allow_nan=False) + "\n")
    temporary.replace(path)


def signals(window: dict, new_rows: int, weekly: bool) -> list[str]:
    """
    Выбирает причины запуска без подстановки метрик за отсутствующие метки.

    Аргументы:
        - window: показатели выбранного окна
        - new_rows: уникальные размеченные анкеты после последнего расчета
        - weekly: наступил срок планового запуска

    Возвращает:
        - Список выполненных условий
    """

    reasons = [
        key for key, threshold in LIMITS.items() if window.get(key, 0) >= threshold
    ]
    if new_rows >= 200:
        reasons.append("data_arrival")
    if weekly:
        reasons.append("weekly")
    return reasons


def additions(engine: sa.Engine, checksum: str, original: pd.DataFrame) -> pd.DataFrame:
    """
    Отбирает уникальные размеченные анкеты активной модели.

    Аргументы:
        - engine: подключение к хранилищу
        - checksum: контрольная сумма графа
        - original: исходные анкеты всех разбиений

    Возвращает:
        - Строки без повторов, конфликтующих фактов и совпадений с UCI
    """

    c = storage.predictions.c
    query = sa.select(c.features, c.actual_default).where(
        c.onnx_sha256 == checksum,
        c.actual_default.is_not(None),
        c.features.is_not(None),
    )
    rows = []
    with engine.connect() as conn:
        for features, label in conn.execution_options(stream_results=True).execute(
            query
        ):
            # JSON null и SQL NULL могут различаться в PostgreSQL
            if features is not None:
                rows.append(
                    {
                        **Application.model_validate(features).model_dump(),
                        TARGET: int(label),
                    }
                )
    frame = pd.DataFrame(rows, columns=[*FEATURES, TARGET]).drop_duplicates()
    if frame.empty:
        return frame

    # Одинаковые признаки с разными исходами исключаем целиком
    frame = frame.drop_duplicates(FEATURES, keep=False)
    existing = pd.MultiIndex.from_frame(original[FEATURES])
    return frame.loc[
        ~pd.MultiIndex.from_frame(frame[FEATURES]).isin(existing)
    ].sort_values(FEATURES)


def replay(dataset, versions: dict, directory: Path) -> dict:
    """
    Проверяет полный расчет рабочего окна на изолированной учебной БД.

    Аргументы:
        - dataset: исходные разбиения UCI
        - versions: сессии обеих моделей
        - directory: каталог отчета

    Возвращает:
        - Показатели искусственного инцидента и теневого инференса
    """

    model = versions["A"]
    reference = dataset.test.iloc[:3000].copy()
    reference["score"] = predict(model, reference)
    sample = dataset.test.iloc[3000:3600].copy()
    # Меняем денежные признаки и задаем противоположные факты только для проверки
    for name in FEATURES[11:]:
        sample.loc[sample.index[:300], name] = (
            sample.iloc[:300][name].clip(lower=0) + 150000
        )
    probabilities = predict(model, sample)
    engine = storage.connect("sqlite://")
    try:
        storage.metadata.create_all(engine)
        records = []
        for i, (features, score) in enumerate(
            zip(sample[FEATURES].to_dict("records"), probabilities, strict=True)
        ):
            records.append(
                {
                    "id": str(i),
                    "request_id": "replay",
                    "position": i,
                    "digest": "test",
                    "created_at": pd.Timestamp("2026-01-01").to_pydatetime(),
                    "model": "v3",
                    "onnx_sha256": model["sha256"],
                    "probability": float(score),
                    "threshold": model["threshold"],
                    "predicted_default": bool(score >= model["threshold"]),
                    "actual_default": not bool(sample.iloc[i][TARGET]),
                    "features": Application.model_validate(features).model_dump(),
                    "batch_ms": 0.0,
                }
            )
        with engine.begin() as conn:
            conn.execute(storage.predictions.insert(), records)
        return live(
            engine, versions, dataset.train, reference, directory / "replay.html"
        )
    finally:
        engine.dispose()


def fingerprint(frame: pd.DataFrame) -> list[str]:
    """
    Вычисляет стабильные отпечатки размеченных строк.

    Аргументы:
        - frame: дополнительные данные

    Возвращает:
        - Хеши без исходных значений признаков
    """

    return [
        hashlib.sha256(row.encode()).hexdigest()
        for row in frame[[*FEATURES, TARGET]]
        .astype("int64")
        .to_csv(index=False, header=False)
        .splitlines()
    ]


class Pipeline:
    """
    Управляет кандидатами без изменения активной модели.

    Аргументы:
        - root: постоянный каталог реестра

    Возвращает:
        - Объект управления шагами DAG
    """

    def __init__(self, root: Path):
        """
        Проверяет происхождение активной версии.

        Аргументы:
            - root: каталог состояния

        Возвращает:
            - None
        """

        self.root = root
        self.dataset = load_dataset()
        self.versions = registry(ARTIFACTS_DIR, self.dataset.sha256)
        self.active = self.versions["A"]
        torch.set_num_threads(1)

    def plan(self, mode: str, weekly: bool) -> dict:
        """
        Создает снимок данных для всех повторных попыток задачи.

        Аргументы:
            - mode: demo или live
            - weekly: признак планового запуска

        Возвращает:
            - Причины, идентификатор версии и статус допуска
        """

        if mode not in {"live", "demo"}:
            raise ValueError("Неизвестный режим")
        folder = self.root / mode
        folder.mkdir(parents=True, exist_ok=True)
        data = self.dataset
        if mode == "demo":
            # Имитация поступления последних 600 строк без дублирования при обучении
            extra = data.train.tail(600)
            window = replay(data, self.versions, folder)
            write_json(folder / "incident.json", {"time": time(), "window": window})
        else:
            with urlopen("http://drift:9102/report", timeout=10) as response:
                report = json.load(response)
            if (
                report["system"]["ok"] != 1
                or not 0 <= time() - report["system"]["updated"] <= 300
                or report["versions"]["A"]["sha256"] != self.active["sha256"]
            ):
                raise ValueError("Нет свежей сводки активной модели")
            window = report["live"]
            engine = storage.connect()
            try:
                extra = additions(
                    engine,
                    self.active["sha256"],
                    pd.concat([data.train, data.validation, data.test]),
                )
            finally:
                engine.dispose()

        hashes = fingerprint(extra)
        previous = folder / "last.json"
        known = (
            set(json.loads(previous.read_text())["hashes"])
            if previous.exists()
            else set()
        )
        count = len(set(hashes) - known)
        reasons = signals(window, count, weekly)
        identity = [POLICY, mode, data.sha256, self.active["sha256"], hashes]
        key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        path = folder / key
        status = "ready"
        if (path / "result.json").exists():
            recorded = json.loads((path / "result.json").read_text())
            if (
                recorded["sha256"]
                != hashlib.sha256((path / "candidate.onnx").read_bytes()).hexdigest()
            ):
                raise ValueError("Поврежден граф зарегистрированного кандидата")
            status = "duplicate"
        elif not reasons:
            status = "waiting"
        elif mode == "live" and not weekly and not count:
            status = "await_labels"
        result = {
            "mode": mode,
            "key": key,
            "status": status,
            "reasons": reasons,
            "new_rows": count,
            "extra": len(extra),
        }
        write_json(folder / "decision.json", result)
        if status == "ready":
            path.mkdir(exist_ok=True)
            # Снимок хранится в закрытом томе только до регистрации
            temp = path / "rows.tmp"
            extra[[*FEATURES, TARGET]].astype("int64").to_csv(temp, index=False)
            temp.replace(path / "rows.csv")
            write_json(
                path / "plan.json",
                {
                    **result,
                    "hashes": hashes,
                    "window": window,
                    "active": self.active["sha256"],
                    "dataset": data.sha256,
                    "policy": POLICY,
                },
            )
        return result

    def train(self, path: Path) -> dict:
        """
        Обучает сеть и конвертирует ее в ONNX без использования тестовых меток.

        Аргументы:
            - path: каталог подготовленного снимка

        Возвращает:
            - Сводка обучения и контрольная сумма кандидата
        """

        marker = path / "training.json"
        if marker.exists():
            return json.loads(marker.read_text())
        plan = json.loads((path / "plan.json").read_text())
        extra = pd.read_csv(path / "rows.csv")
        if (
            fingerprint(extra) != plan["hashes"]
            or self.active["sha256"] != plan["active"]
        ):
            raise ValueError("Снимок изменен")
        data = self.dataset
        base = data.train.iloc[:-600] if plan["mode"] == "demo" else data.train
        frame = pd.concat([extra, base], ignore_index=True) if len(extra) else base
        model, threshold, epoch = fit(frame, data.validation)
        model.eval()
        graph = path / "candidate.onnx"
        export_model(model, features_tensor(data.validation.iloc[:32]), graph)
        torch.save(model.state_dict(), path / "weights.pt")
        result = {
            "rows": len(frame),
            "threshold": float(threshold),
            "epoch": epoch,
            "sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        }
        write_json(marker, result)
        return result

    def validate(self, path: Path) -> dict:
        """
        Сопоставляет PyTorch и ONNX и проверяет качество на общей выборке.

        Аргументы:
            - path: каталог кандидата

        Возвращает:
            - Результат проверки и метрики обеих версий
        """

        from ..models.train_model import CreditScoringModel

        info = json.loads((path / "training.json").read_text())
        graph = (path / "candidate.onnx").read_bytes()
        if hashlib.sha256(graph).hexdigest() != info["sha256"]:
            raise ValueError("Изменен граф кандидата")
        onnx.checker.check_model(graph)
        session = ort.InferenceSession(graph, providers=["CPUExecutionProvider"])
        model = CreditScoringModel()
        model.load_state_dict(
            torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        )
        model.eval()
        # Не используем 3000 строк демонстрации этапа 6 для допуска кандидата
        frame = self.dataset.test.iloc[:3000]
        matrix = features_tensor(frame)
        with torch.inference_mode():
            original = model(matrix).numpy()
        for size in (1, 32, 256, len(frame)):
            scores = session.run(["probability"], {"features": matrix[:size].numpy()})[
                0
            ]
            comparison = compare_scores(original[:size], scores, info["threshold"])
        primary = evaluate(
            frame[TARGET].values, predict(self.active, frame), self.active["threshold"]
        )
        candidate = evaluate(frame[TARGET].values, scores, info["threshold"])
        result = {
            "primary": primary,
            "candidate": candidate,
            "conversion": comparison,
            "accepted": admit(primary, candidate),
            "sha256": info["sha256"],
        }
        write_json(path / "validation.json", result)
        return result

    def register(self, path: Path) -> dict:
        """
        Регистрирует допуск к рассмотрению или отказ без смены активной версии.

        Аргументы:
            - path: каталог версии

        Возвращает:
            - Итоговая карточка кандидата
        """

        plan = json.loads((path / "plan.json").read_text())
        check = json.loads((path / "validation.json").read_text())
        if (
            plan["active"] != self.active["sha256"]
            or plan["key"] != path.name
            or check["sha256"]
            != hashlib.sha256((path / "candidate.onnx").read_bytes()).hexdigest()
        ):
            raise ValueError("Нарушена целостность версии")
        result = {
            **check,
            "version": "v4-" + path.name[:12],
            "mode": plan["mode"],
            "threshold": json.loads((path / "training.json").read_text())["threshold"],
            "active": plan["active"],
            "reasons": plan["reasons"],
            "time": time(),
        }
        # После проверки для повторной регистрации достаточно артефактов и плана
        (path / "rows.csv").unlink(missing_ok=True)
        write_json(
            path.parent / "last.json", {"hashes": plan["hashes"], "result": result}
        )
        write_json(path / "result.json", result)
        return result


def admit(primary: dict, candidate: dict) -> bool:
    """
    Применяет учебные ограничения к сравнению на одной выборке.

    Аргументы:
        - primary, candidate: метрики основной и новой моделей

    Возвращает:
        - Допуск к ручному рассмотрению
    """

    return bool(
        candidate["roc_auc"] >= max(0.7, primary["roc_auc"] - 0.01)
        and candidate["f1"] >= primary["f1"] - 0.02
        and candidate["recall"] >= primary["recall"] - 0.03
    )
