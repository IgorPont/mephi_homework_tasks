"""Явная подготовка указателей DVC после повторного обучения и проверки v3."""

import hashlib
import json
from pathlib import Path

from ..deployment.dvc.transfer import FILES, INDEX

BASE = Path(__file__).resolve().parents[1]


def pin_release(base: Path, index_path: Path) -> None:
    """
    Обновляет версию только при согласованности графов и отчетов.

    Аргументы:
        - base: каталог задания с данными и моделями
        - index_path: путь к файлу контрольных сумм релиза

    Возвращает:
        - None после записи указателей и контрольных сумм
    """

    artifacts = base / "artifacts"
    report = json.loads((artifacts / "load_test.json").read_text(encoding="utf-8"))
    models = report["model_sha256"]
    expected = {
        "UCI_Credit_Card.csv": report["dataset_sha256"],
        "v3.pt": models["torch"],
        "v3.onnx": models["fp32"],
        "v3_int8.onnx": models["int8"],
    }

    # При повторном экспорте могут измениться и граф, и параметры инференса
    index = {}
    pointers = {}
    for name in FILES:
        directory = base / "data" if name.endswith(".csv") else artifacts
        content = (directory / name).read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if name in expected and digest != expected[name]:
            raise ValueError(f"Обновите отчет нагрузочного теста | {name}")
        if name == "validation_onnx.json":
            metadata = json.loads(content)
            if (
                metadata["onnx_sha256"] != models["fp32"]
                or metadata["dataset_sha256"] != report["dataset_sha256"]
                or metadata["threshold"] != report["threshold"]
            ):
                raise ValueError("Отчет ONNX не соответствует версии")

        # Формат однофайлового указателя DVC 3 использует MD5 для адреса кеша
        key = hashlib.md5(content, usedforsecurity=False).hexdigest()
        pointers[name] = (
            f"outs:\n- md5: {key}\n  size: {len(content)}\n  hash: md5\n  path: {name}\n"
        )
        index[name] = {"sha256": digest}

    # Не изменяем указатели до проверки полного набора
    folder = index_path.parent / "pointers"
    folder.mkdir(exist_ok=True, parents=True)
    for name, pointer in pointers.items():
        (folder / f"{name}.dvc").write_text(pointer, encoding="utf-8")
    index_path.write_text(json.dumps(index, indent=4) + "\n", encoding="utf-8")


if __name__ == "__main__":
    pin_release(BASE, INDEX)
    print("DVC | Указатели обновлены")
