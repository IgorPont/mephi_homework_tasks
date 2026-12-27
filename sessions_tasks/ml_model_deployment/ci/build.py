"""Подготовка воспроизводимого контекста сборки без изменения отчетов студента."""

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
TASK = BASE.relative_to(ROOT)
PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "torch",
    "onnx",
    "onnxruntime",
    "onnxscript",
    "psutil",
    "fastapi",
    "pydantic",
    "httpx",
    "sqlalchemy",
    "psycopg2-binary",
    "alembic",
    "prometheus-client",
    "pyyaml",
    "pytest",
    "black",
    "ruff",
)


def requirements() -> list[str]:
    """
    Выбирает зависимости CI из общего файла Poetry.

    Возвращает:
        - Пакеты с точными версиями для Linux
    """

    lock = tomllib.loads((ROOT / "poetry.lock").read_text(encoding="utf-8"))
    result = []
    for name in PACKAGES:
        versions = {item["version"] for item in lock["package"] if item["name"] == name}
        if len(versions) != 1:
            raise ValueError(f"Проверьте версию в poetry.lock | {name}")
        result.append(f"{name}=={versions.pop()}")
    return result


def build(output: Path) -> None:
    """
    Обучает модель во временной директории и собирает пару образов.

    Аргументы:
        - output: каталог для архивов Docker и отчета конвертации

    Возвращает:
        - None после сохранения результатов
    """

    from ..models.dataset import DATA_PATH
    from ..models.onnx_conversion import run
    from ..models.train_model import train_model

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        context = Path(directory)
        task = context / TASK
        artifacts = task / "artifacts"
        artifacts.mkdir(parents=True)

        # В CI недоступен том MinIO с рабочего компьютера
        training = train_model(DATA_PATH, artifacts)
        report = run(artifacts)
        if not training["test"]["roc_auc"] >= 0.74:
            raise ValueError("ROC AUC ниже контрольного значения 0.74")
        pinned = json.loads((BASE / "deployment/dvc/release.json").read_text())
        if report["dataset_sha256"] != pinned[DATA_PATH.name]["sha256"]:
            raise ValueError("Датасет не соответствует версии DVC")

        # Контекст сборки не включает локальные пароли и исходные анкеты
        shutil.copyfile(ROOT / "poetry.lock", context / "poetry.lock")
        for part in ("deployment/docker", "api", "frontend"):
            shutil.copytree(BASE / part, task / part)
        shutil.copyfile(
            artifacts / "validation_onnx.json", output / "validation_onnx.json"
        )

        for service, target in (("api", "backend"), ("frontend", "frontend")):
            image = f"scoring-{service}:candidate"
            subprocess.run(
                [
                    "docker",
                    "build",
                    "--target",
                    target,
                    "-t",
                    image,
                    "-f",
                    str(task / "deployment/docker/Dockerfile"),
                    str(context),
                ],
                check=True,
            )
            subprocess.run(
                ["docker", "save", "-o", str(output / f"{service}.tar"), image],
                check=True,
            )


if __name__ == "__main__":
    if sys.argv[1:] == ["--requirements"]:
        print(*requirements(), sep="\n")
    else:
        build(Path(sys.argv[1]).resolve())
