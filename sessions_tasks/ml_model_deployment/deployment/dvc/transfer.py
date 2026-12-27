"""Публикация версии в MinIO и проверка восстановления из независимого кеша."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

BUCKET = "scoring-models"
INDEX = Path(__file__).with_name("release.json")
FILES = (
    "UCI_Credit_Card.csv",
    "v3.pt",
    "v3.onnx",
    "v3_int8.onnx",
    "validation_onnx.json",
)
SERVING = ("v3.onnx", "validation_onnx.json")


def verify(folder: Path, names: tuple[str, ...], index: dict) -> None:
    """
    Проверяет файлы относительно версии, зафиксированной в проекте.

    Аргументы:
        - folder: каталог восстановленных файлов
        - names: имена проверяемых файлов
        - index: контрольные суммы и указатели DVC

    Возвращает:
        - None при совпадении всех контрольных сумм
    """

    # Контролируем байты независимо от внутреннего формата кеша DVC
    for name in names:
        with (folder / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != index[name]["sha256"]:
            raise ValueError(f"SHA-256 | Несовпадение версии | {name}")


def dvc(folder: Path, *args: str) -> None:
    """
    Выполняет команду в изолированном проекте DVC.

    Аргументы:
        - folder: рабочий каталог
        - args: аргументы CLI

    Возвращает:
        - None при успешном завершении
    """

    subprocess.run(["dvc", *args], cwd=folder, check=True, timeout=180)


def initialize(folder: Path, remote: str) -> None:
    """
    Создает независимый кеш и подключает хранилище.

    Аргументы:
        - folder: пустой рабочий каталог
        - remote: адрес S3 или локального каталога сборки

    Возвращает:
        - None
    """

    dvc(folder, "init", "--no-scm")
    dvc(folder, "remote", "add", "-d", "storage", remote)
    if remote.startswith("s3://"):
        dvc(folder, "remote", "modify", "storage", "endpointurl", "http://minio:9000")


def transfer(mode: str) -> None:
    """
    Публикует версию, восстанавливает ее из S3 или готовит слой API.

    Аргументы:
        - mode: publish, restore или build

    Возвращает:
        - None после проверки SHA-256
    """

    index = json.loads(INDEX.read_text(encoding="utf-8"))
    remote = f"s3://{BUCKET}/dvc"
    names = SERVING if mode == "build" else FILES

    if mode == "publish":
        import boto3

        # В локальном стенде используется один закрытый бакет
        client = boto3.client("s3", endpoint_url="http://minio:9000")
        if BUCKET not in {item["Name"] for item in client.list_buckets()["Buckets"]}:
            client.create_bucket(Bucket=BUCKET)

        with tempfile.TemporaryDirectory() as source:
            folder = Path(source)
            initialize(folder, remote)
            for name in FILES:
                directory = "data" if name.endswith(".csv") else "artifacts"
                shutil.copyfile(Path("/input") / directory / name, folder / name)
            verify(folder, FILES, index)
            dvc(folder, "add", *FILES)
            dvc(folder, "push")

    # Чистый проект исключает успешную проверку за счет кеша публикации
    with tempfile.TemporaryDirectory() as target:
        folder = Path(target)
        initialize(folder, "/offline" if mode == "build" else remote)
        for name in names:
            pointer = INDEX.parent / "pointers" / f"{name}.dvc"
            shutil.copyfile(pointer, folder / pointer.name)
        dvc(folder, "pull", *[f"{name}.dvc" for name in names])
        verify(folder, names, index)

        # В контекст сборки передаем только граф и параметры инференса
        if mode == "build":
            Path("/model").mkdir()
            for name in SERVING:
                shutil.copyfile(folder / name, Path("/model") / name)
        else:
            dvc(folder, "remote", "add", "offline", "/export")
            dvc(folder, "push", "-r", "offline", *[f"{name}.dvc" for name in SERVING])
        print(f"DVC | {mode} | SHA-256 | Проверено файлов {len(names)}")


if __name__ == "__main__":
    transfer(sys.argv[1])
