"""Выбор зафиксированных версий прямых зависимостей рабочих образов."""

import re
import sys
import tomllib
from pathlib import Path

PACKAGES = {
    # Общие зависимости сервиса контроля дрифта
    "drift": (
        "fastapi",
        "pydantic",
        "uvicorn",
        "prometheus-client",
        "onnxruntime",
        "sqlalchemy",
        "psycopg2-binary",
        "pandas",
    ),
    "backend": (
        "fastapi",
        "pydantic",
        "uvicorn",
        "prometheus-client",
        "numpy",
        "onnxruntime",
        "sqlalchemy",
        "psycopg2-binary",
        "alembic",
    ),
    # Версию Pillow выбираем одновременно со Streamlit в общем проекте Poetry
    "frontend": ("streamlit", "pandas", "httpx", "pillow"),
}


# Повторно используем версии среды мониторинга и экспортера
PACKAGES["trainer"] = (*PACKAGES["drift"], "torch", "onnx", "onnxscript")


def requirements(lock: Path, component: str) -> list[str]:
    """
    Выбирает версии из общего файла блокировки проекта.

    Аргументы:
        - lock: путь к poetry.lock
        - component: имя компонента Compose

    Возвращает:
        - Строки для установки через pip внутри сборщика
    """

    # При неоднозначной версии останавливаем сборку до установки пакетов
    packages = tomllib.loads(lock.read_text(encoding="utf-8"))["package"]
    lines = []
    for name in PACKAGES[component]:
        versions = {p["version"] for p in packages if p["name"] == name}
        if len(versions) != 1:
            raise ValueError(f"{name} | Проверьте версии в poetry.lock")
        version = versions.pop()

        # Не допускаем возврата к уязвимой ветке при сборке из старого lock-файла
        if name == "pillow" and (
            not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version)
            or int(version.split(".")[0]) < 13
        ):
            raise ValueError(
                "Для frontend нужен Pillow >=13.0.0 | "
                "Обновите Pillow и Streamlit в общем poetry.lock"
            )

        lines.append(f"{name}=={version}")

    return lines


if __name__ == "__main__":
    print(*requirements(Path("poetry.lock"), sys.argv[1]), sep="\n")
