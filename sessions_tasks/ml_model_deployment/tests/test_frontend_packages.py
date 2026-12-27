"""Проверки выбора зависимостей для рабочего образа Streamlit."""

from pathlib import Path

import pytest

from ..deployment.docker.packages import PACKAGES, requirements


def frontend_lock(folder: Path, version: str) -> Path:
    """
    Создает минимальный lock-файл для проверки генератора зависимостей.

    Аргументы:
        - folder: временный каталог теста
        - version: проверяемая версия Pillow

    Возвращает:
        - Путь к тестовому файлу без изменений в общем проекте
    """

    # Для генератора важны только имена и версии, совместимость проверяет Poetry
    packages = {name: "0.0.0" for name in PACKAGES["frontend"]}
    packages["pillow"] = version
    path = folder / "poetry.lock"
    path.write_text(
        "".join(
            f'[[package]]\nname = "{name}"\nversion = "{value}"\n'
            for name, value in packages.items()
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("version", ["12.3.0", "13.0.0rc1"])
def test_reject_old_pillow(tmp_path: Path, version: str) -> None:
    """
    Останавливает сборку при возврате к старой ветке Pillow.

    Аргументы:
        - tmp_path: временный каталог pytest
        - version: устаревшая или предварительная версия

    Возвращает:
        - None
    """

    with pytest.raises(ValueError, match="Pillow"):
        requirements(frontend_lock(tmp_path, version), "frontend")


def test_pin_pillow(tmp_path: Path) -> None:
    """
    Проверяет передачу точной версии в pip только для frontend.

    Аргументы:
        - tmp_path: временный каталог pytest

    Возвращает:
        - None
    """

    lines = requirements(frontend_lock(tmp_path, "13.0.0"), "frontend")
    assert "pillow==13.0.0" in lines
    assert "pillow" not in PACKAGES["backend"]
