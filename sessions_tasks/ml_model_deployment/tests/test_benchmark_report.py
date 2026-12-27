"""
Проверки воспроизводимости отчета из опубликованных JSON без файлов моделей.
"""

import hashlib
import json
import re
from pathlib import Path
from shutil import copyfile

import pytest

from ..models.benchmark_report import (
    BASE_DIR,
    SOURCES,
    build_markdown,
    number,
    read_reports,
    run,
)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """
    Копирует только исходные отчеты в изолированное окружение.

    Аргументы:
        - tmp_path: каталог pytest

    Возвращает:
        - Path: корень временного проекта
    """

    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()

    for name in SOURCES:
        filename = f"{name}.json"
        copyfile(BASE_DIR / "artifacts" / filename, artifacts / filename)

    return tmp_path


def test_rebuild(project: Path) -> None:
    """
    Проверяет все графики, ссылки и побайтовую повторяемость генерации.

    Аргументы:
        - project: временная копия результатов экспериментов

    Возвращает:
        - None
    """

    page = run(project)
    text = page.read_text(encoding="utf-8")
    images = list((page.parent / "figures").glob("*.png"))

    # Число разделов и иллюстраций соответствует структуре отчета
    assert len(re.findall(r"^## [0-9]+\.", text, re.MULTILINE)) == 17
    assert len(images) == 8
    assert all(p.read_bytes().startswith(b"\x89PNG") for p in images)
    assert all(f"figures/{p.name}" in text for p in images)
    assert all(f"../artifacts/{key}.json" in text for key in SOURCES)

    # Вторая сборка не должна менять отчет или удалять другие документы
    other = page.parent / "ARCHITECTURE.md"
    other.write_text("test", encoding="utf-8")
    checksums = [hashlib.sha256(p.read_bytes()).digest() for p in images]
    run(project)

    assert page.read_text(encoding="utf-8") == text
    assert checksums == [hashlib.sha256(p.read_bytes()).digest() for p in images]
    assert other.read_text(encoding="utf-8") == "test"


@pytest.mark.parametrize(
    "scenario", ["hash", "threshold", "duplicate", "missing", "errors"]
)
def test_invalid_sources(project: Path, scenario: str) -> None:
    """
    Не допускает публикации отчета по несовместимым измерениям.

    Аргументы:
        - project: временный проект
        - scenario: тип ошибки в исходных данных

    Возвращает:
        - None
    """

    source = project / "artifacts" / "sustained_load.json"
    data = json.loads(source.read_text(encoding="utf-8"))

    match scenario:
        case "hash":
            data["onnx_sha256"] = "invalid"
        case "threshold":
            data["threshold"] += 0.1
        case "duplicate":
            data["results"][0] = data["results"][1]
        case "missing":
            data["results"].pop()
        case "errors":
            data["total_errors"] = 1

    # Последняя успешная версия должна сохраниться
    source.write_text(json.dumps(data), encoding="utf-8")
    page = project / "docs" / "BENCHMARK.md"
    page.parent.mkdir()
    page.write_text("previous", encoding="utf-8")

    with pytest.raises(ValueError):
        run(project)

    assert page.read_text(encoding="utf-8") == "previous"


def test_recalculation(project: Path) -> None:
    """
    Проверяет обновление сводки при изменении исходных замеров.

    Аргументы:
        - project: временный каталог отчетов

    Возвращает:
        - None
    """

    data = read_reports(project / "artifacts")
    rows = data["sustained_load"]["results"]

    # Готовые средние из JSON не должны подменять расчет по повторам
    for row in rows:
        if row["clients"] == 4:
            row["rps"] = 123456

    assert "| 4 | 123 456 | 123 456 | 123 456 | 0,00 |" in build_markdown(data)
    assert number(1234.125, 3) == "1 234,125"
