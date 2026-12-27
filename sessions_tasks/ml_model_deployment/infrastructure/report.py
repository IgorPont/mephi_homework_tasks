"""
Формирование отчета по результатам локальных проверок инфраструктуры.
"""

import json
import subprocess
import sys
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

from .report_figures import diagram, tables
from .validation import ROOT, SUITES, fingerprint, inspect_project, parse_log, scenarios


def render(data: dict) -> str:
    """
    Заполняет Markdown проверенными результатами без исходного журнала.

    Аргументы:
        - data: сводка проверок и настройки профилей

    Возвращает:
        - Текст отчета для репозитория
    """

    # Сценарии перечисляются в порядке запуска контейнерного скрипта
    rows = []
    for key, names in data["suites"].items():
        tests = ", ".join(f"`{name}`" for name in names)
        rows.append(f"| {SUITES[key]} | {len(names)} | {tests} |")

    comparison = []
    for name in ("staging", "production"):
        limits = data["thresholds"][name]
        zones = len(data["topology"][name]["zones"])
        comparison.append(
            f"| {name} | {zones} | {limits['min_nodes']} | {limits['cpu_percent']}% | "
            f"{limits['memory_percent']}% | {limits['storage_gib']} |"
        )

    template = Template((ROOT / "report.md.template").read_text(encoding="utf-8"))
    return template.substitute(
        data,
        rows="\n".join(rows),
        comparison="\n".join(comparison),
        controls="\n".join(f"- {check}" for check in data["checks"]),
    )


def publish(data: dict, project: Path = ROOT.parent) -> None:
    """
    Подготавливает файлы перед заменой результатов предыдущего запуска.

    Аргументы:
        - data: проверенная сводка
        - project: каталог задания

    Возвращает:
        - None после сохранения отчета и иллюстраций
    """

    # До окончания построения всех схем не меняем опубликованные файлы
    with TemporaryDirectory(dir=project) as temp:
        staging = Path(temp)
        figures = staging / "docs/figures"
        figures.mkdir(parents=True)
        diagram(figures, modules=False)
        diagram(figures, modules=True)
        tables(figures, data["topology"])

        report = staging / "docs/INFRASTRUCTURE_REPORT.md"
        report.write_text(render(data), encoding="utf-8")
        artifact = staging / "artifacts/infrastructure_validation.json"
        artifact.parent.mkdir()
        artifact.write_text(
            json.dumps(data, ensure_ascii=False, indent=4) + "\n", encoding="utf-8"
        )

        # JSON служит последней записью завершенного запуска
        for path in [*figures.glob("*.png"), report, artifact]:
            target = project / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)


def run(mirror: bool = False) -> None:
    """
    Запускает локальные проверки и формирует отчет после успешного завершения.

    Аргументы:
        - mirror: получать провайдер через зеркало Yandex Cloud

    Возвращает:
        - None при успешной публикации отчета
    """

    # Проверяем режим plan до старта Docker и фиксируем версию входных данных
    checksum = fingerprint()
    for suite in SUITES:
        scenarios(ROOT, suite)
    profile = inspect_project()

    command = [sys.executable, "-m", f"{__package__}.check_local"]
    if mirror:
        command.append("--mirror")

    result = subprocess.run(command, capture_output=True, text=True, timeout=900)
    print(result.stdout, flush=True)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    result.check_returncode()

    # Отбрасываем результат, если во время проверки изменился проект
    data = parse_log(result.stdout)
    if checksum != fingerprint():
        raise ValueError("Конфигурация изменилась во время проверки")

    data.update(
        profile,
        sha256=checksum,
        source="Локальный запуск Docker Compose",
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    publish(data)
    print(f"Terraform | Пройдено {data['passed']} | Предупреждений {data['warnings']}")
    print(f"Отчет сформирован | {ROOT.parent / 'docs/INFRASTRUCTURE_REPORT.md'}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", action="store_true", help="Зеркало провайдера")
    args = parser.parse_args()
    try:
        run(args.mirror)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(
            f"Проверка не завершена | Результат не подтвержден | {error}"
        ) from error
