"""
Проверки полноты журнала и публикации результатов Terraform.
"""

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from ..infrastructure import report
from ..infrastructure.validation import (
    ROOT,
    SUITES,
    parse_log,
    scenarios,
    validate_container,
)


def sample_log() -> str:
    """
    Собирает тестовый журнал по именам сценариев из проекта.

    Возвращает:
        - Строку в формате текстового вывода Terraform
    """

    lines = [
        "Terraform v1.13.5",
        "on linux_arm64",
        "+ provider registry.terraform.io/yandex-cloud/yandex v0.272.0",
        "Terraform | Форматирование конфигурации",
    ]
    for key, title in SUITES.items():
        names = scenarios(ROOT, key)
        lines.extend(
            [
                f"Terraform | {title}",
                "Success! The configuration is valid.",
                f"tests/{key}.tftest.hcl... in progress",
            ]
        )
        lines.extend(f'  run "{name}"... pass' for name in names)
        lines.extend(
            [
                f"tests/{key}.tftest.hcl... pass",
                f"Success! {len(names)} passed, 0 failed.",
            ]
        )
    return "\n".join(lines)


def test_summary() -> None:
    """
    Проверяет учет предупреждений без переноса произвольного вывода в JSON.

    Возвращает:
        - None
    """

    result = parse_log(sample_log() + "\nWarning: example-message")
    assert result["warnings"] == 1
    assert result["passed"] == 16
    assert "example-message" not in json.dumps(result)


@pytest.mark.parametrize("change", ["skip", "fail", "duplicate", "count", "partial"])
def test_invalid_log(change: str) -> None:
    """
    Проверяет отклонение неполных и противоречивых результатов.

    Аргументы:
        - change: вид нарушения журнала

    Возвращает:
        - None
    """

    log = sample_log()
    match change:
        case "skip" | "fail":
            log = log.replace("... pass", f"... {change}", 1)
        case "duplicate":
            log += "\n" + log
        case "count":
            log = log.replace("3 passed", "2 passed", 1)
        case "partial":
            log = log.split("Terraform | Monium")[0]

    with pytest.raises(ValueError):
        parse_log(log)


@pytest.mark.parametrize(
    "change",
    [
        {"network_mode": "host"},
        {"volumes": ["/tmp"]},
        {"privileged": True},
        {"read_only": False},
    ],
)
def test_container_isolation(change: dict) -> None:
    """
    Проверяет отклонение небезопасных настроек контейнера.

    Аргументы:
        - change: измененные параметры Compose

    Возвращает:
        - None
    """

    service = {
        "network_mode": "none",
        "user": "10001:10001",
        "read_only": True,
        "cap_drop": ["ALL"],
        "security_opt": ["no-new-privileges:true"],
    }
    validate_container(service)
    with pytest.raises(ValueError):
        validate_container(service | change)


def test_process_failure() -> None:
    """
    Запрещает публикацию при ошибке процесса даже с полным журналом.

    Возвращает:
        - None
    """

    # Процесс может завершиться ошибкой после успешных тестов
    result = subprocess.CompletedProcess(["docker"], 1, sample_log(), "")
    with (
        patch.object(report, "inspect_project"),
        patch.object(report.subprocess, "run", return_value=result),
        patch.object(report, "publish") as publish,
        pytest.raises(subprocess.CalledProcessError),
    ):
        report.run()
    publish.assert_not_called()


def test_figure_failure(tmp_path: Path) -> None:
    """
    Проверяет сохранение предыдущего отчета при ошибке построения схем.

    Аргументы:
        - tmp_path: каталог временного проекта

    Возвращает:
        - None
    """

    artifact = tmp_path / "artifacts/infrastructure_validation.json"
    artifact.parent.mkdir()
    artifact.write_text("{}", encoding="utf-8")
    with patch.object(report, "diagram", side_effect=OSError), pytest.raises(OSError):
        report.publish({}, tmp_path)
    assert artifact.read_text(encoding="utf-8") == "{}"
