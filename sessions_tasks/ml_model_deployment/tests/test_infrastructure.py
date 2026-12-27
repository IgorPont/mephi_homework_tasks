"""
Проверки адресации и локального запуска Terraform без доступа к облаку.
"""

import json
import re
import subprocess
from unittest.mock import patch

import pytest

from ..infrastructure.check_local import (
    COMPOSE_FILE,
    NETWORK,
    TEST_FILE,
    check_terraform,
    validate_topology,
)


def test_address_plan() -> None:
    """
    Проверяет адреса из того же файла, который читает Terraform.

    Возвращает:
        - None
    """

    validate_topology(
        json.loads((NETWORK / "topology.json").read_text(encoding="utf-8"))
    )


@pytest.mark.parametrize("scenario", ["overlap", "zones", "public", "environment"])
def test_invalid_topology(scenario: str) -> None:
    """
    Проверяет отклонение конфликтующих и неполных профилей.

    Аргументы:
        - scenario: вид нарушения адресного плана

    Возвращает:
        - None
    """

    profiles = json.loads((NETWORK / "topology.json").read_text(encoding="utf-8"))

    match scenario:
        case "overlap":
            profiles["production"]["pods"] = profiles["staging"]["nodes"]
        case "zones":
            profiles["production"]["zones"] = ["ru-central1-a"] * 3
        case "public":
            profiles["staging"]["services"] = "192.0.0.0/16"
        case "environment":
            profiles.pop("production")

    with pytest.raises(ValueError):
        validate_topology(profiles)


def test_mock_plans() -> None:
    """
    Контролирует явный режим plan для каждого сценария в тестовом файле.

    Возвращает:
        - None
    """

    source = (NETWORK / TEST_FILE).read_text(encoding="utf-8")
    runs = re.split(r'^run "[a-z_]+" \{', source, flags=re.MULTILINE)

    assert 'mock_provider "yandex" {}' in runs[0]
    assert len(runs) == 4

    for block in runs[1:]:
        assert re.findall(r"^\s*command\s*=\s*(\w+)", block, re.MULTILINE) == ["plan"]


@pytest.mark.parametrize("mirror", [False, True])
def test_local_commands(mirror: bool) -> None:
    """
    Проверяет порядок команд Compose и передачу флага зеркала.

    Аргументы:
        - mirror: использовать зеркало для провайдера

    Возвращает:
        - None
    """

    with patch.object(subprocess, "run") as runner:
        check_terraform(mirror)

    # На хосте вызывается только Docker CLI
    calls = runner.call_args_list
    assert len(calls) == 3
    assert calls[0].args[0][-2:] == ["config", "--quiet"]
    assert calls[1].args[0][-2:] == ["build", "terraform"]
    assert calls[2].args[0][-5:] == ["run", "--rm", "--no-deps", "-T", "terraform"]

    for call in calls:
        assert call.args[0][:2] == ["docker", "compose"]
        assert call.kwargs["env"]["SCORING_TF_MIRROR"] == str(int(mirror))
        assert call.kwargs["cwd"] == COMPOSE_FILE.parent
        assert call.kwargs["check"]


def test_failed_build() -> None:
    """
    Проверяет остановку при ошибке сборки образа.

    Возвращает:
        - None
    """

    # При ошибке сборки запуск старого образа запрещен
    with patch.object(subprocess, "run") as runner:
        runner.side_effect = [None, subprocess.CalledProcessError(1, ["docker"])]

        with pytest.raises(subprocess.CalledProcessError):
            check_terraform()

        assert runner.call_count == 2


def test_container_settings() -> None:
    """
    Проверяет ограничения Compose и последовательность проверок Terraform.

    Возвращает:
        - None
    """

    directory = COMPOSE_FILE.parent
    compose = COMPOSE_FILE.read_text(encoding="utf-8")
    dockerfile = (directory / "Dockerfile").read_text(encoding="utf-8")
    script = (directory / "check_network.sh").read_text(encoding="utf-8")

    # Отдельно проверяем границы сборки и запуска контейнера
    assert "network_mode: none" in compose
    assert "read_only: true" in compose
    assert "volumes:" not in compose
    assert "ports:" not in compose
    assert "terraform init -backend=false" in dockerfile
    assert "terraform apply" not in dockerfile

    assert re.findall(r"^terraform (\w+)", script, re.MULTILINE) == [
        "version",
        "fmt",
        "validate",
        "test",
    ]
    assert f"-filter={TEST_FILE}" in script
