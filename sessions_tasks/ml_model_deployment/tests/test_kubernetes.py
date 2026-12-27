"""
Проверки изоляции планов Kubernetes и состава Docker-образа.
"""

import re

import pytest

from ..infrastructure.check_local import COMPOSE_FILE

ROOT = COMPOSE_FILE.parent
CLUSTER = ROOT / "modules" / "kubernetes"


@pytest.mark.parametrize(
    ("relative_path", "count"),
    [
        ("modules/kubernetes/tests/kubernetes.tftest.hcl", 3),
        ("tests/stack.tftest.hcl", 2),
    ],
)
def test_mock_plans(relative_path: str, count: int) -> None:
    """
    Проверяет, что все сценарии выполняют только план с подменой провайдера.

    Аргументы:
        - relative_path: путь от корня инфраструктуры
        - count: ожидаемое количество сценариев

    Возвращает:
        - None
    """

    # Без явного режима plan Terraform может перейти к созданию ресурсов
    source = (ROOT / relative_path).read_text(encoding="utf-8")
    blocks = re.split(r'^run "[a-z_]+" [{]', source, flags=re.MULTILINE)
    assert 'mock_provider "yandex" {}' in blocks[0]
    assert len(blocks) == count + 1

    for block in blocks[1:]:
        assert re.findall(r"^\s*command\s*=\s*(\w+)", block, re.MULTILINE) == ["plan"]

    # Файл должен попадать в образ и запускаться при проверке
    script = (ROOT / "check_network.sh").read_text(encoding="utf-8")
    assert f"-filter=tests/{(ROOT / relative_path).name}" in script


def test_provider_versions() -> None:
    """
    Проверяет совместимость модулей с общей установкой провайдера.

    Возвращает:
        - None
    """

    expected = (ROOT / "versions.tf").read_text(encoding="utf-8")
    for module in (CLUSTER, ROOT / "modules" / "network"):
        assert (module / "versions.tf").read_text(encoding="utf-8") == expected


def test_build_context() -> None:
    """
    Контролирует список файлов, разрешенных для передачи сборщику.

    Возвращает:
        - None
    """

    # Локальное состояние и переменные не должны попасть в контекст
    rules = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "**" in rules
    allowed = {rule[1:] for rule in rules if rule.startswith("!")}
    assert all("*" not in name for name in allowed)
    assert all(
        name.endswith(("/", ".tf", ".tftest.hcl", ".sh"))
        or name
        in {
            "Dockerfile",
            "modules/network/mirror.tfrc",
            "modules/network/topology.json",
            "modules/monitoring/thresholds.json",
        }
        for name in allowed
    )

    # Проверяем включение файлов модулей и корневой конфигурации
    for path in ROOT.rglob("*"):
        if path.suffix in {".tf", ".hcl"} and path.name != ".terraform.lock.hcl":
            assert path.relative_to(ROOT).as_posix() in allowed
