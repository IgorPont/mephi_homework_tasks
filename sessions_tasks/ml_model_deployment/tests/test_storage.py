"""
Проверки разделения состояния и локального запуска планов Object Storage.
"""

import re
from pathlib import Path

import pytest

from ..infrastructure.check_local import COMPOSE_FILE, validate_state_keys

ROOT = COMPOSE_FILE.parent


def test_state_profiles() -> None:
    """
    Проверяет рабочие профили удаленного состояния без подключения к S3.

    Возвращает:
        - None
    """

    validate_state_keys(ROOT / "environments")


@pytest.mark.parametrize(
    "change",
    [
        'key = "credit-scoring/staging/terraform.tfstate"',
        'key = "credit-scoring/production/terraform.tfstate"\nbucket = "other"',
        'key = "credit-scoring/production/terraform.tfstate"\naccess_key = "test"',
    ],
)
def test_invalid_profile(tmp_path: Path, change: str) -> None:
    """
    Проверяет отклонение повторного пути и посторонних параметров.

    Аргументы:
        - tmp_path: каталог временных профилей
        - change: содержимое ошибочного профиля production

    Возвращает:
        - None
    """

    # Первый профиль оставляем корректным для проверки второго
    for environment in ("staging", "production"):
        path = tmp_path / environment / "state.tfbackend"
        path.parent.mkdir()
        source = ROOT / "environments" / environment / path.name
        path.write_text(
            (
                change
                if environment == "production"
                else source.read_text(encoding="utf-8")
            ),
            encoding="utf-8",
        )

    with pytest.raises(ValueError, match="production"):
        validate_state_keys(tmp_path)


@pytest.mark.parametrize(
    ("directory", "name", "count"),
    [("bootstrap", "bootstrap", 2), ("modules/storage", "storage", 3)],
)
def test_storage_plans(directory: str, name: str, count: int) -> None:
    """
    Контролирует запуск тестов с подменой провайдера и без создания ресурсов.

    Аргументы:
        - directory: рабочий каталог проверки
        - name: имя набора тестов
        - count: ожидаемое количество планов

    Возвращает:
        - None
    """

    # Проверяем режим каждого сценария отдельно
    relative = f"tests/{name}.tftest.hcl"
    source = (ROOT / directory / relative).read_text(encoding="utf-8")
    blocks = re.split(r'^run "[a-z_]+" [{]', source, flags=re.MULTILINE)
    assert 'mock_provider "yandex" {}' in blocks[0]
    assert len(blocks) == count + 1

    for block in blocks[1:]:
        assert re.findall(r"^\s*command\s*=\s*(\w+)", block, re.MULTILINE) == ["plan"]

    # Автономным планам нужен тот же провайдер, что и основному проекту
    script = (ROOT / "check_network.sh").read_text(encoding="utf-8")
    assert f"-filter={relative}" in script
    assert (ROOT / directory / "versions.tf").read_bytes() == (
        ROOT / "versions.tf"
    ).read_bytes()


def test_backend_isolation() -> None:
    """
    Проверяет разделение первичной конфигурации и удаленного состояния.

    Возвращает:
        - None
    """

    # Для создания бакета нельзя требовать существующий S3 backend
    for path in (ROOT / "bootstrap").glob("*.tf"):
        assert 'backend "s3"' not in path.read_text(encoding="utf-8")

    backend = (ROOT / "backend.tf").read_text(encoding="utf-8")
    assert 'backend "s3"' in backend
    assert "https://storage.yandexcloud.net" in backend
    assert not re.search(
        r"^\s*(access_key|secret_key|token|bucket|key)\s*=", backend, re.M
    )

    # Сборка не должна подключаться к удаленному состоянию
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    commands = [line for line in dockerfile.splitlines() if " init " in line]
    assert commands and all("-backend=false" in line for line in commands)
