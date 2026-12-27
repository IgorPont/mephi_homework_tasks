"""
Сверка выводов Terraform, конфигурации контейнера и ограничений инфраструктуры.
"""

import hashlib
import json
import re
import subprocess
from pathlib import Path

from .check_local import validate_state_keys, validate_topology
from .monitoring import load_thresholds

ROOT = Path(__file__).resolve().parent
SUITES = {
    "network": "VPC",
    "kubernetes": "Managed Kubernetes",
    "storage": "Object Storage",
    "bootstrap": "Бакет состояния",
    "monitoring": "Monium",
    "stack": "Совместный план",
}


def fingerprint(root: Path = ROOT) -> str:
    """
    Вычисляет контрольную сумму входных файлов инфраструктуры.

    Аргументы:
        - root: корень Terraform-проекта

    Возвращает:
        - SHA-256 относительных путей и содержимого конфигураций
    """

    # Разрешенный список исключает локальные ключи, состояние и кеш Terraform
    files = {"compose.yaml", ".dockerignore"}
    rules = (root / ".dockerignore").read_text(encoding="utf-8").splitlines()
    files.update(
        line[1:] for line in rules if line.startswith("!") and not line.endswith("/")
    )
    files.update(
        f"environments/{name}/state.tfbackend" for name in ("staging", "production")
    )

    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0")
        digest.update(hashlib.sha256((root / name).read_bytes()).digest())

    return digest.hexdigest()


def validate_container(service: dict) -> None:
    """
    Проверяет изоляцию итогового сервиса Compose.

    Аргументы:
        - service: настройки контейнера Terraform после подстановок Compose

    Возвращает:
        - None при соблюдении ограничений
    """

    # Контейнеру не требуется доступ к сети, портам или постоянным томам
    if (
        service.get("network_mode") != "none"
        or service.get("user") != "10001:10001"
        or not service.get("read_only")
        or any(
            service.get(key)
            for key in (
                "volumes",
                "ports",
                "privileged",
                "cap_add",
                "devices",
                "secrets",
            )
        )
        or "ALL" not in service.get("cap_drop", [])
        or "no-new-privileges:true" not in service.get("security_opt", [])
    ):
        raise ValueError("Нарушена изоляция контейнера Terraform")


def inspect_project(root: Path = ROOT) -> dict:
    """
    Проверяет профили и статические ограничения текущего проекта.

    Аргументы:
        - root: каталог инфраструктуры

    Возвращает:
        - Адреса, пороги и выполненные проверки без учетных данных
    """

    # Сравниваем профили с фактическим количеством зон размещения
    modules = root / "modules"
    topology = json.loads(
        (modules / "network/topology.json").read_text(encoding="utf-8")
    )
    validate_topology(topology)
    validate_state_keys(root / "environments")
    limits = load_thresholds(modules / "monitoring/thresholds.json")
    for name, profile in topology.items():
        if limits[name]["min_nodes"] != len(profile["zones"]):
            raise ValueError(f"{name} | Проверьте порог количества узлов")

    # Проверяем итоговую конфигурацию без запуска Docker Engine
    config = subprocess.check_output(
        [
            "docker",
            "compose",
            "--env-file",
            "/dev/null",
            "-f",
            str(root / "compose.yaml"),
            "config",
            "--format",
            "json",
        ],
        text=True,
        timeout=30,
    )
    validate_container(json.loads(config)["services"]["terraform"])

    # Точечные проверки HCL дополняют проверки планов с подменой провайдера
    security = (modules / "kubernetes/security.tf").read_text(encoding="utf-8")
    ingress = re.findall(r"ingress\s*\{([^{}]*)\}", security)
    if not ingress or any("0.0.0.0/0" in block or "::/0" in block for block in ingress):
        raise ValueError("Проверьте входящие правила групп безопасности")

    # В репозитории сохраняется только сводка, без полного вывода Compose
    return {
        "topology": topology,
        "thresholds": limits,
        "checks": [
            "Диапазоны VPC, Pod и Service не пересекаются",
            "Ключи состояния соответствуют окружениям",
            "Минимум узлов согласован с числом зон CPU",
            "Контейнер без сети и томов, с файловой системой только для чтения",
            "В явных правилах ingress нет общего CIDR для всего интернета",
        ],
    }


def scenarios(root: Path, suite: str) -> list[str]:
    """
    Читает имена сценариев и проверяет режим каждого запуска.

    Аргументы:
        - root: каталог инфраструктуры
        - suite: имя набора тестов

    Возвращает:
        - Упорядоченный список сценариев с подменой провайдера
    """

    directory = {"stack": ".", "bootstrap": "bootstrap"}.get(suite, f"modules/{suite}")
    source = (root / directory / "tests" / f"{suite}.tftest.hcl").read_text(
        encoding="utf-8"
    )
    sections = re.split(r'^\s*run\s+"([^"]+)"\s*\{', source, flags=re.MULTILINE)
    names = sections[1::2]
    if (
        not names
        or len(set(names)) != len(names)
        or 'mock_provider "yandex" {}' not in sections[0]
    ):
        raise ValueError(f"{suite} | Проверьте сценарии и подмену провайдера")

    # Terraform без явного plan может перейти к созданию ресурсов
    for block in sections[2::2]:
        if re.findall(r"^\s*command\s*=\s*(\w+)", block, re.MULTILINE) != ["plan"]:
            raise ValueError(f"{suite} | Разрешен только plan")

    return names


def parse_log(log: str, root: Path = ROOT) -> dict:
    """
    Сопоставляет журнал успешного процесса с файлами всех тестов.

    Аргументы:
        - log: вывод локального запуска Terraform
        - root: каталог инфраструктуры

    Возвращает:
        - Версии, платформа, число предупреждений и пройденные сценарии
    """

    # Отдельно проверяем версии инструментов и этап форматирования
    text = log.replace("\r", "")
    version = re.search(r"^Terraform v([\d.]+)\non ([\w]+)", text, re.MULTILINE)
    provider = re.search(r"registry\.terraform\.io/yandex-cloud/yandex v([\d.]+)", text)
    if (
        not version
        or not provider
        or "Terraform | Форматирование конфигурации" not in text
    ):
        raise ValueError("Неполный журнал Terraform")

    # Сверяем каждый итог с именами запусков внутри соответствующего блока
    chunks = re.split(r"^Terraform \| .*?$", text, flags=re.MULTILINE)
    results = {}
    for chunk in chunks:
        if "tftest.hcl" not in chunk:
            continue
        match = re.search(
            r"^tests/(\w+)\.tftest\.hcl\.\.\. in progress", chunk, re.MULTILINE
        )
        if not match or match[1] not in SUITES or match[1] in results:
            raise ValueError("Неизвестный или повторный набор Terraform")

        suite = match[1]
        names = scenarios(root, suite)
        runs = re.findall(r'^\s*run "([^"]+)"\.\.\. (\w+)', chunk, re.MULTILINE)
        if (
            "Success! The configuration is valid" not in chunk
            or f"tests/{suite}.tftest.hcl... pass" not in chunk
            or runs != [(name, "pass") for name in names]
            or re.findall(r"Success! (\d+) passed, (\d+) failed\.", chunk)
            != [(str(len(names)), "0")]
        ):
            raise ValueError(f"{suite} | Не все проверки подтверждены")
        results[suite] = names

    if results.keys() != SUITES.keys() or re.search(r"^Error:", text, re.MULTILINE):
        raise ValueError("Неполный журнал или ошибка Terraform")

    return {
        "terraform": version[1],
        "platform": version[2],
        "provider": provider[1],
        "warnings": len(re.findall(r"^Warning:", text, re.MULTILINE)),
        "passed": sum(map(len, results.values())),
        "suites": results,
    }
