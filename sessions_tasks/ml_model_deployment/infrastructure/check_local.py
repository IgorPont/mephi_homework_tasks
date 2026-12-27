"""
Локальная проверка инфраструктуры скоринга без облачного аккаунта.

Запуск из директории ml_model_deployment:
    python -m infrastructure.check_local --offline
    python -m infrastructure.check_local
"""

import json
import os
import subprocess
import tomllib
from argparse import ArgumentParser
from ipaddress import IPv4Network
from itertools import combinations
from pathlib import Path

from .monitoring import load_thresholds

NETWORK = Path(__file__).resolve().parent / "modules" / "network"
COMPOSE_FILE = Path(__file__).with_name("compose.yaml")
TEST_FILE = "tests/network.tftest.hcl"
ZONES = {"ru-central1-a", "ru-central1-b", "ru-central1-d"}


def validate_topology(profiles: dict) -> None:
    """
    Проверяет изоляцию адресов узлов, Pod и Service между окружениями.

    Аргументы:
        - profiles: параметры staging и production из topology.json

    Возвращает:
        - None

    Исключения:
        - ValueError при пересечении сетей или ошибке в списке зон
    """

    if set(profiles) != {"staging", "production"}:
        raise ValueError("Нужны два окружения | staging и production")

    networks = {}

    for name, profile in profiles.items():
        # Зону нельзя повторять даже при корректном числе элементов
        zones = profile["zones"]
        expected = {"ru-central1-a"} if name == "staging" else ZONES

        if set(zones) != expected or len(zones) != len(expected):
            raise ValueError(f"{name} | Проверьте зоны доступности")

        # Модуль выделяет подсети узлов с префиксом 24 из блока с префиксом 16
        for role in ("nodes", "pods", "services"):
            network = IPv4Network(profile[role])

            if network.prefixlen != 16 or not network.subnet_of(
                IPv4Network("10.0.0.0/8")
            ):
                raise ValueError(f"{name} | Недопустимый диапазон {network}")

            networks[f"{name}.{role}"] = network

    # Пересечения недопустимы и при последующем объединении сетей
    for first, second in combinations(networks, 2):
        if networks[first].overlaps(networks[second]):
            raise ValueError(f"Пересечение адресов | {first} | {second}")


def validate_state_keys(directory: Path) -> None:
    """
    Проверяет разделение состояния и отсутствие лишних настроек в профилях.

    Аргументы:
        - directory: каталог профилей окружений

    Возвращает:
        - None

    Исключения:
        - ValueError при неверном ключе или дополнительных параметрах
        - OSError при отсутствии файла профиля
    """

    for environment in ("staging", "production"):
        # Для профиля разрешена одна строка key в общем подмножестве HCL и TOML
        path = directory / environment / "state.tfbackend"
        settings = tomllib.loads(path.read_text(encoding="utf-8"))

        # Не допускаем подмену бакета, адреса сервиса и передачу ключей доступа
        expected = f"credit-scoring/{environment}/terraform.tfstate"
        if settings != {"key": expected}:
            raise ValueError(f"{environment} | Проверьте профиль состояния")


def check_terraform(mirror: bool = False) -> None:
    """
    Собирает локальный образ и запускает проверку инфраструктуры через Docker Compose.

    Аргументы:
        - mirror: использовать зеркало Yandex Cloud для скачивания провайдера

    Возвращает:
        - None

    Исключения:
        - subprocess.CalledProcessError при ошибке сборки или проверки
    """

    # Явное имя проекта отделяет учебный стенд от остальных Compose-проектов
    command = [
        "docker",
        "compose",
        "--project-name",
        "mephi-scoring-iac",
        "--env-file",
        os.devnull,
        "--file",
        str(COMPOSE_FILE),
    ]
    environment = {**os.environ, "SCORING_TF_MIRROR": str(int(mirror))}

    # Проверяем манифест до скачивания образа
    for args in (
        ["config", "--quiet"],
        ["build", "terraform"],
        ["run", "--rm", "--no-deps", "-T", "terraform"],
    ):
        print(f"Docker Compose | {args[0]} | terraform", flush=True)
        subprocess.run(
            [*command, *args], env=environment, cwd=COMPOSE_FILE.parent, check=True
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="Проверки без Docker")
    modes.add_argument("--mirror", action="store_true", help="Зеркало Yandex Cloud")
    args = parser.parse_args()

    validate_topology(
        json.loads((NETWORK / "topology.json").read_text(encoding="utf-8"))
    )
    print("VPC | 2 окружения | 6 диапазонов | пересечений нет", flush=True)

    validate_state_keys(COMPOSE_FILE.parent / "environments")
    print("Object Storage | Ключи состояния проверены", flush=True)

    profiles = load_thresholds()
    print(f"Monium | Профилей проверено | {len(profiles)}", flush=True)

    if not args.offline:
        try:
            check_terraform(args.mirror)
        except FileNotFoundError as error:
            raise SystemExit(
                "Docker CLI не найден | Проверьте Docker Desktop"
            ) from error
        except subprocess.CalledProcessError as error:
            raise SystemExit(error.returncode) from error

        print("Terraform | Проверки инфраструктуры с подменой провайдера пройдены")
