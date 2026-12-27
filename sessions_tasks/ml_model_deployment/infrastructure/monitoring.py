"""
Проверка порогов Monium и локального снимка инфраструктуры без доступа к API.
"""

import json
from argparse import ArgumentParser
from math import isfinite
from pathlib import Path

PROFILES = Path(__file__).parent / "modules" / "monitoring" / "thresholds.json"
METRICS = ("cpu_percent", "memory_percent", "storage_gib")


def load_thresholds(path: Path = PROFILES) -> dict[str, dict[str, int]]:
    """
    Читает общие для Python и Terraform пороги.

    Аргументы:
        - path: путь к JSON с профилями окружений

    Возвращает:
        - Словарь проверенных порогов по окружениям
    """

    profiles = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(profiles, dict) or set(profiles) != {"staging", "production"}:
        raise ValueError("Проверьте состав окружений Monium")

    for name, limits in profiles.items():
        # Не допускаем молчаливого отключения правила из-за опечатки в ключе
        if not isinstance(limits, dict) or set(limits) != {*METRICS, "min_nodes"}:
            raise ValueError(f"{name} | Проверьте состав порогов")

        for key, value in limits.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} | Некорректный порог {key}")

            if key.endswith("_percent") and value > 100:
                raise ValueError(f"{name} | Процент превышает 100")

    return profiles


def evaluate(snapshot: dict, limits: dict[str, int]) -> dict[str, str]:
    """
    Проверяет показатели и состояние узлов на момент снимка.

    Аргументы:
        - snapshot: значения метрик и список узлов в формате Kubernetes NodeList
        - limits: проверенные пороги выбранного окружения

    Возвращает:
        - Статусы проверок и список узлов без подтвержденного Ready
    """

    if not isinstance(snapshot, dict):
        raise ValueError("Ожидается объект JSON")

    # Отсутствие наблюдений не означает нулевую нагрузку
    results = {}
    for key in METRICS:
        value = snapshot.get(key)
        if value is None:
            results[key] = "NO_DATA"
            continue

        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"Некорректное значение {key}")

        results[key] = "WARN" if value >= limits[key] else "OK"

    # Наличие метрики CPU не гарантирует готовность узла принимать Pod
    nodes = snapshot.get("nodes")
    if nodes is None:
        results["ready_nodes"] = "NO_DATA"
        return results

    if not isinstance(nodes, dict) or not isinstance(nodes.get("items"), list):
        raise ValueError("Ожидается список узлов Kubernetes")

    ready = set()
    unavailable = set()
    for node in nodes["items"]:
        name = node["metadata"]["name"]
        if not name or name in ready or name in unavailable:
            raise ValueError("Пустое или повторное имя узла")

        # Пропуск условия Ready и статус Unknown считаем потерей готовности
        conditions = node.get("status", {}).get("conditions", [])
        statuses = [
            item.get("status") for item in conditions if item["type"] == "Ready"
        ]
        if statuses == ["True"]:
            ready.add(name)
        else:
            unavailable.add(name)

    results["ready_nodes"] = "OK" if len(ready) >= limits["min_nodes"] else "WARN"
    for name in sorted(unavailable):
        results[f"node/{name}"] = "WARN"

    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=("staging", "production"))
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()

    try:
        data = json.loads(args.snapshot.read_text(encoding="utf-8"))
        results = evaluate(data, load_thresholds()[args.environment])
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
    ) as error:
        parser.error(str(error))

    # Код возврата позволяет использовать проверку в автоматизации
    for metric, status in results.items():
        print(f"{args.environment} | {metric} | {status}")

    raise SystemExit(int(any(status != "OK" for status in results.values())))
