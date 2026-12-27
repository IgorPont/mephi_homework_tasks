"""
Проверки порогов, готовности узлов и запуска планов Monium.
"""

import json
import re
from pathlib import Path

import pytest

from ..infrastructure.monitoring import PROFILES, evaluate, load_thresholds

EXAMPLE = Path(__file__).parents[1] / "docs" / "monitoring_example.json"


def test_environment_limits() -> None:
    """
    Проверяет один и тот же снимок для двух окружений.

    Возвращает:
        - None
    """

    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    profiles = load_thresholds()

    # Для production двух готовых узлов недостаточно
    assert set(evaluate(data, profiles["staging"]).values()) == {"OK"}
    assert evaluate(data, profiles["production"]) == {
        "cpu_percent": "WARN",
        "memory_percent": "OK",
        "storage_gib": "OK",
        "ready_nodes": "WARN",
    }


@pytest.mark.parametrize("status", ["Unknown", "False", None])
def test_unavailable_node(status: str | None) -> None:
    """
    Проверяет обнаружение проблемного узла при достаточном общем числе готовых.

    Аргументы:
        - status: значение Ready или отсутствие условия

    Возвращает:
        - None
    """

    data = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    conditions = data["nodes"]["items"][0]["status"]["conditions"]
    if status is None:
        conditions.clear()
    else:
        conditions[0]["status"] = status

    result = evaluate(data, load_thresholds()["staging"])
    assert result["ready_nodes"] == "OK"
    assert result["node/cpu-a"] == "WARN"


def test_missing_values() -> None:
    """
    Различает нулевую нагрузку, отсутствие снимка и пустой кластер.

    Возвращает:
        - None
    """

    limits = load_thresholds()["staging"]
    assert set(evaluate({}, limits).values()) == {"NO_DATA"}

    result = evaluate({"cpu_percent": 0, "nodes": {"items": []}}, limits)
    assert result["cpu_percent"] == "OK"
    assert result["ready_nodes"] == "WARN"


def test_boundary() -> None:
    """
    Проверяет предупреждения при точном достижении каждого порога.

    Возвращает:
        - None
    """

    limits = load_thresholds()["production"]
    result = evaluate(limits, limits)
    for name in ("cpu_percent", "memory_percent", "storage_gib"):
        assert result[name] == "WARN"


@pytest.mark.parametrize("value", [True, -1, float("nan"), "70"])
def test_invalid_value(value: object) -> None:
    """
    Отклоняет ошибочные значения вместо ложного статуса OK.

    Аргументы:
        - value: некорректный показатель нагрузки

    Возвращает:
        - None
    """

    with pytest.raises(ValueError, match="cpu_percent"):
        evaluate({"cpu_percent": value}, load_thresholds()["production"])


@pytest.mark.parametrize(
    "key,value", [("cpu_percent", 101), ("min_nodes", 0), ("extra", 3)]
)
def test_invalid_thresholds(tmp_path: Path, key: str, value: int) -> None:
    """
    Проверяет защиту от ошибочного изменения общего профиля.

    Аргументы:
        - tmp_path: каталог временного файла
        - key: имя параметра
        - value: ошибочное значение

    Возвращает:
        - None
    """

    profiles = load_thresholds()
    profiles["production"][key] = value
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(profiles), encoding="utf-8")
    with pytest.raises(ValueError, match="production"):
        load_thresholds(path)


def test_monitoring_plans() -> None:
    """
    Проверяет подмену провайдера и запуск всех сценариев в режиме plan.

    Возвращает:
        - None
    """

    module = PROFILES.parent
    root = module.parents[1]
    relative = "tests/monitoring.tftest.hcl"
    source = (module / relative).read_text(encoding="utf-8")
    blocks = re.split(r'^run "[a-z_]+" [{]', source, flags=re.MULTILINE)
    assert 'mock_provider "yandex" {}' in blocks[0]
    assert len(blocks) == 4

    for block in blocks[1:]:
        assert re.findall(r"^\s*command\s*=\s*(\w+)", block, re.MULTILINE) == ["plan"]

    # Модуль должен использовать тот же пакет провайдера при автономной проверке
    assert (module / "versions.tf").read_bytes() == (root / "versions.tf").read_bytes()
    assert f"-filter={relative}" in (root / "check_network.sh").read_text(
        encoding="utf-8"
    )
    assert "!modules/monitoring/thresholds.json" in (root / ".dockerignore").read_text(
        encoding="utf-8"
    )
