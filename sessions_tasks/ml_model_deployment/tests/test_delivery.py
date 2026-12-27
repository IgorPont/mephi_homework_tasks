"""Проверки версии DVC и контрактов развертывания без доступа к облаку."""

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from sessions_tasks.ml_model_deployment.deployment.dvc.transfer import (
    FILES,
    INDEX,
    SERVING,
    verify,
)

BASE = Path(__file__).resolve().parents[1]
KUBE = BASE / "deployment/kubernetes"


def manifests(path: str) -> dict:
    """
    Группирует ресурсы одного компонента по типу.

    Аргументы:
        - path: путь относительно каталога Kubernetes

    Возвращает:
        - Ресурсы компонента по типу объекта
    """

    documents = yaml.safe_load_all((KUBE / path).read_text(encoding="utf-8"))
    return {item["kind"]: item for item in documents}


def test_pointers() -> None:
    """
    Сверяет версию DVC с отчетами до публикации.

    Возвращает:
        - None
    """

    index = json.loads(INDEX.read_text(encoding="utf-8"))
    report = json.loads((BASE / "artifacts/load_test.json").read_text(encoding="utf-8"))
    assert set(index) == set(FILES)
    assert index[FILES[0]]["sha256"] == report["dataset_sha256"]
    assert index["v3.onnx"]["sha256"] == report["model_sha256"]["fp32"]
    assert index["v3.pt"]["sha256"] == report["model_sha256"]["torch"]
    assert index["v3_int8.onnx"]["sha256"] == report["model_sha256"]["int8"]

    # В чистом клоне бинарные файлы могут отсутствовать до восстановления
    for name in FILES:
        pointer = INDEX.parent / "pointers" / f"{name}.dvc"
        output = yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]
        assert output["path"] == name
        source = BASE / ("data" if name.endswith(".csv") else "artifacts") / name
        if source.exists():
            verify(source.parent, (name,), index)
            assert source.stat().st_size == output["size"]
            assert (
                hashlib.md5(source.read_bytes(), usedforsecurity=False).hexdigest()
                == output["md5"]
            )


def test_corrupt_release(tmp_path: Path) -> None:
    """
    Проверяет остановку при повреждении графа.

    Аргументы:
        - tmp_path: изолированный каталог pytest

    Возвращает:
        - None
    """

    (tmp_path / "v3.onnx").write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(tmp_path, SERVING, json.loads(INDEX.read_text(encoding="utf-8")))


@pytest.mark.parametrize("name", ["api", "frontend"])
def test_workload(name: str) -> None:
    """
    Проверяет согласованность портов, масштабирования и обновлений.

    Аргументы:
        - name: имя компонента приложения

    Возвращает:
        - None
    """

    objects = manifests(f"application/{name}.yaml")
    deployment = objects["Deployment"]["spec"]
    service = objects["Service"]["spec"]
    template = deployment["template"]
    container = template["spec"]["containers"][0]

    # Service и пробы должны обращаться к одному порту
    assert service["selector"] == template["metadata"]["labels"]
    port = service["ports"][0]["targetPort"]
    assert port == container["ports"][0]["containerPort"]
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"]["port"] == port

    # Порог CPU рассчитывается относительно запроса ресурсов
    autoscaler = objects["HorizontalPodAutoscaler"]["spec"]
    assert autoscaler["scaleTargetRef"]["name"] == name
    assert 2 <= autoscaler["minReplicas"] < autoscaler["maxReplicas"]
    assert container["resources"]["requests"]["cpu"]
    assert deployment["strategy"]["rollingUpdate"]["maxUnavailable"] == 0
    assert objects["PodDisruptionBudget"]["spec"]["minAvailable"] == 1


def test_roles() -> None:
    """
    Контролирует разделение доступа миграций, API и интерфейса.

    Возвращает:
        - None
    """

    api = manifests("application/api.yaml")["Deployment"]
    frontend = manifests("application/frontend.yaml")["Deployment"]
    job = manifests("migration/migrate.yaml")["Job"]
    containers = [
        item["spec"]["template"]["spec"]["containers"][0]
        for item in (api, frontend, job)
    ]
    backend, ui, migration = containers
    assert backend["image"] == migration["image"]
    assert "env" not in ui
    assert backend["env"][0]["valueFrom"]["secretKeyRef"]["key"] == "SCORING_PASSWORD"
    assert (
        migration["env"][0]["valueFrom"]["secretKeyRef"]["key"] == "POSTGRES_PASSWORD"
    )
    assert (KUBE / "database/init.sql").read_bytes() == (
        BASE / "deployment/docker/init.sql"
    ).read_bytes()


def test_storage_network() -> None:
    """
    Проверяет изоляцию MinIO от внешней сети.

    Возвращает:
        - None
    """

    config = yaml.safe_load((BASE / "compose.dvc.yaml").read_text(encoding="utf-8"))
    assert config["networks"]["storage"]["internal"]
    for service in config["services"].values():
        assert "ports" not in service
        assert service["networks"] == ["storage"]


def test_rebuild_index(tmp_path: Path) -> None:
    """
    Проверяет воспроизводимость указателей в отдельном каталоге.

    Аргументы:
        - tmp_path: каталог для временной версии

    Возвращает:
        - None
    """

    from sessions_tasks.ml_model_deployment.scripts.pin_release import pin_release

    if not all((BASE / "artifacts" / name).exists() for name in FILES[1:]):
        pytest.skip("Не все веса восстановлены")

    target = tmp_path / "release.json"
    pin_release(BASE, target)
    assert target.read_bytes() == INDEX.read_bytes()
    for name in FILES:
        relative = f"pointers/{name}.dvc"
        assert (tmp_path / relative).read_bytes() == (
            INDEX.parent / relative
        ).read_bytes()
