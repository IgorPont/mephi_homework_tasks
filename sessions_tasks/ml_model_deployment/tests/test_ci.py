"""Проверки CI/CD без связи с реестром и кластером."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from ..ci import build, deploy

WORKFLOWS = build.ROOT / ".github/workflows"
IMAGES = {
    name: f"ghcr.io/test/scoring-{name}@sha256:" + "a" * 64 for name in deploy.SERVICES
}


def test_pipeline() -> None:
    """
    Проверяет ограничения публикации и порядок продвижения сборки.

    Возвращает:
        - None
    """

    workflow = yaml.safe_load((WORKFLOWS / "scoring.yml").read_text())
    jobs = workflow["jobs"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "pull_request_target" not in workflow["on"]
    assert set(jobs["publish"]["needs"]) == {"test", "security"}
    for condition in ("SCORING_PUBLISH", "refs/heads/main", "event_name == 'push'"):
        assert condition in jobs["publish"]["if"]
    assert "staging" in jobs["production"]["needs"]
    for target in ("staging", "production"):
        assert jobs[target]["with"]["api"] == "${{ needs.publish.outputs.api }}"
        assert (
            jobs[target]["with"]["frontend"] == "${{ needs.publish.outputs.frontend }}"
        )
        assert jobs[target]["with"]["target"] == target
        assert jobs[target]["uses"] == "./.github/workflows/scoring-deploy.yml"


def test_lock() -> None:
    """
    Проверяет однозначность версий из общего файла Poetry.

    Возвращает:
        - None
    """

    assert {row.split("==")[0] for row in build.requirements()} == set(build.PACKAGES)


def test_overlays(tmp_path: Path) -> None:
    """
    Проверяет согласованность миграции и API.

    Аргументы:
        - tmp_path: каталог временного окружения

    Возвращает:
        - None
    """

    deploy.prepare(tmp_path, IMAGES, "staging.example.test", "123-1")
    app = yaml.safe_load((tmp_path / "application/kustomization.yaml").read_text())
    job = yaml.safe_load((tmp_path / "migration/kustomization.yaml").read_text())
    assert job["images"] == app["images"][:1]
    assert job["nameSuffix"] == "-123-1"
    assert "staging.example.test" in (tmp_path / "application/ingress.yaml").read_text()


@pytest.mark.parametrize(
    "image", ["api:latest", "ghcr.io/test/api:dev", "ghcr.io/test/api@sha256:abc"]
)
def test_invalid_image(tmp_path: Path, image: str) -> None:
    """
    Запрещает замену проверенного digest изменяемым тегом.

    Аргументы:
        - tmp_path: каталог сборки
        - image: некорректная ссылка

    Возвращает:
        - None
    """

    with pytest.raises(ValueError, match="digest"):
        deploy.prepare(tmp_path, IMAGES | {"api": image}, "example.test", "123-2")


@pytest.mark.parametrize("existing", [True, False])
def test_failure(existing: bool) -> None:
    """
    Проверяет сохранение ошибки после отката и первую установку.

    Аргументы:
        - existing: наличие предыдущих ревизий

    Возвращает:
        - None
    """

    def response(*args: str) -> str:
        """
        Подменяет ответы Kubernetes.

        Аргументы:
            - args: аргументы команды

        Возвращает:
            - Снимок ревизии для существующего сервиса
        """

        if args[0] == "get" and existing:
            revision = "7" if args[1] == "deployment/api" else "4"
            return json.dumps(
                {
                    "metadata": {
                        "annotations": {"deployment.kubernetes.io/revision": revision}
                    }
                }
            )
        return ""

    with (
        patch.object(deploy, "kubectl", side_effect=response) as client,
        patch.object(deploy, "monitor", side_effect=RuntimeError("SHA-256")),
        pytest.raises(RuntimeError, match="SHA-256"),
    ):
        deploy.rollout(Path("application"), "a" * 64)

    undo = [
        item.args
        for item in client.call_args_list
        if item.args[:2] == ("rollout", "undo")
    ]
    assert undo == (
        [
            ("rollout", "undo", "deployment/frontend", "--to-revision=4"),
            ("rollout", "undo", "deployment/api", "--to-revision=7"),
        ]
        if existing
        else []
    )


def test_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Не допускает развертывание в системном пространстве имен.

    Аргументы:
        - monkeypatch: изолированные переменные окружения

    Возвращает:
        - None
    """

    monkeypatch.setenv("NAMESPACE", "kube-system")
    with pytest.raises(ValueError, match="namespace"):
        deploy.kubectl("get", "pods")
