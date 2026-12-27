"""Проверки документации, доступной преподавателю из репозитория."""

import re
from pathlib import Path

import yaml

BASE = Path(__file__).resolve().parents[1]


def test_review_links():
    """Проверяет локальные ссылки и явные якоря в маршрутах демонстрации."""
    for name in ("README.md", "docs/DEMO.md", "docs/evidence/CHECKS.md"):
        page = BASE / name
        for link in re.findall(r"\]\((?!https?://)([^)]+)\)", page.read_text()):
            path, _, anchor = link.partition("#")
            target = page.parent / path if path else page
            assert target.exists(), (name, link)
            if anchor:
                assert f'id="{anchor}"' in target.read_text(), (name, link)


def test_api_resources():
    """Сверяет лимиты и цель HPA в документации с манифестом API."""
    source = BASE / "deployment/kubernetes/application/api.yaml"
    objects = {
        doc["kind"]: doc["spec"] for doc in yaml.safe_load_all(source.read_text())
    }
    containers = objects["Deployment"]["template"]["spec"]["containers"]
    resources = next(c["resources"] for c in containers if c["name"] == "api")
    hpa = objects["HorizontalPodAutoscaler"]
    cpu = next(m["resource"] for m in hpa["metrics"] if m["resource"]["name"] == "cpu")
    for name in (
        "docs/BENCHMARK.md",
        "models/benchmark.md.template",
        "docs/INFRASTRUCTURE.md",
    ):
        text = (BASE / name).read_text()
        for values in (resources["requests"], resources["limits"]):
            assert f'{values["cpu"]} CPU' in text, name
            assert values["memory"] in text, name
        assert f'{hpa["minReplicas"]}-{hpa["maxReplicas"]} реплик' in text, name
        assert f'{cpu["target"]["averageUtilization"]}%' in text, name
