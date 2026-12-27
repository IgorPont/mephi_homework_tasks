#!/usr/bin/env bash
# Запуск из корня репозитория без публикации и подключения к кластеру
set -euo pipefail
task=sessions_tasks/ml_model_deployment
python -m black --check "$task"
python -m ruff check --no-fix "$task"
python -m pytest "$task/tests" -q
docker run --rm -v "$PWD/.github/workflows:/repo/.github/workflows:ro" -w /repo \
    rhysd/actionlint:1.7.9 .github/workflows/scoring.yml .github/workflows/scoring-deploy.yml
sh "$task/scripts/check_manifests.sh"
