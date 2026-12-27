#!/usr/bin/env bash
# Проверка из корня репозитория без сборки, публикации и изменения данных
set -euo pipefail
task=sessions_tasks/ml_model_deployment
poetry check --lock
(
    cd "$task"
    # Значения нужны только для интерполяции обязательных переменных Compose
    export POSTGRES_PASSWORD=validation SCORING_PASSWORD=validation
    docker compose -f compose.yaml -f compose.monitoring.yaml \
        -f compose.drift.yaml -f compose.retraining.yaml config --quiet
)
python -m black --check "$task"
python -m ruff check --no-fix "$task"
python -m pytest "$task/tests" -q -rs -o addopts=""
