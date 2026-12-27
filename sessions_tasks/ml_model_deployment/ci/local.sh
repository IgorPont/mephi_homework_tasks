#!/usr/bin/env bash
# Изолированный прогон CI без обращения к GHCR и Kubernetes
set -euo pipefail
task=sessions_tasks/ml_model_deployment
bundle=$(mktemp -d)
trap 'rm -rf "$bundle"' EXIT
python -m sessions_tasks.ml_model_deployment.ci.build "$bundle"
bash "$task/ci/check.sh"
python -m sessions_tasks.ml_model_deployment.ci.smoke "$bundle/validation_onnx.json"
bash "$task/ci/scan.sh" "$bundle"
echo "CI | Сборка, тесты, PostgreSQL и Trivy | OK"
