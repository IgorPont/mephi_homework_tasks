#!/usr/bin/env bash
# Только для одноразового виртуального окружения runner
set -euo pipefail
: "${VIRTUAL_ENV:?Сначала активируйте окружение CI}"
lock=$(mktemp)
trap 'rm -f "$lock"' EXIT
python -m sessions_tasks.ml_model_deployment.ci.build --requirements > "$lock"

# Исключаем библиотеки CUDA из CPU-сборки Linux
python -m pip install --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' "$lock")"
python -m pip install -r "$lock"
python -m pip check
