#!/usr/bin/env bash
# Проверяем архивы до публикации и не передаем сканеру сокет Docker
set -euo pipefail
bundle=$(cd "$1" && pwd)
cache=$(mktemp -d)
trap 'rm -rf "$cache"' EXIT
scan() {
    docker run --rm -u "$(id -u):$(id -g)" -e TRIVY_CACHE_DIR=/cache \
        -v "$cache:/cache" -v "$bundle:/release:ro" \
        -v "$PWD/sessions_tasks/ml_model_deployment:/project:ro" \
        -v "$PWD/.github/workflows:/workflows:ro" \
        aquasec/trivy:0.70.0 "$@"
}
scan fs --scanners secret --exit-code 1 --skip-files /project/.env /project
scan fs --scanners secret --exit-code 1 /workflows

# Сохраняем отказ даже при успешной проверке следующего образа
failed=0
for name in api frontend; do
    echo "Trivy | $name"
    report="$cache/$name.json"
    code=0
    scan image --input "/release/$name.tar" --scanners vuln,secret \
        --severity HIGH,CRITICAL --ignore-unfixed --exit-code 10 \
        --format json > "$report" || code=$?
    if [ "$code" -ne 0 ]; then
        failed=1
    fi

    # Отличаем сбой сканера от обнаруженных проблем
    case "$code" in
        0|10) python3 sessions_tasks/ml_model_deployment/ci/scan_report.py "$report" || failed=1 ;;
        *) echo "Trivy | Ошибка запуска | $name | Код $code" >&2 ;;
    esac
done
exit "$failed"
