#!/bin/sh
# Только для локального Kubernetes с доступом к образам Docker Desktop
set -eu
cd "$(dirname "$0")"
namespace=scoring-local
context=docker-desktop
cluster() {
    kubectl --context "$context" "$@"
}
scoring() {
    cluster -n "$namespace" "$@"
}

# Не применяем конфигурацию к текущему облачному контексту
test "$(kubectl config current-context)" = "$context" || {
    echo "Требуется локальный контекст docker-desktop" >&2
    exit 1
}
cluster create namespace "$namespace" --dry-run=client -o yaml | cluster apply -f -

# Не меняем пароли уже инициализированного тома PostgreSQL
if [ -z "$(scoring get secret scoring-db --ignore-not-found -o name)" ]; then
    test -z "$(scoring get pvc data-postgres-0 --ignore-not-found -o name)" || {
        echo "Восстановите Secret для существующего тома" >&2
        exit 1
    }
    python -c 'import json, secrets
print(json.dumps({"apiVersion":"v1", "kind":"Secret", "metadata":{"name":"scoring-db"},
"stringData":{k:secrets.token_hex(32) for k in ("POSTGRES_PASSWORD","SCORING_PASSWORD")}}))' | scoring create -f -
fi

# Дожидаемся схемы до запуска API
scoring apply -f application/network.yaml
scoring apply -k database
scoring rollout status statefulset/postgres --timeout=240s
scoring delete job migrate --ignore-not-found --wait=true
scoring apply -k migration
scoring wait --for=condition=complete job/migrate --timeout=200s
scoring apply -k application
for service in api frontend; do
    scoring rollout status "deployment/$service" --timeout=360s
done
scoring get pods,svc,hpa,ingress
