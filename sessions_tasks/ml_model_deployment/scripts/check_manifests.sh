#!/bin/sh
# Рендерим локально без подключения к кластеру и передачи kubeconfig
set -eu
cd "$(dirname "$0")/../deployment/kubernetes"
result=$(mktemp)
trap 'rm -f "$result"' EXIT
docker run --rm --network=none -v "$PWD:/config:ro" \
    registry.k8s.io/kubectl:v1.32.3 kustomize /config > "$result"
test -s "$result"
docker run --rm -i ghcr.io/yannh/kubeconform:v0.6.7 \
    -strict -summary -kubernetes-version 1.32.0 < "$result"
