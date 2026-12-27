#!/bin/sh
# Первое нарушение останавливает все последующие проверки
set -eu

printf '%s\n' 'Terraform | Версия CLI'
terraform version

printf '%s\n' 'Terraform | Форматирование конфигурации'
terraform fmt -check -diff -recursive

# Каждый набор тестов запускается в своей рабочей директории
(
    cd modules/network
    printf '%s\n' 'Terraform | VPC'
    terraform validate -no-color
    terraform test -no-color -filter=tests/network.tftest.hcl
)

(
    cd modules/kubernetes
    printf '%s\n' 'Terraform | Managed Kubernetes'
    terraform validate -no-color
    terraform test -no-color -filter=tests/kubernetes.tftest.hcl
)

(
    cd modules/storage
    printf '%s\n' 'Terraform | Object Storage'
    terraform validate -no-color
    terraform test -no-color -filter=tests/storage.tftest.hcl
)

(
    cd bootstrap
    printf '%s\n' 'Terraform | Бакет состояния'
    terraform validate -no-color
    terraform test -no-color -filter=tests/bootstrap.tftest.hcl
)

(
    cd modules/monitoring
    printf '%s\n' 'Terraform | Monium'
    terraform validate -no-color
    terraform test -no-color -filter=tests/monitoring.tftest.hcl
)

printf '%s\n' 'Terraform | Совместный план VPC, Kubernetes, DVC и Monium'
terraform validate -no-color
terraform test -no-color -filter=tests/stack.tftest.hcl
