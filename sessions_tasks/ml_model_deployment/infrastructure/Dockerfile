# Terraform остается внутри Linux-образа Docker Desktop
FROM hashicorp/terraform:1.13.5

ENV CHECKPOINT_DISABLE=1 \
    TF_INPUT=0 \
    TF_IN_AUTOMATION=1 \
    HOME=/tmp

# Кешируем установку провайдера отдельно от исходного кода модулей
WORKDIR /opt/scoring
RUN chown 10001:10001 /opt/scoring
USER 10001:10001
COPY versions.tf ./
COPY --chown=10001:10001 modules/network/mirror.tfrc /opt/mirror.tfrc
ARG TF_MIRROR=0
RUN set -eu; \
    if [ "$TF_MIRROR" = "1" ]; then \
        export TF_CLI_CONFIG_FILE=/opt/mirror.tfrc; \
    fi; \
    terraform init -backend=false -input=false -no-color

# Передаем только файлы из разрешенного списка .dockerignore
COPY main.tf variables.tf backend.tf ./
RUN mkdir bootstrap
COPY --chown=10001:10001 bootstrap/ ./bootstrap/
COPY --chown=10001:10001 modules/ ./modules/
COPY tests/ ./tests/
COPY check_network.sh /opt/check_network.sh

# Используем один пакет провайдера для модулей и их совместной проверки
RUN set -eu; \
    if [ "$TF_MIRROR" = "1" ]; then \
        export TF_CLI_CONFIG_FILE=/opt/mirror.tfrc; \
    fi; \
    terraform init -backend=false -input=false -no-color -lockfile=readonly; \
    for module in modules/network modules/kubernetes modules/storage modules/monitoring bootstrap; do \
        cp .terraform.lock.hcl "$module/"; \
        terraform -chdir="$module" init -backend=false -input=false -no-color \
            -plugin-dir=/opt/scoring/.terraform/providers -lockfile=readonly; \
    done

ENTRYPOINT ["/bin/sh", "/opt/check_network.sh"]
