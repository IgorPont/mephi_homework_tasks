# Для локальных тестов нужен Terraform с поддержкой mock_provider
terraform {
  required_version = ">= 1.7.0, < 2.0.0"

  required_providers {
    yandex = {
      source  = "yandex-cloud/yandex"
      version = "0.272.0"
    }
  }
}
