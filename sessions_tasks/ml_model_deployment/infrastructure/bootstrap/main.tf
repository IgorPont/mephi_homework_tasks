# Первичная конфигурация не зависит от еще не созданного S3 backend
provider "yandex" {
  folder_id = var.folder_id
}

module "state" {
  source      = "../modules/storage"
  folder_id   = var.folder_id
  environment = var.environment
  purpose     = "state"
}

output "state_bucket" {
  description = "Значение bucket для инициализации основного проекта"
  value       = module.state.bucket_name
}

output "backend_account_id" {
  description = "Сервисный аккаунт для чтения и записи состояния"
  value       = module.state.client_ids["backend"]
}
