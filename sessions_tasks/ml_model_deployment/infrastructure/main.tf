# Один корневой модуль соответствует одному окружению
provider "yandex" {
  folder_id = var.folder_id
}

module "network" {
  source      = "./modules/network"
  environment = var.environment
}

module "kubernetes" {
  source      = "./modules/kubernetes"
  environment = var.environment
  folder_id   = var.folder_id
  network     = module.network
  enable_gpu  = var.enable_gpu
}

output "cluster_id" {
  description = "Идентификатор кластера для последующих модулей"
  value       = module.kubernetes.cluster_id
}

# Бакет состояния имеет отдельный жизненный цикл в bootstrap
module "artifacts" {
  source      = "./modules/storage"
  folder_id   = var.folder_id
  environment = var.environment
  purpose     = "dvc"
}

output "dvc_remote" {
  description = "Путь хранилища DVC для выбранного окружения"
  value       = "s3://${module.artifacts.bucket_name}/models"
}

output "dvc_account_ids" {
  description = "Идентификаторы клиентов обучения и доставки"
  value       = module.artifacts.client_ids
}

# Мониторинг получает идентификаторы из модулей текущего окружения
module "monitoring" {
  source      = "./modules/monitoring"
  environment = var.environment
  folder_id   = var.folder_id
  cluster_id  = module.kubernetes.cluster_id
  bucket_name = module.artifacts.bucket_name
}

output "dashboard_ids" {
  description = "Дашборды Kubernetes и Object Storage в Monium"
  value       = module.monitoring.dashboard_ids
}
