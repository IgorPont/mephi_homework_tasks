locals {
  # Состояние доступно только отдельному клиенту Terraform
  profiles = {
    state = {
      backend = "storage.uploader"
    }
    dvc = {
      training = "storage.uploader"
      serving  = "storage.viewer"
    }
  }

  roles = local.profiles[var.purpose]
}

resource "yandex_iam_service_account" "client" {
  for_each = local.roles

  name      = "${local.prefix}-${each.key}"
  folder_id = var.folder_id
}

# Назначения ограничены одним бакетом, статические ключи не создаются
resource "yandex_storage_bucket_iam_binding" "client" {
  for_each = local.roles

  bucket  = yandex_storage_bucket.scoring.bucket
  role    = each.value
  members = ["serviceAccount:${yandex_iam_service_account.client[each.key].id}"]
}

output "client_ids" {
  description = "Сервисные аккаунты по назначению"
  value       = { for name, account in yandex_iam_service_account.client : name => account.id }
}
