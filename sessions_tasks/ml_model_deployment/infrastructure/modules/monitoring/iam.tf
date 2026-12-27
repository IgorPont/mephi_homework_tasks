# Доступ к метрикам не требует чтения моделей и состояния Terraform
resource "yandex_iam_service_account" "reader" {
  folder_id = var.folder_id
  name      = "scoring-${var.environment}-metrics"
}

resource "yandex_resourcemanager_folder_iam_member" "reader" {
  for_each = toset(["monium.metrics.reader", "monium.dashboards.viewer"])

  folder_id = var.folder_id
  role      = each.value
  member    = "serviceAccount:${yandex_iam_service_account.reader.id}"
}
