mock_provider "yandex" {}

variables {
  environment = "staging"
  folder_id   = "b1g00000000000000000"
  cluster_id  = "cat00000000000000000"
  bucket_name = "scoring-staging-dvc-b1g00000000000000000"
}

run "staging_dashboards" {
  command = plan

  assert {
    condition = (
      length(yandex_monitoring_dashboard.scoring["kubernetes"].widgets) == 4 &&
      length(yandex_monitoring_dashboard.scoring["storage"].widgets) == 2 &&
      output.thresholds.min_nodes == 1
    )
    error_message = "Проверьте панели staging и минимальное число узлов."
  }
}

run "production_queries" {
  command = plan

  variables {
    environment = "production"
    bucket_name = "scoring-production-dvc-b1g00000000000000000"
  }

  assert {
    condition = (
      alltrue([for panel in local.charts.kubernetes : strcontains(panel.query, var.cluster_id)]) &&
      alltrue([for panel in local.charts.storage : strcontains(panel.query, var.bucket_name)]) &&
      output.thresholds.min_nodes == 3 &&
      yandex_monitoring_dashboard.scoring["storage"].name == "scoring-production-storage"
    )
    error_message = "Метрики должны относиться только к ресурсам production."
  }
}

run "reader_permissions" {
  command = plan

  assert {
    condition = (
      length(yandex_resourcemanager_folder_iam_member.reader) == 2 &&
      yandex_resourcemanager_folder_iam_member.reader["monium.metrics.reader"].role == "monium.metrics.reader" &&
      yandex_resourcemanager_folder_iam_member.reader["monium.dashboards.viewer"].role == "monium.dashboards.viewer"
    )
    error_message = "Учетной записи нужны только права чтения метрик и дашбордов."
  }
}
