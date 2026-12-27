mock_provider "yandex" {}

variables {
  folder_id = "b1g00000000000000000"
}

run "staging_stack" {
  command = plan

  variables {
    environment = "staging"
  }

  assert {
    condition = (
      module.monitoring.thresholds.min_nodes == length(module.kubernetes.capacity.cpu) &&
      length(output.dashboard_ids) == 2
    )
    error_message = "Проверьте число дашбордов и порог доступности CPU-групп."
  }

  assert {
    condition     = output.dvc_remote == "s3://scoring-staging-dvc-b1g00000000000000000/models"
    error_message = "Проверьте хранилище моделей staging."
  }

  assert {
    condition = (
      module.kubernetes.capacity.masters == 1 &&
      one(module.kubernetes.capacity.groups) == "cpu-ru-central1-a" &&
      module.kubernetes.capacity.cpu["cpu-ru-central1-a"] == 2
    )
    error_message = "Проверьте связь VPC и кластера staging."
  }
}

run "production_stack" {
  command = plan

  variables {
    environment = "production"
  }

  assert {
    condition = (
      module.monitoring.thresholds.min_nodes == length(module.kubernetes.capacity.cpu) &&
      length(output.dashboard_ids) == 2
    )
    error_message = "Проверьте число дашбордов и порог доступности CPU-групп."
  }

  assert {
    condition     = output.dvc_remote == "s3://scoring-production-dvc-b1g00000000000000000/models"
    error_message = "Проверьте хранилище моделей production."
  }

  assert {
    condition = (
      module.kubernetes.capacity.masters == 3 &&
      length(module.kubernetes.capacity.groups) == 3 &&
      alltrue([for zone in keys(module.network.subnet_ids) :
        module.kubernetes.capacity.cpu["cpu-${zone}"] == 4
      ])
    )
    error_message = "В каждой зоне production нужна группа до четырех узлов."
  }
}
