# Подмена действует на все сценарии этого файла
mock_provider "yandex" {}

run "staging_network" {
  command = plan

  variables {
    environment = "staging"
  }

  assert {
    condition = (
      yandex_vpc_network.scoring.name == "credit-scoring-staging" &&
      length(yandex_vpc_subnet.nodes) == 1 &&
      one(yandex_vpc_subnet.nodes["ru-central1-a"].v4_cidr_blocks) == "10.10.0.0/24"
    )
    error_message = "Проверьте сеть и подсеть staging."
  }
}

run "production_network" {
  command = plan

  variables {
    environment = "production"
  }

  assert {
    condition = (
      yandex_vpc_network.scoring.name == "credit-scoring-production" &&
      length(yandex_vpc_subnet.nodes) == 3 &&
      one(yandex_vpc_subnet.nodes["ru-central1-a"].v4_cidr_blocks) == "10.20.0.0/24" &&
      one(yandex_vpc_subnet.nodes["ru-central1-b"].v4_cidr_blocks) == "10.20.1.0/24" &&
      one(yandex_vpc_subnet.nodes["ru-central1-d"].v4_cidr_blocks) == "10.20.2.0/24"
    )
    error_message = "Проверьте разбиение production по зонам."
  }

  assert {
    condition     = output.pod_cidr == "10.21.0.0/16" && output.service_cidr == "10.22.0.0/16"
    error_message = "Изменились адреса Pod или Service."
  }
}

run "reject_unknown_environment" {
  command = plan

  variables {
    environment = "development"
  }

  expect_failures = [var.environment]
}
