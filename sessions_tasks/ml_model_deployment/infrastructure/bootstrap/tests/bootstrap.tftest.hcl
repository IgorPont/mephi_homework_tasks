mock_provider "yandex" {}

variables {
  folder_id = "b1g00000000000000000"
}

run "staging_state" {
  command = plan

  variables {
    environment = "staging"
  }

  assert {
    condition     = output.state_bucket == "scoring-staging-state-b1g00000000000000000"
    error_message = "Проверьте имя бакета staging."
  }
}

run "production_state" {
  command = plan

  variables {
    environment = "production"
  }

  assert {
    condition     = output.state_bucket == "scoring-production-state-b1g00000000000000000"
    error_message = "Проверьте имя бакета production."
  }
}
