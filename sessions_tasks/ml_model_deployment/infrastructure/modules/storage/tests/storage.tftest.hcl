mock_provider "yandex" {}

variables {
  folder_id   = "b1g00000000000000000"
  environment = "staging"
  purpose     = "state"
}

run "private_state" {
  command = plan

  assert {
    condition = (
      yandex_storage_bucket_grant.private.bucket == yandex_storage_bucket.scoring.bucket &&
      yandex_storage_bucket_grant.private.acl == "private" &&
      !yandex_storage_bucket.scoring.force_destroy &&
      one(yandex_storage_bucket.scoring.versioning).enabled &&
      !one(yandex_storage_bucket.scoring.anonymous_access_flags).read &&
      !one(yandex_storage_bucket.scoring.anonymous_access_flags).list &&
      !one(yandex_storage_bucket.scoring.anonymous_access_flags).config_read
    )
    error_message = "Проверьте приватность и версионирование состояния."
  }

  assert {
    condition = (
      length(yandex_storage_bucket_iam_binding.client) == 1 &&
      yandex_storage_bucket_iam_binding.client["backend"].role == "storage.uploader" &&
      one([for rule in yandex_storage_bucket.scoring.lifecycle_rule :
        one(rule.noncurrent_version_expiration).days if rule.id == "previous-versions"
      ]) == 90
    )
    error_message = "Проверьте роль Terraform и срок хранения версий."
  }
}

run "dvc_roles" {
  command = plan

  variables {
    purpose     = "dvc"
    environment = "production"
  }

  assert {
    condition = (
      yandex_storage_bucket_grant.private.bucket == yandex_storage_bucket.scoring.bucket &&
      yandex_storage_bucket_grant.private.acl == "private" &&
      length(yandex_storage_bucket_iam_binding.client) == 2 &&
      yandex_storage_bucket_iam_binding.client["training"].role == "storage.uploader" &&
      yandex_storage_bucket_iam_binding.client["serving"].role == "storage.viewer" &&
      one(yandex_storage_bucket.scoring.versioning).enabled
    )
    error_message = "Обучению разрешена запись, доставке только чтение."
  }

  assert {
    condition = (
      one([for rule in yandex_storage_bucket.scoring.lifecycle_rule :
        one(rule.noncurrent_version_expiration).days if rule.id == "previous-versions"
      ]) == 30 &&
      one([for rule in yandex_storage_bucket.scoring.lifecycle_rule :
        rule.abort_incomplete_multipart_upload_days if rule.id == "unfinished-uploads"
      ]) == 7 &&
      alltrue([for rule in yandex_storage_bucket.scoring.lifecycle_rule :
        rule.enabled && length(rule.expiration) == 0
      ])
    )
    error_message = "Проверьте очистку старых версий без удаления текущих объектов."
  }
}

run "reject_unknown_purpose" {
  command = plan

  variables {
    purpose = "logs"
  }

  expect_failures = [var.purpose]
}
