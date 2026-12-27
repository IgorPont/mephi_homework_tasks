locals {
  # Идентификатор каталога снижает риск совпадения глобальных имен
  prefix = "scoring-${var.environment}-${var.purpose}"
  days   = var.purpose == "state" ? 90 : 30
}

resource "yandex_storage_bucket" "scoring" {
  folder_id     = var.folder_id
  bucket        = "${local.prefix}-${var.folder_id}"
  force_destroy = false

  anonymous_access_flags {
    read        = false
    list        = false
    config_read = false
  }

  versioning {
    enabled = true
  }

  # Активные объекты сохраняются независимо от даты загрузки
  lifecycle_rule {
    id      = "previous-versions"
    enabled = true

    filter {
      prefix = ""
    }

    noncurrent_version_expiration {
      days = local.days
    }
  }

  lifecycle_rule {
    id                                     = "unfinished-uploads"
    enabled                                = true
    abort_incomplete_multipart_upload_days = 7

    filter {
      prefix = ""
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}

# Управляем ACL отдельно от настроек бакета и назначений IAM
resource "yandex_storage_bucket_grant" "private" {
  bucket = yandex_storage_bucket.scoring.bucket
  acl    = "private"
}

output "bucket_name" {
  description = "Имя бакета для подключения клиента"
  value       = yandex_storage_bucket.scoring.bucket
}
