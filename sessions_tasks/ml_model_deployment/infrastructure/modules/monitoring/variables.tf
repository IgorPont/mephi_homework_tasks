variable "environment" {
  description = "Окружение кредитного скоринга"
  type        = string
  nullable    = false

  validation {
    condition     = contains(["staging", "production"], var.environment)
    error_message = "Допустимы только staging и production."
  }
}

variable "folder_id" {
  description = "Каталог для инфраструктуры выбранного окружения"
  type        = string
  nullable    = false
}

variable "cluster_id" {
  description = "Кластер, для которого собираются метрики узлов"
  type        = string
  nullable    = false
}

variable "bucket_name" {
  description = "Бакет с артефактами DVC выбранного окружения"
  type        = string
  nullable    = false
}
