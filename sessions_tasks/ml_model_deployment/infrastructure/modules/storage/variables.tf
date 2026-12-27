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

variable "purpose" {
  description = "Назначение бакета определяет права и срок хранения версий"
  type        = string
  nullable    = false

  validation {
    condition     = contains(["state", "dvc"], var.purpose)
    error_message = "Допустимы только state и dvc."
  }
}
