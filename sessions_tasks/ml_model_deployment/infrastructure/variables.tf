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

variable "enable_gpu" {
  description = "Дополнительная группа для обучения модели"
  type        = bool
  default     = false
  nullable    = false
}
