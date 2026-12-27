variable "environment" {
  description = "Окружение кредитного скоринга"
  type        = string
  nullable    = false

  validation {
    condition     = contains(["staging", "production"], var.environment)
    error_message = "Допустимы только staging и production."
  }
}
