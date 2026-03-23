variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "app_name" {
  type    = string
  default = "credbl"
}

variable "pdf_bucket_name" {
  type = string
}

variable "environment" {
  description = "Environment name"
  type        = string
}