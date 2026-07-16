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

# --- PostgreSQL (RDS) ---

variable "db_engine_version" {
  description = "PostgreSQL major.minor for RDS"
  type        = string
  default     = "16"
}

variable "db_instance_class" {
  description = "RDS instance size (e.g. db.t4g.micro for dev)"
  type        = string
  default     = "db.t4g.micro"
}

variable "db_allocated_storage" {
  description = "Initial allocated storage in GB"
  type        = number
  default     = 20
}

variable "db_max_allocated_storage" {
  description = "Autoscaling cap in GB (set 0 to disable autoscaling)"
  type        = number
  default     = 100
}

variable "db_name" {
  description = "Database name (created on the instance)"
  type        = string
  default     = "credbl"
}

variable "db_username" {
  description = "Master username (not 'rdsadmin' / 'postgres' reserved patterns avoided)"
  type        = string
  default     = "credbl"
}

variable "db_publicly_accessible" {
  description = "If true, instance gets a public IP (easier for local dev; use false + VPN/bastion for prod)"
  type        = bool
  default     = true
}

variable "db_allowed_cidrs" {
  description = "CIDRs allowed to reach PostgreSQL (restrict in production)"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "db_deletion_protection" {
  type    = bool
  default = false
}

variable "db_apply_immediately" {
  description = "Apply changes immediately (useful in dev)"
  type        = bool
  default     = true
}

variable "db_backup_retention_days" {
  type    = number
  default = 1
}

variable "db_performance_insights_enabled" {
  type    = bool
  default = false
}

# --- ECS Fargate + ALB ---

variable "ecs_cpu" {
  description = "Fargate task CPU units (e.g. 512 = 0.5 vCPU)"
  type        = number
  default     = 512
}

variable "ecs_memory" {
  description = "Fargate task memory (MiB); must match CPU for Fargate"
  type        = number
  default     = 1024
}

variable "ecs_desired_count" {
  type    = number
  default = 1
}

variable "ecs_container_image_tag" {
  description = "Image tag in ECR (build and push after first apply)"
  type        = string
  default     = "latest"
}

variable "ecs_alb_ingress_cidrs" {
  description = "CIDRs allowed to reach the ALB on port 80"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "ecs_start_worker_with_server" {
  description = "If true, starts SQS worker in-process (needs worker deps in image; often false on Fargate)"
  type        = bool
  default     = true
}

variable "ecs_run_migrations_on_startup" {
  description = "If false, API tasks skip Alembic on boot (run migrations once in CI or a one-off task instead)"
  type        = bool
  default     = true
}

# --- Clerk JWT (credbl-base-token) ---

variable "ecs_clerk_jwt_audience" {
  description = "Must match the aud claim in the Clerk JWT template"
  type        = string
  default     = "https://getcredbl.com"
}

variable "ecs_clerk_authorized_parties" {
  description = "Comma-separated allowed azp origins (e.g. https://getcredbl.com,http://localhost:5173). Empty skips azp check (not recommended for production)."
  type        = string
  default     = ""
}

# --- App secrets (Secrets Manager; see secrets.tf) ---

variable "app_secret_initial_values" {
  description = <<-EOT
    Optional map of env var name -> initial secret string for first-time terraform apply.
    Keys must match secrets.tf (CLERK_SECRET_KEY, GEMINI_API_KEY, etc.).
    If omitted, a placeholder is stored; update values in Secrets Manager after apply.
    After the first version exists, Terraform ignores changes to secret values (see secrets.tf lifecycle).
  EOT
  type        = map(string)
  sensitive   = true
  default     = {}
}

# --- Frontend (S3 + CloudFront) ---

variable "cloudfront_price_class" {
  description = "CloudFront price class (e.g. PriceClass_100 for US/Europe/Israel)"
  type        = string
  default     = "PriceClass_100"
}

variable "frontend_domain_names" {
  description = "CloudFront alternate domain names (must match ACM certificate SANs)"
  type        = list(string)
  default     = ["getcredbl.com", "www.getcredbl.com"]
}

variable "frontend_acm_certificate_arn" {
  description = "ACM certificate ARN in us-east-1 for CloudFront custom domains"
  type        = string
}

variable "frontend_route53_zone_id" {
  description = "Route53 hosted zone ID for A/AAAA aliases to CloudFront. Null skips DNS records (create manually if IAM lacks route53:ChangeResourceRecordSets)."
  type        = string
  default     = null
}

variable "ecs_cors_extra_origins" {
  description = "Additional allowed browser origins for CREDBL_CORS_ORIGINS (prepended with custom domains + CloudFront URL in ecs.tf)"
  type        = list(string)
  default     = ["http://localhost:5173"]
}