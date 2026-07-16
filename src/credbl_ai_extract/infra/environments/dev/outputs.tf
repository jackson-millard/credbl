output "aws_region" {
  value = var.aws_region
}

output "pdf_bucket_name" {
  value = aws_s3_bucket.pdf_bucket.bucket
}

output "pdf_queue_url" {
  value = aws_sqs_queue.pdf_queue.id
}

output "pdf_queue_arn" {
  value = aws_sqs_queue.pdf_queue.arn
}

# PostgreSQL — use these to build CREDBL_DATABASE_URL / DATABASE_URL
output "db_endpoint" {
  description = "RDS hostname (no port)"
  value       = aws_db_instance.postgres.address
}

output "db_port" {
  value = aws_db_instance.postgres.port
}

output "db_name" {
  value = aws_db_instance.postgres.db_name
}

output "db_username" {
  value = aws_db_instance.postgres.username
}

output "db_master_user_secret_arn" {
  description = "Secrets Manager secret with master username/password JSON (aws secretsmanager get-secret-value)"
  value       = aws_db_instance.postgres.master_user_secret[0].secret_arn
}

output "app_env_secret_arns" {
  description = "Secrets Manager ARNs for API keys and tokens (one secret per env var name)"
  value       = { for k, s in aws_secretsmanager_secret.app_env : k => s.arn }
}

output "db_connection_url_template" {
  description = "Build async/sync URLs after reading password from Secrets Manager"
  value = <<-EOT
    postgresql+asyncpg://USER:PASSWORD@${aws_db_instance.postgres.address}:${aws_db_instance.postgres.port}/${aws_db_instance.postgres.db_name}
    postgresql+psycopg2://USER:PASSWORD@${aws_db_instance.postgres.address}:${aws_db_instance.postgres.port}/${aws_db_instance.postgres.db_name}
  EOT
}

output "ecr_api_repository_url" {
  description = "docker build -t ... && docker push here"
  value       = aws_ecr_repository.api.repository_url
}

output "alb_dns_name" {
  description = "HTTP API base URL (port 80): http://<this>/"
  value       = aws_lb.api.dns_name
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.app.name
}

output "ecs_service_name" {
  value = aws_ecs_service.api.name
}

# Frontend (S3 + CloudFront)
output "frontend_s3_bucket_name" {
  description = "Sync built Vite assets: aws s3 sync frontend/dist/ s3://<this> --delete"
  value       = aws_s3_bucket.frontend_web.bucket
}

output "cloudfront_distribution_id" {
  description = "Invalidate after deploy: aws cloudfront create-invalidation --distribution-id <this> --paths \"/*\""
  value       = aws_cloudfront_distribution.frontend.id
}

output "frontend_url" {
  description = "Primary HTTPS URL for the SPA (custom domain when configured)"
  value       = "https://${var.frontend_domain_names[0]}/"
}

output "frontend_cloudfront_url" {
  description = "Default CloudFront hostname (still works alongside custom domains)"
  value       = "https://${aws_cloudfront_distribution.frontend.domain_name}/"
}