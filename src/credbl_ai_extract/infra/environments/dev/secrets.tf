# One Secrets Manager secret per sensitive environment variable injected into the ECS task.
# After the first apply, set real values in the AWS console or CLI; Terraform will not
# overwrite secret_string (lifecycle ignore_changes) so manual rotations stay safe.

locals {
  managed_secret_env_names = toset([
    "CLERK_SECRET_KEY",
    "GEMINI_API_KEY",
    "LLAMA_CLOUD_API_KEY",
    "QDRANT_API_KEY",
  ])
}

resource "aws_secretsmanager_secret" "app_env" {
  for_each = local.managed_secret_env_names

  name        = "${var.app_name}/${var.environment}/env/${each.key}"
  description = "ECS API task: ${each.key} (${var.app_name}-${var.environment})"

  tags = {
    App         = var.app_name
    Environment = var.environment
    EnvVar      = each.key
  }
}

resource "aws_secretsmanager_secret_version" "app_env" {
  for_each = aws_secretsmanager_secret.app_env

  secret_id = each.value.id
  secret_string = trimspace(
    lookup(var.app_secret_initial_values, each.key, "CHANGE_ME_UPDATE_IN_AWS_SECRETS_MANAGER")
  )

  lifecycle {
    ignore_changes = [secret_string]
  }
}

locals {
  app_secret_entries = [
    for name in sort(tolist(local.managed_secret_env_names)) : {
      name      = name
      valueFrom = aws_secretsmanager_secret.app_env[name].arn
    }
  ]
}
