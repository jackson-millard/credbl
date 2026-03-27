# Dev environment (AWS)

## Apply

```bash
cd src/credible_ai_extract/infra/environments/dev
terraform init
terraform plan
terraform apply
```

Requires AWS credentials (here: `profile = "local-app"` in `main.tf`).

## PostgreSQL (RDS)

This stack creates a **PostgreSQL** instance in the **default VPC** (typical for dev). If your account has no default VPC, create one in the EC2 console or switch this stack to a dedicated VPC module. Tighten `db_allowed_cidrs` in `terraform.tfvars` (or via `-var`) so port 5432 is not open to `0.0.0.0/0` in production.

After apply:

```bash
terraform output db_endpoint
terraform output db_master_user_secret_arn
```

The master password is in **Secrets Manager**. Fetch JSON (username + password):

```bash
aws secretsmanager get-secret-value \
  --secret-id "$(terraform output -raw db_master_user_secret_arn)" \
  --query SecretString --output text
```

Set `CREDIBLE_DATABASE_URL` for the app (async):

`postgresql+asyncpg://USER:PASSWORD@HOST:5432/DBNAME`

Use the host from `db_endpoint`, database name from `db_name`, and credentials from the secret.

Run Alembic against the same host (sync driver):

`postgresql+psycopg2://USER:PASSWORD@HOST:5432/DBNAME`

## ECS Fargate + ALB (API container)

The stack runs the **FastAPI app** on **ECS Fargate** (no EC2 cluster to manage) behind an **Application Load Balancer** on port **80**. Images are stored in **ECR**.

1. **Apply Terraform** (creates cluster, service, ECR repo, etc.).
2. **Build and push** the image from the **repo root** (see root `Dockerfile`):

```bash
REGION="$(terraform output -raw aws_region)"
aws ecr get-login-password --region "$REGION" --profile local-app | docker login --username AWS --password-stdin "$(terraform output -raw ecr_api_repository_url | cut -d/ -f1)"
docker build -t "$(terraform output -raw ecr_api_repository_url):latest" .
docker push "$(terraform output -raw ecr_api_repository_url):latest"
```

3. **Force new deployment** (if the service already failed on missing image):

```bash
aws ecs update-service --cluster "$(terraform output -raw ecs_cluster_name)" \
  --service "$(terraform output -raw ecs_service_name)" --force-new-deployment --profile local-app
```

**API URL:** `http://$(terraform output -raw alb_dns_name)/`

The task loads **RDS credentials** from the same Secrets Manager secret as the database (`PGHOST`, `PGUSER`, etc.); no DB password is stored in plain Terraform env vars.

Add other secrets (e.g. `GEMINI_API_KEY`, `OPENAI_API_KEY`) via **Secrets Manager** or **SSM Parameter Store** and wire them into the task definition (or extend `ecs.tf`).

## Copy `terraform.tfvars`

`terraform.tfvars` is gitignored. Start from `terraform.tfvars.example` if present.
