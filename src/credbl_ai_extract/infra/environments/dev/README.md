# Dev environment (AWS)

## Apply

```bash
cd src/credbl_ai_extract/infra/environments/dev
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

Set `CREDBL_DATABASE_URL` for the app (async):

`postgresql+asyncpg://USER:PASSWORD@HOST:5432/DBNAME`

Use the host from `db_endpoint`, database name from `db_name`, and credentials from the secret.

Run Alembic against the same host (sync driver):

`postgresql+psycopg2://USER:PASSWORD@HOST:5432/DBNAME`

## ECS Fargate + ALB (API container)

The stack runs the **FastAPI app** on **ECS Fargate** (no EC2 cluster to manage) behind an **Application Load Balancer** on port **80**. Images are stored in **ECR**.

1. **Apply Terraform** (creates cluster, service, ECR repo, etc.).
2. **Build and push** the image from the **repo root** (see root `Dockerfile`). Use **`--platform linux/amd64`** so the image matches Fargate’s default CPU (x86_64). Building on Apple Silicon without that flag produces **arm64** images and leads to `CannotPullContainerError` (manifest does not match `linux/amd64`).

```bash
REGION="$(terraform output -raw aws_region)"
aws ecr get-login-password --region "$REGION" --profile local-app | docker login --username AWS --password-stdin "$(terraform output -raw ecr_api_repository_url | cut -d/ -f1)"
docker build --platform linux/amd64 -t "$(terraform output -raw ecr_api_repository_url):latest" .
docker push "$(terraform output -raw ecr_api_repository_url):latest"
```

3. **Force new deployment** (if the service already failed on missing image):

```bash
aws ecs update-service --cluster "$(terraform output -raw ecs_cluster_name)" \
  --service "$(terraform output -raw ecs_service_name)" --force-new-deployment --profile local-app
```

**API URL:** `http://$(terraform output -raw alb_dns_name)/`

The task sets **`PGHOST`**, **`PGPORT`**, and **`PGDATABASE`** from the RDS instance in Terraform (plain env vars). **`PGUSER`** and **`PGPASSWORD`** come from the same Secrets Manager master-user secret as the database (`:username::` / `:password::` JSON keys). The password is never stored in Terraform state as plain text.

**App secrets:** Terraform creates one **Secrets Manager** secret per sensitive env var (`CLERK_SECRET_KEY`, `GEMINI_API_KEY`, `LLAMA_CLOUD_API_KEY`, `QDRANT_API_KEY`) in `secrets.tf` and injects them into the ECS task. After the first `terraform apply`, set real values in the console or CLI (`aws secretsmanager put-secret-value`); Terraform is configured not to overwrite manual updates to those secret values.

Add other non-sensitive configuration via new task `environment` entries in `ecs.tf` / variables as needed (e.g. `CREDBL_VECTORDB_URL`).

## Copy `terraform.tfvars`

`terraform.tfvars` is gitignored. Start from `terraform.tfvars.example` if present.
