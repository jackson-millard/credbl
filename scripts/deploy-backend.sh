#!/usr/bin/env bash
# Build the API Docker image (repo root Dockerfile), push to ECR, optionally roll ECS.
#
# Prerequisites: terraform applied (dev), Docker, AWS CLI with ECR push rights.
#
# Usage (from repo root):
#   ./scripts/deploy-backend.sh
#   ./scripts/deploy-backend.sh --roll-ecs    # also force new ECS deployment (recommended)
#
# Optional:
#   export ECS_CONTAINER_IMAGE_TAG=latest    # default: latest; must match ecs_container_image_tag in Terraform
#   export AWS_PROFILE=local-app             # default: local-app

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TF_DIR="${REPO_ROOT}/src/credbl_ai_extract/infra/environments/dev"

AWS_PROFILE="${AWS_PROFILE:-local-app}"
TAG="${ECS_CONTAINER_IMAGE_TAG:-latest}"

ROLL_ECS=false
if [[ "${1:-}" == "--roll-ecs" ]]; then
  ROLL_ECS=true
elif [[ -n "${1:-}" ]]; then
  echo "usage: $0 [--roll-ecs]" >&2
  exit 1
fi

if [[ ! -d "$TF_DIR" ]]; then
  echo "error: missing Terraform dir: $TF_DIR" >&2
  exit 1
fi

cd "$TF_DIR"
REGION="$(terraform output -raw aws_region)"
REPO_URL="$(terraform output -raw ecr_api_repository_url)"
REGISTRY_HOST="$(echo "$REPO_URL" | cut -d/ -f1)"

cd "$REPO_ROOT"

aws ecr get-login-password --region "$REGION" --profile "$AWS_PROFILE" \
  | docker login --username AWS --password-stdin "$REGISTRY_HOST"

docker build --platform linux/amd64 -t "${REPO_URL}:${TAG}" .
docker push "${REPO_URL}:${TAG}"

if [[ "$ROLL_ECS" == true ]]; then
  CLUSTER="$(cd "$TF_DIR" && terraform output -raw ecs_cluster_name)"
  SERVICE="$(cd "$TF_DIR" && terraform output -raw ecs_service_name)"
  aws ecs update-service \
    --region "$REGION" \
    --cluster "$CLUSTER" \
    --service "$SERVICE" \
    --force-new-deployment \
    --profile "$AWS_PROFILE"
  echo "ECS service update requested; tasks will roll to the new image."
else
  echo "Image pushed. To roll ECS tasks: $0 --roll-ecs"
fi
