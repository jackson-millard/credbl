#!/usr/bin/env bash
# Build the Vite app and deploy to the S3 web bucket + invalidate CloudFront.
#
# Prerequisites: terraform applied (dev), Node/npm, AWS CLI, credentials for S3 + CloudFront.
#
# Usage (from repo root):
#   export VITE_CLERK_PUBLISHABLE_KEY="pk_..."
#   ./scripts/deploy-frontend.sh
#
# Optional:
#   export VITE_API_BASE_URL="https://api.example.com"   # default: empty (same origin via CloudFront /api* → ALB)
#   export AWS_PROFILE=local-app                         # default: local-app

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TF_DIR="${REPO_ROOT}/src/credbl_ai_extract/infra/environments/dev"
FRONTEND_DIR="${REPO_ROOT}/frontend"

AWS_PROFILE="${AWS_PROFILE:-local-app}"

if [[ -z "${VITE_CLERK_PUBLISHABLE_KEY:-}" ]]; then
  echo "error: set VITE_CLERK_PUBLISHABLE_KEY (export before running)" >&2
  exit 1
fi

if [[ ! -d "$TF_DIR" ]]; then
  echo "error: missing Terraform dir: $TF_DIR" >&2
  exit 1
fi

cd "$TF_DIR"
BUCKET="$(terraform output -raw frontend_s3_bucket_name)"
DIST_ID="$(terraform output -raw cloudfront_distribution_id)"
REGION="$(terraform output -raw aws_region)"
FRONTEND_URL="$(terraform output -raw frontend_url)"

if [[ -n "${VITE_API_BASE_URL:-}" ]]; then
  API_BASE="${VITE_API_BASE_URL}"
else
  # Same-origin /api/* is proxied by CloudFront to the ALB (avoids mixed-content blocking of http://<alb> from HTTPS SPA).
  API_BASE=""
fi

cd "$FRONTEND_DIR"
npm ci
VITE_API_BASE_URL="${API_BASE}" VITE_CLERK_PUBLISHABLE_KEY="${VITE_CLERK_PUBLISHABLE_KEY}" npm run build

AWS_CLI=(aws --region "${REGION}" --profile "${AWS_PROFILE}")
"${AWS_CLI[@]}" s3 sync dist/ "s3://${BUCKET}/" --delete
"${AWS_CLI[@]}" cloudfront create-invalidation --distribution-id "${DIST_ID}" --paths "/*"

echo "Deployed. SPA URL: ${FRONTEND_URL}"
