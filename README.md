# credbl

Pydantic-first document extraction using an LLM.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[pdf,worker]"
cp .env.example .env
```

For the SQS worker, also set `LLAMA_CLOUD_API_KEY` (LlamaParse) and point `CREDBL_VECTORDB_URL` at your Qdrant instance.

## AWS: Upgrade the API Docker image (ECR + ECS)

The [Dockerfile](Dockerfile) at the repo root builds the FastAPI image. Terraform creates the **private ECR** repository and ECS service; you **build and push** the image from your machine (or CI). Full stack details: `[src/credbl_ai_extract/infra/environments/dev/README.md](src/credbl_ai_extract/infra/environments/dev/README.md)`.

**Prerequisites**

1. `terraform apply` has been run at least once so the ECR repo exists (`src/credbl_ai_extract/infra/environments/dev`).
2. AWS CLI user can call `**ecr:GetAuthorizationToken`** and push to the repo (e.g. attach the managed policy `**AmazonEC2ContainerRegistryPowerUser`** to your IAM user, or use credentials that already have ECR push access).
3. **Docker** is installed.

**Steps** (replace `local-app` if you use another AWS CLI profile; run `terraform output` commands from the `dev` directory)

1. From `**src/credbl_ai_extract/infra/environments/dev`**, note the image tag Terraform expects (variable `ecs_container_image_tag`, default `**latest`**) in `terraform.tfvars` or defaults—your pushed tag must match.
2. From the **repo root** (`credible/`), authenticate Docker to ECR, then build and push.
  **Script:** from the repo root, `**./scripts/deploy-backend.sh`** performs login, build, and push (use `**./scripts/deploy-backend.sh --roll-ecs`** to also force a new ECS deployment). Optional `**ECS_CONTAINER_IMAGE_TAG**` (default `latest`) must match Terraform’s `ecs_container_image_tag`.
   **Platform:** ECS Fargate uses **linux/amd64** (x86_64) unless you configure ARM in the task definition. Docker on **Apple Silicon** defaults to **linux/arm64**, which causes `CannotPullContainerError` / manifest does not match platform `linux/amd64`. Always build for the task’s architecture, e.g. `**--platform linux/amd64`** below.

```bash
cd src/credbl_ai_extract/infra/environments/dev
REGION="$(terraform output -raw aws_region)"
REPO_URL="$(terraform output -raw ecr_api_repository_url)"
TAG="latest"   # must match ecs_container_image_tag
cd ../../../../..

aws ecr get-login-password --region "$REGION" --profile local-app \
  | docker login --username AWS --password-stdin "$(echo "$REPO_URL" | cut -d/ -f1)"

docker build --platform linux/amd64 -t "${REPO_URL}:${TAG}" .
docker push "${REPO_URL}:${TAG}"
```

1. **Roll the ECS service** so tasks pull the new image (required after every push, including when reusing the `latest` tag):

```bash
cd src/credbl_ai_extract/infra/environments/dev
aws ecs update-service \
  --region "$(terraform output -raw aws_region)" \
  --cluster "$(terraform output -raw ecs_cluster_name)" \
  --service "$(terraform output -raw ecs_service_name)" \
  --force-new-deployment \
  --profile local-app
```

1. Hit the load balancer: `http://$(terraform output -raw alb_dns_name)/` (from the `dev` directory).

## CLI

Extract from a text file:

```bash
credbl-extract extract --input ./your_doc.txt
```

Extract from a PDF (requires `pip install -e ".[pdf]"`):

```bash
credbl-extract extract --input ./your_doc.pdf
```

## Web UI (Vite + FastAPI)

The React app lives in `frontend/`. Local dev uses the Vite dev server and proxies API calls to FastAPI on **port 8080** (same as `[.vscode/launch.json](.vscode/launch.json)`).

### PostgreSQL (upload history + multi-tenant dedupe)

Upload metadata is stored in **PostgreSQL** (not the browser). Set a connection URL in `.env`:

- `CREDBL_DATABASE_URL` or `DATABASE_URL` — use the **async** driver, e.g.  
`postgresql+asyncpg://USER:PASSWORD@HOST:5432/DBNAME`

For **AWS**, use **Amazon RDS for PostgreSQL** (or Aurora PostgreSQL) in the same VPC as your API; put the endpoint and credentials in Secrets Manager / env vars on the task. Terraform for a dev stack (S3, SQS, **RDS PostgreSQL**, **ECS Fargate + ALB**, **ECR**) lives under `[src/credbl_ai_extract/infra/environments/dev/](src/credbl_ai_extract/infra/environments/dev/README.md)`. The API runs as a **container on Fargate**, not on self-managed EC2. To build, push, and roll out a new image, see the **AWS: Upgrade the API Docker image (ECR + ECS)** section near the top of this file.

Run migrations (from repo root, venv active, `psycopg2-binary` installed via `pip install -e ".[dev]"`):

```bash
export CREDBL_DATABASE_URL="postgresql+psycopg2://USER:PASSWORD@localhost:5432/credbl"
PYTHONPATH=src alembic upgrade head
```

Use `postgresql+psycopg2://` for Alembic; the app uses `postgresql+asyncpg://` at runtime (see `[src/credbl_ai_extract/backend/db/session.py](src/credbl_ai_extract/backend/db/session.py)`).

**Org scope:** Routes that touch uploads, lists, delete, or RAG require `**X-Org-ID`**, or set `**CREDBL_DEFAULT_ORG_ID`** on the server for local dev. Optional `**X-Tenant-ID**` is audit-only (S3 metadata); use `**CREDBL_DEFAULT_TENANT_ID**` / `**VITE_TENANT_ID**` if you want that label without sending the header. The frontend should set `**VITE_ORG_ID**` when Clerk has no active org (local dev), or rely on Clerk’s `orgId` when present.

**1. API** (from repo root, venv active):

```bash
uvicorn credbl_ai_extract.backend.server:app --host 127.0.0.1 --port 8080
```

Or use VS Code: **Debug FastAPI (credbl_ai_extract.backend.server)**.

**2. Frontend** (separate terminal):

```bash
cd frontend
npm install
npm run dev
```

Create `frontend/.env` with `**VITE_ORG_ID**` (required when not using Clerk’s active org) and optionally `VITE_TENANT_ID` for audit metadata. The server must receive the same org via `X-Org-ID` or `CREDBL_DEFAULT_ORG_ID`.

Open the URL Vite prints (usually `http://localhost:5173`).

## Async PDF Worker (SQS -> LlamaParse markdown -> LlamaIndex -> Qdrant)

After upload, S3 sends an event to your SQS queue (`credbl-dev-pdf-queue`).
The worker polls the queue, downloads each PDF from S3, converts it to **markdown** with **LlamaParse**, splits text by document type (LlamaIndex `SentenceSplitter`), embeds with **OpenAIEmbedding**, and upserts into **Qdrant** via `**QdrantClient` + `QdrantVectorStore`**.

Install worker dependencies:

```bash
pip install -e ".[worker]"
```

Required env vars:

- `OPENAI_API_KEY`
- `LLAMA_CLOUD_API_KEY` (LlamaParse / Llama Cloud)
- `CREDBL_PDF_QUEUE_NAME` (example: `credbl-dev-pdf-queue`)
- `CREDBL_VECTORDB_URL` (example: `http://localhost:6333`)
- `CREDBL_VECTORDB_COLLECTION` (example: `credbl_doc_chunks`)

Optional worker env vars:

- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `QDRANT_API_KEY` (Qdrant Cloud only)
- `CREDBL_LLAMA_PARSE_RESULT_TYPE` (default: `markdown`)
- `CREDBL_WORKER_BATCH_SIZE` (default: `5`)
- `CREDBL_WORKER_WAIT_SECONDS` (default: `20`)
- `CREDBL_WORKER_VISIBILITY_TIMEOUT_SECONDS` (default: `60`)
- `CREDBL_WORKER_LOG_LEVEL` (default: `INFO`)
- `CREDBL_START_WORKER_WITH_SERVER` (default: `true`; set to `false` to skip in-process worker and use `credbl-worker` separately)

Run:

```bash
credbl-worker
```

### Qdrant org isolation (RAG)

Chunks are stored with payload field `org_id` matching the active org (`X-Org-ID`). The API filters retrieval by that field.

**Payload index (recommended in production):** create a keyword index on `org_id` so filtered vector search stays fast, for example via the Qdrant REST API or dashboard for your `CREDBL_VECTORDB_COLLECTION`.

**Legacy points:** vectors that only have the old payload key `tenant_id` (or no org field) will not match the `org_id` filter until those PDFs are **re-processed** from S3 (re-upload or replay the worker on existing keys).

**Hybrid search (dense + sparse BM25):** ingestion and query must agree. Set `CREDBL_QDRANT_HYBRID=1` so the worker writes sparse vectors (via fastembed) alongside Gemini dense embeddings. Turn on query fusion with `CREDBL_RAG_HYBRID=1` (alias: `CREDBL_RAG_HYBRID_ENABLED`). If hybrid retrieval fails (for example the collection was indexed dense-only), the API falls back to dense vectors automatically and logs a warning. Hybrid requires a Qdrant collection that includes sparse vectors; an existing dense-only collection cannot be upgraded in place—use a **new** `CREDBL_VECTORDB_COLLECTION` (or delete the collection) and **reindex** all documents. Optional: `CREDBL_QDRANT_SPARSE_MODEL` (default `Qdrant/bm25`), `CREDBL_QDRANT_SPARSE_BATCH_SIZE`, `CREDBL_RAG_SPARSE_TOP_K`, `CREDBL_RAG_HYBRID_ALPHA` (fusion weight).

**Reranking:** set `CREDBL_RAG_RERANK=1` (alias: `CREDBL_RAG_RERANK_ENABLED`) to run LlamaIndex `SentenceTransformerRerank` after retrieval (requires `sentence-transformers` / PyTorch from the `worker` extra). Retrieves a larger candidate pool (`CREDBL_RAG_RETRIEVAL_CANDIDATES`, or `max(CREDBL_RAG_TOP_K, 20)` when unset), then keeps `CREDBL_RAG_FINAL_TOP_K` chunks (fallback: `CREDBL_RAG_MAX_CONTEXT_CHUNKS` / `CREDBL_RAG_TOP_K`). Optional: `CREDBL_RAG_RERANK_MODEL`, `CREDBL_RAG_RERANK_DEVICE`. With reranking enabled, cosine `CREDBL_RAG_SIMILARITY_CUTOFF` is skipped because scores come from the cross-encoder.

## Library usage

```python
from credbl_ai_extract.backend.extract import extract_commercial_lease

doc_text = "…lease text…"
lease = extract_commercial_lease(doc_text)
print(lease.model_dump())
```

```bash
docker run -p 6333:6333 -p 6334:6334 \
-v "$(pwd)/qdrant_storage:/qdrant/storage:z" \
qdrant/qdrant
```

