# credible

Pydantic-first document extraction using an LLM.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[pdf,worker]"
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env`. For the SQS worker, also set `LLAMA_CLOUD_API_KEY` (LlamaParse) and point `CREDIBLE_VECTORDB_URL` at your Qdrant instance.

## CLI

Extract from a text file:

```bash
credible-extract extract --input ./your_doc.txt
```

Extract from a PDF (requires `pip install -e ".[pdf]"`):

```bash
credible-extract extract --input ./your_doc.pdf
```

## Web UI (Vite + FastAPI)

The React app lives in `frontend/`. Local dev uses the Vite dev server and proxies API calls to FastAPI on **port 8080** (same as [`.vscode/launch.json`](.vscode/launch.json)).

### PostgreSQL (upload history + multi-tenant dedupe)

Upload metadata is stored in **PostgreSQL** (not the browser). Set a connection URL in `.env`:

- `CREDIBLE_DATABASE_URL` or `DATABASE_URL` — use the **async** driver, e.g.  
  `postgresql+asyncpg://USER:PASSWORD@HOST:5432/DBNAME`

For **AWS**, use **Amazon RDS for PostgreSQL** (or Aurora PostgreSQL) in the same VPC as your API; put the endpoint and credentials in Secrets Manager / env vars on the task. Terraform for a dev stack (S3, SQS, **RDS PostgreSQL**, **ECS Fargate + ALB**, **ECR**) lives under [`src/credible_ai_extract/infra/environments/dev/`](src/credible_ai_extract/infra/environments/dev/README.md). The API runs as a **container on Fargate**, not on self-managed EC2. Build with the repo-root [`Dockerfile`](Dockerfile) and push to ECR as documented there.

Run migrations (from repo root, venv active, `psycopg2-binary` installed via `pip install -e ".[dev]"`):

```bash
export CREDIBLE_DATABASE_URL="postgresql+psycopg2://USER:PASSWORD@localhost:5432/credible"
PYTHONPATH=src alembic upgrade head
```

Use `postgresql+psycopg2://` for Alembic; the app uses `postgresql+asyncpg://` at runtime (see [`src/credible_ai_extract/backend/db/session.py`](src/credible_ai_extract/backend/db/session.py)).

**Multi-tenant:** API routes that touch uploads expect `X-Tenant-ID` on each request, or set `CREDIBLE_DEFAULT_TENANT_ID` in the environment for single-tenant local dev. The frontend reads **`VITE_TENANT_ID`** and sends it as `X-Tenant-ID` (add to `frontend/.env`).

**1. API** (from repo root, venv active):

```bash
uvicorn credible_ai_extract.backend.server:app --host 127.0.0.1 --port 8080
```

Or use VS Code: **Debug FastAPI (credible_ai_extract.backend.server)**.

**2. Frontend** (separate terminal):

```bash
cd frontend
npm install
npm run dev
```

Create `frontend/.env` with e.g. `VITE_TENANT_ID=dev-tenant-1` (must match server tenant resolution).

Open the URL Vite prints (usually `http://localhost:5173`).

## Async PDF Worker (SQS -> LlamaParse markdown -> LlamaIndex -> Qdrant)

After upload, S3 sends an event to your SQS queue (`credbl-dev-pdf-queue`).
The worker polls the queue, downloads each PDF from S3, converts it to **markdown** with **LlamaParse**, splits text by document type (LlamaIndex `SentenceSplitter`), embeds with **OpenAIEmbedding**, and upserts into **Qdrant** via **`QdrantClient` + `QdrantVectorStore`**.

Install worker dependencies:

```bash
pip install -e ".[worker]"
```

Required env vars:

- `OPENAI_API_KEY`
- `LLAMA_CLOUD_API_KEY` (LlamaParse / Llama Cloud)
- `CREDIBLE_PDF_QUEUE_NAME` (example: `credbl-dev-pdf-queue`)
- `CREDIBLE_VECTORDB_URL` (example: `http://localhost:6333`)
- `CREDIBLE_VECTORDB_COLLECTION` (example: `credible_doc_chunks`)

Optional worker env vars:

- `OPENAI_EMBEDDING_MODEL` (default: `text-embedding-3-small`)
- `QDRANT_API_KEY` (Qdrant Cloud only)
- `CREDIBLE_LLAMA_PARSE_RESULT_TYPE` (default: `markdown`)
- `CREDIBLE_WORKER_BATCH_SIZE` (default: `5`)
- `CREDIBLE_WORKER_WAIT_SECONDS` (default: `20`)
- `CREDIBLE_WORKER_VISIBILITY_TIMEOUT_SECONDS` (default: `60`)
- `CREDIBLE_WORKER_LOG_LEVEL` (default: `INFO`)
- `CREDIBLE_START_WORKER_WITH_SERVER` (default: `true`; set to `false` to skip in-process worker and use `credible-worker` separately)

Run:

```bash
credible-worker
```

## Library usage

```python
from credible_ai_extract.backend.extract import extract_commercial_lease

doc_text = "…lease text…"
lease = extract_commercial_lease(doc_text)
print(lease.model_dump())
```

```bash
docker run -p 6333:6333 -p 6334:6334 \
-v "$(pwd)/qdrant_storage:/qdrant/storage:z" \
qdrant/qdrant
```