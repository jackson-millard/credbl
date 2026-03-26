from __future__ import annotations

import asyncio
import boto3
from botocore.exceptions import ClientError
from contextlib import asynccontextmanager
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

from pydantic import BaseModel, Field

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from credible_ai_extract.backend.document_types import list_document_types
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _run_worker_entrypoint() -> None:
    logger.info("Starting worker entrypoint")
    print("Starting worker entrypoint")
    """Lazy import so the API process can start without loading Llama/Qdrant deps when the worker is off."""
    from credible_ai_extract.backend.worker import run_worker

    run_worker()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start the SQS worker in a background thread unless disabled via env."""
    logger.info("Starting lifespan")
    print("Starting lifespan")
    if _env_bool("CREDIBLE_START_WORKER_WITH_SERVER", default=True):
        worker_thread = threading.Thread(
            target=_run_worker_entrypoint,
            name="credible-sqs-worker",
            daemon=True,
        )
        worker_thread.start()
        logger.info("Started background worker thread from API startup.")
    else:
        logger.info(
            "In-process worker not started (CREDIBLE_START_WORKER_WITH_SERVER is false). "
            "Run `credible-worker` separately or set CREDIBLE_START_WORKER_WITH_SERVER=true."
        )
    yield


app = FastAPI(title="Credible AI Extract", lifespan=lifespan)


class DocumentTypeItem(BaseModel):
    key: str
    label: str


@app.get("/api/document-types", response_model=list[DocumentTypeItem])
def api_document_types() -> list[DocumentTypeItem]:
    return [
        DocumentTypeItem(key=t.key, label=t.label) for t in list_document_types()
    ]


class AskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    conversation_id: str = Field(..., min_length=1, max_length=200)


class SourceChunk(BaseModel):
    text: str
    score: float | None = None
    metadata: dict = Field(default_factory=dict)


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    conversation_id: str


@app.post("/api/ask", response_model=AskResponse)
async def api_ask(body: AskRequest) -> AskResponse:
    try:
        from credible_ai_extract.backend.rag import answer_from_qdrant
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="RAG dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc
    try:
        # GoogleGenAI's sync path uses asyncio.run(); running on the main asyncio loop
        # raises "cannot be called from a running event loop". Offload to a worker thread.
        raw = await asyncio.to_thread(answer_from_qdrant, body.prompt, body.conversation_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("RAG query failed")
        raise HTTPException(status_code=500, detail="RAG query failed.") from exc

    answer = raw.get("answer", "")
    sources = [SourceChunk(**s) for s in raw["sources"]]
    return AskResponse(
        answer=answer,
        sources=sources,
        conversation_id=body.conversation_id,
    )


async def _upload_pdf(
    file: UploadFile,
    document_type: str,
    _dry_run: str,
) -> JSONResponse:
    try:
        s3_key = _build_s3_key(document_type, file.filename)
        bucket = _s3_bucket_from_env()
        region = _aws_region_from_env()
        s3_client = boto3.client("s3", region_name=region)

        # Use upload_fileobj to stream the file directly
        # 'file.file' is the underlying spooled temporary file
        s3_client.upload_fileobj(
            file.file,
            bucket,
            s3_key,
            ExtraArgs={
                "ContentType": "application/pdf",  # Ensures it opens in browser
                "Metadata": {
                    "document-type": document_type,
                    "source": "web-ui",
                },
            },
        )
    except ClientError as e:
        return JSONResponse(content={"error": str(e)})
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(e)) from e

    return JSONResponse(content={"message": "Upload successful", "s3_key": s3_key})


@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    document_type: str = Form(...),
    dry_run: str = Form("false"),
) -> JSONResponse:
    return await _upload_pdf(file, document_type, dry_run)


@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    document_type: str = Form(...),
    dry_run: str = Form("false"),
) -> JSONResponse:
    return await _upload_pdf(file, document_type, dry_run)

def _s3_bucket_from_env() -> str:
    bucket = os.getenv("CREDIBLE_S3_BUCKET", "").strip()
    if not bucket:
        raise RuntimeError("Missing CREDIBLE_S3_BUCKET (set it in .env or environment variables).")
    return bucket


def _s3_prefix_from_env() -> str:
    prefix = os.getenv("CREDIBLE_S3_PREFIX", "").strip().strip("/")
    return prefix


def _aws_region_from_env() -> Optional[str]:
    region = (os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip()
    return region or None


def _build_s3_key(document_type: str, filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower() or ".pdf"
    prefix = _s3_prefix_from_env()
    # Keep objects grouped by document type to make browsing easier.
    parts = [p for p in [prefix, document_type, f"{uuid.uuid4().hex}{suffix}"] if p]
    return "/".join(parts)
