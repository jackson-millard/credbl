from __future__ import annotations

import asyncio
import hashlib
import io
import uuid
from pathlib import Path
from datetime import datetime
from typing import Annotated, Optional

import boto3
from alembic import command
from alembic.config import Config
from botocore.exceptions import ClientError
from contextlib import asynccontextmanager
import logging
import os
import sys
import threading
import traceback

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from credible_ai_extract.backend.db.models import TenantUpload
from credible_ai_extract.backend.db.session import close_db, get_db, init_db
from credible_ai_extract.backend.deps import (
    get_optional_org_id,
    get_optional_user_id,
    get_tenant_id,
)
from credible_ai_extract.backend.document_types import list_document_types
from credible_ai_extract.backend.metadata_ingestion import UploadMetadataInput, normalize_document_type
from credible_ai_extract.backend.utils import env_bool

load_dotenv()


def _configure_app_logging() -> None:
    """Emit INFO+ for ``credible_ai_extract`` on stderr; uvicorn owns root logging."""
    pkg = logging.getLogger("credible_ai_extract")
    if pkg.handlers:
        return
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    pkg.addHandler(handler)
    pkg.setLevel(logging.INFO)
    pkg.propagate = False


_configure_app_logging()
logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]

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

class DocumentTypeItem(BaseModel):
    key: str
    label: str


class UploadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    tenant_id: str
    content_sha256: str
    document_type: str
    s3_key: str
    file_name: str
    created_at: datetime

@asynccontextmanager
async def lifespan(app: FastAPI):
    """DB pool + optional in-process SQS worker."""
    logger.info("Starting lifespan")
    if env_bool("CREDIBLE_RUN_MIGRATIONS_ON_STARTUP", default=True):
        # Alembic uses sync SQLAlchemy/psycopg2; run off the event loop.
        logger.info("Running Alembic migrations (upgrade head)...")
        try:
            await asyncio.to_thread(_run_alembic_migrations)
        except Exception:
            # Uvicorn sometimes makes startup failures easy to miss; force stderr.
            traceback.print_exc(file=sys.stderr)
            logger.error(
                "Alembic migrations failed (traceback printed above). "
                "Check DB credentials, PGSSLMODE/sslmode for RDS, and network access."
            )
            print(
                "Startup aborted: Alembic migrations failed.",
                file=sys.stderr,
                flush=True,
            )
            raise
        logger.info("Alembic migrations completed.")
    await init_db()
    if env_bool("CREDIBLE_START_WORKER_WITH_SERVER", default=True):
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
    await close_db()


app = FastAPI(title="Credible AI Extract", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    """ALB / ECS health checks."""
    return {"status": "ok"}


@app.get("/api/document-types", response_model=list[DocumentTypeItem])
def api_document_types() -> list[DocumentTypeItem]:
    return [
        DocumentTypeItem(key=t.key, label=t.label) for t in list_document_types()
    ]


@app.get("/api/uploads", response_model=list[UploadOut])
async def list_uploads(
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    org_id: Annotated[str | None, Depends(get_optional_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> list[UploadOut]:
    logger.debug("list_uploads tenant=%s org=%s user=%s", tenant_id, org_id, user_id)
    result = await session.execute(
        select(TenantUpload)
        .where(TenantUpload.tenant_id == tenant_id)
        .order_by(TenantUpload.created_at.desc())
    )
    rows = result.scalars().all()
    return [
        UploadOut(
            id=str(r.id),
            tenant_id=r.tenant_id,
            content_sha256=r.content_sha256,
            document_type=r.document_type,
            s3_key=r.s3_key,
            file_name=r.file_name,
            created_at=r.created_at,
        )
        for r in rows
    ]


@app.delete("/api/uploads/{upload_id}", status_code=204)
async def delete_upload(
    upload_id: uuid.UUID,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    org_id: Annotated[str | None, Depends(get_optional_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    logger.debug("delete_upload tenant=%s org=%s user=%s", tenant_id, org_id, user_id)
    result = await session.execute(
        delete(TenantUpload).where(
            TenantUpload.id == upload_id,
            TenantUpload.tenant_id == tenant_id,
        )
    )
    if (result.rowcount or 0) == 0:
        raise HTTPException(status_code=404, detail="Upload not found.")

@app.post("/api/ask", response_model=AskResponse)
async def api_ask(
    body: AskRequest,
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    org_id: Annotated[str | None, Depends(get_optional_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
) -> AskResponse:
    logger.debug("api_ask tenant=%s org=%s user=%s", tenant_id, org_id, user_id)
    try:
        from credible_ai_extract.backend.rag import answer_from_qdrant
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="RAG dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc
    try:
        raw = await asyncio.to_thread(answer_from_qdrant, body.prompt, body.conversation_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("RAG query failed")
        print(exc)
        raise HTTPException(status_code=500, detail="RAG query failed.") from exc

    answer = raw.get("answer", "")
    sources = [SourceChunk(**s) for s in raw["sources"]]
    return AskResponse(
        answer=answer,
        sources=sources,
        conversation_id=body.conversation_id,
    )


@app.post("/api/upload")
async def api_upload(
    tenant_id: Annotated[str, Depends(get_tenant_id)],
    org_id: Annotated[str | None, Depends(get_optional_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
    file: UploadFile = File(...),
    document_type: str = Form(...),
    property_address: str = Form(...),
    property_name: str | None = Form(None),
    owner: str | None = Form(None),
    city: str | None = Form(None),
    state: str | None = Form(None),
    zip: str | None = Form(None),
    market: str | None = Form(None),
    submarket: str | None = Form(None),
    dry_run: str = Form("false"),
    content_sha256: str | None = Form(None),
) -> JSONResponse:
    logger.debug("api_upload tenant=%s org=%s user=%s", tenant_id, org_id, user_id)
    return await _upload_pdf(
        file=file,
        document_type=document_type,
        property_address=property_address,
        property_name=property_name,
        owner=owner,
        city=city,
        state=state,
        zip=zip,
        market=market,
        submarket=submarket,
        _dry_run=dry_run,
        content_sha256=content_sha256,
        tenant_id=tenant_id,
        session=session,
    )

async def _upload_pdf(
    file: UploadFile,
    document_type: str,
    property_address: str,
    property_name: str | None,
    owner: str | None,
    city: str | None,
    market: str | None,
    state: str | None,
    zip: str | None,
    submarket: str | None,
    _dry_run: str,
    content_sha256: str | None,
    tenant_id: str,
    session: AsyncSession,
) -> JSONResponse:
    try:
        upload_meta = UploadMetadataInput(
            property_address=property_address,
            document_type=normalize_document_type(document_type),
            property_name=property_name,
            owner=owner,
            city=city,
            state=state,
            zip=zip,
            market=market,
            submarket=submarket,
        )

        contents = await file.read()
        digest = hashlib.sha256(contents).hexdigest()
        if content_sha256 is not None and content_sha256.strip():
            if digest.lower() != content_sha256.strip().lower():
                raise HTTPException(
                    status_code=400,
                    detail="content_sha256 does not match the uploaded file.",
                )

        existing = await session.execute(
            select(TenantUpload).where(
                TenantUpload.tenant_id == tenant_id,
                TenantUpload.content_sha256 == digest,
            )
        )
        dup = existing.scalar_one_or_none()
        if dup is not None:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "This file was already uploaded (same content).",
                    "s3_key": dup.s3_key,
                    "upload_id": str(dup.id),
                },
            )

        s3_key = _build_s3_key(tenant_id, upload_meta.document_type.value, digest)
        bucket = _s3_bucket_from_env()
        region = _aws_region_from_env()
        s3_client = boto3.client("s3", region_name=region)

        s3_client.upload_fileobj(
            io.BytesIO(contents),
            bucket,
            s3_key,
            ExtraArgs={
                "ContentType": "application/pdf",
                "Metadata": {
                    "document-type": upload_meta.document_type.value,
                    "property-address": upload_meta.property_address,
                    "property-name": upload_meta.property_name or "",
                    "owner": upload_meta.owner or "",
                    "city": upload_meta.city or "",
                    "state": upload_meta.state or "",
                    "zip": upload_meta.zip or "",
                    "market": upload_meta.market or "",
                    "submarket": upload_meta.submarket or "",
                    "source": "web-ui",
                    "content-sha256": digest,
                    "tenant-id": tenant_id,
                },
            },
        )

        row = TenantUpload(
            tenant_id=tenant_id,
            content_sha256=digest,
            document_type=upload_meta.document_type.value,
            s3_key=s3_key,
            file_name=file.filename or "document.pdf",
        )
        session.add(row)
        try:
            await session.flush()
        except IntegrityError:
            await session.rollback()
            existing2 = await session.execute(
                select(TenantUpload).where(
                    TenantUpload.tenant_id == tenant_id,
                    TenantUpload.content_sha256 == digest,
                )
            )
            dup2 = existing2.scalar_one_or_none()
            if dup2 is None:
                raise HTTPException(
                    status_code=500,
                    detail="Upload conflict but existing row not found.",
                ) from None
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "This file was already uploaded (same content).",
                    "s3_key": dup2.s3_key,
                    "upload_id": str(dup2.id),
                },
            )

    except HTTPException:
        raise
    except ClientError as e:
        return JSONResponse(content={"error": str(e)})
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(e)) from e

    return JSONResponse(
        content={
            "message": "Upload successful",
            "s3_key": s3_key,
            "content_sha256": digest,
            "upload_id": str(row.id),
        }
    )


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


def _build_s3_key(tenant_id: str, document_type: str, content_sha256_hex: str) -> str:
    """Tenant-scoped key; worker infers document type from path segment before filename."""
    prefix = _s3_prefix_from_env()
    filename = f"{content_sha256_hex}.pdf"
    parts = [p for p in [prefix, tenant_id, document_type, filename] if p]
    return "/".join(parts)


def _run_worker_entrypoint() -> None:
    """Lazy import so the API process can start without loading Llama/Qdrant deps when the worker is off."""
    logger.info("Starting worker entrypoint")
    from credible_ai_extract.backend.worker import run_worker

    run_worker()


def _run_alembic_migrations() -> None:
    """Apply Alembic migrations on API startup."""
    alembic_ini = REPO_ROOT / "alembic.ini"
    if not alembic_ini.exists():
        raise RuntimeError(f"Missing Alembic config: {alembic_ini}")
    cfg = Config(str(alembic_ini))
    command.upgrade(cfg, "head")
