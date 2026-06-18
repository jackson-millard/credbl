from __future__ import annotations

import asyncio
import hashlib
import io
import os
import re
import uuid
from pathlib import Path
from datetime import datetime, timezone
from typing import Annotated

import boto3
from alembic import command
from alembic.config import Config
from botocore.exceptions import ClientError
from contextlib import asynccontextmanager
import logging
import threading

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from credbl_ai_extract.backend.db.models import ChatSession, TenantUpload
from credbl_ai_extract.backend.db.session import close_db, get_db, init_db
from credbl_ai_extract.backend.deps import (
    get_org_id,
    get_optional_user_id,
)
from credbl_ai_extract.backend.document_types import list_document_types
from credbl_ai_extract.backend.metadata_ingestion import (
    UploadMetadataInput,
    normalize_document_type,
    property_id_from_normalized_address,
)
from credbl_ai_extract.backend.upload_duplicate import lookup_upload_duplicate
from credbl_ai_extract.backend.upload_metadata_inference import (
    UploadAnalyzeResponse,
    analyze_upload_file,
)
from credbl_ai_extract.backend.utils import (
    build_s3_key,
    content_type_for_upload_suffix,
    cors_origins_from_env,
    env_bool,
    s3_bucket_from_env,
    aws_region_from_env,
)
from credbl_ai_extract.logging_config import configure_credbl_logging, request_id_var

load_dotenv()

configure_credbl_logging()
logger = logging.getLogger(__name__)


def _find_alembic_config_dir() -> Path:
    """Directory containing alembic.ini: walk up from this module, then try cwd.

    Fixed `parents[N]` only works for a source layout; an installed package under
    site-packages would resolve the wrong path.
    """
    start = Path(__file__).resolve().parent
    for directory in (start, *start.parents):
        if (directory / "alembic.ini").is_file():
            return directory
    cwd = Path.cwd().resolve()
    if (cwd / "alembic.ini").is_file():
        return cwd
    raise RuntimeError(
        "Could not find alembic.ini. Run uvicorn from the project root, or use "
        "`pip install -e .` so the package resolves next to the repo copy."
    )


class AskRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=16000)
    conversation_id: str = Field(..., min_length=1, max_length=200)
    property_ids: list[str] | None = None
    property_id: str | None = Field(default=None, min_length=1, max_length=200)
    property_address: str | None = Field(default=None, min_length=3, max_length=300)


class SourceChunk(BaseModel):
    text: str
    score: float | None = None
    metadata: dict = Field(default_factory=dict)


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]
    conversation_id: str
    pending_ingestion: bool = False


class PropertyOptionItem(BaseModel):
    property_id: str | None = None
    property_address: str


class TableSummaryItem(BaseModel):
    chunk_id: str
    property_id: str | None = None
    property_address: str
    city: str | None = None
    zip: str | None = None
    file_name: str
    section_title: str | None = None


class TablesListResponse(BaseModel):
    items: list[TableSummaryItem]
    total: int
    page: int
    page_size: int


class TableDetailResponse(BaseModel):
    chunk_id: str
    property_address: str
    city: str | None = None
    zip: str | None = None
    file_name: str
    section_title: str | None = None
    table_html: str


class DocumentTypeItem(BaseModel):
    key: str
    label: str


class UploadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    org_id: str
    content_sha256: str
    document_type: str
    s3_key: str
    file_name: str
    property_address: str | None = None
    property_name: str | None = None
    property_id: str | None = None
    resolved_canonical_address: str | None = None
    address_key: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    property_resolution_status: str | None = None
    property_resolver: str | None = None
    uploaded_by_user_id: str | None = None
    ingestion_status: str
    ingestion_error: str | None = None
    ingestion_error_code: str | None = None
    created_at: datetime


class UploadDownloadOut(BaseModel):
    url: str
    file_name: str
    expires_in: int

@asynccontextmanager
async def lifespan(app: FastAPI):
    """DB pool + optional in-process SQS worker."""
    logger.info("Starting lifespan")
    if env_bool("CREDBL_RUN_MIGRATIONS_ON_STARTUP", default=True):
        # Alembic uses sync SQLAlchemy/psycopg2; run off the event loop.
        logger.info("Running Alembic migrations (upgrade head)...")
        try:
            await asyncio.to_thread(_run_alembic_migrations)
        except Exception:
            logger.exception(
                "Alembic migrations failed; startup aborted. "
                "Check DB credentials, PGSSLMODE/sslmode for RDS, and network access."
            )
            raise
        logger.info("Alembic migrations completed.")
    await init_db()
    try:
        await asyncio.to_thread(_ensure_qdrant_hybrid_collection_at_startup)
    except Exception:
        logger.exception(
            "Qdrant hybrid bootstrap failed; startup aborted. "
            "Check CREDBL_VECTORDB_URL, collection env, and CREDBL_QDRANT_DENSE_VECTOR_SIZE / GEMINI_API_KEY."
        )
        raise
    if env_bool("CREDBL_START_WORKER_WITH_SERVER", default=True):
        worker_thread = threading.Thread(
            target=_run_worker_entrypoint,
            name="credbl-sqs-worker",
            daemon=True,
        )
        worker_thread.start()
        logger.info("Started background worker thread from API startup.")
    else:
        logger.info(
            "In-process worker not started (CREDBL_START_WORKER_WITH_SERVER is false). "
            "Run `credbl-worker` separately or set CREDBL_START_WORKER_WITH_SERVER=true."
        )
    yield
    logger.info("Lifespan shutdown: closing database pool.")
    await close_db()


app = FastAPI(title="Credbl AI Extract", lifespan=lifespan)


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    raw = request.headers.get("X-Request-ID")
    rid = raw.strip() if raw and raw.strip() else str(uuid.uuid4())
    token = request_id_var.set(rid)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        return response
    finally:
        request_id_var.reset(token)


_cors_origins = cors_origins_from_env()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )


@app.get("/health")
def health() -> dict[str, str]:
    """ALB / ECS health checks."""
    return {"status": "ok"}


@app.get("/api/document-types", response_model=list[DocumentTypeItem])
def api_document_types() -> list[DocumentTypeItem]:
    return [
        DocumentTypeItem(key=t.key, label=t.label) for t in list_document_types()
    ]


@app.get("/api/properties", response_model=list[PropertyOptionItem])
async def api_properties(
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
) -> list[PropertyOptionItem]:
    from credbl_ai_extract.backend.db.properties_list import list_properties_for_org_sync

    def _read_properties() -> list[dict[str, str]]:
        return list_properties_for_org_sync(org_id=org_id)

    try:
        rows = await asyncio.to_thread(_read_properties)
    except Exception as exc:  # pragma: no cover
        logger.exception("api_properties failed org=%s", org_id)
        raise HTTPException(status_code=500, detail="Could not load properties.") from exc

    logger.info("api_properties org=%s user=%s count=%d", org_id, user_id, len(rows))
    return [
        PropertyOptionItem(
            property_id=(r.get("property_id") or None),
            property_address=str(r.get("property_address") or ""),
        )
        for r in rows
        if str(r.get("property_address") or "").strip()
    ]


def _normalize_property_ids_query(property_ids: list[str] | None) -> list[str]:
    return sorted(
        {
            p.strip()
            for p in (property_ids or [])
            if isinstance(p, str) and p.strip()
        }
    )


@app.get("/api/tables", response_model=TablesListResponse)
async def api_tables_list(
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    page: int = Query(1, ge=1),
    page_size: int = Query(10, ge=1, le=25),
    property_ids: list[str] | None = Query(None),
) -> TablesListResponse:
    try:
        from credbl_ai_extract.backend.qdrant_document_chunks import qdrant_client_from_env
        from credbl_ai_extract.backend.table_extract import (
            ALLOWED_PAGE_SIZES,
            list_table_summaries_for_org,
            paginate_summaries,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Qdrant dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc

    if page_size not in ALLOWED_PAGE_SIZES:
        raise HTTPException(
            status_code=422,
            detail=f"page_size must be one of {list(ALLOWED_PAGE_SIZES)}",
        )

    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise HTTPException(status_code=503, detail="Missing CREDBL_VECTORDB_COLLECTION.")

    normalized_property_ids = _normalize_property_ids_query(property_ids)
    filter_ids = normalized_property_ids or None

    def _list_tables() -> TablesListResponse:
        client = qdrant_client_from_env()
        summaries = list_table_summaries_for_org(
            client,
            collection,
            org_id=org_id,
            property_ids=filter_ids,
        )
        page_items, total = paginate_summaries(
            summaries,
            page=page,
            page_size=page_size,
        )
        return TablesListResponse(
            items=[
                TableSummaryItem(
                    chunk_id=s.chunk_id,
                    property_id=s.property_id,
                    property_address=s.property_address,
                    city=s.city,
                    zip=s.zip,
                    file_name=s.file_name,
                    section_title=s.section_title,
                )
                for s in page_items
            ],
            total=total,
            page=page,
            page_size=page_size,
        )

    try:
        result = await asyncio.to_thread(_list_tables)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("api_tables_list failed org=%s", org_id)
        raise HTTPException(status_code=500, detail="Could not load tables.") from exc

    logger.info(
        "api_tables_list org=%s user=%s page=%d page_size=%d total=%d property_ids=%d",
        org_id,
        user_id,
        result.page,
        result.page_size,
        result.total,
        len(normalized_property_ids),
    )
    return result


@app.get("/api/tables/{chunk_id}", response_model=TableDetailResponse)
async def api_tables_detail(
    chunk_id: str,
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
) -> TableDetailResponse:
    try:
        from credbl_ai_extract.backend.qdrant_document_chunks import qdrant_client_from_env
        from credbl_ai_extract.backend.table_extract import get_table_detail_for_chunk
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Qdrant dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc

    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise HTTPException(status_code=503, detail="Missing CREDBL_VECTORDB_COLLECTION.")

    cid = chunk_id.strip()
    if not cid:
        raise HTTPException(status_code=422, detail="chunk_id is required.")

    def _detail() -> TableDetailResponse:
        client = qdrant_client_from_env()
        summary, table_html = get_table_detail_for_chunk(
            client,
            collection,
            org_id=org_id,
            chunk_id=cid,
        )
        return TableDetailResponse(
            chunk_id=summary.chunk_id,
            property_address=summary.property_address,
            city=summary.city,
            zip=summary.zip,
            file_name=summary.file_name,
            section_title=summary.section_title,
            table_html=table_html,
        )

    try:
        result = await asyncio.to_thread(_detail)
    except LookupError:
        raise HTTPException(status_code=404, detail="Table chunk not found.") from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("api_tables_detail failed org=%s chunk_id=%s", org_id, cid)
        raise HTTPException(status_code=500, detail="Could not load table detail.") from exc

    logger.info("api_tables_detail org=%s user=%s chunk_id=%s", org_id, user_id, cid)
    return result


def _export_filename(summary_section: str | None, chunk_id: str) -> str:
    label = (summary_section or chunk_id).strip()
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", label).strip("-").lower() or "table"
    safe_id = re.sub(r"[^a-zA-Z0-9:_-]+", "_", chunk_id)
    return f"{slug}-{safe_id}.xlsx"


@app.get("/api/tables/{chunk_id}/export")
async def api_tables_export(
    chunk_id: str,
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
) -> Response:
    try:
        from credbl_ai_extract.backend.qdrant_document_chunks import qdrant_client_from_env
        from credbl_ai_extract.backend.table_extract import get_table_xlsx_for_chunk
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Qdrant dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc

    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise HTTPException(status_code=503, detail="Missing CREDBL_VECTORDB_COLLECTION.")

    cid = chunk_id.strip()
    if not cid:
        raise HTTPException(status_code=422, detail="chunk_id is required.")

    def _export() -> tuple[bytes, str]:
        client = qdrant_client_from_env()
        summary, xlsx_bytes = get_table_xlsx_for_chunk(
            client,
            collection,
            org_id=org_id,
            chunk_id=cid,
        )
        filename = _export_filename(summary.section_title, summary.chunk_id)
        return xlsx_bytes, filename

    try:
        xlsx_bytes, filename = await asyncio.to_thread(_export)
    except LookupError:
        raise HTTPException(status_code=404, detail="Table chunk not found.") from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("api_tables_export failed org=%s chunk_id=%s", org_id, cid)
        raise HTTPException(status_code=500, detail="Could not export table.") from exc

    logger.info("api_tables_export org=%s user=%s chunk_id=%s", org_id, user_id, cid)
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/uploads", response_model=list[UploadOut])
async def list_uploads(
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> list[UploadOut]:
    rid = request_id_var.get() or "-"
    logger.info("list_uploads start org=%s user=%s request_id=%s", org_id, user_id, rid)
    try:
        result = await session.execute(
            select(TenantUpload)
            .where(TenantUpload.org_id == org_id)
            .order_by(TenantUpload.created_at.desc())
        )
        rows = result.scalars().all()
        out = [
            UploadOut(
                id=str(r.id),
                org_id=r.org_id,
                content_sha256=r.content_sha256,
                document_type=r.document_type,
                s3_key=r.s3_key,
                file_name=r.file_name,
                property_address=r.property_address,
                property_name=r.property_name,
                property_id=r.property_id,
                resolved_canonical_address=r.resolved_canonical_address,
                address_key=r.address_key,
                latitude=r.latitude,
                longitude=r.longitude,
                property_resolution_status=r.property_resolution_status,
                property_resolver=r.property_resolver,
                uploaded_by_user_id=r.uploaded_by_user_id,
                ingestion_status=r.ingestion_status,
                ingestion_error=r.ingestion_error,
                ingestion_error_code=r.ingestion_error_code,
                created_at=r.created_at,
            )
            for r in rows
        ]
    except Exception:
        logger.exception(
            "list_uploads failed org=%s user=%s request_id=%s",
            org_id,
            user_id,
            rid,
        )
        raise HTTPException(status_code=500, detail="Could not list uploads.") from None
    logger.info(
        "list_uploads ok org=%s user=%s count=%d request_id=%s",
        org_id,
        user_id,
        len(out),
        rid,
    )
    return out


@app.get("/api/uploads/{upload_id}/download", response_model=UploadDownloadOut)
async def download_upload(
    upload_id: uuid.UUID,
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> UploadDownloadOut:
    """Return a short-lived presigned S3 URL so the user can download the original upload."""
    result = await session.execute(
        select(TenantUpload).where(
            TenantUpload.id == upload_id,
            TenantUpload.org_id == org_id,
        )
    )
    row = result.scalar_one_or_none()
    if row is None:
        logger.info(
            "download_upload not_found org=%s user=%s upload_id=%s",
            org_id,
            user_id,
            upload_id,
        )
        raise HTTPException(status_code=404, detail="Upload not found.")

    bucket = s3_bucket_from_env()
    region = aws_region_from_env()
    expires_in = 300

    def _presign() -> str:
        client = boto3.client("s3", region_name=region)
        return client.generate_presigned_url(
            "get_object",
            Params={
                "Bucket": bucket,
                "Key": row.s3_key,
                "ResponseContentType": content_type_for_upload_suffix(Path(row.s3_key).suffix),
                "ResponseContentDisposition": (
                    f'attachment; filename="{row.file_name}"'
                ),
            },
            ExpiresIn=expires_in,
        )

    try:
        url = await asyncio.to_thread(_presign)
    except ClientError as e:
        logger.error(
            "download_upload s3_client_error org=%s upload_id=%s error=%s",
            org_id,
            upload_id,
            e,
        )
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        logger.exception(
            "download_upload presign_failed org=%s user=%s upload_id=%s",
            org_id,
            user_id,
            upload_id,
        )
        raise HTTPException(
            status_code=502,
            detail=f"Could not create download URL: {e!s}"[:2000],
        ) from e

    logger.info(
        "download_upload ok org=%s user=%s upload_id=%s s3_key=%s",
        org_id,
        user_id,
        upload_id,
        row.s3_key,
    )
    return UploadDownloadOut(url=url, file_name=row.file_name, expires_in=expires_in)


@app.delete("/api/uploads/{upload_id}", status_code=204)
async def delete_upload(
    upload_id: uuid.UUID,
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    logger.debug("delete_upload org=%s user=%s upload_id=%s", org_id, user_id, upload_id)
    result = await session.execute(
        select(TenantUpload).where(
            TenantUpload.id == upload_id,
            TenantUpload.org_id == org_id,
        )
    )
    row = result.scalar_one_or_none()
    if row is None:
        logger.info(
            "delete_upload not_found org=%s user=%s upload_id=%s",
            org_id,
            user_id,
            upload_id,
        )
        raise HTTPException(status_code=404, detail="Upload not found.")

    try:
        from credbl_ai_extract.backend.upload_cascade_delete import delete_upload_vectors_and_s3
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="Vector delete dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc

    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        raise HTTPException(status_code=503, detail="Missing CREDBL_VECTORDB_COLLECTION.")

    bucket = s3_bucket_from_env()
    try:
        await asyncio.to_thread(
            delete_upload_vectors_and_s3,
            bucket=bucket,
            vector_collection=collection,
            org_id=org_id,
            s3_key=row.s3_key,
        )
    except ClientError as e:
        logger.error(
            "delete_upload s3_client_error org=%s upload_id=%s error=%s",
            org_id,
            upload_id,
            e,
        )
        raise HTTPException(status_code=502, detail=str(e)) from e
    except Exception as e:
        logger.exception(
            "delete_upload cascade_failed org=%s user=%s upload_id=%s",
            org_id,
            user_id,
            upload_id,
        )
        raise HTTPException(
            status_code=502,
            detail=f"Could not remove stored vectors or file: {e!s}"[:2000],
        ) from e

    await session.execute(
        delete(TenantUpload).where(
            TenantUpload.id == upload_id,
            TenantUpload.org_id == org_id,
        )
    )
    logger.info(
        "delete_upload ok org=%s user=%s upload_id=%s s3_key=%s",
        org_id,
        user_id,
        upload_id,
        row.s3_key,
    )

@app.post("/api/ask", response_model=AskResponse)
async def api_ask(
    body: AskRequest,
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> AskResponse:
    try:
        from langchain_core.messages import AIMessage, HumanMessage, messages_from_dict, messages_to_dict

        from credbl_ai_extract.backend.rag import answer_from_qdrant
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail="RAG dependencies are not installed. Install with: pip install -e '.[worker]'",
        ) from exc

    result = await session.execute(
        select(ChatSession).where(
            ChatSession.org_id == org_id,
            ChatSession.conversation_id == body.conversation_id,
        )
    )
    chat_row = result.scalar_one_or_none()
    raw_messages = list(chat_row.messages) if chat_row and chat_row.messages is not None else []
    logger.info(
        "api_ask start org=%s user=%s conversation_id=%s prompt_chars=%d raw_db_messages=%d",
        org_id,
        user_id,
        body.conversation_id,
        len(body.prompt),
        len(raw_messages),
    )
    try:
        history = messages_from_dict(raw_messages)
    except Exception as exc:
        logger.warning("Resetting invalid chat session messages org=%s id=%s", org_id, body.conversation_id)
        history = []
    pending_uploads_result = await session.execute(
        select(TenantUpload.id)
        .where(
            TenantUpload.org_id == org_id,
            TenantUpload.ingestion_status == "pending",
        )
        .limit(1)
    )
    pending_ingestion = pending_uploads_result.scalar_one_or_none() is not None

    property_ids = sorted(
        {
            p.strip()
            for p in (body.property_ids or [])
            if isinstance(p, str) and p.strip()
        }
    )
    if not property_ids and (body.property_id or "").strip():
        property_ids = [(body.property_id or "").strip()]

    try:
        raw = await asyncio.to_thread(
            answer_from_qdrant,
            body.prompt,
            org_id,
            history,
            property_ids=property_ids,
            property_id=body.property_id,
            property_address=body.property_address,
        )
    except RuntimeError as exc:
        logger.warning(
            "api_ask rag_runtime_error org=%s conversation_id=%s detail=%s",
            org_id,
            body.conversation_id,
            exc,
        )
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception(
            "RAG query failed org=%s user=%s conversation_id=%s prompt_chars=%d history_len=%d "
            "property_ids_count=%d exc_type=%s exc_message=%s",
            org_id,
            user_id,
            body.conversation_id,
            len(body.prompt or ""),
            len(history),
            len(property_ids),
            type(exc).__name__,
            str(exc),
        )
        raise HTTPException(status_code=500, detail="RAG query failed.") from exc

    answer = raw.get("answer", "")
    sources = [SourceChunk(**s) for s in raw["sources"]]
    updated = list(history) + [
        HumanMessage(content=body.prompt.strip()),
        AIMessage(content=answer),
    ]
    stored = messages_to_dict(updated)
    now = datetime.now(timezone.utc)
    await session.execute(
        pg_insert(ChatSession)
        .values(
            id=uuid.uuid4(),
            org_id=org_id,
            conversation_id=body.conversation_id,
            messages=stored,
            updated_at=now,
        )
        .on_conflict_do_update(
            constraint="uq_chat_sessions_org_conversation",
            set_={"messages": stored, "updated_at": now},
        )
    )

    logger.info(
        "api_ask completed org=%s user=%s conversation_id=%s sources=%d answer_chars=%d pending_ingestion=%s",
        org_id,
        user_id,
        body.conversation_id,
        len(sources),
        len(answer),
        pending_ingestion,
    )
    return AskResponse(
        answer=answer,
        sources=sources,
        conversation_id=body.conversation_id,
        pending_ingestion=pending_ingestion,
    )


@app.delete("/api/chat-sessions/{conversation_id}", status_code=204)
async def delete_chat_session(
    conversation_id: str,
    org_id: Annotated[str, Depends(get_org_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
) -> None:
    if not conversation_id.strip() or len(conversation_id) > 200:
        raise HTTPException(status_code=400, detail="Invalid conversation_id.")
    result = await session.execute(
        delete(ChatSession).where(
            ChatSession.org_id == org_id,
            ChatSession.conversation_id == conversation_id.strip(),
        )
    )
    logger.info(
        "delete_chat_session org=%s conversation_id=%s rows=%s",
        org_id,
        conversation_id.strip(),
        result.rowcount,
    )


@app.post("/api/upload/analyze", response_model=UploadAnalyzeResponse)
async def api_upload_analyze(
    org_id: Annotated[str, Depends(get_org_id)],
    user_id: Annotated[str | None, Depends(get_optional_user_id)],
    session: Annotated[AsyncSession, Depends(get_db)],
    file: UploadFile = File(...),
) -> UploadAnalyzeResponse:
    raw_name = (file.filename or "").strip()
    if not raw_name:
        raise HTTPException(
            status_code=400,
            detail="A file name with a .pdf, .doc, .docx, or .csv extension is required.",
        )
    object_ext = Path(raw_name).suffix.lower()
    if object_ext not in (".pdf", ".doc", ".docx", ".csv"):
        raise HTTPException(
            status_code=400,
            detail="Supported types: PDF, Word (.pdf, .doc, .docx), CSV (.csv).",
        )
    contents = await file.read()
    digest = hashlib.sha256(contents).hexdigest()
    duplicate = await lookup_upload_duplicate(
        session,
        org_id=org_id,
        content_sha256=digest,
    )
    if duplicate is not None and duplicate.blocking:
        logger.info(
            "api_upload_analyze duplicate_blocked org=%s sha256_prefix=%s status=%s upload_id=%s",
            org_id,
            digest[:12],
            duplicate.ingestion_status,
            duplicate.upload_id,
        )
        return JSONResponse(
            status_code=409,
            content={
                "detail": duplicate.detail,
                "upload_id": duplicate.upload_id,
                "ingestion_status": duplicate.ingestion_status,
                "content_sha256": digest,
            },
        )
    logger.info(
        "api_upload_analyze start org=%s user=%s bytes=%d filename=%s sha256_prefix=%s",
        org_id,
        user_id,
        len(contents),
        raw_name,
        digest[:12],
    )
    try:
        result = await asyncio.to_thread(
            analyze_upload_file,
            contents,
            filename=raw_name,
        )
        result.content_sha256 = digest
        result.duplicate = duplicate
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("api_upload_analyze failed org=%s filename=%s", org_id, raw_name)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("api_upload_analyze failed org=%s filename=%s", org_id, raw_name)
        raise HTTPException(
            status_code=500,
            detail="Could not analyze the document. Try again or enter metadata manually.",
        ) from exc


@app.post("/api/upload")
async def api_upload(
    org_id: Annotated[str, Depends(get_org_id)],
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
    logger.info(
        "api_upload start org=%s user=%s request_id=%s filename=%s document_type=%s",
        org_id,
        user_id,
        request_id_var.get() or "-",
        file.filename or "",
        document_type,
    )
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
        org_id=org_id,
        tenant_id=None,
        user_id=user_id,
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
    org_id: str,
    tenant_id: str | None,
    user_id: str | None,
    session: AsyncSession,
) -> JSONResponse:
    row: TenantUpload | None = None
    digest: str | None = None
    s3_key: str | None = None
    request_id = request_id_var.get() or "-"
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
        property_id = property_id_from_normalized_address(org_id, upload_meta.property_address)

        raw_name = (file.filename or "").strip()
        if not raw_name:
            raise HTTPException(
                status_code=400,
                detail="A file name with a .pdf, .doc, .docx, or .csv extension is required.",
            )
        object_ext = Path(raw_name).suffix.lower()
        if object_ext not in (".pdf", ".doc", ".docx", ".csv"):
            raise HTTPException(
                status_code=400,
                detail="Supported types: PDF, Word (.pdf, .doc, .docx), CSV (.csv).",
            )
        upload_content_type = content_type_for_upload_suffix(object_ext)

        contents = await file.read()
        digest = hashlib.sha256(contents).hexdigest()
        logger.info(
            "upload_pdf start org=%s user=%s document_type=%s bytes=%d sha256_prefix=%s filename=%s",
            org_id,
            user_id,
            upload_meta.document_type.value,
            len(contents),
            digest[:12],
            file.filename or "",
        )
        if content_sha256 is not None and content_sha256.strip():
            if digest.lower() != content_sha256.strip().lower():
                logger.warning(
                    "upload_pdf sha256_mismatch org=%s expected_prefix=%s actual_prefix=%s",
                    org_id,
                    content_sha256.strip()[:12],
                    digest[:12],
                )
                raise HTTPException(
                    status_code=400,
                    detail="content_sha256 does not match the uploaded file.",
                )

        s3_key = build_s3_key(org_id, upload_meta.document_type.value, digest, object_ext=object_ext)
        bucket = s3_bucket_from_env()
        region = aws_region_from_env()
        s3_client = boto3.client("s3", region_name=region)

        existing = await session.execute(
            select(TenantUpload).where(
                TenantUpload.org_id == org_id,
                TenantUpload.content_sha256 == digest,
            )
        )
        dup = existing.scalar_one_or_none()
        if dup is not None:
            st = dup.ingestion_status
            if st == "completed":
                logger.info(
                    "upload_pdf duplicate_completed org=%s sha256_prefix=%s existing_upload_id=%s",
                    org_id,
                    digest[:12],
                    dup.id,
                )
                return JSONResponse(
                    status_code=409,
                    content={
                        "detail": "This file was already uploaded (same content).",
                        "request_id": request_id,
                        "s3_key": dup.s3_key,
                        "upload_id": str(dup.id),
                        "ingestion_status": dup.ingestion_status,
                        "ingestion_error": dup.ingestion_error,
                        "ingestion_error_code": dup.ingestion_error_code,
                    },
                )
            if st == "pending":
                logger.info(
                    "upload_pdf duplicate_pending org=%s sha256_prefix=%s existing_upload_id=%s",
                    org_id,
                    digest[:12],
                    dup.id,
                )
                return JSONResponse(
                    status_code=409,
                    content={
                        "detail": "This file is already being processed. Check back shortly.",
                        "request_id": request_id,
                        "s3_key": dup.s3_key,
                        "upload_id": str(dup.id),
                        "ingestion_status": dup.ingestion_status,
                        "ingestion_error": dup.ingestion_error,
                        "ingestion_error_code": dup.ingestion_error_code,
                    },
                )
            if st == "failed":
                dup.ingestion_status = "pending"
                dup.ingestion_error = None
                dup.ingestion_error_code = None
                dup.document_type = upload_meta.document_type.value
                dup.s3_key = s3_key
                dup.file_name = raw_name
                dup.property_address = upload_meta.property_address
                dup.property_name = upload_meta.property_name
                dup.property_id = property_id
                dup.uploaded_by_user_id = user_id
                row = dup
                await session.flush()
            else:
                logger.error(
                    "upload_pdf unknown_ingestion_status org=%s upload_id=%s status=%r",
                    org_id,
                    dup.id,
                    st,
                )
                raise HTTPException(
                    status_code=500,
                    detail=f"Unknown ingestion_status {st!r} for existing upload.",
                )
        else:
            row = TenantUpload(
                org_id=org_id,
                content_sha256=digest,
                document_type=upload_meta.document_type.value,
                s3_key=s3_key,
                file_name=raw_name,
                property_address=upload_meta.property_address,
                property_name=upload_meta.property_name,
                property_id=property_id,
                uploaded_by_user_id=user_id,
                ingestion_status="pending",
                ingestion_error=None,
                ingestion_error_code=None,
            )
            session.add(row)
            try:
                await session.flush()
            except IntegrityError:
                await session.rollback()
                existing2 = await session.execute(
                    select(TenantUpload).where(
                        TenantUpload.org_id == org_id,
                        TenantUpload.content_sha256 == digest,
                    )
                )
                dup2 = existing2.scalar_one_or_none()
                if dup2 is None:
                    logger.error(
                        "upload_pdf integrity_race org=%s sha256_prefix=%s no_existing_row",
                        org_id,
                        digest[:12],
                    )
                    raise HTTPException(
                        status_code=500,
                        detail="Upload conflict but existing row not found.",
                    ) from None
                st2 = dup2.ingestion_status
                if st2 == "completed":
                    logger.info(
                        "upload_pdf duplicate_after_race_completed org=%s sha256_prefix=%s id=%s",
                        org_id,
                        digest[:12],
                        dup2.id,
                    )
                    return JSONResponse(
                        status_code=409,
                        content={
                            "detail": "This file was already uploaded (same content).",
                            "request_id": request_id,
                            "s3_key": dup2.s3_key,
                            "upload_id": str(dup2.id),
                            "ingestion_status": dup2.ingestion_status,
                            "ingestion_error": dup2.ingestion_error,
                            "ingestion_error_code": dup2.ingestion_error_code,
                        },
                    )
                if st2 == "pending":
                    logger.info(
                        "upload_pdf duplicate_after_race_pending org=%s sha256_prefix=%s id=%s",
                        org_id,
                        digest[:12],
                        dup2.id,
                    )
                    return JSONResponse(
                        status_code=409,
                        content={
                            "detail": "This file is already being processed. Check back shortly.",
                            "request_id": request_id,
                            "s3_key": dup2.s3_key,
                            "upload_id": str(dup2.id),
                            "ingestion_status": dup2.ingestion_status,
                            "ingestion_error": dup2.ingestion_error,
                            "ingestion_error_code": dup2.ingestion_error_code,
                        },
                    )
                logger.warning(
                    "upload_pdf integrity_race_unexpected_status org=%s status=%s id=%s",
                    org_id,
                    st2,
                    dup2.id,
                )
                raise HTTPException(
                    status_code=409,
                    detail="Upload conflict; please retry in a moment.",
                ) from None

        assert row is not None
        # Commit before S3 so the in-process worker can see the upload row when the
        # S3→SQS notification arrives (get_db commits again harmlessly at request end).
        await session.commit()
        try:
            s3_client.upload_fileobj(
                io.BytesIO(contents),
                bucket,
                s3_key,
                ExtraArgs={
                    "ContentType": upload_content_type,
                    "Metadata": {
                        "document-type": upload_meta.document_type.value,
                        "file-name": raw_name[:1024],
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
                        "tenant-id": tenant_id or "",
                        "org-id": org_id,
                        "upload-id": str(row.id),
                        "property-id": property_id,
                    },
                },
            )
        except ClientError:
            row.ingestion_status = "failed"
            row.ingestion_error_code = "s3_upload_error"
            row.ingestion_error = "Failed to store file in S3."
            await session.commit()
            raise

        logger.info(
            "upload_pdf s3_put_object ok org=%s bucket=%s s3_key=%s bytes=%d",
            org_id,
            bucket,
            s3_key,
            len(contents),
        )

    except HTTPException:
        raise
    except ClientError as e:
        logger.error("upload_pdf s3_client_error org=%s error=%s", org_id, e)
        return JSONResponse(status_code=502, content={"error": str(e), "request_id": request_id})
    except KeyError as e:
        logger.warning("upload_pdf bad_request org=%s detail=%s", org_id, e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        logger.exception("upload_pdf failed org=%s", org_id)
        raise HTTPException(status_code=500, detail=str(e)) from e

    assert row is not None and digest is not None and s3_key is not None
    logger.info(
        "upload_pdf success org=%s user=%s upload_id=%s s3_key=%s bytes=%d",
        org_id,
        user_id,
        row.id,
        s3_key,
        len(contents),
    )
    return JSONResponse(
        content={
            "message": "Upload successful",
            "request_id": request_id,
            "s3_key": s3_key,
            "content_sha256": digest,
            "upload_id": str(row.id),
            "ingestion_status": row.ingestion_status,
            "ingestion_error": row.ingestion_error,
            "ingestion_error_code": row.ingestion_error_code,
        }
    )


def _ensure_qdrant_hybrid_collection_at_startup() -> None:
    """Create hybrid Qdrant collection when missing; ensure payload indexes (matches worker/reindex)."""
    from credbl_ai_extract.backend.qdrant_document_chunks import (
        ensure_ingestion_payload_indexes,
        qdrant_client_from_env,
    )
    from credbl_ai_extract.backend.qdrant_vector_store_factory import (
        ensure_hybrid_qdrant_collection,
        qdrant_hybrid_enabled,
    )

    if not qdrant_hybrid_enabled():
        return
    collection = os.getenv("CREDBL_VECTORDB_COLLECTION", "credbl_doc_chunks").strip()
    if not collection:
        return
    client = qdrant_client_from_env()
    ensure_hybrid_qdrant_collection(client, collection)
    ensure_ingestion_payload_indexes(client, collection)


def _run_worker_entrypoint() -> None:
    """Lazy import so the API process can start without loading Llama/Qdrant deps when the worker is off."""
    logger.info("Starting worker entrypoint")
    try:
        from credbl_ai_extract.backend.worker import run_worker

        run_worker()
    except Exception:
        logger.exception("Background worker thread exited with an error")


def _run_alembic_migrations() -> None:
    """Apply Alembic migrations on API startup."""
    alembic_ini = _find_alembic_config_dir() / "alembic.ini"
    if not alembic_ini.exists():
        raise RuntimeError(f"Missing Alembic config: {alembic_ini}")
    cfg = Config(str(alembic_ini))
    command.upgrade(cfg, "head")
