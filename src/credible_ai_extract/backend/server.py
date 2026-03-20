from __future__ import annotations

import boto3
from botocore.exceptions import ClientError
import os
import uuid
from pathlib import Path
from typing import Optional
import os
from dotenv import load_dotenv

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from credible_ai_extract.backend.document_types import list_document_types

load_dotenv()

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"

app = FastAPI(title="Credible AI Extract")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _render_index_html()

@app.get("/types")
def types() -> list[dict]:
    return [{"key": t.key, "label": t.label} for t in list_document_types()]

@app.post("/upload")
async def upload(
    file: UploadFile = File(...),
    document_type: str = Form(...),
    dry_run: str = Form("false"),
) -> JSONResponse:
    try:
        s3_key = _build_s3_key(document_type, file.filename)
        bucket = _s3_bucket_from_env()
        region = _aws_region_from_env()
        s3_client = boto3.client("s3", region_name=region)

        # 2. Use upload_fileobj to stream the file directly
        # 'file.file' is the underlying spooled temporary file
        s3_client.upload_fileobj(
            file.file, 
            bucket, 
            s3_key,
            ExtraArgs={
                "ContentType": "application/pdf", # Ensures it opens in browser
                "Metadata": {
                    "document-type": document_type,
                    "source": "web-ui"
                }
            }
        )
    except ClientError as e:
        return {"error": str(e)}
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(e)) from e
        
    return {"message": "Upload successful", "s3_key": s3_key}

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

def _render_index_html() -> str:
    types = list_document_types()
    options = "\n".join(
        f'<option value="{t.key}">{t.label}</option>' for t in types
    )

    template_path = FRONTEND_DIR / "index.html"
    template = template_path.read_text(encoding="utf-8")
    return template.replace("{{OPTIONS}}", options)
