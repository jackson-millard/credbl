import os
from typing import Literal, Optional
from llama_index.llms.google_genai import GoogleGenAI


from dotenv import load_dotenv

load_dotenv()

ParseTier = Literal["fast", "cost_effective", "agentic", "agentic_plus"]

def require_llama_cloud_api_key() -> str:
    key = os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing LLAMA_CLOUD_API_KEY for LlamaParse.")
    return key

def env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def cors_origins_from_env() -> list[str]:
    """Comma-separated CREDBL_CORS_ORIGINS (e.g. CloudFront + localhost). Empty => no CORS middleware."""
    raw = os.getenv("CREDBL_CORS_ORIGINS", "").strip()
    if not raw:
        return []
    return [o.strip() for o in raw.split(",") if o.strip()]

def build_chat_llm() -> GoogleGenAI:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Missing GEMINI_API_KEY.")
    model = os.getenv("GEMINI_CHAT_MODEL", "models/gemini-2.5-flash").strip()
    # No built_in_tool => no Google Search / URL grounding; model only sees our prompt + context.
    return GoogleGenAI(model=model, api_key=api_key, built_in_tool=None)

def llama_cloud_project_id() -> str | None:
    v = (os.getenv("LLAMA_CLOUD_PROJECT_ID") or "").strip()
    return v or None


def llama_cloud_organization_id() -> str | None:
    v = (os.getenv("LLAMA_CLOUD_ORGANIZATION_ID") or "").strip()
    return v or None


def default_tier() -> ParseTier:
    raw = (os.getenv("CREDBL_LLAMA_PARSE_TIER") or "agentic_plus").strip().lower()
    if raw in ("fast", "cost_effective", "agentic", "agentic_plus"):
        return raw  # type: ignore[return-value]
    return "agentic_plus"


def require_llama_cloud_api_key() -> str:
    key = os.getenv("LLAMA_CLOUD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("Missing LLAMA_CLOUD_API_KEY for LlamaParse.")
    return key

def s3_bucket_from_env() -> str:
    bucket = os.getenv("CREDBL_S3_BUCKET", "").strip()
    if not bucket:
        raise RuntimeError("Missing CREDBL_S3_BUCKET (set it in .env or environment variables).")
    return bucket


def s3_prefix_from_env() -> str:
    prefix = os.getenv("CREDBL_S3_PREFIX", "").strip().strip("/")
    return prefix


def aws_region_from_env() -> Optional[str]:
    region = (os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip()
    return region or None


_ALLOWED_S3_OBJECT_EXTENSIONS = frozenset({".pdf", ".doc", ".docx", ".csv"})


def build_s3_key(
    org_id: str,
    document_type: str,
    content_sha256_hex: str,
    *,
    object_ext: str = ".pdf",
) -> str:
    """Org-scoped key; worker infers document type from path segment before filename."""
    ext = object_ext.lower()
    if ext not in _ALLOWED_S3_OBJECT_EXTENSIONS:
        raise ValueError(
            f"Unsupported object_ext {object_ext!r}; expected one of: {sorted(_ALLOWED_S3_OBJECT_EXTENSIONS)}"
        )
    prefix = s3_prefix_from_env()
    filename = f"{content_sha256_hex}{ext}"
    parts = [p for p in [prefix, org_id, document_type, filename] if p]
    return "/".join(parts)


def content_type_for_upload_suffix(suffix: str) -> str:
    """MIME type for S3 Content-Type / presigned download (``suffix`` includes the dot, e.g. ``.docx``)."""
    ext = suffix.lower()
    mapping = {
        ".pdf": "application/pdf",
        ".doc": "application/msword",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".csv": "text/csv",
    }
    return mapping.get(ext, "application/octet-stream")