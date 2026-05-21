"""Fast upload metadata inference: local text sample + Gemini structured output."""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from pydantic import BaseModel, Field
from llama_index.core.prompts import PromptTemplate

from credbl_ai_extract.backend.document_types import list_document_types
from credbl_ai_extract.backend.upload_duplicate import UploadDuplicateHint
from credbl_ai_extract.backend.gemini_retry import call_with_gemini_retry
from credbl_ai_extract.backend.metadata_ingestion import (
    MetadataProvenance,
    normalize_document_type,
)
from credbl_ai_extract.backend.utils import build_chat_llm

logger = logging.getLogger(__name__)

_MAX_SAMPLE_CHARS = 12_000
_MAX_PDF_PAGES = 5
_MAX_CSV_ROWS = 50

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class InferredUploadMetadataLLM(BaseModel):
    """Structured output from Gemini for upload confirmation."""

    document_type: str = Field(
        description="Document type key from the allowed list only.",
    )
    document_type_confidence: float = Field(ge=0.0, le=1.0, default=0.5)
    property_address: str | None = Field(
        default=None,
        description="Street address of the subject property; null if not found.",
    )
    property_address_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    property_name: str | None = None
    property_name_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    owner: str | None = None
    owner_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    city: str | None = None
    city_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    state: str | None = None
    state_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    zip: str | None = None
    zip_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    market: str | None = None
    market_confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    submarket: str | None = None
    submarket_confidence: float = Field(ge=0.0, le=1.0, default=0.0)


class UploadAnalyzeResponse(BaseModel):
    document_type: str
    property_address: str | None = None
    property_name: str | None = None
    owner: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    market: str | None = None
    submarket: str | None = None
    field_sources: dict[str, MetadataProvenance] = Field(default_factory=dict)
    sample_chars: int = 0
    content_sha256: str | None = None
    duplicate: UploadDuplicateHint | None = None


def _import_pypdf():
    try:
        from pypdf import PdfReader  # noqa: F401

        return PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF analysis requires pypdf. Install with: pip install -e \".[pdf,worker]\""
        ) from exc


def _cap_sample(text: str) -> str:
    text = text.strip()
    if len(text) <= _MAX_SAMPLE_CHARS:
        return text
    return text[:_MAX_SAMPLE_CHARS]


def extract_sample_text(file_bytes: bytes, *, filename: str) -> str:
    """Extract a bounded plain-text sample for metadata inference."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _cap_sample(_sample_from_pdf(file_bytes))
    if ext == ".csv":
        return _cap_sample(_sample_from_csv(file_bytes))
    if ext == ".docx":
        return _cap_sample(_sample_from_docx(file_bytes))
    if ext == ".doc":
        return ""
    raise ValueError(f"Unsupported extension for analyze: {ext!r}")


def _sample_from_pdf(pdf_bytes: bytes) -> str:
    PdfReader = _import_pypdf()
    reader = PdfReader(io.BytesIO(pdf_bytes))
    parts: list[str] = []
    for page in reader.pages[:_MAX_PDF_PAGES]:
        text = page.extract_text() or ""
        if text.strip():
            parts.append(text)
    return "\n\n".join(parts)


def _sample_from_csv(csv_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            text = csv_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = csv_bytes.decode("utf-8", errors="replace")

    reader = csv.reader(io.StringIO(text))
    rows: list[list[str]] = []
    for i, row in enumerate(reader):
        if i >= _MAX_CSV_ROWS:
            break
        rows.append(row)
    if not rows:
        return text[:_MAX_SAMPLE_CHARS]
    return "\n".join(",".join(cell for cell in row) for row in rows)


def _sample_from_docx(docx_bytes: bytes) -> str:
    parts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
        try:
            xml_bytes = zf.read("word/document.xml")
        except KeyError:
            return ""
    root = ET.fromstring(xml_bytes)
    for para in root.iter(f"{_W_NS}p"):
        texts = [node.text for node in para.iter(f"{_W_NS}t") if node.text]
        line = "".join(texts).strip()
        if line:
            parts.append(line)
    return "\n".join(parts)


def _strip_optional(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _provenance_for_field(value: str | None, confidence: float) -> MetadataProvenance:
    if value:
        return MetadataProvenance(value_source="derived", confidence=confidence)
    return MetadataProvenance(value_source="unknown", confidence=0.0)


def _build_field_sources(inferred: InferredUploadMetadataLLM) -> dict[str, MetadataProvenance]:
    return {
        "document_type": _provenance_for_field(
            inferred.document_type,
            inferred.document_type_confidence,
        ),
        "property_address": _provenance_for_field(
            inferred.property_address,
            inferred.property_address_confidence,
        ),
        "property_name": _provenance_for_field(
            inferred.property_name,
            inferred.property_name_confidence,
        ),
        "owner": _provenance_for_field(inferred.owner, inferred.owner_confidence),
        "city": _provenance_for_field(inferred.city, inferred.city_confidence),
        "state": _provenance_for_field(inferred.state, inferred.state_confidence),
        "zip": _provenance_for_field(inferred.zip, inferred.zip_confidence),
        "market": _provenance_for_field(inferred.market, inferred.market_confidence),
        "submarket": _provenance_for_field(
            inferred.submarket,
            inferred.submarket_confidence,
        ),
    }


def _document_type_prompt_lines() -> str:
    return "\n".join(f"- {t.key}: {t.label}" for t in list_document_types())


_INFERENCE_PROMPT = PromptTemplate(
    "You extract commercial real estate upload metadata from a document sample.\n\n"
    "Filename: {filename}\n\n"
    "Allowed document_type keys (use exactly one):\n"
    "{document_types}\n\n"
    "Document sample (may be incomplete or noisy):\n"
    "---\n"
    "{sample_text}\n"
    "---\n\n"
    "Rules:\n"
    "- Use null for any field not clearly supported by the sample; do not guess.\n"
    "- property_address should be the subject property street address when present.\n"
    "- Set confidence 0.0–1.0 per field (higher when explicitly stated in the sample).\n"
    "- For legacy .doc files with no sample text, infer only from filename if possible; "
    "otherwise use document_type other and nulls with low confidence.\n"
)


def infer_upload_metadata_from_sample(
    *,
    filename: str,
    sample_text: str,
) -> UploadAnalyzeResponse:
    """Run Gemini structured inference on a text sample."""
    llm = build_chat_llm()
    sample_for_prompt = sample_text.strip() or (
        "(No extractable text in sample; use filename and file type only.)"
    )

    def _predict() -> InferredUploadMetadataLLM:
        return llm.structured_predict(
            InferredUploadMetadataLLM,
            _INFERENCE_PROMPT,
            filename=filename,
            document_types=_document_type_prompt_lines(),
            sample_text=sample_for_prompt,
        )

    inferred = call_with_gemini_retry(
        _predict,
        operation_name=f"infer_upload_metadata filename={filename!r}",
    )

    doc_type = normalize_document_type(inferred.document_type)
    return UploadAnalyzeResponse(
        document_type=doc_type.value,
        property_address=_strip_optional(inferred.property_address),
        property_name=_strip_optional(inferred.property_name),
        owner=_strip_optional(inferred.owner),
        city=_strip_optional(inferred.city),
        state=_strip_optional(inferred.state),
        zip=_strip_optional(inferred.zip),
        market=_strip_optional(inferred.market),
        submarket=_strip_optional(inferred.submarket),
        field_sources=_build_field_sources(inferred),
        sample_chars=len(sample_text),
    )


def analyze_upload_file(file_bytes: bytes, *, filename: str) -> UploadAnalyzeResponse:
    """Extract sample text and infer upload metadata."""
    sample = extract_sample_text(file_bytes, filename=filename)
    logger.info(
        "analyze_upload_file filename=%s sample_chars=%d",
        filename,
        len(sample),
    )
    return infer_upload_metadata_from_sample(filename=filename, sample_text=sample)
