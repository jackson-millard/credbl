"""Metadata models and helpers for PDF upload and ingestion.

Upload UX intent (MVP):
- Keep the form lightweight and require only:
  - property_address
  - document_type
- Allow optional:
  - property_name, owner, city, market, submarket
- For now, persist only user-provided metadata.
- Automatic deterministic/LLM extraction is intentionally disabled.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Dict, Literal, TYPE_CHECKING

from pydantic import BaseModel, Field, field_validator

if TYPE_CHECKING:
    from credbl_ai_extract.backend.property_resolution import PropertyResolutionResult


class DocumentTypeKey(str, Enum):
    offering_memorandum = "offering_memorandum"
    broker_opinion_of_value = "broker_opinion_of_value"
    appraisal = "appraisal"
    lease_comp = "lease_comp"
    sale_comp = "sale_comp"
    other = "other"


class UploadMetadataInput(BaseModel):
    property_address: str = Field(..., min_length=3, max_length=300)
    document_type: DocumentTypeKey
    upload_file_name: str | None = Field(default=None, max_length=1024)
    property_name: str | None = Field(default=None, max_length=200)
    owner: str | None = Field(default=None, max_length=200)
    state: str | None = Field(default=None, max_length=120)
    zip: str | None = Field(default=None, max_length=120)
    city: str | None = Field(default=None, max_length=120)
    market: str | None = Field(default=None, max_length=120)
    submarket: str | None = Field(default=None, max_length=120)

    @field_validator(
        "property_address",
        "upload_file_name",
        "property_name",
        "owner",
        "city",
        "market",
        "submarket",
        mode="before",
    )
    @classmethod
    def _strip_or_none(cls, value: Any) -> Any:
        if value is None:
            return None
        text = str(value).strip()
        return text or None


class MetadataProvenance(BaseModel):
    value_source: Literal["user", "derived", "unknown"]
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class NormalizedDocumentMetadata(BaseModel):
    property_id: str | None = None
    property_name: str | None = None
    upload_file_name: str | None = Field(
        default=None,
        max_length=1024,
        description="Original PDF filename for citations (not the S3 object key).",
    )
    property_address: str
    resolved_canonical_address: str | None = None
    address_key: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    property_resolution_status: str | None = None
    property_resolver: str | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    market: str | None = None
    submarket: str | None = None
    owner: str | None = None
    document_type: DocumentTypeKey
    source_file: str | None = None
    field_sources: dict[str, MetadataProvenance] = Field(default_factory=dict)


def normalize_property_address(address: str) -> str:
    """Normalize address text for stable identity and matching."""
    text = " ".join(address.strip().lower().split())
    replacements = {
        " street": " st",
        " avenue": " ave",
        " road": " rd",
        " drive": " dr",
        " boulevard": " blvd",
        " lane": " ln",
        " court": " ct",
    }
    for src, target in replacements.items():
        text = text.replace(src, target)
    text = "".join(ch for ch in text if ch.isalnum() or ch in {" ", "#", "-"})
    return text


def normalize_document_type(value: str | DocumentTypeKey) -> DocumentTypeKey:
    if isinstance(value, DocumentTypeKey):
        return value
    raw = value.strip().lower().replace(" ", "_")
    aliases = {
        "om": DocumentTypeKey.offering_memorandum,
        "offering_memo": DocumentTypeKey.offering_memorandum,
        "bov": DocumentTypeKey.broker_opinion_of_value,
    }
    if raw in aliases:
        return aliases[raw]
    try:
        return DocumentTypeKey(raw)
    except ValueError:
        return DocumentTypeKey.other


def property_id_from_normalized_address(org_id: str, property_address: str) -> str:
    """Stable property key for one org from normalized address text (upload-time grouping)."""
    seed = f"{org_id}|{normalize_property_address(property_address)}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
    return f"prop_{digest}"


def generate_property_id(property_address: str, property_name: str | None = None, city: str | None = None) -> str:
    """Deprecated: use property_id_from_normalized_address for map grouping."""
    seed = "|".join(
        [
            normalize_property_address(property_address),
            (property_name or "").strip().lower(),
            (city or "").strip().lower(),
        ]
    )
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
    return f"prop_{digest}"


def normalized_document_metadata_from_resolution(
    upload: UploadMetadataInput,
    *,
    resolution: "PropertyResolutionResult",
    source_file: str | None = None,
    upload_file_name: str | None = None,
) -> NormalizedDocumentMetadata:
    """Build normalized metadata from upload fields and address resolution."""
    from credbl_ai_extract.backend.property_resolution import PropertyResolutionResult

    if not isinstance(resolution, PropertyResolutionResult):
        raise TypeError("resolution must be a PropertyResolutionResult")

    normalized_address = normalize_property_address(upload.property_address)
    resolved_upload_name = (upload_file_name or upload.upload_file_name or "").strip() or None
    resolved_city = resolution.city or upload.city
    resolved_state = resolution.state or upload.state
    resolved_zip = resolution.zip or upload.zip

    return NormalizedDocumentMetadata(
        property_id=resolution.property_id,
        property_name=upload.property_name,
        upload_file_name=resolved_upload_name,
        property_address=normalized_address,
        resolved_canonical_address=resolution.resolved_canonical_address,
        address_key=resolution.address_key,
        latitude=resolution.latitude,
        longitude=resolution.longitude,
        property_resolution_status=resolution.property_resolution_status,
        property_resolver=resolution.property_resolver,
        city=resolved_city,
        state=resolved_state,
        zip=resolved_zip,
        market=upload.market,
        submarket=upload.submarket,
        owner=upload.owner,
        document_type=upload.document_type,
        source_file=source_file,
        field_sources={
            "property_address": MetadataProvenance(value_source="user", confidence=1.0),
            "document_type": MetadataProvenance(value_source="user", confidence=1.0),
            "property_name": MetadataProvenance(value_source="user" if upload.property_name else "unknown", confidence=1.0 if upload.property_name else 0.0),
            "owner": MetadataProvenance(value_source="user" if upload.owner else "unknown", confidence=1.0 if upload.owner else 0.0),
            "city": MetadataProvenance(value_source="user" if upload.city else "unknown", confidence=1.0 if upload.city else 0.0),
            "state": MetadataProvenance(value_source="user" if upload.state else "unknown", confidence=1.0 if upload.state else 0.0),
            "zip": MetadataProvenance(value_source="user" if upload.zip else "unknown", confidence=1.0 if upload.zip else 0.0),
            "market": MetadataProvenance(value_source="user" if upload.market else "unknown", confidence=1.0 if upload.market else 0.0),
            "submarket": MetadataProvenance(value_source="user" if upload.submarket else "unknown", confidence=1.0 if upload.submarket else 0.0),
        },
    )


def normalized_document_metadata_for_ingest(
    upload: UploadMetadataInput,
    *,
    org_id: str,
    property_id: str | None = None,
    source_file: str | None = None,
    upload_file_name: str | None = None,
) -> NormalizedDocumentMetadata:
    """Build chunk metadata from upload fields and a stable org-scoped property_id."""
    normalized_address = normalize_property_address(upload.property_address)
    resolved_upload_name = (upload_file_name or upload.upload_file_name or "").strip() or None
    resolved_property_id = property_id or property_id_from_normalized_address(org_id, upload.property_address)
    return NormalizedDocumentMetadata(
        property_id=resolved_property_id,
        property_name=upload.property_name,
        upload_file_name=resolved_upload_name,
        property_address=normalized_address,
        city=upload.city,
        state=upload.state,
        zip=upload.zip,
        market=upload.market,
        submarket=upload.submarket,
        owner=upload.owner,
        document_type=upload.document_type,
        source_file=source_file,
        field_sources={
            "property_address": MetadataProvenance(value_source="user", confidence=1.0),
            "document_type": MetadataProvenance(value_source="user", confidence=1.0),
            "property_name": MetadataProvenance(value_source="user" if upload.property_name else "unknown", confidence=1.0 if upload.property_name else 0.0),
            "owner": MetadataProvenance(value_source="user" if upload.owner else "unknown", confidence=1.0 if upload.owner else 0.0),
            "city": MetadataProvenance(value_source="user" if upload.city else "unknown", confidence=1.0 if upload.city else 0.0),
            "state": MetadataProvenance(value_source="user" if upload.state else "unknown", confidence=1.0 if upload.state else 0.0),
            "zip": MetadataProvenance(value_source="user" if upload.zip else "unknown", confidence=1.0 if upload.zip else 0.0),
            "market": MetadataProvenance(value_source="user" if upload.market else "unknown", confidence=1.0 if upload.market else 0.0),
            "submarket": MetadataProvenance(value_source="user" if upload.submarket else "unknown", confidence=1.0 if upload.submarket else 0.0),
        },
    )


def normalized_document_metadata_from_upload(
    upload: UploadMetadataInput,
    *,
    org_id: str,
    source_file: str | None = None,
    upload_file_name: str | None = None,
) -> NormalizedDocumentMetadata:
    """Build normalized metadata using user-provided upload form fields only."""
    return normalized_document_metadata_for_ingest(
        upload,
        org_id=org_id,
        source_file=source_file,
        upload_file_name=upload_file_name,
    )


def parse_upload_metadata_from_s3_metadata(metadata: Dict[str, str]) -> UploadMetadataInput:
    """Build UploadMetadataInput from S3 user metadata for worker ingestion."""
    return UploadMetadataInput(
        property_address=metadata.get("property-address", "unknown address"),
        document_type=normalize_document_type(metadata.get("document-type", "other")),
        upload_file_name=metadata.get("file-name"),
        property_name=metadata.get("property-name"),
        owner=metadata.get("owner"),
        city=metadata.get("city"),
        state=metadata.get("state"),
        zip=metadata.get("zip"),
        market=metadata.get("market"),
        submarket=metadata.get("submarket"),
    )
