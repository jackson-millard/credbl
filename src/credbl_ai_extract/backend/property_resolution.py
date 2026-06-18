"""Orchestrate address resolution and property assignment."""

from __future__ import annotations

import hashlib
import logging

from pydantic import BaseModel, Field

from credbl_ai_extract.backend.address_resolution.census_resolver import CensusAddressResolver
from credbl_ai_extract.backend.address_resolution.models import ResolutionStatus, ResolvedAddress
from credbl_ai_extract.backend.db.properties import create_property_sync, get_property_by_address_key_sync
from credbl_ai_extract.backend.metadata_ingestion import UploadMetadataInput

logger = logging.getLogger(__name__)


def property_id_from_address_key(org_id: str, address_key: str) -> str:
    seed = f"{org_id}|{address_key}"
    digest = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:16]
    return f"prop_{digest}"


class PropertyResolutionResult(BaseModel):
    property_id: str | None = None
    resolved_canonical_address: str | None = None
    address_key: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    property_resolution_status: str = Field(default=ResolutionStatus.needs_review.value)
    property_resolver: str | None = None
    candidate_address: str = ""


def _result_from_resolved(*, org_id: str, resolved: ResolvedAddress) -> PropertyResolutionResult:
    existing = get_property_by_address_key_sync(org_id=org_id, address_key=resolved.address_key)
    if existing is not None:
        logger.info(
            "property_reuse org=%s property_id=%s address_key=%s",
            org_id,
            existing.property_id,
            resolved.address_key,
        )
        return PropertyResolutionResult(
            property_id=existing.property_id,
            resolved_canonical_address=existing.canonical_address,
            address_key=existing.address_key,
            latitude=existing.latitude,
            longitude=existing.longitude,
            city=existing.city,
            state=existing.state,
            zip=existing.zip,
            property_resolution_status=ResolutionStatus.resolved.value,
            property_resolver=existing.resolver,
            candidate_address=resolved.candidate_address,
        )

    property_id = property_id_from_address_key(org_id, resolved.address_key)
    created = create_property_sync(
        property_id=property_id,
        org_id=org_id,
        address_key=resolved.address_key,
        canonical_address=resolved.canonical_address,
        city=resolved.city,
        state=resolved.state,
        zip=resolved.zip,
        latitude=resolved.latitude,
        longitude=resolved.longitude,
        resolver=resolved.resolver,
    )
    logger.info(
        "property_created org=%s property_id=%s address_key=%s",
        org_id,
        created.property_id,
        resolved.address_key,
    )
    return PropertyResolutionResult(
        property_id=created.property_id,
        resolved_canonical_address=created.canonical_address,
        address_key=created.address_key,
        latitude=created.latitude,
        longitude=created.longitude,
        city=created.city,
        state=created.state,
        zip=created.zip,
        property_resolution_status=ResolutionStatus.resolved.value,
        property_resolver=created.resolver,
        candidate_address=resolved.candidate_address,
    )


def resolve_and_assign_property(
    *,
    org_id: str,
    upload: UploadMetadataInput,
) -> PropertyResolutionResult:
    """Resolve candidate address via Census and assign or reuse a canonical property."""
    resolved = CensusAddressResolver().resolve(
        address=upload.property_address,
        city=upload.city,
        state=upload.state,
        zip=upload.zip,
    )

    if resolved.status == ResolutionStatus.resolved:
        return _result_from_resolved(org_id=org_id, resolved=resolved)

    return PropertyResolutionResult(
        property_id=None,
        resolved_canonical_address=resolved.canonical_address or None,
        address_key=resolved.address_key or None,
        latitude=resolved.latitude,
        longitude=resolved.longitude,
        city=resolved.city,
        state=resolved.state,
        zip=resolved.zip,
        property_resolution_status=resolved.status.value,
        property_resolver=resolved.resolver or None,
        candidate_address=resolved.candidate_address,
    )
