from __future__ import annotations

from unittest.mock import MagicMock, patch

from credbl_ai_extract.backend.address_resolution.models import ResolutionStatus, ResolvedAddress
from credbl_ai_extract.backend.db.properties import PropertyRow
from credbl_ai_extract.backend.metadata_ingestion import DocumentTypeKey, UploadMetadataInput
from credbl_ai_extract.backend.property_resolution import (
    property_id_from_address_key,
    resolve_and_assign_property,
)


def _resolved() -> ResolvedAddress:
    return ResolvedAddress(
        canonical_address="1551 BUSSE RD, ELK GROVE VILLAGE, IL, 60007",
        address_key="1551|busse|rd|elk|grove|village|IL|60007",
        latitude=42.0,
        longitude=-87.95,
        city="ELK GROVE VILLAGE",
        state="IL",
        zip="60007",
        resolver="census",
        status=ResolutionStatus.resolved,
        candidate_address="1551 Busse Rd, Elk Grove Village, IL 60007",
    )


def _upload() -> UploadMetadataInput:
    return UploadMetadataInput(
        property_address="1551 Busse Rd",
        document_type=DocumentTypeKey.offering_memorandum,
        city="Elk Grove Village",
        state="IL",
        zip="60007",
    )


def _mock_resolver(resolved: ResolvedAddress) -> MagicMock:
    resolver = MagicMock()
    resolver.resolve.return_value = resolved
    return resolver


def test_property_id_from_address_key_stable() -> None:
    a = property_id_from_address_key("org_1", "1551|busse|rd|il|60007")
    b = property_id_from_address_key("org_1", "1551|busse|rd|il|60007")
    c = property_id_from_address_key("org_2", "1551|busse|rd|il|60007")
    assert a == b
    assert a != c
    assert a.startswith("prop_")


def test_resolve_creates_new_property() -> None:
    with (
        patch(
            "credbl_ai_extract.backend.property_resolution.CensusAddressResolver",
            return_value=_mock_resolver(_resolved()),
        ),
        patch(
            "credbl_ai_extract.backend.property_resolution.get_property_by_address_key_sync",
            return_value=None,
        ),
        patch("credbl_ai_extract.backend.property_resolution.create_property_sync") as create_mock,
    ):
        create_mock.return_value = PropertyRow(
            property_id=property_id_from_address_key("org_1", _resolved().address_key),
            org_id="org_1",
            address_key=_resolved().address_key,
            canonical_address=_resolved().canonical_address,
            city=_resolved().city,
            state=_resolved().state,
            zip=_resolved().zip,
            latitude=_resolved().latitude,
            longitude=_resolved().longitude,
            resolver="census",
            resolution_status="resolved",
        )
        result = resolve_and_assign_property(org_id="org_1", upload=_upload())

    create_mock.assert_called_once()
    assert result.property_id is not None
    assert result.property_resolution_status == "resolved"
    assert result.resolved_canonical_address == _resolved().canonical_address


def test_resolve_reuses_existing_property() -> None:
    existing = PropertyRow(
        property_id="prop_existing123456",
        org_id="org_1",
        address_key=_resolved().address_key,
        canonical_address=_resolved().canonical_address,
        city=_resolved().city,
        state=_resolved().state,
        zip=_resolved().zip,
        latitude=_resolved().latitude,
        longitude=_resolved().longitude,
        resolver="census",
        resolution_status="resolved",
    )

    with (
        patch(
            "credbl_ai_extract.backend.property_resolution.CensusAddressResolver",
            return_value=_mock_resolver(_resolved()),
        ),
        patch(
            "credbl_ai_extract.backend.property_resolution.get_property_by_address_key_sync",
            return_value=existing,
        ),
        patch("credbl_ai_extract.backend.property_resolution.create_property_sync") as create_mock,
    ):
        result = resolve_and_assign_property(org_id="org_1", upload=_upload())

    create_mock.assert_not_called()
    assert result.property_id == "prop_existing123456"


def test_resolve_needs_review_skips_property_creation() -> None:
    with (
        patch(
            "credbl_ai_extract.backend.property_resolution.CensusAddressResolver",
            return_value=_mock_resolver(
                ResolvedAddress(
                    status=ResolutionStatus.needs_review,
                    resolver="census",
                    candidate_address="1551 Busse Rd",
                )
            ),
        ),
        patch("credbl_ai_extract.backend.property_resolution.create_property_sync") as create_mock,
    ):
        result = resolve_and_assign_property(org_id="org_1", upload=_upload())

    create_mock.assert_not_called()
    assert result.property_id is None
    assert result.property_resolution_status == "needs_review"


def test_resolve_failed_skips_property_creation() -> None:
    with (
        patch(
            "credbl_ai_extract.backend.property_resolution.CensusAddressResolver",
            return_value=_mock_resolver(
                ResolvedAddress(
                    status=ResolutionStatus.failed,
                    resolver="census",
                    candidate_address="1551 Busse Rd",
                )
            ),
        ),
        patch("credbl_ai_extract.backend.property_resolution.create_property_sync") as create_mock,
    ):
        result = resolve_and_assign_property(org_id="org_1", upload=_upload())

    create_mock.assert_not_called()
    assert result.property_id is None
    assert result.property_resolution_status == "failed"
