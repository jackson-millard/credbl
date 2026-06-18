from __future__ import annotations

from credbl_ai_extract.backend.metadata_ingestion import (
    DocumentTypeKey,
    UploadMetadataInput,
    generate_property_id,
    normalized_document_metadata_from_resolution,
    normalized_document_metadata_from_upload,
    normalize_document_type,
    normalize_property_address,
    parse_upload_metadata_from_s3_metadata,
    property_id_from_normalized_address,
)
from credbl_ai_extract.backend.property_resolution import PropertyResolutionResult


def test_normalize_property_address() -> None:
    assert normalize_property_address(" 1551 Busse Road, Elk Grove Village ") == "1551 busse rd elk grove village"


def test_generate_property_id_stable() -> None:
    a = generate_property_id("1551 Busse Rd", property_name="Busse Center", city="Elk Grove Village")
    b = generate_property_id("1551 busse road", property_name="Busse Center", city="Elk Grove Village")
    assert a == b


def test_property_id_from_normalized_address_stable_for_address_variants() -> None:
    org = "org_test"
    a = property_id_from_normalized_address(org, "1551 Busse Rd")
    b = property_id_from_normalized_address(org, "1551 BUSSE RD")
    c = property_id_from_normalized_address(org, "1551 busse road")
    assert a == b == c
    assert a.startswith("prop_")


def test_property_id_from_normalized_address_scoped_by_org() -> None:
    address = "1551 Busse Rd"
    a = property_id_from_normalized_address("org_a", address)
    b = property_id_from_normalized_address("org_b", address)
    assert a != b


def test_normalize_document_type_aliases() -> None:
    assert normalize_document_type("bov") == DocumentTypeKey.broker_opinion_of_value
    assert normalize_document_type("unknown_type") == DocumentTypeKey.other


def test_parse_upload_metadata_from_s3_reads_file_name() -> None:
    meta = parse_upload_metadata_from_s3_metadata(
        {
            "property-address": "1551 Busse Rd",
            "document-type": "offering_memorandum",
            "file-name": "My OM.pdf",
        }
    )
    assert meta.upload_file_name == "My OM.pdf"


def test_build_metadata_from_upload_uses_only_user_fields() -> None:
    upload = UploadMetadataInput(
        property_address="1551 Busse Rd",
        document_type=DocumentTypeKey.offering_memorandum,
        property_name="Busse Commerce Center",
        owner="CREDBL Owner LLC",
        city="Elk Grove Village",
        market="Chicago",
        submarket="O'Hare",
    )
    final_meta = normalized_document_metadata_from_upload(
        upload,
        org_id="org_test",
        source_file="uploads/sample.pdf",
        upload_file_name="Human Name.pdf",
    )
    assert final_meta.upload_file_name == "Human Name.pdf"
    assert "1551 busse rd" in final_meta.property_address
    assert final_meta.document_type == DocumentTypeKey.offering_memorandum
    assert final_meta.property_name == "Busse Commerce Center"
    assert final_meta.owner == "CREDBL Owner LLC"
    assert final_meta.city == "Elk Grove Village"
    assert final_meta.market == "Chicago"
    assert final_meta.submarket == "O'Hare"
    assert final_meta.field_sources["property_address"].value_source == "user"


def test_build_metadata_from_resolution_uses_candidate_address() -> None:
    upload = UploadMetadataInput(
        property_address="1551 Busse Rd",
        document_type=DocumentTypeKey.offering_memorandum,
        city="Elk Grove Village",
        state="IL",
    )
    resolution = PropertyResolutionResult(
        property_id="prop_abc123",
        resolved_canonical_address="1551 BUSSE RD, ELK GROVE VILLAGE, IL, 60007",
        address_key="1551|busse|rd|il|60007",
        latitude=42.0,
        longitude=-87.95,
        city="ELK GROVE VILLAGE",
        state="IL",
        zip="60007",
        property_resolution_status="resolved",
        property_resolver="census",
    )
    final_meta = normalized_document_metadata_from_resolution(
        upload,
        resolution=resolution,
        source_file="uploads/sample.pdf",
    )
    assert final_meta.property_id == "prop_abc123"
    assert "1551 busse rd" in final_meta.property_address
    assert final_meta.resolved_canonical_address == resolution.resolved_canonical_address
    assert final_meta.property_resolution_status == "resolved"


def test_build_metadata_from_resolution_needs_review_has_no_property_id() -> None:
    upload = UploadMetadataInput(
        property_address="1551 Busse Rd",
        document_type=DocumentTypeKey.offering_memorandum,
    )
    resolution = PropertyResolutionResult(
        property_id=None,
        property_resolution_status="needs_review",
        property_resolver="census",
    )
    final_meta = normalized_document_metadata_from_resolution(upload, resolution=resolution)
    assert final_meta.property_id is None
    assert final_meta.property_address == "1551 busse rd"
    assert final_meta.property_resolution_status == "needs_review"
