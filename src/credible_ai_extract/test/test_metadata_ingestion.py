from __future__ import annotations

from credible_ai_extract.backend.metadata_ingestion import (
    DocumentTypeKey,
    UploadMetadataInput,
    generate_property_id,
    normalized_document_metadata_from_upload,
    normalize_document_type,
    normalize_property_address,
)


def test_normalize_property_address() -> None:
    assert normalize_property_address(" 1551 Busse Road, Elk Grove Village ") == "1551 busse rd elk grove village"


def test_generate_property_id_stable() -> None:
    a = generate_property_id("1551 Busse Rd", property_name="Busse Center", city="Elk Grove Village")
    b = generate_property_id("1551 busse road", property_name="Busse Center", city="Elk Grove Village")
    assert a == b


def test_normalize_document_type_aliases() -> None:
    assert normalize_document_type("bov") == DocumentTypeKey.broker_opinion_of_value
    assert normalize_document_type("unknown_type") == DocumentTypeKey.other


def test_build_metadata_from_upload_uses_only_user_fields() -> None:
    upload = UploadMetadataInput(
        property_address="1551 Busse Rd",
        document_type=DocumentTypeKey.offering_memorandum,
        property_name="Busse Commerce Center",
        owner="Credible Owner LLC",
        city="Elk Grove Village",
        market="Chicago",
        submarket="O'Hare",
    )
    final_meta = normalized_document_metadata_from_upload(upload, source_file="uploads/sample.pdf")
    assert "1551 busse rd" in final_meta.property_address
    assert final_meta.document_type == DocumentTypeKey.offering_memorandum
    assert final_meta.property_name == "Busse Commerce Center"
    assert final_meta.owner == "Credible Owner LLC"
    assert final_meta.city == "Elk Grove Village"
    assert final_meta.market == "Chicago"
    assert final_meta.submarket == "O'Hare"
    assert final_meta.field_sources["property_address"].value_source == "user"
