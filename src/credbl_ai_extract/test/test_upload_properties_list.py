from __future__ import annotations

from credbl_ai_extract.backend.metadata_ingestion import (
    property_id_from_normalized_address,
)


def test_property_id_groups_address_variants() -> None:
    org = "org_1"
    variants = ["1551 Busse Rd", "1551 BUSSE RD", "1551 busse road"]
    ids = {property_id_from_normalized_address(org, address) for address in variants}
    assert len(ids) == 1
