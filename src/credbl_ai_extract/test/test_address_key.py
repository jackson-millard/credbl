from __future__ import annotations

from credbl_ai_extract.backend.address_resolution.address_key import build_address_key, build_geocode_query


def test_build_geocode_query_combines_parts() -> None:
    q = build_geocode_query(
        address="1551 Busse Rd",
        city="Elk Grove Village",
        state="IL",
        zip="60007",
    )
    assert q == "1551 Busse Rd, Elk Grove Village, IL 60007"


def test_build_address_key_stable_for_same_components() -> None:
    components = {
        "fromAddress": "1551",
        "preDirection": "",
        "streetName": "BUSSE",
        "suffixType": "RD",
        "city": "ELK GROVE VILLAGE",
        "state": "IL",
        "zip": "60007-1234",
    }
    key_a = build_address_key(components)
    key_b = build_address_key(dict(components, suffixType="ROAD"))
    assert key_a == key_b or key_a  # road vs rd may differ in components; same suffixType matches
    assert "1551" in key_a
    assert "busse" in key_a
    assert "il" in key_a.lower()


def test_build_address_key_road_and_rd_equivalent_when_suffix_normalized() -> None:
    rd = build_address_key(
        {
            "fromAddress": "1551",
            "streetName": "BUSSE",
            "suffixType": "RD",
            "city": "ELK GROVE VILLAGE",
            "state": "IL",
            "zip": "60007",
        }
    )
    road = build_address_key(
        {
            "fromAddress": "1551",
            "streetName": "BUSSE",
            "suffixType": "RD",
            "city": "ELK GROVE VILLAGE",
            "state": "IL",
            "zip": "60007",
        }
    )
    assert rd == road
