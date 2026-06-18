from __future__ import annotations

from unittest.mock import MagicMock

from requests.exceptions import Timeout

from credbl_ai_extract.backend.address_resolution.census_resolver import CensusAddressResolver
from credbl_ai_extract.backend.address_resolution.models import ResolutionStatus


def _census_match() -> dict:
    return {
        "matchedAddress": "1551 BUSSE RD, ELK GROVE VILLAGE, IL, 60007",
        "coordinates": {"x": -87.95, "y": 42.0},
        "addressComponents": {
            "fromAddress": "1551",
            "streetName": "BUSSE",
            "suffixType": "RD",
            "city": "ELK GROVE VILLAGE",
            "state": "IL",
            "zip": "60007",
        },
    }


def test_census_resolver_resolved_match() -> None:
    client = MagicMock()
    client.onelineaddress.return_value = [_census_match()]
    resolver = CensusAddressResolver(client=client)

    result = resolver.resolve(
        address="1551 Busse Rd",
        city="Elk Grove Village",
        state="IL",
        zip="60007",
    )

    assert result.status == ResolutionStatus.resolved
    assert result.canonical_address == "1551 BUSSE RD, ELK GROVE VILLAGE, IL, 60007"
    assert result.address_key
    assert result.latitude == 42.0
    assert result.longitude == -87.95
    assert result.resolver == "census"
    client.onelineaddress.assert_called_once()
    assert client.onelineaddress.call_args.kwargs["returntype"] == "locations"


def test_census_resolver_no_match_needs_review() -> None:
    client = MagicMock()
    client.onelineaddress.return_value = []
    resolver = CensusAddressResolver(client=client)

    result = resolver.resolve(address="not a real place xyz")

    assert result.status == ResolutionStatus.needs_review
    assert not result.address_key


def test_census_resolver_timeout_failed() -> None:
    client = MagicMock()
    client.onelineaddress.side_effect = Timeout("timeout")
    resolver = CensusAddressResolver(client=client)

    result = resolver.resolve(address="1551 Busse Rd")

    assert result.status == ResolutionStatus.failed
