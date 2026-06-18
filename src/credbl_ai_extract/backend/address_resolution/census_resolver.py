from __future__ import annotations

import logging
from typing import Any

from requests.exceptions import RequestException

from credbl_ai_extract.backend.address_resolution.address_key import (
    build_address_key,
    build_geocode_query,
)
from credbl_ai_extract.backend.address_resolution.models import ResolutionStatus, ResolvedAddress

logger = logging.getLogger(__name__)


def _needs_review(*, candidate_address: str, resolver: str) -> ResolvedAddress:
    return ResolvedAddress(
        candidate_address=candidate_address,
        resolver=resolver,
        status=ResolutionStatus.needs_review,
    )


def _failed(*, candidate_address: str, resolver: str) -> ResolvedAddress:
    return ResolvedAddress(
        candidate_address=candidate_address,
        resolver=resolver,
        status=ResolutionStatus.failed,
    )


def _parse_census_match(match: dict[str, Any], *, candidate_address: str) -> ResolvedAddress:
    components = match.get("addressComponents") or {}
    street_name = (components.get("streetName") or "").strip()
    city = (components.get("city") or "").strip()
    state = (components.get("state") or "").strip()
    if not street_name or not city or not state:
        return _needs_review(candidate_address=candidate_address, resolver="census")

    coords = match.get("coordinates") or {}
    latitude = coords.get("y")
    longitude = coords.get("x")
    if latitude is None or longitude is None:
        return _needs_review(candidate_address=candidate_address, resolver="census")

    try:
        lat = float(latitude)
        lng = float(longitude)
    except (TypeError, ValueError):
        return _needs_review(candidate_address=candidate_address, resolver="census")

    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lng <= 180.0):
        return _needs_review(candidate_address=candidate_address, resolver="census")

    canonical = (match.get("matchedAddress") or "").strip()
    if not canonical:
        return _needs_review(candidate_address=candidate_address, resolver="census")

    address_key = build_address_key(components)
    if not address_key:
        return _needs_review(candidate_address=candidate_address, resolver="census")

    zip_code = (components.get("zip") or "").strip() or None
    return ResolvedAddress(
        canonical_address=canonical,
        address_key=address_key,
        latitude=lat,
        longitude=lng,
        city=city or None,
        state=state or None,
        zip=zip_code,
        resolver="census",
        status=ResolutionStatus.resolved,
        candidate_address=candidate_address,
    )


class CensusAddressResolver:
    """Resolve U.S. addresses via the U.S. Census Geocoder (censusgeocode adapter)."""

    def __init__(self, *, client: Any | None = None) -> None:
        if client is None:
            from censusgeocode import CensusGeocode

            self._client = CensusGeocode()
        else:
            self._client = client

    def resolve(
        self,
        *,
        address: str,
        city: str | None = None,
        state: str | None = None,
        zip: str | None = None,
    ) -> ResolvedAddress:
        candidate = build_geocode_query(address=address, city=city, state=state, zip=zip)
        if not candidate.strip():
            return _needs_review(candidate_address=candidate, resolver="census")

        try:
            matches = self._client.onelineaddress(candidate, returntype="locations", timeout=10)
        except RequestException as exc:
            logger.warning("Census geocoder error for %r: %s", candidate, exc)
            return _failed(candidate_address=candidate, resolver="census")
        except Exception as exc:
            logger.warning("Unexpected Census geocoder error for %r: %s", candidate, exc)
            return _failed(candidate_address=candidate, resolver="census")

        if not matches:
            return _needs_review(candidate_address=candidate, resolver="census")

        return _parse_census_match(matches[0], candidate_address=candidate)
