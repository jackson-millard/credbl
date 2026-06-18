from __future__ import annotations

from credbl_ai_extract.backend.metadata_ingestion import normalize_property_address


def build_address_key(components: dict[str, str | None]) -> str:
    """Build a stable dedup key from geocoder address components."""
    from_addr = (components.get("fromAddress") or "").strip()
    pre_dir = (components.get("preDirection") or "").strip().lower()
    street = (components.get("streetName") or "").strip().lower()
    suffix = (components.get("suffixType") or "").strip().lower()
    city = (components.get("city") or "").strip().lower()
    state = (components.get("state") or "").strip().upper()
    zip_raw = (components.get("zip") or "").strip()
    zip5 = zip_raw[:5] if zip_raw else ""

    parts = [from_addr, pre_dir, street, suffix, city, state, zip5]
    raw_key = "|".join(p for p in parts if p)
    return normalize_property_address(raw_key.replace("|", " ")).replace(" ", "|")


def build_geocode_query(
    *,
    address: str,
    city: str | None = None,
    state: str | None = None,
    zip: str | None = None,
) -> str:
    """Combine candidate address parts into a single geocoder query."""
    parts: list[str] = []
    if address.strip():
        parts.append(address.strip())
    if city and city.strip():
        parts.append(city.strip())
    state_zip: list[str] = []
    if state and state.strip():
        state_zip.append(state.strip())
    if zip and zip.strip():
        state_zip.append(zip.strip())
    if state_zip:
        parts.append(" ".join(state_zip))
    return ", ".join(parts)
