from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class DocumentType:
    key: str
    label: str
    extraction_instructions: str
    chunk_size: int = 1200
    chunk_overlap: int = 150


_DOCUMENT_TYPES: Dict[str, DocumentType] = {
    "offering_memorandum": DocumentType(
        key="offering_memorandum",
        label="Offering Memorandum",
        extraction_instructions=(
            "You are extracting structured fields from a commercial lease. "
            "Prefer explicit dates, monetary amounts, and clause language. "
            "If a field is not present, use null (for optional fields) rather than guessing. "
            "Return values in the correct data types."
        ),
        chunk_size=3000,
        chunk_overlap=200,
    ),
    "broker_opinion_of_value": DocumentType(
        key="broker_opinion_of_value",
        label="Broker Opinion of Value",
        extraction_instructions="Extract pricing rationale, assumptions, and valuation inputs.",
        chunk_size=1600,
        chunk_overlap=200,
    ),
    "appraisal": DocumentType(
        key="appraisal",
        label="Appraisal",
        extraction_instructions="Extract appraised value, valuation method, and effective date.",
        chunk_size=1600,
        chunk_overlap=200,
    ),
    "lease_comp": DocumentType(
        key="lease_comp",
        label="Lease Comp",
        extraction_instructions="Extract comparable lease terms, rates, and concessions.",
        chunk_size=1400,
        chunk_overlap=150,
    ),
    "sale_comp": DocumentType(
        key="sale_comp",
        label="Sale Comp",
        extraction_instructions="Extract comparable sale prices, cap rates, and transaction dates.",
        chunk_size=1400,
        chunk_overlap=150,
    ),
    "flyer": DocumentType(
        key="flyer",
        label="Flyer",
        extraction_instructions="Extract headline property facts, broker info, and marketing metrics.",
        chunk_size=1200,
        chunk_overlap=150,
    ),
    "other": DocumentType(
        key="other",
        label="Other",
        extraction_instructions="Extract any clear property identity and financial facts.",
        chunk_size=1200,
        chunk_overlap=150,
    ),
}


def get_document_type(document_type_key: str) -> DocumentType:
    try:
        return _DOCUMENT_TYPES[document_type_key]
    except KeyError as e:
        raise KeyError(
            f"Unknown document_type '{document_type_key}'. "
            f"Valid keys: {', '.join(sorted(_DOCUMENT_TYPES.keys()))}"
        ) from e


def list_document_types() -> List[DocumentType]:
    return [*_DOCUMENT_TYPES.values()]

