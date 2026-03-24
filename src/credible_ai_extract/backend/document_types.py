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
        chunk_size=1600,
        chunk_overlap=200,
    )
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

