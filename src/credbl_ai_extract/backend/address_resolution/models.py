from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ResolutionStatus(str, Enum):
    resolved = "resolved"
    needs_review = "needs_review"
    failed = "failed"


class ResolvedAddress(BaseModel):
    canonical_address: str = ""
    address_key: str = ""
    latitude: float | None = None
    longitude: float | None = None
    city: str | None = None
    state: str | None = None
    zip: str | None = None
    resolver: str = ""
    status: ResolutionStatus = ResolutionStatus.needs_review
    candidate_address: str = Field(
        default="",
        description="Original candidate query text sent to the resolver.",
    )
